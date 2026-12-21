use nerva::framework::mechanism::{
    CallCotangents, CallPullback, Effects, ExecutionMode, Join, Mechanism, Plan, PlanBackwardError,
    PlanPullback, PlanSpec, PlanTrace, Predicate, Registry,
};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[derive(Clone, Copy)]
struct Affine(f64);

impl Mechanism for Affine {
    type Input = f64;
    type Output = f64;
    type State = f64;
    type Error = &'static str;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<f64, Self::Error> {
        Ok(0.0)
    }

    fn transition(&self, input: &f64, state: &f64) -> Result<(f64, f64), Self::Error> {
        let next = self.0 * input + 0.5 * state;
        Ok((next, next))
    }
}

fn record(input: f64, weight: f64) -> (f64, PlanTrace<f64, f64>) {
    let mut registry = Registry::default();
    for (name, weight) in [("a", weight), ("b", 2.0), ("other", 3.0)] {
        registry.register(name.into(), Affine(weight)).unwrap();
    }
    let mut predicates: Registry<Box<Predicate<'_, Affine>>> = Registry::default();
    predicates
        .register("positive".into(), Box::new(|value| Ok(*value > 0.0)))
        .unwrap();
    let mut joins: Registry<Box<Join<'_, Affine>>> = Registry::default();
    joins
        .register(
            "product".into(),
            Box::new(|values| Ok(values[0] * values[1])),
        )
        .unwrap();
    let spec = PlanSpec::Parallel {
        branches: vec![
            PlanSpec::Branch {
                predicate: "positive".into(),
                when_true: Box::new(PlanSpec::Repeat {
                    count: NonZeroUsize::new(2).unwrap(),
                    body: Box::new(PlanSpec::Call("a".into())),
                }),
                when_false: Box::new(PlanSpec::Call("other".into())),
            },
            PlanSpec::Call("b".into()),
        ],
        join: "product".into(),
    };
    let plan = Plan::compile_with_joins(
        &spec,
        &registry,
        Some(&predicates),
        &joins,
        ExecutionMode::Research,
        5,
    )
    .unwrap();
    plan.session().unwrap().run_recorded(input).unwrap()
}

struct Kernel {
    weight: f64,
    bad_join: bool,
}

impl PlanPullback<f64, f64> for Kernel {
    type ValueCotangent = f64;
    type StateCotangent = f64;
    type Parameters = f64;
    type Error = &'static str;

    fn call(
        &mut self,
        call: CallPullback<'_, f64, f64, f64, f64>,
    ) -> Result<CallCotangents<f64, f64, f64>, Self::Error> {
        let weight = match call.name {
            "a" => self.weight,
            "b" => 2.0,
            _ => return Err("unselected call was executed"),
        };
        let merged = call.output_cotangent.copied().unwrap_or_default()
            + call.next_state_cotangent.copied().unwrap_or_default();
        Ok(CallCotangents {
            input: Some(weight * merged),
            previous_state: Some(0.5 * merged),
            parameters: Some(call.input * merged),
        })
    }

    fn join(
        &mut self,
        _: &str,
        inputs: &[&f64],
        _: &f64,
        cotangent: &f64,
    ) -> Result<Vec<Option<f64>>, Self::Error> {
        if self.bad_join {
            return Ok(vec![]);
        }
        Ok(vec![
            Some(inputs[1] * cotangent),
            Some(inputs[0] * cotangent),
        ])
    }

    fn add_values(&mut self, accumulated: &mut f64, contribution: f64) -> Result<(), Self::Error> {
        *accumulated += contribution;
        Ok(())
    }
}

#[test]
fn reverse_plan_matches_finite_differences_for_shared_inputs_and_parameters() {
    let (input, weight) = (0.75, 1.25);
    let (_, trace) = record(input, weight);
    let mut kernel = Kernel {
        weight,
        bad_join: false,
    };
    let terminal = BTreeMap::from([("a".into(), 0.25), ("other".into(), 2.0)]);
    let result = trace.backward(Some(1.0), terminal, &mut kernel).unwrap();
    assert_eq!(result.initial_states["other"], 2.0);
    assert_eq!(
        result
            .parameters
            .iter()
            .map(|row| row.event)
            .collect::<Vec<_>>(),
        [1, 2, 3]
    );

    let objective = |input, weight| {
        let (output, trace) = record(input, weight);
        output
            + 0.25
                * trace
                    .value(nerva::framework::mechanism::ValueSource::Event(2))
                    .unwrap()
    };
    let delta = 1e-5;
    let dx = (objective(input + delta, weight) - objective(input - delta, weight)) / (2.0 * delta);
    let dw = (objective(input, weight + delta) - objective(input, weight - delta)) / (2.0 * delta);
    let shared_gradient: f64 = result
        .parameters
        .iter()
        .filter(|row| row.name == "a")
        .map(|row| row.gradient)
        .sum();
    assert!((dx - result.input.unwrap()).abs() < 1e-8);
    assert!((dw - shared_gradient).abs() < 1e-8);

    // State-only loss traverses the recurrent branch without activating the join or b.
    let state_only = trace
        .backward(None, BTreeMap::from([("a".into(), 1.0)]), &mut kernel)
        .unwrap();
    assert_eq!(state_only.parameters.len(), 2);
    assert_eq!(state_only.input, Some(weight * (weight + 0.5)));
    assert_eq!(state_only.initial_states.get("b"), None);

    kernel.bad_join = true;
    assert_eq!(
        trace.backward(Some(1.0), BTreeMap::new(), &mut kernel),
        Err(PlanBackwardError::JoinArity {
            event: 4,
            expected: 2,
            actual: 0
        })
    );
}

#[test]
fn reverse_heterogeneous_plan_uses_the_memory_derivative() {
    use nerva::framework::mechanism::{
        DifferentiableMechanism, MemoryState, MultiScaleGradients, MultiScaleMemory, PortRegistry,
    };
    use std::{any::Any, rc::Rc};

    struct MemoryKernel<'a>(&'a MultiScaleMemory);
    impl PlanPullback<Rc<dyn Any>, Rc<dyn Any>> for MemoryKernel<'_> {
        type ValueCotangent = Vec<f32>;
        type StateCotangent = Vec<f32>;
        type Parameters = MultiScaleGradients;
        type Error = &'static str;

        fn call(
            &mut self,
            call: CallPullback<'_, Rc<dyn Any>, Rc<dyn Any>, Vec<f32>, Vec<f32>>,
        ) -> Result<CallCotangents<Vec<f32>, Vec<f32>, MultiScaleGradients>, Self::Error> {
            let input = if let Some(value) = call.input.downcast_ref::<Vec<f32>>() {
                value.as_slice()
            } else {
                call.input
                    .downcast_ref::<MemoryState>()
                    .ok_or("input type")?
                    .as_ref()
            };
            let state = call
                .previous_state
                .downcast_ref::<MemoryState>()
                .ok_or("state type")?;
            let zero = [0.0];
            let gradients = self
                .0
                .backward(
                    input,
                    state,
                    call.output_cotangent.map_or(&zero, Vec::as_slice),
                    call.next_state_cotangent.map_or(&zero, Vec::as_slice),
                )
                .map_err(|_| "memory pullback")?;
            Ok(CallCotangents {
                input: Some(gradients.input.clone()),
                previous_state: Some(gradients.previous_state.clone()),
                parameters: Some(gradients),
            })
        }

        fn join(
            &mut self,
            _: &str,
            _: &[&Rc<dyn Any>],
            _: &Rc<dyn Any>,
            _: &Vec<f32>,
        ) -> Result<Vec<Option<Vec<f32>>>, Self::Error> {
            Err("unexpected join")
        }

        fn add_values(&mut self, _: &mut Vec<f32>, _: Vec<f32>) -> Result<(), Self::Error> {
            Err("unexpected fan-in")
        }
    }

    let memory = || MultiScaleMemory::new(NonZeroUsize::MIN, vec![0.5]).unwrap();
    let mut registry = PortRegistry::default();
    registry
        .register_borrowed::<Vec<f32>, _>("first".into(), memory())
        .unwrap();
    registry
        .register_borrowed::<MemoryState, _>("second".into(), memory())
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("first".into()),
        PlanSpec::Call("second".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, MemoryState>(&spec, ExecutionMode::Research, 2)
        .unwrap();
    let (result, trace) = plan.session().unwrap().run_recorded(vec![4.0]).unwrap();
    assert_eq!(result.as_ref().as_ref(), &[1.0]);
    let mut kernel = MemoryKernel(&memory());
    let gradients = trace
        .backward(Some(vec![1.0]), BTreeMap::new(), &mut kernel)
        .unwrap();
    assert_eq!(gradients.input, Some(vec![0.25]));
    assert_eq!(gradients.initial_states["first"], [0.25]);
    assert_eq!(gradients.initial_states["second"], [0.5]);
    assert_eq!(gradients.parameters[0].gradient.retentions, [-2.0]);
    assert_eq!(gradients.parameters[1].gradient.retentions, [-2.0]);
}
