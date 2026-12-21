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
fn registered_pullback_uses_the_same_heterogeneous_mechanism() {
    use nerva::framework::mechanism::{
        DifferentiableMechanism, MemoryError, MemoryState, MultiScaleGradients, MultiScaleMemory,
        PortCotangent, PortRegistry, PortRunError, RegisteredBackwardError, RegisteredCall,
        RegisteredCallGradients,
    };

    fn backward(
        mechanism: &MultiScaleMemory,
        call: RegisteredCall<'_, [f32], MemoryState, MemoryState>,
    ) -> Result<RegisteredCallGradients, RegisteredBackwardError<MemoryError>> {
        let zero = vec![0.0; call.output.as_ref().len()];
        let output = call
            .output_cotangent
            .map(PortCotangent::get::<Vec<f32>>)
            .transpose()?
            .unwrap_or(&zero);
        let state = call
            .next_state_cotangent
            .map(PortCotangent::get::<Vec<f32>>)
            .transpose()?
            .unwrap_or(&zero);
        let gradients = mechanism
            .backward(call.input, call.previous_state, output, state)
            .map_err(|error| {
                RegisteredBackwardError::ForwardValue(PortRunError::Operation(error))
            })?;
        Ok(CallCotangents {
            input: Some(PortCotangent::new(gradients.input.clone())),
            previous_state: Some(PortCotangent::new(gradients.previous_state.clone())),
            parameters: Some(Box::new(gradients)),
        })
    }

    let memory = |retention| MultiScaleMemory::new(NonZeroUsize::MIN, vec![retention]).unwrap();
    let mut registry = PortRegistry::default();
    registry
        .register_with_pullback::<Vec<f32>, _>("first".into(), memory(0.5), backward)
        .unwrap();
    registry
        .register_with_pullback::<MemoryState, _>("second".into(), memory(0.75), backward)
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("first".into()),
        PlanSpec::Call("second".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, MemoryState>(&spec, ExecutionMode::Research, 2)
        .unwrap();
    let (result, recording) = plan.session().unwrap().run_for_backward(vec![4.0]).unwrap();
    assert_eq!(result.as_ref().as_ref(), &[0.5]);
    let gradients = recording
        .backward(Some(PortCotangent::new(vec![1.0_f32])), BTreeMap::new())
        .unwrap();
    assert_eq!(
        gradients.input.unwrap().get::<Vec<f32>>().unwrap(),
        &[0.125]
    );
    assert_eq!(
        gradients.initial_states["second"]
            .get::<Vec<f32>>()
            .unwrap(),
        &[0.75]
    );
    let retentions = |i: usize| {
        &gradients.parameters[i]
            .gradient
            .downcast_ref::<MultiScaleGradients>()
            .unwrap()
            .retentions
    };
    assert_eq!(retentions(0), &[-1.0]);
    assert_eq!(retentions(1), &[-2.0]);
}

#[test]
fn registered_join_accumulates_shared_sources_and_reports_missing_pullbacks() {
    use nerva::framework::mechanism::{PortCotangent, PortRegistry, RegisteredBackwardError};

    let mut registry = PortRegistry::<&str>::default();
    registry
        .register_join_with_pullback(
            "sum".into(),
            |left: &Vec<f32>, right: &Vec<f32>| Ok(vec![left[0] + right[0]]),
            |_, _, _, output| {
                let gradient = output.get::<Vec<f32>>()?;
                Ok([
                    Some(PortCotangent::new(gradient.clone())),
                    Some(PortCotangent::new(gradient.clone())),
                ])
            },
        )
        .unwrap();
    registry.register("forward".into(), Affine(2.0)).unwrap();
    let identity = || PlanSpec::Sequence(vec![]);
    let spec = PlanSpec::Parallel {
        branches: vec![identity(), identity()],
        join: "sum".into(),
    };
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::Research, 1)
        .unwrap();
    let (output, recording) = plan.session().unwrap().run_for_backward(vec![3.0]).unwrap();
    assert_eq!(output.as_ref(), &[6.0]);
    let result = recording
        .backward(Some(PortCotangent::new(vec![2.0_f32])), BTreeMap::new())
        .unwrap();
    assert_eq!(result.input.unwrap().get::<Vec<f32>>().unwrap(), &[4.0]);

    let forward = registry
        .compile::<f64, f64>(
            &PlanSpec::Call("forward".into()),
            ExecutionMode::Research,
            1,
        )
        .unwrap();
    let (_, recording) = forward.session().unwrap().run_for_backward(2.0).unwrap();
    assert!(matches!(
        recording.backward(Some(PortCotangent::new(vec![1.0_f32])), BTreeMap::new()),
        Err(PlanBackwardError::Pullback { event: 0, error: RegisteredBackwardError::MissingCall(name) })
        if name == "forward"
    ));
}
