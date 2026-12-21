#![cfg(feature = "training")]

use nerva::{
    framework::mechanism::{
        CallCotangents, Effects, ExecutionMode, Mechanism, PlanSpec, PortCotangent, PortRegistry,
        RegisteredBackwardError, RegisteredCall, RegisteredCallGradients, RegisteredPlanGradients,
    },
    training::{
        NamedGradient, NamedGradients, OptimizerError, PlanParameterError, PlanParameters, Sgd,
    },
};
use std::{collections::BTreeMap, num::NonZeroUsize};

struct Scale(f32);

impl Mechanism for Scale {
    type Input = Vec<f32>;
    type Output = Vec<f32>;
    type State = ();
    type Error = &'static str;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn transition(&self, input: &Vec<f32>, _: &()) -> Result<(Vec<f32>, ()), Self::Error> {
        Ok((vec![self.0 * input[0]], ()))
    }
}

fn backward(
    mechanism: &Scale,
    call: RegisteredCall<'_, Vec<f32>, (), Vec<f32>>,
) -> Result<RegisteredCallGradients, RegisteredBackwardError<&'static str>> {
    let output = call.output_cotangent.unwrap().get::<Vec<f32>>()?[0];
    Ok(CallCotangents {
        input: Some(PortCotangent::new(vec![output * mechanism.0])),
        previous_state: None,
        parameters: Some(Box::new(NamedGradients::from([(
            "weight".into(),
            NamedGradient {
                value: mechanism.0,
                derivative: output * call.input[0],
            },
        )]))),
    })
}

fn run_batch(parameters: &PlanParameters) -> (Vec<f32>, Vec<RegisteredPlanGradients>) {
    let mut registry = PortRegistry::default();
    for slot in ["first", "second"] {
        let scale = Scale(parameters.value(slot, "weight").unwrap());
        registry
            .register_with_pullback::<Vec<f32>, _>(slot.into(), scale, backward)
            .unwrap();
    }
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Repeat {
            count: NonZeroUsize::new(2).unwrap(),
            body: Box::new(PlanSpec::Call("first".into())),
        },
        PlanSpec::Call("second".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::Research, 3)
        .unwrap();
    [([2.0], 1.0_f32), ([4.0], 0.5_f32)]
        .into_iter()
        .map(|(input, seed)| {
            let (output, recording) = plan
                .session()
                .unwrap()
                .run_for_backward(input.to_vec())
                .unwrap();
            let gradients = recording
                .backward(Some(PortCotangent::new(vec![seed])), BTreeMap::new())
                .unwrap();
            (output[0], gradients)
        })
        .unzip()
}

#[test]
fn sgd_updates_reused_parameters_once_per_batch() {
    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    parameters
        .register("second", "weight", 2.0, 0.0..=4.0)
        .unwrap();
    parameters
        .register("inactive", "weight", 7.0, 0.0..=10.0)
        .unwrap();
    let (outputs, gradients) = run_batch(&parameters);
    assert_eq!(outputs, [1.0, 2.0]);
    assert!(gradients.iter().all(|plan| plan.parameters.len() == 3));

    let optimizer = Sgd::new(0.025).unwrap();
    let updated = optimizer
        .update_plan_parameters(&parameters, &gradients)
        .unwrap();
    assert_eq!(updated.value("first", "weight"), Some(0.3));
    assert_eq!(updated.value("second", "weight"), Some(1.975));
    assert_eq!(updated.value("inactive", "weight"), Some(7.0));
    let (predictions, _) = run_batch(&updated);
    assert!(
        predictions
            .iter()
            .zip(outputs)
            .all(|(&prediction, original)| prediction < original)
    );
    assert!(matches!(
        optimizer.update_plan_parameters(&updated, &gradients),
        Err(PlanParameterError::Stale { slot, parameter, .. }) if slot == "first" && parameter == "weight"
    ));
    let bounded = Sgd::new(0.1)
        .unwrap()
        .update_plan_parameters(&parameters, &gradients)
        .unwrap();
    assert_eq!(bounded.value("first", "weight"), Some(0.0));
    assert_eq!(parameters.value("first", "weight"), Some(0.5));
}

#[test]
fn parameter_table_rejects_invalid_entries_without_replacing_existing_values() {
    let mut parameters = PlanParameters::default();
    parameters
        .register("memory", "retention", 0.5, 0.0..=1.0)
        .unwrap();
    assert!(matches!(
        parameters.register("memory", "retention", 0.25, 0.0..=1.0),
        Err(PlanParameterError::Duplicate { .. })
    ));
    assert!(matches!(
        parameters.register("memory", "other", f32::NAN, 0.0..=1.0),
        Err(PlanParameterError::InvalidValue { .. })
    ));
    assert!(matches!(
        parameters.register("", "other", 0.25, 0.0..=1.0),
        Err(PlanParameterError::EmptyName)
    ));
    assert_eq!(parameters.value("memory", "retention"), Some(0.5));
}

fn contribution(slot: &str, value: f32, derivative: f32) -> RegisteredPlanGradients {
    use nerva::framework::mechanism::{CallParameterGradient, PlanGradients};

    PlanGradients {
        input: None,
        initial_states: BTreeMap::new(),
        parameters: vec![CallParameterGradient {
            event: 0,
            name: slot.into(),
            gradient: Box::new(NamedGradients::from([(
                "weight".into(),
                NamedGradient { value, derivative },
            )])),
        }],
    }
}

#[test]
fn adamw_named_history_matches_graph_adamw_and_preserves_inactive_entries() {
    use nerva::training::{AdamW, Gradients, Optimizer, ParameterBuffers, PlanAdamW};

    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    parameters
        .register("second", "weight", 2.0, 0.0..=4.0)
        .unwrap();
    let mut optimizer = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    let mut reference = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    let mut reference_value = ParameterBuffers::from_values(vec![0.5, 0.0, 0.0], 0);
    for derivative in [0.75, -0.5, 1.25] {
        let value = parameters.value("first", "weight").unwrap();
        let batch = [contribution("first", value, derivative)];
        parameters = optimizer
            .update_plan_parameters(&parameters, &batch)
            .unwrap();
        let mut gradients = Gradients::zeros(0);
        gradients.scalars_mut()[0] = derivative;
        reference.step(&mut reference_value, &gradients).unwrap();
        assert_eq!(
            parameters.value("first", "weight"),
            Some(reference_value.values()[0])
        );
        assert_eq!(parameters.value("second", "weight"), Some(2.0));
    }
    assert_eq!(optimizer.parameter_updates("first", "weight"), 3);
    assert_eq!(optimizer.parameter_updates("second", "weight"), 0);

    let (_, batch) = run_batch(&parameters);
    let next = optimizer
        .update_plan_parameters(&parameters, &batch)
        .unwrap();
    assert_eq!(optimizer.parameter_updates("first", "weight"), 4);
    assert_eq!(optimizer.parameter_updates("second", "weight"), 1);
    let mut fresh = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    let comparison = fresh.update_plan_parameters(&parameters, &batch).unwrap();
    assert_eq!(
        next.value("second", "weight"),
        comparison.value("second", "weight")
    );
    assert_ne!(
        next.value("first", "weight"),
        comparison.value("first", "weight")
    );

    let mut replacement = PlanParameters::default();
    replacement
        .register("first", "weight", 0.8, 0.0..=1.0)
        .unwrap();
    let replacement_update = [contribution("first", 0.8, 0.5)];
    let replaced = optimizer
        .update_plan_parameters(&replacement, &replacement_update)
        .unwrap();
    let fresh_replacement = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1)
        .unwrap()
        .update_plan_parameters(&replacement, &replacement_update)
        .unwrap();
    assert_eq!(replaced, fresh_replacement);
    assert_eq!(optimizer.parameter_updates("first", "weight"), 1);
}

#[test]
fn adamw_rejects_nonfinite_moments_without_advancing_other_history() {
    use nerva::training::PlanAdamW;

    let mut parameters = PlanParameters::default();
    for slot in ["first", "second"] {
        parameters.register(slot, "weight", 0.5, 0.0..=1.0).unwrap();
    }
    let mut optimizer = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).unwrap();
    let invalid = [
        contribution("first", 0.5, 1.0),
        contribution("second", 0.5, f32::MAX),
    ];
    assert!(matches!(
        optimizer.update_plan_parameters(&parameters, &invalid),
        Err(PlanParameterError::Optimizer(
            OptimizerError::NonFiniteParameter {
                field: "second moment",
                ..
            }
        ))
    ));
    assert_eq!(optimizer.parameter_updates("first", "weight"), 0);
    assert_eq!(optimizer.parameter_updates("second", "weight"), 0);
    let updated = optimizer
        .update_plan_parameters(&parameters, &[contribution("first", 0.5, 1.0)])
        .unwrap();
    assert!(updated.value("first", "weight").unwrap() < 0.5);
    assert_eq!(optimizer.parameter_updates("first", "weight"), 1);
}
