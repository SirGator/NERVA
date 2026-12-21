#![cfg(feature = "training")]

use nerva::{
    framework::mechanism::{
        CallCotangents, Effects, ExecutionMode, Mechanism, PlanSpec, PortCotangent, PortRegistry,
        RegisteredBackwardError, RegisteredCall, RegisteredCallGradients, RegisteredPlanGradients,
    },
    training::{NamedGradient, NamedGradients, PlanParameterError, PlanParameters, Sgd},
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
