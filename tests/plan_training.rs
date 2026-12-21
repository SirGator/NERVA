#![cfg(feature = "training")]

use nerva::{
    framework::mechanism::{
        CallCotangents, Effects, ExecutionMode, Mechanism, PlanBudget, PlanDocument, PlanError, PlanSpec,
        PortCotangent, RegisteredBackwardError, RegisteredCall, RegisteredCallGradients, RegisteredPlanGradients,
    },
    training::{
        NamedGradient, NamedGradients, OptimizerError, PlanFactories, PlanParameterError,
        PlanParameters, Sgd,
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

fn training_spec() -> PlanSpec {
    PlanSpec::Sequence(vec![
        PlanSpec::Repeat {
            count: NonZeroUsize::new(2).unwrap(),
            body: Box::new(PlanSpec::Call("first".into())),
        },
        PlanSpec::Call("second".into()),
    ])
}

fn training_factories() -> PlanFactories<'static, &'static str> {
    let mut factories = PlanFactories::default();
    for slot in ["first", "second"] {
        factories
            .register_with_pullback::<Vec<f32>, _>(
                slot,
                |values| Ok(Scale(values.require("weight")?)),
                backward,
            )
            .unwrap();
    }
    factories
}

fn run_batch(parameters: &PlanParameters) -> (Vec<f32>, Vec<RegisteredPlanGradients>) {
    run_batch_with_factories(
        &training_factories(),
        parameters,
        &PlanDocument::V1(training_spec()),
    )
}

fn run_batch_with_factories(
    factories: &PlanFactories<'_, &'static str>,
    parameters: &PlanParameters,
    document: &PlanDocument,
) -> (Vec<f32>, Vec<RegisteredPlanGradients>) {
    let generation = factories.materialize(document, parameters).unwrap();
    let plan = generation
        .compile::<Vec<f32>, Vec<f32>>(ExecutionMode::Research, 3)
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

#[cfg(feature = "checkpoint")]
#[test]
fn checkpoint_resumes_the_next_training_batch_exactly() {
    use nerva::training::{PlanAdamW, PlanTrainingCheckpoint};

    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    parameters
        .register("second", "weight", 2.0, 0.0..=4.0)
        .unwrap();
    let mut optimizer = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    let spec = PlanDocument::V1(training_spec());

    parameters = optimizer
        .update_plan_parameters(&parameters, &[contribution("first", 0.5, 0.75)])
        .unwrap();
    let checkpoint =
        PlanTrainingCheckpoint::capture(spec.clone(), 1, &parameters, Some(&optimizer));
    let bytes = serde_json::to_vec(&checkpoint).unwrap();
    let restored = serde_json::from_slice::<PlanTrainingCheckpoint>(&bytes)
        .unwrap()
        .restore()
        .unwrap();
    assert_eq!(restored.completed_batches, 1);
    assert_eq!(restored.plan, spec);
    assert_eq!(restored.parameters, parameters);
    let mut restored_optimizer = restored.adamw.unwrap();
    assert_eq!(restored_optimizer.parameter_updates("first", "weight"), 1);
    assert_eq!(restored_optimizer.parameter_updates("second", "weight"), 0);

    let factories = training_factories();
    let (outputs, expected_batch) = run_batch_with_factories(&factories, &parameters, &spec);
    let (restored_outputs, restored_batch) =
        run_batch_with_factories(&factories, &restored.parameters, &restored.plan);
    assert_eq!(restored_outputs, outputs);
    let expected = optimizer
        .update_plan_parameters(&parameters, &expected_batch)
        .unwrap();
    let actual = restored_optimizer
        .update_plan_parameters(&restored.parameters, &restored_batch)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(
        PlanTrainingCheckpoint::capture(spec.clone(), 2, &actual, Some(&restored_optimizer)),
        PlanTrainingCheckpoint::capture(spec, 2, &expected, Some(&optimizer)),
    );
}

#[cfg(feature = "checkpoint")]
#[test]
fn checkpoint_rejects_bad_versions_identities_and_moments() {
    use nerva::{
        framework::mechanism::PlanDocument,
        training::{PlanAdamW, PlanCheckpointError, PlanTrainingCheckpoint},
    };
    use serde_json::json;

    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    let mut optimizer = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    parameters = optimizer
        .update_plan_parameters(&parameters, &[contribution("first", 0.5, 0.75)])
        .unwrap();
    let checkpoint = serde_json::to_value(PlanTrainingCheckpoint::capture(
        PlanDocument::V1(training_spec()),
        1,
        &parameters,
        Some(&optimizer),
    ))
    .unwrap();
    let mut unknown_version = checkpoint.clone();
    unknown_version["version"] = json!("9");
    assert!(serde_json::from_value::<PlanTrainingCheckpoint>(unknown_version).is_err());
    let mut invalid_moment = checkpoint.clone();
    invalid_moment["training"]["adamw"]["history"][0]["second"] = json!(-1.0);
    let restore = |value| {
        serde_json::from_value::<PlanTrainingCheckpoint>(value)
            .unwrap()
            .restore()
    };
    assert!(matches!(
        restore(invalid_moment),
        Err(PlanCheckpointError::InvalidMoment { .. })
    ));
    let mut unknown_moment = checkpoint.clone();
    unknown_moment["training"]["adamw"]["history"][0]["name"] = json!("missing");
    assert!(matches!(
        restore(unknown_moment),
        Err(PlanCheckpointError::UnknownMoment { .. })
    ));
    let mut duplicate = checkpoint.clone();
    let history = duplicate["training"]["adamw"]["history"]
        .as_array_mut()
        .unwrap();
    history.push(history[0].clone());
    assert!(matches!(
        restore(duplicate),
        Err(PlanCheckpointError::DuplicateMoment { .. })
    ));
    let mut bad_beta = checkpoint.clone();
    bad_beta["training"]["adamw"]["beta1"] = json!(1.0);
    assert!(matches!(
        restore(bad_beta),
        Err(PlanCheckpointError::Optimizer(_))
    ));
}

#[test]
fn factories_reuse_slot_configuration_and_keep_existing_sessions_isolated() {
    use nerva::{framework::mechanism::RegistrationError, training::PlanBuildError};
    use std::{cell::Cell, rc::Rc};

    let builds = Rc::new(Cell::new(0));
    let observed = Rc::clone(&builds);
    let mut factories = PlanFactories::default();
    factories
        .register::<Vec<f32>, _>("scale", move |values| {
            let scale = Scale(values.require("weight")?);
            observed.set(observed.get() + 1);
            Ok(scale)
        })
        .unwrap();
    assert_eq!(
        factories.register::<Vec<f32>, _>("scale", |_| Ok(Scale(9.0))),
        Err(RegistrationError::DuplicateName)
    );
    factories
        .register::<Vec<f32>, _>("unused", |values| Ok(Scale(values.require("unused")?)))
        .unwrap();
    factories.add_setup(|registry| {
        registry.register_predicate("positive".into(), |row: &Vec<f32>| Ok(row[0] > 0.0))
    });
    let spec = PlanDocument::V1(PlanSpec::Branch {
        predicate: "positive".into(),
        when_true: Box::new(PlanSpec::Repeat {
            count: NonZeroUsize::new(2).unwrap(),
            body: Box::new(PlanSpec::Call("scale".into())),
        }),
        when_false: Box::new(PlanSpec::Sequence(vec![])),
    });

    assert!(matches!(
        factories.materialize(&spec, &PlanParameters::default()),
        Err(PlanBuildError::MissingParameter { slot, name }) if slot == "scale" && name == "weight"
    ));
    let parameters = |weight| {
        let mut table = PlanParameters::default();
        table
            .register("scale", "weight", weight, 0.0..=4.0)
            .unwrap();
        table
    };
    let before = factories.materialize(&spec, &parameters(2.0)).unwrap();
    let after = factories.materialize(&spec, &parameters(3.0)).unwrap();
    assert_eq!(builds.get(), 2);

    let previous_plan = before
        .compile::<Vec<f32>, Vec<f32>>(ExecutionMode::TokenInference, 3)
        .unwrap();
    let current_plan = after
        .compile::<Vec<f32>, Vec<f32>>(ExecutionMode::TokenInference, 3)
        .unwrap();
    let mut previous_session = previous_plan.session().unwrap();
    assert_eq!(previous_session.run(vec![1.0]).unwrap().as_ref(), &[4.0]);
    assert_eq!(
        current_plan
            .session()
            .unwrap()
            .run(vec![1.0])
            .unwrap()
            .as_ref(),
        &[9.0]
    );
    assert_eq!(previous_session.run(vec![2.0]).unwrap().as_ref(), &[8.0]);
}

#[test]
fn shared_parameter_collects_gradients_across_mechanism_slots() {
    use nerva::training::PlanAdamW;

    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    parameters
        .bind("second", "weight", "first", "weight")
        .unwrap();
    parameters
        .bind("third", "scale", "second", "weight")
        .unwrap();
    assert_eq!(
        parameters.canonical_name("third", "scale"),
        Some(("first", "weight"))
    );
    assert!(matches!(
        parameters.register("second", "weight", 0.75, 0.0..=1.0),
        Err(PlanParameterError::Duplicate { .. })
    ));
    assert!(matches!(
        parameters.bind("fourth", "weight", "fourth", "weight"),
        Err(PlanParameterError::Unknown { .. })
    ));

    let (outputs, gradients) = run_batch(&parameters);
    assert_eq!(outputs, [0.25, 0.5]);
    assert!(
        gradients
            .iter()
            .all(|plan| plan.parameters.iter().any(|call| call.name == "second"))
    );

    let updated = Sgd::new(0.05)
        .unwrap()
        .update_plan_parameters(&parameters, &gradients)
        .unwrap();
    for (slot, parameter) in [
        ("first", "weight"),
        ("second", "weight"),
        ("third", "scale"),
    ] {
        assert!((updated.value(slot, parameter).unwrap() - 0.35).abs() < 1e-6);
    }
    let mut adamw = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).unwrap();
    let updated = adamw
        .update_plan_parameters(&parameters, &gradients)
        .unwrap();
    assert_eq!(
        updated.value("first", "weight"),
        updated.value("second", "weight")
    );
    assert_eq!(adamw.parameter_updates("first", "weight"), 1);
    assert_eq!(adamw.parameter_updates("second", "weight"), 0);
}

#[cfg(feature = "checkpoint")]
#[test]
fn checkpoint_v2_preserves_shared_bindings_and_one_optimizer_history() {
    use nerva::training::{PlanAdamW, PlanCheckpointError, PlanTrainingCheckpoint};

    let mut initial = PlanParameters::default();
    initial.register("first", "weight", 0.5, 0.0..=1.0).unwrap();
    initial.bind("second", "weight", "first", "weight").unwrap();
    let mut optimizer = PlanAdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
    let (_, batch) = run_batch(&initial);
    let next = optimizer.update_plan_parameters(&initial, &batch).unwrap();
    let spec = PlanDocument::V1(training_spec());
    let saved = PlanTrainingCheckpoint::capture(spec.clone(), 1, &next, Some(&optimizer));
    let json = serde_json::to_value(saved).unwrap();
    assert_eq!(json["version"], "2");
    assert_eq!(
        json["training"]["snapshot"]["adamw"]["history"]
            .as_array()
            .unwrap()
            .len(),
        1
    );
    let mut invalid = json.clone();
    invalid["training"]["aliases"][0]["target_slot"] = serde_json::json!("second");
    assert!(matches!(
        serde_json::from_value::<PlanTrainingCheckpoint>(invalid)
            .unwrap()
            .restore(),
        Err(PlanCheckpointError::Parameter(
            PlanParameterError::Unknown { .. }
        ))
    ));
    let restored = serde_json::from_value::<PlanTrainingCheckpoint>(json)
        .unwrap()
        .restore()
        .unwrap();
    assert_eq!(restored.parameters, next);
    assert_eq!(restored.plan, spec);
    let mut resumed = restored.adamw.unwrap();
    let (_, batch) = run_batch(&next);
    let expected = optimizer.update_plan_parameters(&next, &batch).unwrap();
    let actual = resumed
        .update_plan_parameters(&restored.parameters, &batch)
        .unwrap();
    assert_eq!(actual, expected);
    assert_eq!(resumed.parameter_updates("first", "weight"), 2);
}

#[cfg(feature = "tensor")]
#[test]
fn shared_window_attention_bias_matches_finite_differences_and_trains() {
    use nerva::compute::tensor::attention::{DiscardedMassBudget, KeyValueWindow};
    use nerva::framework::mechanism::{WindowAttentionInput, WindowAttentionSelection};
    use nerva::training::PlanBuildError;
    use std::rc::Rc;

    let bins = NonZeroUsize::new(2).unwrap();
    let mut factories = PlanFactories::default();
    factories
        .register_window_attention("dense", WindowAttentionSelection::Dense, bins)
        .unwrap();
    factories
        .register_window_attention(
            "adaptive",
            WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.2).unwrap()),
            bins,
        )
        .unwrap();
    factories.add_setup(|registry| {
        registry.register_join_with_pullback(
            "sum".into(),
            |left: &Vec<f32>, right: &Vec<f32>| Ok(vec![left[0] + right[0]]),
            |_, _, _, output| {
                let seed = output.get::<Vec<f32>>()?;
                Ok([
                    Some(PortCotangent::new(seed.clone())),
                    Some(PortCotangent::new(seed.clone())),
                ])
            },
        )
    });
    let document = PlanDocument::V1(PlanSpec::Parallel {
        branches: vec![
            PlanSpec::Call("dense".into()),
            PlanSpec::Call("adaptive".into()),
        ],
        join: "sum".into(),
    });
    assert!(matches!(
        factories.materialize(&document, &PlanParameters::default()),
        Err(PlanBuildError::MissingParameter { slot, name }) if slot == "adaptive" && name == "relative_bias.0"
    ));

    let parameters = |latest| {
        let mut table = PlanParameters::default();
        table
            .register("shared", "latest", latest, -2.0..=2.0)
            .unwrap();
        for (slot, older) in [("dense", 0.1), ("adaptive", -0.15)] {
            table
                .bind(slot, "relative_bias.0", "shared", "latest")
                .unwrap();
            table
                .register(slot, "relative_bias.1", older, -2.0..=2.0)
                .unwrap();
        }
        table
    };
    let mut window = KeyValueWindow::new(NonZeroUsize::new(4).unwrap(), 1, 1).unwrap();
    for (key, value) in [(-1.5, 0.5), (0.8, -0.7), (0.1, 0.3), (0.7, 1.2)] {
        window.push(&[key], &[value]).unwrap();
    }
    let window = Rc::new(window);
    let evaluate = |table: &PlanParameters| {
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation
            .compile::<WindowAttentionInput, Vec<f32>>(ExecutionMode::Research, 3)
            .unwrap();
        let (output, recording) = plan
            .session()
            .unwrap()
            .run_for_backward(WindowAttentionInput {
                query: vec![1.0],
                window: Rc::clone(&window),
            })
            .unwrap();
        let gradients = recording
            .backward(Some(PortCotangent::new(vec![1.0_f32])), BTreeMap::new())
            .unwrap();
        (output[0], gradients)
    };

    let original = parameters(0.2);
    let (before, gradients) = evaluate(&original);
    assert_eq!(gradients.parameters.len(), 2);
    let derivative: f32 = gradients
        .parameters
        .iter()
        .map(|event| {
            let gradients = event.gradient.downcast_ref::<NamedGradients>().unwrap();
            assert_eq!(gradients["relative_bias.0"].value, 0.2);
            // All older distances share the final bin in each slot.
            assert!(
                (gradients["relative_bias.0"].derivative + gradients["relative_bias.1"].derivative)
                    .abs()
                    < 1e-6
            );
            gradients["relative_bias.0"].derivative
        })
        .sum();
    let delta = 0.001;
    let numeric = (evaluate(&parameters(0.2 + delta)).0 - evaluate(&parameters(0.2 - delta)).0)
        / (2.0 * delta);
    assert!((derivative - numeric).abs() < 0.0002);
    let optimizer = Sgd::new(0.05).unwrap();
    let batch = [gradients];
    let updated = optimizer.update_plan_parameters(&original, &batch).unwrap();
    let latest = updated.value("shared", "latest").unwrap();
    assert!((latest - (0.2 - 0.05 * derivative)).abs() < 1e-6);
    assert_eq!(updated.value("dense", "relative_bias.0"), Some(latest));
    assert_eq!(updated.value("adaptive", "relative_bias.0"), Some(latest));
    assert!(evaluate(&updated).0 < before);
    assert!(matches!(
        optimizer.update_plan_parameters(&updated, &batch),
        Err(PlanParameterError::Stale { .. })
    ));
}

#[test]
fn recorded_sequence_gradients_feed_the_existing_batch_optimizer() {
    let mut parameters = PlanParameters::default();
    parameters
        .register("first", "weight", 0.5, 0.0..=1.0)
        .unwrap();
    parameters
        .register("second", "weight", 2.0, 0.0..=4.0)
        .unwrap();
    let factories = training_factories();
    let generation = factories
        .materialize(&PlanDocument::V1(training_spec()), &parameters)
        .unwrap();
    let budget = PlanBudget {
        calls: 3,
        node_visits: 5,
    };
    for (limits, expected) in [
        (
            PlanBudget { calls: 2, ..budget },
            PlanError::CallBudgetExceeded,
        ),
        (
            PlanBudget {
                node_visits: 4,
                ..budget
            },
            PlanError::NodeBudgetExceeded,
        ),
    ] {
        let result =
            generation.compile_bounded::<Vec<f32>, Vec<f32>>(ExecutionMode::Research, limits);
        assert!(matches!(result, Err(error) if error == expected));
    }
    let plan = generation
        .compile_bounded::<Vec<f32>, Vec<f32>>(ExecutionMode::Research, budget)
        .unwrap();
    let (outputs, sequence) = plan
        .session()
        .unwrap()
        .record_sequence(vec![vec![2.0], vec![4.0]], 2)
        .unwrap();
    assert_eq!((*outputs[0]).as_slice(), [1.0]);
    assert_eq!((*outputs[1]).as_slice(), [2.0]);
    let gradients = sequence
        .backward(
            vec![
                Some(PortCotangent::new(vec![1.0_f32])),
                Some(PortCotangent::new(vec![0.5_f32])),
            ],
            BTreeMap::new(),
        )
        .unwrap();
    let (replayed_outputs, checkpointed) = plan
        .session()
        .unwrap()
        .record_checkpointed_sequence(vec![vec![2.0], vec![4.0]], 2, std::num::NonZeroUsize::MIN)
        .unwrap();
    assert_eq!(outputs, replayed_outputs);
    let replayed = checkpointed
        .backward(
            vec![
                Some(PortCotangent::new(vec![1.0_f32])),
                Some(PortCotangent::new(vec![0.5_f32])),
            ],
            BTreeMap::new(),
        )
        .unwrap();
    let optimizer = Sgd::new(0.025).unwrap();
    assert_eq!(
        optimizer.update_plan_parameters(&parameters, &gradients.steps).unwrap(),
        optimizer.update_plan_parameters(&parameters, &replayed.steps).unwrap(),
    );
    let (_, reference) = run_batch(&parameters);
    assert_eq!(
        optimizer
            .update_plan_parameters(&parameters, &gradients.steps)
            .unwrap(),
        optimizer
            .update_plan_parameters(&parameters, &reference)
            .unwrap(),
    );
}

#[test]
fn shared_memory_retentions_train_through_checkpointed_sequences() {
    use nerva::framework::mechanism::{MemoryError, MemoryState};

    let mut factories = PlanFactories::<MemoryError>::default();
    factories
        .register_multiscale_memory("memory", NonZeroUsize::MIN, NonZeroUsize::new(2).unwrap())
        .unwrap();
    let document = PlanDocument::V1(PlanSpec::Call("memory".into()));
    let parameters = |retention| {
        let mut table = PlanParameters::default();
        table
            .register("memory", "retention.0", retention, 0.0..=1.0)
            .unwrap();
        table
            .bind("memory", "retention.1", "memory", "retention.0")
            .unwrap();
        table
    };
    let measure = |table: &PlanParameters| {
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation
            .compile::<Vec<f32>, MemoryState>(ExecutionMode::Research, 1)
            .unwrap();
        let (outputs, recorded) = plan
            .session()
            .unwrap()
            .record_checkpointed_sequence(
                vec![vec![0.4], vec![-0.1], vec![0.7]],
                3,
                NonZeroUsize::new(2).unwrap(),
            )
            .unwrap();
        let output: &[f32] = outputs[2].as_ref().as_ref();
        let gradients = recorded
            .backward(
                vec![None, None, Some(PortCotangent::new(vec![1.0_f32, 0.5]))],
                BTreeMap::new(),
            )
            .unwrap();
        (output[0] + 0.5 * output[1], gradients.steps)
    };

    let original = parameters(0.35);
    let (before, steps) = measure(&original);
    let analytic: f32 = steps
        .iter()
        .flat_map(|step| &step.parameters)
        .map(|gradient| {
            let named = gradient.gradient.downcast_ref::<NamedGradients>().unwrap();
            named["retention.0"].derivative + named["retention.1"].derivative
        })
        .sum();
    let delta = 0.001;
    let numeric = (measure(&parameters(0.35 + delta)).0 - measure(&parameters(0.35 - delta)).0)
        / (2.0 * delta);
    assert!((analytic - numeric).abs() < 0.0002);
    let updated = Sgd::new(0.1)
        .unwrap()
        .update_plan_parameters(&original, &steps)
        .unwrap();
    let retention = updated.value("memory", "retention.0").unwrap();
    assert!((retention - (0.35 - 0.1 * analytic)).abs() < 1e-6);
    assert_eq!(updated.value("memory", "retention.1"), Some(retention));
    assert!(measure(&updated).0 < before);
}

#[test]
fn materialized_rms_gate_trains_center_and_width_with_named_sgd() {
    use nerva::framework::mechanism::{ElementwiseFusion, FusionError, GateBranches, RmsGateInput};

    let mut factories = PlanFactories::<FusionError>::default();
    factories.add_setup(|registry| {
        ElementwiseFusion::Product.register(registry, "square".into())?;
        GateBranches::register_join(registry, "pair".into())?;
        RmsGateInput::register_join(registry, "gate_input".into())
    });
    factories.register_rms_gate("gate").unwrap();
    let identity = || PlanSpec::Sequence(vec![]);
    let fork = |join: &str, branches| PlanSpec::Parallel {
        branches,
        join: join.into(),
    };
    let square = fork("square", vec![identity(), identity()]);
    let pair = fork("pair", vec![identity(), square]);
    let document = PlanDocument::V1(PlanSpec::Sequence(vec![
        fork("gate_input", vec![identity(), pair]),
        PlanSpec::Call("gate".into()),
    ]));
    let parameters = |center, width| {
        let mut table = PlanParameters::default();
        table.register("gate", "center", center, 0.0..=2.0).unwrap();
        table.register("gate", "width", width, 0.01..=2.0).unwrap();
        table
    };
    let evaluate = |table: &PlanParameters| {
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation
            .compile::<Vec<f32>, Vec<f32>>(ExecutionMode::Research, 4)
            .unwrap();
        let (values, sequence) = plan
            .session()
            .unwrap()
            .record_checkpointed_sequence(
                vec![vec![0.4, -0.8], vec![0.5, 0.2]],
                2,
                NonZeroUsize::MIN,
            )
            .unwrap();
        let gradients = sequence
            .backward(
                vec![
                    Some(PortCotangent::new(vec![1.0_f32; 2])),
                    Some(PortCotangent::new(vec![1.0_f32; 2])),
                ],
                BTreeMap::new(),
            )
            .unwrap();
        let objective = values.iter().flat_map(|row| row.iter()).sum::<f32>();
        (objective, gradients.steps)
    };
    let original = parameters(0.55, 0.4);
    let (before, steps) = evaluate(&original);
    let analytic = |name| -> f32 {
        steps
            .iter()
            .flat_map(|step| &step.parameters)
            .map(|call| {
                assert_eq!(call.name, "gate");
                call.gradient.downcast_ref::<NamedGradients>().unwrap()[name].derivative
            })
            .sum()
    };
    let delta = 0.001;
    let numeric_center = (evaluate(&parameters(0.55 + delta, 0.4)).0
        - evaluate(&parameters(0.55 - delta, 0.4)).0)
        / (2.0 * delta);
    let numeric_width = (evaluate(&parameters(0.55, 0.4 + delta)).0
        - evaluate(&parameters(0.55, 0.4 - delta)).0)
        / (2.0 * delta);
    assert!((analytic("center") - numeric_center).abs() < 0.0002);
    assert!((analytic("width") - numeric_width).abs() < 0.0002);
    let updated = Sgd::new(0.05)
        .unwrap()
        .update_plan_parameters(&original, &steps)
        .unwrap();
    assert!(evaluate(&updated).0 < before);
}

#[test]
fn explicit_associative_retention_trains_through_materialized_plan() {
    use nerva::framework::mechanism::{
        AssociationEvent, AssociationEventError, AssociationEvents, AssociativeWriteRule,
    };

    let width = NonZeroUsize::MIN;
    let mut factories = PlanFactories::<AssociationEventError>::default();
    factories.add_setup(move |registry| {
        AssociationEvents::new(width, width).register(registry, "events".into())
    });
    factories
        .register_associative_memory("memory", width, width, AssociativeWriteRule::Delta)
        .unwrap();
    let document = PlanDocument::V1(PlanSpec::Sequence(vec![
        PlanSpec::Call("events".into()),
        PlanSpec::Call("memory".into()),
    ]));
    let parameters = |retention| {
        let mut table = PlanParameters::default();
        table.register("memory", "retention", retention, 0.0..=1.0).unwrap();
        table
    };
    let measure = |table: &PlanParameters| {
        use AssociationEvent::{Key, Query, Value};
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation.compile::<AssociationEvent, Vec<f32>>(ExecutionMode::Research, 2).unwrap();
        let (output, tape) = plan.session().unwrap().record_checkpointed_sequence(
            vec![Key(vec![0.4]), Value(vec![0.7]), Key(vec![-0.3]), Value(vec![0.2]), Query(vec![1.0])],
            5,
            NonZeroUsize::new(2).unwrap(),
        ).unwrap();
        let value = output[4][0];
        let gradients = tape.backward(
            vec![None, None, None, None, Some(PortCotangent::new(vec![1.0_f32]))],
            BTreeMap::new(),
        ).unwrap();
        (value, gradients.steps)
    };
    let original = parameters(0.5);
    let (before, steps) = measure(&original);
    assert!(steps[4].parameters.is_empty());
    let analytic: f32 = steps.iter().flat_map(|step| &step.parameters).map(|call| {
        call.gradient.downcast_ref::<NamedGradients>().unwrap()["retention"].derivative
    }).sum();
    let numeric = (measure(&parameters(0.501)).0 - measure(&parameters(0.499)).0) / 0.002;
    assert!((analytic - numeric).abs() < 0.0001);
    let updated = Sgd::new(0.1).unwrap().update_plan_parameters(&original, &steps).unwrap();
    assert!(measure(&updated).0 < before);
}

#[test]
fn association_projection_shares_key_and_query_weights_in_training() {
    use nerva::framework::mechanism::{
        AssociationEvent::{Key, Query, Value},
        AssociationEventError, AssociationEvents, AssociationProjectionShape, AssociativeWriteRule,
    };
    let one = NonZeroUsize::MIN;
    let two = NonZeroUsize::new(2).unwrap();
    let mut factories = PlanFactories::<AssociationEventError>::default();
    factories.add_setup(move |registry| {
        AssociationEvents::new(one, two).register(registry, "events".into())
    });
    factories.register_association_projection(
        "projection",
        AssociationProjectionShape { input: two, output: one },
        AssociationProjectionShape { input: one, output: two },
    ).unwrap();
    factories.register_associative_memory("memory", one, two, AssociativeWriteRule::Delta).unwrap();
    let document = PlanDocument::V1(PlanSpec::Sequence(
        ["projection", "events", "memory"].map(|slot| PlanSpec::Call(slot.into())).into(),
    ));
    let names = ["key.0", "key.1", "value.0", "value.1"];
    let parameters = |weights: [f32; 4]| {
        let mut table = PlanParameters::default();
        for (name, value) in names.into_iter().zip(weights) {
            table.register("projection", name, value, -2.0..=2.0).unwrap();
        }
        table.register("memory", "retention", 0.8, 0.0..=1.0).unwrap();
        table
    };
    let measure = |table: &PlanParameters| {
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation.compile::<nerva::framework::mechanism::AssociationEvent, Vec<f32>>(
            ExecutionMode::Research, 3,
        ).unwrap();
        let (output, tape) = plan.session().unwrap().record_checkpointed_sequence(
            vec![Key(vec![0.4, -0.3]), Value(vec![0.9]), Query(vec![0.2, 0.7])],
            3,
            two,
        ).unwrap();
        let value = output[2][0] - 0.3 * output[2][1];
        let gradients = tape.backward(
            vec![None, None, Some(PortCotangent::new(vec![1.0_f32, -0.3]))], BTreeMap::new(),
        ).unwrap();
        (value, gradients.steps)
    };
    let original = [0.6, -0.2, 0.7, 0.35];
    let table = parameters(original);
    let (before, steps) = measure(&table);
    for (index, name) in names.into_iter().enumerate() {
        let contributions: Vec<_> = steps.iter().flat_map(|step| &step.parameters)
            .filter(|call| call.name == "projection")
            .filter_map(|call| call.gradient.downcast_ref::<NamedGradients>().unwrap().get(name))
            .collect();
        assert_eq!(contributions.len(), if name.starts_with("key") { 2 } else { 1 });
        let analytic: f32 = contributions.iter().map(|seed| seed.derivative).sum();
        let mut plus = original;
        let mut minus = original;
        plus[index] += 0.001;
        minus[index] -= 0.001;
        let numeric = (measure(&parameters(plus)).0 - measure(&parameters(minus)).0) / 0.002;
        assert!((analytic - numeric).abs() < 0.0001, "{name}: {analytic} vs {numeric}");
    }
    let updated = Sgd::new(0.1).unwrap().update_plan_parameters(&table, &steps).unwrap();
    assert!(measure(&updated).0 < before);
}
