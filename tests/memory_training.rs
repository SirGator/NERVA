#![cfg(feature = "training")]

use nerva::{
    framework::mechanism::{
        AssociativeInput, ExecutionMode, KeyValueRow, LinearAssociativeMemory, Mechanism,
        MultiScaleGradients, MultiScaleMemory, RecurrentTape,
    },
    training::{MemoryTrainingError, OptimizerError, Sgd},
};
use std::num::NonZeroUsize;

#[test]
fn shared_multi_scale_retention_learns_from_a_delayed_target() {
    let inputs = [[1.0], [0.0], [0.0]];
    let mut memory = MultiScaleMemory::new(NonZeroUsize::MIN, vec![0.4]).unwrap();
    let optimizer = Sgd::new(1.0).unwrap();
    let target = 0.125;
    let mode = ExecutionMode::Research;
    let initial_error = {
        let tape =
            RecurrentTape::record(&memory, &inputs, memory.initial_state().unwrap(), mode, 3)
                .unwrap();
        (tape.outputs()[2].as_ref()[0] - target).abs()
    };

    for _ in 0..100 {
        let tape =
            RecurrentTape::record(&memory, &inputs, memory.initial_state().unwrap(), mode, 3)
                .unwrap();
        let residual = tape.outputs()[2].as_ref()[0] - target;
        let gradients = tape.backward(&[[0.0], [0.0], [residual]], &[0.0]).unwrap();
        memory = optimizer
            .update_multi_scale_memory(&memory, &gradients)
            .unwrap();
    }

    let tape =
        RecurrentTape::record(&memory, &inputs, memory.initial_state().unwrap(), mode, 3).unwrap();
    let final_error = (tape.outputs()[2].as_ref()[0] - target).abs();
    assert!(final_error < initial_error * 0.01);
    assert!((memory.retentions()[0] - 0.5).abs() < 0.001);
}

#[test]
fn associative_retention_updates_from_writes_and_projects_to_bounds() {
    let width = NonZeroUsize::MIN;
    let memory = LinearAssociativeMemory::new(width, width, 0.5).unwrap();
    let inputs = [
        AssociativeInput {
            query: vec![0.0],
            write: Some(KeyValueRow {
                key: vec![1.0],
                value: vec![1.0],
            }),
        },
        AssociativeInput {
            query: vec![0.0],
            write: Some(KeyValueRow {
                key: vec![0.0],
                value: vec![0.0],
            }),
        },
        AssociativeInput {
            query: vec![1.0],
            write: None,
        },
    ];
    let tape = RecurrentTape::record(
        &memory,
        &inputs,
        memory.initial_state().unwrap(),
        ExecutionMode::Research,
        3,
    )
    .unwrap();
    let gradients = tape.backward(&[[0.0], [0.0], [-0.5]], &[0.0]).unwrap();
    assert!(gradients[2].write.is_none());
    let updated = Sgd::new(0.5)
        .unwrap()
        .update_associative_memory(&memory, &gradients)
        .unwrap();
    assert_eq!(updated.retention(), 0.75);
    let at_bound = Sgd::new(4.0)
        .unwrap()
        .update_associative_memory(&memory, &gradients)
        .unwrap();
    assert_eq!(at_bound.retention(), 1.0);
    assert_eq!(memory.retention(), 0.5);

    let lower_gradients = tape.backward(&[[0.0], [0.0], [0.5]], &[0.0]).unwrap();
    let lower = Sgd::new(4.0)
        .unwrap()
        .update_associative_memory(&memory, &lower_gradients)
        .unwrap();
    assert_eq!(lower.retention(), 0.0);

    let delta = memory.with_write_rule(nerva::framework::mechanism::AssociativeWriteRule::Delta);
    let tape = RecurrentTape::record(
        &delta,
        &inputs,
        delta.initial_state().unwrap(),
        ExecutionMode::Research,
        3,
    )
    .unwrap();
    let gradients = tape.backward(&[[0.0], [0.0], [-0.5]], &[0.0]).unwrap();
    let updated = Sgd::new(0.5)
        .unwrap()
        .update_associative_memory(&delta, &gradients)
        .unwrap();
    assert_eq!(updated.retention(), 0.625);
    assert_eq!(updated.write_rule(), delta.write_rule());
}

#[test]
fn parameter_update_rejects_bad_shapes_and_nonfinite_totals() {
    let memory = MultiScaleMemory::new(NonZeroUsize::MIN, vec![0.4, 0.6]).unwrap();
    let optimizer = Sgd::new(0.5).unwrap();
    let make = |retentions| MultiScaleGradients {
        retentions,
        input: vec![],
        previous_state: vec![],
    };
    assert!(matches!(
        optimizer.update_multi_scale_memory(&memory, &[make(vec![0.0])]),
        Err(MemoryTrainingError::Optimizer(OptimizerError::ValueShape {
            expected: 2,
            found: 1
        }))
    ));
    assert!(matches!(
        optimizer.update_multi_scale_memory(&memory, &[make(vec![0.0, f32::NAN])]),
        Err(MemoryTrainingError::Optimizer(OptimizerError::Gradient(_)))
    ));
    assert_eq!(memory.retentions(), &[0.4, 0.6]);
}
