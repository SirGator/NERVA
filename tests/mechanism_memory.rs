use nerva::framework::mechanism::{
    ExecutionMode, InstanceError, Mechanism, MemoryError, MemoryState, MultiScaleMemory, PlanSpec,
    PortRegistry, PortRunError,
};
use std::num::NonZeroUsize;

#[test]
fn memory_filters_at_multiple_scales_with_isolated_sessions() {
    let mut registry = PortRegistry::default();
    let memory = MultiScaleMemory::new(NonZeroUsize::new(2).unwrap(), vec![0.0, 0.5, 1.0]).unwrap();
    registry
        .register_borrowed::<Vec<f32>, _>("memory".into(), memory)
        .unwrap();
    let plan = registry
        .compile::<Vec<f32>, MemoryState>(
            &PlanSpec::Call("memory".into()),
            ExecutionMode::TokenInference,
            1,
        )
        .unwrap();
    let mut session = plan.session().unwrap();
    let first = session.run(vec![8.0, -4.0]).unwrap();
    assert_eq!(first.as_ref().as_ref(), &[8.0, -4.0, 4.0, -2.0, 0.0, 0.0]);
    assert!(matches!(
        session.run(vec![f32::NAN, 1.0]),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            MemoryError::NonFiniteInput { index: 0 }
        )))
    ));
    assert_eq!(
        session.run(vec![0.0, 0.0]).unwrap().as_ref().as_ref(),
        &[0.0, 0.0, 2.0, -1.0, 0.0, 0.0]
    );
    let mut independent = plan.session().unwrap();
    assert_eq!(
        independent.run(vec![0.0, 0.0]).unwrap().as_ref().as_ref(),
        &[0.0; 6]
    );
    session.reset().unwrap();
    assert_eq!(
        session.run(vec![0.0, 0.0]).unwrap().as_ref().as_ref(),
        &[0.0; 6]
    );
}

#[test]
fn memory_rejects_invalid_shapes_and_accepts_finite_extremes() {
    let width = NonZeroUsize::MIN;
    assert!(matches!(
        MultiScaleMemory::new(width, vec![]),
        Err(MemoryError::NoScales)
    ));
    assert!(matches!(
        MultiScaleMemory::new(width, vec![f32::INFINITY]),
        Err(MemoryError::InvalidRetention { scale: 0 })
    ));
    assert!(matches!(
        MultiScaleMemory::new(NonZeroUsize::MAX, vec![0.5]),
        Err(MemoryError::CapacityOverflow)
    ));
    let memory = MultiScaleMemory::new(width, vec![0.5]).unwrap();
    let state = memory.initial_state().unwrap();
    assert!(matches!(
        memory.transition(&[], &state),
        Err(MemoryError::InputWidth {
            expected: 1,
            actual: 0
        })
    ));
    let mut state = state;
    for _ in 0..32 {
        state = memory.transition(&[f32::MAX], &state).unwrap().1;
        assert!(state.as_ref()[0].is_finite());
    }
}

#[test]
fn memory_local_derivatives_match_centered_differences() {
    let width = NonZeroUsize::MIN;
    let step = |retention, state: &MemoryState, input| {
        MultiScaleMemory::new(width, vec![retention])
            .unwrap()
            .transition(&[input], state)
            .unwrap()
            .0
            .as_ref()[0]
    };
    let retention = 0.75;
    let memory = MultiScaleMemory::new(width, vec![retention]).unwrap();
    let initial = memory.initial_state().unwrap();
    let state = |value| memory.transition(&[value], &initial).unwrap().1;
    let delta = 0.001;
    let prev = state(2.0);
    let input = -0.5;
    let dx = (step(retention, &prev, input + delta) - step(retention, &prev, input - delta))
        / (2.0 * delta);
    let dr = (step(retention + delta, &prev, input) - step(retention - delta, &prev, input))
        / (2.0 * delta);
    let ds = (step(retention, &state(2.0 + 4.0 * delta), input)
        - step(retention, &state(2.0 - 4.0 * delta), input))
        / (2.0 * delta);
    for (numeric, analytic) in [
        (dx, 1.0 - retention),
        (dr, prev.as_ref()[0] - input),
        (ds, retention),
    ] {
        assert!(
            (numeric - analytic).abs() < 0.0001,
            "{numeric} != {analytic}"
        );
    }
}

#[test]
fn memory_banks_compose_across_scales() {
    let mut registry = PortRegistry::default();
    let first = MultiScaleMemory::new(NonZeroUsize::MIN, vec![0.0, 0.5]).unwrap();
    let second = MultiScaleMemory::new(NonZeroUsize::new(2).unwrap(), vec![0.5]).unwrap();
    registry
        .register_borrowed::<Vec<f32>, _>("first".into(), first)
        .unwrap();
    registry
        .register_borrowed::<MemoryState, _>("second".into(), second)
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("first".into()),
        PlanSpec::Call("second".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, MemoryState>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let mut session = plan.session().unwrap();
    assert_eq!(
        session.run(vec![8.0]).unwrap().as_ref().as_ref(),
        &[4.0, 2.0]
    );
    assert_eq!(
        session.run(vec![0.0]).unwrap().as_ref().as_ref(),
        &[2.0, 2.0]
    );
}

#[cfg(feature = "tensor")]
#[test]
fn kv_window_composes_with_exact_position_lookup() {
    use nerva::compute::tensor::attention::{AttentionError, KeyValueWindow};
    use nerva::framework::mechanism::{Effects, KeyValueRow, WindowMemory};
    use std::rc::Rc;

    struct PreviousValue;
    impl Mechanism for PreviousValue {
        type Input = KeyValueWindow;
        type Output = Option<f32>;
        type State = ();
        type Error = AttentionError;

        fn effects(&self) -> Effects {
            Effects::default()
        }

        fn initial_state(&self) -> Result<(), AttentionError> {
            Ok(())
        }

        fn transition(
            &self,
            input: &KeyValueWindow,
            _: &(),
        ) -> Result<(Option<f32>, ()), AttentionError> {
            if input.get(0).is_some_and(|(key, _)| !key[0].is_finite()) {
                return Err(AttentionError::NonFinite);
            }
            Ok((input.get(1).map(|(_, value)| value[0]), ()))
        }
    }

    let mut registry = PortRegistry::default();
    let memory = WindowMemory::new(NonZeroUsize::new(2).unwrap(), 1, 1).unwrap();
    registry.register("memory".into(), memory).unwrap();
    registry
        .register_borrowed::<Rc<KeyValueWindow>, _>("previous".into(), PreviousValue)
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("memory".into()),
        PlanSpec::Call("previous".into()),
    ]);
    let plan = registry
        .compile::<KeyValueRow, Option<f32>>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let mut session = plan.session().unwrap();
    let row = |key| KeyValueRow {
        key: vec![key],
        value: vec![key * 2.0],
    };
    assert_eq!(*session.run(row(1.0)).unwrap(), None);
    assert!(session.run(row(f32::NAN)).is_err());
    assert_eq!(*session.run(row(2.0)).unwrap(), Some(2.0));
    assert_eq!(*session.run(row(3.0)).unwrap(), Some(4.0));
    session.reset().unwrap();
    assert_eq!(*session.run(row(4.0)).unwrap(), None);
}

#[test]
fn multi_scale_reverse_steps_merge_direct_and_recurrent_cotangents() {
    use nerva::framework::mechanism::{RecurrentTape, TapeError};

    let build = |retention| MultiScaleMemory::new(NonZeroUsize::MIN, vec![retention, 0.5]).unwrap();
    let retention = 0.75;
    let first = 2.0;
    let memory = build(retention);
    let initial = memory.initial_state().unwrap();
    let inputs = [[first], [-1.0]];
    let mode = ExecutionMode::Research;
    assert!(matches!(
        RecurrentTape::record(&memory, &inputs, initial.clone(), mode, 1),
        Err(TapeError::StepBudget {
            requested: 2,
            limit: 1
        })
    ));
    let tape = RecurrentTape::record(&memory, &inputs, initial.clone(), mode, 2).unwrap();
    assert_eq!(tape.outputs()[0].as_ref(), &[0.5, 1.0]);
    assert_eq!(tape.final_state().as_ref(), &[0.125, 0.0]);
    assert!(matches!(
        tape.backward(&[[0.25, 0.0]], &[0.5, 0.25]),
        Err(TapeError::OutputCotangentCount {
            expected: 2,
            actual: 1
        })
    ));
    assert!(matches!(
        tape.backward(&[[0.25, 0.0], [1.0, -1.0]], &[]),
        Err(TapeError::Transition {
            step: 1,
            error: InstanceError::Mechanism(MemoryError::InputWidth { .. })
        })
    ));
    let gradients = tape
        .backward(&[[0.25, 0.0], [1.0, -1.0]], &[0.5, 0.25])
        .unwrap();
    let first_grad = &gradients[0];
    let last_grad = &gradients[1];

    let prefix = RecurrentTape::record(&memory, &inputs[..1], initial.clone(), mode, 1).unwrap();
    let suffix =
        RecurrentTape::record(&memory, &inputs[1..], prefix.final_state().clone(), mode, 1)
            .unwrap();
    let suffix_gradient = suffix.backward(&[[1.0, -1.0]], &[0.5, 0.25]).unwrap();
    let prefix_gradient = prefix
        .backward(&[[0.25, 0.0]], &suffix_gradient[0].previous_state)
        .unwrap();
    assert_eq!(suffix_gradient[0], *last_grad);
    assert_eq!(prefix_gradient[0], *first_grad);

    let objective = |input, retention| {
        let memory = build(retention);
        let (first_output, state) = memory.transition(&[input], &initial).unwrap();
        let (last_output, _) = memory.transition(&[-1.0], &state).unwrap();
        0.25 * first_output.as_ref()[0] + 1.5 * last_output.as_ref()[0]
            - 0.75 * last_output.as_ref()[1]
    };
    let delta = 0.001;
    let input_gradient =
        (objective(first + delta, retention) - objective(first - delta, retention)) / (2.0 * delta);
    let retention_gradient =
        (objective(first, retention + delta) - objective(first, retention - delta)) / (2.0 * delta);
    assert!((input_gradient - first_grad.input[0]).abs() < 0.0002);
    assert!(
        (retention_gradient - first_grad.retentions[0] - last_grad.retentions[0]).abs() < 0.0002
    );
}

#[test]
fn explicit_association_events_compose_with_memory_and_isolate_pending_keys() {
    use nerva::framework::mechanism::{
        AssociationEvent, AssociationEventError, AssociationEvents, AssociativeWriteRule,
        LinearAssociativeMemory, MapMechanismError,
    };
    use AssociationEvent::{Key, Query, Value};

    let width = NonZeroUsize::new(2).unwrap();
    let mut registry = PortRegistry::<AssociationEventError>::default();
    registry.register("events".into(), AssociationEvents::new(width, width)).unwrap();
    registry
        .register(
            "memory".into(),
            MapMechanismError::new(
                LinearAssociativeMemory::new(width, width, 1.0)
                    .unwrap()
                    .with_write_rule(AssociativeWriteRule::Delta),
                AssociationEventError::from,
            ),
        )
        .unwrap();
    let plan = registry.compile::<AssociationEvent, Vec<f32>>(
        &PlanSpec::Sequence(vec![PlanSpec::Call("events".into()), PlanSpec::Call("memory".into())]),
        ExecutionMode::TokenInference,
        2,
    ).unwrap();
    let mut session = plan.session().unwrap();
    let key = vec![1.0, 0.0];
    session.run(Key(key.clone())).unwrap();
    let mut branch = session.fork();
    assert!(matches!(
        session.run(Value(vec![1.0])),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            AssociationEventError::InvalidRow(MemoryError::InputWidth { .. })
        )))
    ));
    assert!(matches!(
        session.run(Key(vec![0.0, 1.0])),
        Err(InstanceError::Mechanism(PortRunError::Operation(AssociationEventError::PendingKey)))
    ));
    assert_eq!(&*session.run(Query(key.clone())).unwrap(), &[0.0, 0.0]);
    session.run(Value(vec![0.0, 2.0])).unwrap();
    branch.run(Value(vec![2.0, 0.0])).unwrap();
    assert_eq!(&*session.run(Query(key.clone())).unwrap(), &[0.0, 1.0]);
    assert_eq!(&*branch.run(Query(key.clone())).unwrap(), &[1.0, 0.0]);
    session.reset().unwrap();
    assert!(matches!(
        session.run(Value(vec![2.0, 0.0])),
        Err(InstanceError::Mechanism(PortRunError::Operation(AssociationEventError::MissingKey)))
    ));
    assert_eq!(&*session.run(Query(key)).unwrap(), &[0.0, 0.0]);
}

#[cfg(feature = "training")]
#[test]
fn explicit_association_payload_gradients_match_numerical_differences() {
    use nerva::framework::mechanism::{
        AssociationEvent, AssociationEventError, AssociationEvents, AssociativeWriteRule,
        LinearAssociativeMemory, PortCotangent,
    };
    use std::collections::BTreeMap;

    let inputs = |values: &[f32; 6]| {
        use AssociationEvent::{Key, Query, Value};
        vec![
            Key(vec![values[0]]),
            Value(vec![values[1]]),
            Key(vec![values[2]]),
            Query(vec![values[3]]),
            Value(vec![values[4]]),
            Query(vec![values[5]]),
        ]
    };
    let values = [0.7, 0.3, -0.5, 0.4, 0.9, -0.8];
    let seeds = || {
        [None, None, None, Some(0.3), None, Some(1.0)]
            .map(|seed| seed.map(|seed| PortCotangent::new(vec![seed])))
            .into_iter()
            .collect()
    };
    for rule in [AssociativeWriteRule::Additive, AssociativeWriteRule::Delta] {
        let width = NonZeroUsize::MIN;
        let mut registry = PortRegistry::<AssociationEventError>::default();
        AssociationEvents::new(width, width)
            .register(&mut registry, "events".into())
            .unwrap();
        LinearAssociativeMemory::new(width, width, 0.75)
            .unwrap()
            .with_write_rule(rule)
            .register(&mut registry, "memory".into())
            .unwrap();
        let spec = PlanSpec::Sequence(vec![
            PlanSpec::Call("events".into()),
            PlanSpec::Call("memory".into()),
        ]);
        let plan = registry
            .compile::<AssociationEvent, Vec<f32>>(&spec, ExecutionMode::Research, 2)
            .unwrap();
        let (_, recorded) = plan.session().unwrap().record_sequence(inputs(&values), 6).unwrap();
        let gradients = recorded.backward(seeds(), BTreeMap::new()).unwrap();
        let (_, checkpointed) = plan.session().unwrap()
            .record_checkpointed_sequence(inputs(&values), 6, NonZeroUsize::new(2).unwrap())
            .unwrap();
        let replayed = checkpointed.backward(seeds(), BTreeMap::new()).unwrap();
        let objective = |values: &[f32; 6]| {
            let mut session = plan.session().unwrap();
            let output: Vec<_> = inputs(values)
                .into_iter()
                .map(|event| session.run(event).unwrap()[0])
                .collect();
            0.3 * output[3] + output[5]
        };
        for (index, step) in gradients.steps.iter().enumerate() {
            let analytic = step.input.as_ref().unwrap().get::<Vec<f32>>().unwrap()[0];
            let replayed_input = replayed.steps[index].input.as_ref().unwrap()
                .get::<Vec<f32>>().unwrap()[0];
            assert_eq!(analytic, replayed_input);
            let mut plus = values;
            let mut minus = values;
            plus[index] += 0.001;
            minus[index] -= 0.001;
            let numeric = (objective(&plus) - objective(&minus)) / 0.002;
            assert!((analytic - numeric).abs() < 0.0001, "{rule:?}, {index}: {analytic} vs {numeric}");
        }
    }
}
