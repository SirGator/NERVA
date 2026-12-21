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
    use nerva::framework::mechanism::DifferentiableMechanism;

    let build = |retention| MultiScaleMemory::new(NonZeroUsize::MIN, vec![retention, 0.5]).unwrap();
    let retention = 0.75;
    let first = 2.0;
    let memory = build(retention);
    let initial = memory.initial_state().unwrap();
    let (_, state) = memory.transition(&[first], &initial).unwrap();
    let last_grad = memory
        .backward(&[-1.0], &state, &[1.0, -1.0], &[0.5, 0.25])
        .unwrap();
    let first_grad = memory
        .backward(&[first], &initial, &[0.25, 0.0], &last_grad.previous_state)
        .unwrap();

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
