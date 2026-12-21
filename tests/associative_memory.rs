use nerva::framework::mechanism::{
    AssociativeInput, ExecutionMode, InstanceError, KeyValueRow, LinearAssociativeMemory,
    Mechanism, MemoryError, PlanSpec, PortRegistry, PortRunError,
};
use std::num::NonZeroUsize;

fn request(query: &[f32], write: Option<(&[f32], &[f32])>) -> AssociativeInput {
    AssociativeInput {
        query: query.to_vec(),
        write: write.map(|(key, value)| KeyValueRow {
            key: key.to_vec(),
            value: value.to_vec(),
        }),
    }
}

#[test]
fn association_recalls_by_content_and_rolls_back_a_failed_write_read() {
    let width = NonZeroUsize::new(2).unwrap();
    let mut registry = PortRegistry::default();
    registry
        .register(
            "memory".into(),
            LinearAssociativeMemory::new(width, width, 0.5).unwrap(),
        )
        .unwrap();
    let plan = registry
        .compile::<AssociativeInput, Vec<f32>>(
            &PlanSpec::Call("memory".into()),
            ExecutionMode::TokenInference,
            1,
        )
        .unwrap();
    let mut session = plan.session().unwrap();
    let first = [1.0, 0.0];
    let second = [0.0, 1.0];
    assert_eq!(
        *session
            .run(request(&first, Some((&first, &[6.0, 8.0]))))
            .unwrap(),
        [6.0, 8.0]
    );
    assert_eq!(
        *session
            .run(request(&first, Some((&second, &[3.0, -6.0]))))
            .unwrap(),
        [3.0, 4.0]
    );
    assert_eq!(*session.run(request(&second, None)).unwrap(), [3.0, -6.0]);
    assert!(matches!(
        session.run(request(&[0.0, f32::MAX], Some((&second, &[3.0, 0.0])))),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            MemoryError::NumericalOverflow
        )))
    ));
    assert_eq!(*session.run(request(&second, None)).unwrap(), [3.0, -6.0]);
    assert_eq!(
        *session.run(request(&[1.0, 1.0], None)).unwrap(),
        [6.0, -2.0]
    );
    assert_eq!(
        *plan.session().unwrap().run(request(&first, None)).unwrap(),
        [0.0; 2]
    );
    session.reset().unwrap();
    assert_eq!(*session.run(request(&second, None)).unwrap(), [0.0; 2]);
}

#[test]
fn malformed_associations_and_out_of_range_writes_fail() {
    let width = NonZeroUsize::MIN;
    let memory = LinearAssociativeMemory::new(width, width, 1.0).unwrap();
    let state = memory.initial_state().unwrap();
    for (input, error) in [
        (
            request(&[], None),
            MemoryError::InputWidth {
                expected: 1,
                actual: 0,
            },
        ),
        (
            request(&[1.0], Some((&[f32::NAN], &[1.0]))),
            MemoryError::NonFiniteInput { index: 0 },
        ),
        (
            request(&[1.0], Some((&[1.0], &[]))),
            MemoryError::InputWidth {
                expected: 1,
                actual: 0,
            },
        ),
        (
            request(&[0.0], Some((&[f32::MAX], &[2.0]))),
            MemoryError::NumericalOverflow,
        ),
    ] {
        assert_eq!(memory.transition(&input, &state).unwrap_err(), error);
    }
    assert!(matches!(
        LinearAssociativeMemory::new(width, width, -0.5),
        Err(MemoryError::InvalidRetention { .. })
    ));
    assert!(matches!(
        LinearAssociativeMemory::new(NonZeroUsize::MAX, width, 0.5),
        Err(MemoryError::CapacityOverflow)
    ));
}

#[test]
fn associative_local_derivatives_match_centered_differences() {
    let width = NonZeroUsize::MIN;
    let [previous, retention, key, value, query] = [0.75, 0.5, 0.25, 2.0, -2.0];
    let input = [previous, retention, key, value, query];
    let evaluate = |[previous, retention, key, value, query]: [f32; 5]| {
        let memory = LinearAssociativeMemory::new(width, width, retention).unwrap();
        let initial = memory.initial_state().unwrap();
        let (_, prior) = memory
            .transition(&request(&[0.0], Some((&[1.0], &[previous]))), &initial)
            .unwrap();
        memory
            .transition(&request(&[query], Some((&[key], &[value]))), &prior)
            .unwrap()
            .0[0]
    };
    let derivatives = [
        retention * query,
        previous * query,
        value * query,
        key * query,
        retention * previous + key * value,
    ];
    let delta = 0.001;
    for (index, analytic) in derivatives.into_iter().enumerate() {
        let (mut plus, mut minus) = (input, input);
        plus[index] += delta;
        minus[index] -= delta;
        let numeric = (evaluate(plus) - evaluate(minus)) / (2.0 * delta);
        assert!(
            (numeric - analytic).abs() < 0.0002,
            "index {index}: {numeric} != {analytic}"
        );
    }
}

#[test]
fn reverse_steps_propagate_later_reads_and_writes() {
    use nerva::framework::mechanism::DifferentiableMechanism;

    let width = NonZeroUsize::new(2).unwrap();
    let first = |value| request(&[0.5, 1.0], Some((&[1.0, -0.5], &[value])));
    let read = request(&[-1.0, 0.5], None);
    let last = request(&[0.25, 1.0], Some((&[0.75, 0.5], &[2.0])));
    let memory =
        |retention| LinearAssociativeMemory::new(width, NonZeroUsize::MIN, retention).unwrap();
    let retention = 0.625;
    let value = 2.5;
    let mechanism = memory(retention);
    let initial = mechanism.initial_state().unwrap();
    let (_, after_first) = mechanism.transition(&first(value), &initial).unwrap();
    let (_, after_read) = mechanism.transition(&read, &after_first).unwrap();

    let last_grad = mechanism
        .backward(&last, &after_read, &[1.0], &[0.25, -0.5])
        .unwrap();
    let read_grad = mechanism
        .backward(&read, &after_first, &[0.25], &last_grad.previous_state)
        .unwrap();
    assert!(read_grad.write.is_none());
    let first_grad = mechanism
        .backward(&first(value), &initial, &[-0.5], &read_grad.previous_state)
        .unwrap();
    assert!(
        mechanism
            .backward(&read, &after_first, &[0.1], &[])
            .is_err()
    );
    let first_write = first_grad.write.unwrap();
    let last_write = last_grad.write.unwrap();

    let objective = |value, retention| {
        let mechanism = memory(retention);
        let (first_output, state) = mechanism.transition(&first(value), &initial).unwrap();
        let (read_output, state) = mechanism.transition(&read, &state).unwrap();
        let (last_output, state) = mechanism.transition(&last, &state).unwrap();
        -0.5 * first_output[0] + 0.25 * read_output[0] + last_output[0] + 0.25 * state.as_ref()[0]
            - 0.5 * state.as_ref()[1]
    };
    let delta = 0.001;
    let value_gradient =
        (objective(value + delta, retention) - objective(value - delta, retention)) / (2.0 * delta);
    let retention_gradient =
        (objective(value, retention + delta) - objective(value, retention - delta)) / (2.0 * delta);
    assert!((value_gradient - first_write.value[0]).abs() < 0.0002);
    assert!((retention_gradient - first_write.retention - last_write.retention).abs() < 0.0002);
}
