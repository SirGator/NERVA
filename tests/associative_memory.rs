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
    use nerva::framework::mechanism::RecurrentTape;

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
    let inputs = [first(value), read, last];
    let tape = RecurrentTape::record(
        &mechanism,
        &inputs,
        initial.clone(),
        ExecutionMode::Research,
        3,
    )
    .unwrap();
    let gradients = tape
        .backward(&[[-0.5], [0.25], [1.0]], &[0.25, -0.5])
        .unwrap();
    assert!(gradients[1].write.is_none());
    let first_write = gradients[0].write.as_ref().unwrap();
    let last_write = gradients[2].write.as_ref().unwrap();

    let objective = |value, retention| {
        let mechanism = memory(retention);
        let (first_output, state) = mechanism.transition(&first(value), &initial).unwrap();
        let (read_output, state) = mechanism.transition(&inputs[1], &state).unwrap();
        let (last_output, state) = mechanism.transition(&inputs[2], &state).unwrap();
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

#[test]
fn delta_write_corrects_repeated_keys_and_preserves_orthogonal_values() {
    use nerva::framework::mechanism::AssociativeWriteRule;

    let memory =
        LinearAssociativeMemory::new(NonZeroUsize::new(2).unwrap(), NonZeroUsize::MIN, 1.0)
            .unwrap()
            .with_write_rule(AssociativeWriteRule::Delta);
    let initial = memory.initial_state().unwrap();
    let (first, state) = memory
        .transition(&request(&[2.0, 0.0], Some((&[2.0, 0.0], &[1.0]))), &initial)
        .unwrap();
    assert_eq!(first, [0.8]);
    let (_, state) = memory
        .transition(&request(&[2.0, 0.0], Some((&[0.0, 2.0], &[4.0]))), &state)
        .unwrap();
    let (corrected, state) = memory
        .transition(&request(&[2.0, 0.0], Some((&[2.0, 0.0], &[-1.0]))), &state)
        .unwrap();
    assert!((corrected[0] + 0.64).abs() < 1e-6);
    let (orthogonal, _) = memory
        .transition(&request(&[0.0, 2.0], None), &state)
        .unwrap();
    assert_eq!(orthogonal, [3.2]);
    let (zero_write, _) = memory
        .transition(&request(&[0.0, 2.0], Some((&[0.0, 0.0], &[99.0]))), &state)
        .unwrap();
    assert_eq!(zero_write, orthogonal);
}

#[test]
fn delta_write_pullback_matches_centered_differences() {
    use nerva::framework::mechanism::{AssociativeWriteRule, DifferentiableMechanism};

    let width = NonZeroUsize::new(2).unwrap();
    let value_width = NonZeroUsize::MIN;
    let base = LinearAssociativeMemory::new(width, value_width, 1.0).unwrap();
    let initial = base.initial_state().unwrap();
    let seeds = [0.7, -0.2];
    let evaluate = |p: [f32; 8]| {
        let (_, prior) = base
            .transition(&request(&[0.0, 0.0], Some((&p[..2], &[1.0]))), &initial)
            .unwrap();
        let memory = LinearAssociativeMemory::new(width, value_width, p[2])
            .unwrap()
            .with_write_rule(AssociativeWriteRule::Delta);
        let input = request(&p[6..], Some((&p[3..5], &p[5..6])));
        let (output, state) = memory.transition(&input, &prior).unwrap();
        let loss = 0.6 * output[0] + seeds[0] * state.as_ref()[0] + seeds[1] * state.as_ref()[1];
        let gradients = memory.backward(&input, &prior, &[0.6], &seeds).unwrap();
        let write = gradients.write.unwrap();
        (
            loss,
            [
                gradients.previous_state[0],
                gradients.previous_state[1],
                write.retention,
                write.key[0],
                write.key[1],
                write.value[0],
                gradients.query[0],
                gradients.query[1],
            ],
        )
    };
    let parameters = [0.3, -0.5, 0.72, 0.8, -0.2, 1.1, 0.25, 0.9];
    let (_, analytic) = evaluate(parameters);
    let delta = 0.001;
    for (index, expected) in analytic.into_iter().enumerate() {
        let (mut plus, mut minus) = (parameters, parameters);
        plus[index] += delta;
        minus[index] -= delta;
        let numeric = (evaluate(plus).0 - evaluate(minus).0) / (plus[index] - minus[index]);
        assert!(
            (numeric - expected).abs() < 0.0002,
            "index {index}: {numeric} vs {expected}"
        );
    }
}

#[test]
fn delta_write_contracts_state_differences_under_shared_writes() {
    use nerva::framework::mechanism::AssociativeWriteRule;

    let width = NonZeroUsize::new(2).unwrap();
    let additive = LinearAssociativeMemory::new(width, NonZeroUsize::MIN, 1.0).unwrap();
    let initial = additive.initial_state().unwrap();
    let initial_row = |key| {
        additive
            .transition(&request(&[0.0, 0.0], Some((key, &[1.0]))), &initial)
            .unwrap()
            .1
    };
    let mut left = initial_row(&[1.0, 2.0]);
    let mut right = initial_row(&[-2.0, 0.5]);
    let r = 0.75_f32;
    let delta = LinearAssociativeMemory::new(width, NonZeroUsize::MIN, r)
        .unwrap()
        .with_write_rule(AssociativeWriteRule::Delta);
    let distance = |left: &[f32], right: &[f32]| {
        left.iter()
            .zip(right)
            .map(|(&l, &r)| (f64::from(l) - f64::from(r)).powi(2))
            .sum::<f64>()
    };
    let mut bound = distance(left.as_ref(), right.as_ref());
    for (key, value) in [([1.0, 0.0], 0.5), ([0.0, 0.0], 1.0), ([0.5, -2.0], -1.0)] {
        let input = request(&[0.0, 0.0], Some((&key, &[value])));
        left = delta.transition(&input, &left).unwrap().1;
        right = delta.transition(&input, &right).unwrap().1;
        bound *= f64::from(r).powi(2);
        assert!(distance(left.as_ref(), right.as_ref()) <= bound + 1e-6);
    }
}

#[test]
fn gated_writes_preserve_state_at_zero_and_match_one_at_full_strength() {
    use nerva::framework::mechanism::{AssociativeWriteRule, GatedAssociativeInput, GatedAssociativeMemory};

    let width = NonZeroUsize::MIN;
    let base = LinearAssociativeMemory::new(width, width, 0.6).unwrap()
        .with_write_rule(AssociativeWriteRule::Delta);
    let controlled = GatedAssociativeMemory(base);
    let initial = base.initial_state().unwrap();
    let (_, state) = base.transition(&request(&[1.0], Some((&[1.0], &[2.0]))), &initial).unwrap();
    let candidate = request(&[1.0], Some((&[1.0], &[-5.0])));
    let mut input = GatedAssociativeInput { association: candidate, strength: Some(0.0) };
    let (unchanged, shared) = controlled.transition(&input, &state).unwrap();
    assert_eq!(unchanged, [1.0]);
    assert!(std::ptr::eq(shared.as_ref(), state.as_ref()));
    input.strength = Some(1.0);
    let (full, expected) = base.transition(&input.association, &state).unwrap();
    let (actual, updated) = controlled.transition(&input, &state).unwrap();
    assert_eq!(actual, full);
    assert_eq!(updated.as_ref(), expected.as_ref());
    input.strength = Some(0.25);
    let (quarter, updated) = controlled.transition(&input, &state).unwrap();
    let write_only = controlled.advance_without_read(&input, &state).unwrap();
    assert_eq!(write_only.as_ref(), updated.as_ref());
    assert!((quarter[0] - (0.75 * unchanged[0] + 0.25 * full[0])).abs() < 1e-6);
    input.strength = Some(f32::NAN);
    assert_eq!(controlled.transition(&input, &state).unwrap_err(), MemoryError::InvalidWriteStrength);
}

#[test]
fn gated_write_rule_pullbacks_match_centered_differences() {
    use nerva::framework::mechanism::{
        AssociativeReadOrder, AssociativeWriteRule, DifferentiableMechanism, GatedAssociativeInput, GatedAssociativeMemory,
    };

    let width = NonZeroUsize::MIN;
    let base = LinearAssociativeMemory::new(width, width, 1.0).unwrap();
    let initial = base.initial_state().unwrap();
    for order in [AssociativeReadOrder::BeforeWrite, AssociativeReadOrder::AfterWrite] {
        for (rule, key) in [
            (AssociativeWriteRule::Additive, -0.75),
            (AssociativeWriteRule::Delta, -0.75),
            (AssociativeWriteRule::NormalizedDelta, -0.75),
            (AssociativeWriteRule::NormalizedDelta, -1.25),
        ] {
            let evaluate = |[prior, retention, key, value, query, strength]: [f32; 6]| {
                let (_, state) = base.transition(&request(&[0.0], Some((&[1.0], &[prior]))), &initial).unwrap();
                let memory = GatedAssociativeMemory(LinearAssociativeMemory::new(width, width, retention)
                    .unwrap().with_write_rule(rule).with_read_order(order));
                let input = GatedAssociativeInput {
                    association: request(&[query], Some((&[key], &[value]))),
                    strength: Some(strength),
                };
                let (output, next) = memory.transition(&input, &state).unwrap();
                let gradient = memory.backward(&input, &state, &[0.6], &[0.7]).unwrap();
                let write = gradient.association.write.unwrap();
                (
                    0.6 * output[0] + 0.7 * next.as_ref()[0],
                    [
                        gradient.association.previous_state[0], write.retention,
                        write.key[0], write.value[0], gradient.association.query[0], gradient.strength,
                    ],
                )
            };
            let inputs = [0.83, 0.58, key, 1.2, 0.4, 0.37];
            let (_, analytic) = evaluate(inputs);
            for (index, expected) in analytic.into_iter().enumerate() {
                let (mut plus, mut minus) = (inputs, inputs);
                plus[index] += 0.001;
                minus[index] -= 0.001;
                let numeric = (evaluate(plus).0 - evaluate(minus).0) / (plus[index] - minus[index]);
                assert!((numeric - expected).abs() < 0.0002, "{order:?}, {rule:?}, {index}: {numeric} vs {expected}");
            }
        }
    }
}

#[test]
fn block_mean_collisions_survive_normalization_on_a_fixed_memory() {
    use nerva::framework::mechanism::BlockMean;

    let first = [1.0, 3.0, 2.0];
    let second = [3.0, 1.0, 2.0];
    let block = BlockMean(NonZeroUsize::new(2).unwrap());
    let normalize = |values: &[f32]| {
        let norm = values
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>()
            .sqrt();
        values
            .iter()
            .map(|&value| (f64::from(value) / norm) as f32)
            .collect::<Vec<_>>()
    };
    let compressed = |input: &[f32]| {
        let (row, ()) = block.transition(input, &()).unwrap();
        normalize(row.means())
    };
    let first_key = compressed(&first);
    let second_key = compressed(&second);
    assert_eq!(first_key, second_key);

    let width = NonZeroUsize::new(2).unwrap();
    let memory = LinearAssociativeMemory::new(width, NonZeroUsize::MIN, 1.0).unwrap();
    let (_, state) = memory
        .transition(
            &request(&[0.0, 0.0], Some((&[1.0, 0.0], &[1.0]))),
            &memory.initial_state().unwrap(),
        )
        .unwrap();
    let read = |key| memory.transition(&request(key, None), &state).unwrap().0[0];
    assert_eq!(read(&first_key), read(&second_key));
    let loss = (read(&first_key) - 1.0).powi(2) + (read(&second_key) + 1.0).powi(2);
    assert!(loss >= 2.0);

    let full = LinearAssociativeMemory::new(NonZeroUsize::new(3).unwrap(), NonZeroUsize::MIN, 1.0)
        .unwrap();
    let (_, state) = full
        .transition(
            &request(&[0.0; 3], Some((&[-1.0, 1.0, 0.0], &[1.0]))),
            &full.initial_state().unwrap(),
        )
        .unwrap();
    let read = |features: &[f32]| {
        full.transition(&request(&normalize(features), None), &state)
            .unwrap()
            .0[0]
    };
    assert!(read(&first) > 0.0 && read(&second) < 0.0);
}


#[test]
fn normalized_delta_replaces_only_the_addressed_value() {
    use nerva::framework::mechanism::AssociativeWriteRule;
    let memory = LinearAssociativeMemory::new(
        NonZeroUsize::new(2).unwrap(), NonZeroUsize::MIN, 1.0,
    ).unwrap().with_write_rule(AssociativeWriteRule::NormalizedDelta);
    let initial = memory.initial_state().unwrap();
    let (_, first) = memory.transition(&request(&[0.0, 0.0], Some((&[1.0, 0.0], &[4.0]))), &initial).unwrap();
    let (_, second) = memory.transition(&request(&[0.0, 0.0], Some((&[0.0, 1.0], &[8.0]))), &first).unwrap();
    let (read, updated) = memory.transition(&request(&[1.0, 0.0], Some((&[1.0, 0.0], &[10.0]))), &second).unwrap();
    assert_eq!(read, [10.0]);
    assert_eq!(updated.as_ref(), [10.0, 8.0]);
}


#[test]
fn read_before_write_exposes_the_previous_addressed_value() {
    use nerva::framework::mechanism::{AssociativeReadOrder, AssociativeWriteRule};
    let memory = LinearAssociativeMemory::new(NonZeroUsize::MIN, NonZeroUsize::MIN, 1.0)
        .unwrap()
        .with_write_rule(AssociativeWriteRule::NormalizedDelta)
        .with_read_order(AssociativeReadOrder::BeforeWrite);
    let initial = memory.initial_state().unwrap();
    let (read, first) = memory.transition(&request(&[1.0], Some((&[1.0], &[4.0]))), &initial).unwrap();
    let (read_again, second) = memory.transition(&request(&[1.0], Some((&[1.0], &[9.0]))), &first).unwrap();
    let (read_later, _) = memory.transition(&request(&[1.0], None), &second).unwrap();
    assert_eq!(read, [0.0]);
    assert_eq!(read_again, [4.0]);
    assert_eq!(read_later, [9.0]);
}
