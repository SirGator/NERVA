#![cfg(feature = "tensor")]

use nerva::compute::tensor::attention::{AttentionError, DiscardedMassBudget, KeyValueWindow};
use nerva::framework::mechanism::{
    ExecutionMode, InstanceError, KeyValueRow, Mechanism, PlanDocument, PlanSequenceError,
    PlanSpec, PortRegistry, PortRunError, WindowAttention, WindowAttentionInput,
    WindowAttentionSelection, WindowMemory,
};
use std::{num::NonZeroUsize, rc::Rc};

#[test]
fn attention_readout_validates_cache_and_projection_shape() {
    let selection = WindowAttentionSelection::Dense;
    assert!(matches!(
        WindowAttention::new(selection, vec![f32::NAN]),
        Err(AttentionError::NonFinite)
    ));
    let attention = WindowAttention::new(selection, vec![]).unwrap();
    let mut window = KeyValueWindow::new(NonZeroUsize::new(2).unwrap(), 2, 1).unwrap();
    assert_eq!(
        attention.transition(
            &WindowAttentionInput {
                query: vec![0.0; 2],
                window: Rc::new(window.clone())
            },
            &(),
        ),
        Err(AttentionError::Shape)
    );
    window.push(&[1.0, 0.0], &[2.0]).unwrap();
    window.push(&[1.0, 0.0], &[4.0]).unwrap();
    assert_eq!(
        attention.transition(
            &WindowAttentionInput {
                query: vec![0.0],
                window: Rc::new(window.clone())
            },
            &(),
        ),
        Err(AttentionError::Shape)
    );
    assert_eq!(
        attention.transition(
            &WindowAttentionInput {
                query: vec![0.0; 2],
                window: Rc::new(window)
            },
            &(),
        ),
        Ok((vec![3.0], ()))
    );
}

#[test]
fn declarative_attention_branches_share_one_transactional_window() {
    let mut registry = PortRegistry::default();
    registry
        .register(
            "cache".into(),
            WindowMemory::new(NonZeroUsize::new(3).unwrap(), 1, 1).unwrap(),
        )
        .unwrap();
    registry
        .register_join(
            "query_cache".into(),
            |row: &KeyValueRow, window: &Rc<KeyValueWindow>| {
                Ok(WindowAttentionInput {
                    query: row.key.clone(),
                    window: Rc::clone(window),
                })
            },
        )
        .unwrap();
    registry
        .register_predicate("fixed".into(), |input: &WindowAttentionInput| {
            Ok(input.window.get(0).is_some_and(|(_, value)| value == [8.0]))
        })
        .unwrap();
    registry
        .register(
            "top_one".into(),
            WindowAttention::new(WindowAttentionSelection::TopK(NonZeroUsize::MIN), vec![])
                .unwrap(),
        )
        .unwrap();
    registry
        .register(
            "mass".into(),
            WindowAttention::new(
                WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.35).unwrap()),
                vec![],
            )
            .unwrap(),
        )
        .unwrap();

    let document = PlanDocument::V1(PlanSpec::Sequence(vec![
        PlanSpec::Parallel {
            branches: vec![PlanSpec::Sequence(vec![]), PlanSpec::Call("cache".into())],
            join: "query_cache".into(),
        },
        PlanSpec::Branch {
            predicate: "fixed".into(),
            when_true: Box::new(PlanSpec::Call("top_one".into())),
            when_false: Box::new(PlanSpec::Call("mass".into())),
        },
    ]));
    #[cfg(feature = "checkpoint")]
    let document: PlanDocument =
        serde_json::from_str(&serde_json::to_string(&document).unwrap()).unwrap();

    let plan = registry
        .compile::<KeyValueRow, Vec<f32>>(
            document.specification(),
            ExecutionMode::TokenInference,
            4,
        )
        .unwrap();
    assert_eq!(plan.calls_per_run(), 4);
    assert_eq!(plan.node_visits_per_run(), Some(6));
    assert!(plan.validate_node_budget(6).is_ok());
    let mut session = plan.session().unwrap();
    let row = |key, value| KeyValueRow {
        key: vec![key],
        value: vec![value],
    };
    let (output, stats) = session.run_profiled(row(0.0, 2.0)).unwrap();
    assert_eq!(output.as_slice(), [2.0]);
    assert_eq!(stats.calls, 4);
    assert_eq!(stats.node_visits, 6);
    assert_eq!(stats.decisions["fixed"].when_false, 1);
    assert!(matches!(
        session.run(row(0.0, f32::NAN)),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            AttentionError::NonFinite
        )))
    ));
    assert!(matches!(
        session.record_sequence(vec![row(0.0, 40.0), row(0.0, f32::NAN)], 2),
        Err(PlanSequenceError::Step { index: 1, .. })
    ));
    assert!(matches!(
        session.record_sequence(vec![row(0.0, 40.0)], 0),
        Err(PlanSequenceError::Limit {
            requested: 1,
            limit: 0
        })
    ));
    assert!(matches!(
        session.record_checkpointed_sequence(
            vec![row(0.0, 40.0), row(0.0, f32::NAN)],
            2,
            NonZeroUsize::MIN,
        ),
        Err(PlanSequenceError::Step { index: 1, .. })
    ));
    assert_eq!(&*session.run(row(0.0, 4.0)).unwrap(), &[3.0]);
    assert_eq!(&*session.run(row(0.0, 8.0)).unwrap(), &[2.0]);
    assert_eq!(&*session.run(row(0.0, 16.0)).unwrap(), &[6.0]);

    let mut independent = plan.session().unwrap();
    assert_eq!(&*independent.run(row(0.0, 16.0)).unwrap(), &[16.0]);
    session.reset().unwrap();
    assert_eq!(&*session.run(row(0.0, 16.0)).unwrap(), &[16.0]);
}

#[test]
fn registered_attention_gradients_follow_surviving_cache_rows_across_runs() {
    use nerva::framework::mechanism::{
        CallCotangents, Effects, PortCotangent, WindowMemoryGradient,
    };
    use std::collections::BTreeMap;

    struct Query;
    impl Mechanism for Query {
        type Input = KeyValueRow;
        type Output = Vec<f32>;
        type State = ();
        type Error = AttentionError;

        fn effects(&self) -> Effects {
            Effects::default()
        }
        fn initial_state(&self) -> Result<(), Self::Error> {
            Ok(())
        }
        fn transition(&self, input: &KeyValueRow, _: &()) -> Result<(Vec<f32>, ()), Self::Error> {
            Ok((input.key.clone(), ()))
        }
    }

    for selection in [
        WindowAttentionSelection::Dense,
        WindowAttentionSelection::TopK(NonZeroUsize::MIN),
        WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.18).unwrap()),
    ] {
        let mut registry = PortRegistry::default();
        WindowMemory::new(NonZeroUsize::new(2).unwrap(), 1, 1)
            .unwrap()
            .register(&mut registry, "cache".into())
            .unwrap();
        registry
            .register_with_pullback::<KeyValueRow, _>("query".into(), Query, |_, call| {
                let input = match call.output_cotangent {
                    Some(seed) => Some(PortCotangent::new(WindowMemoryGradient {
                        keys: seed.get::<Vec<f32>>()?.clone(),
                        values: vec![0.0; call.input.value.len()],
                    })),
                    None => None,
                };
                Ok(CallCotangents {
                    input,
                    previous_state: None,
                    parameters: None,
                })
            })
            .unwrap();
        WindowAttentionInput::register_join(&mut registry, "query_cache".into()).unwrap();
        WindowAttention::new(selection, vec![0.05, 0.0])
            .unwrap()
            .register(&mut registry, "attention".into())
            .unwrap();
        let spec = PlanSpec::Sequence(vec![
            PlanSpec::Parallel {
                branches: vec![
                    PlanSpec::Call("query".into()),
                    PlanSpec::Call("cache".into()),
                ],
                join: "query_cache".into(),
            },
            PlanSpec::Call("attention".into()),
        ]);
        let plan = registry
            .compile::<KeyValueRow, Vec<f32>>(&spec, ExecutionMode::Research, 4)
            .unwrap();
        let keys = [0.2, 0.5, -0.4, 1.1];
        let values = [3.0, 0.2, -0.9, 1.5];
        let seeds = [0.0, 0.0, 0.4, -0.8];
        let row = |key, value| KeyValueRow {
            key: vec![key],
            value: vec![value],
        };

        let mut session = plan.session().unwrap();
        let make_inputs =
            |start: usize, end: usize| (start..end).map(|i| row(keys[i], values[i])).collect();
        let (outputs, sequence) = session.record_sequence(make_inputs(0, 4), 4).unwrap();
        assert!(matches!(
            sequence.backward(vec![], BTreeMap::new()),
            Err(PlanSequenceError::SeedCount {
                expected: 4,
                actual: 0
            })
        ));
        let make_seeds = || {
            seeds
                .into_iter()
                .map(|seed| Some(PortCotangent::new(vec![seed])))
                .collect()
        };
        let gradients = sequence.backward(make_seeds(), BTreeMap::new()).unwrap();
        let analytical: Vec<_> = gradients
            .steps
            .iter()
            .map(|step| {
                step.input
                    .as_ref()
                    .unwrap()
                    .get::<WindowMemoryGradient>()
                    .unwrap()
            })
            .collect();
        for segment in [1, 2, 3, 5] {
            let mut session = plan.session().unwrap();
            let (replayed_output, replay) = session
                .record_checkpointed_sequence(
                    make_inputs(0, 4),
                    4,
                    NonZeroUsize::new(segment).unwrap(),
                )
                .unwrap();
            assert_eq!(replayed_output, outputs);
            assert_eq!(replay.checkpoint_count(), 4_usize.div_ceil(segment));
            let replayed = replay.backward(make_seeds(), BTreeMap::new()).unwrap();
            for (step, &expected) in replayed.steps.iter().zip(&analytical) {
                assert_eq!(
                    step.input
                        .as_ref()
                        .unwrap()
                        .get::<WindowMemoryGradient>()
                        .unwrap(),
                    expected,
                );
            }
            assert_eq!(
                replayed.initial_states["cache"]
                    .get::<WindowMemoryGradient>()
                    .unwrap(),
                gradients.initial_states["cache"]
                    .get::<WindowMemoryGradient>()
                    .unwrap(),
            );
            let failure = replay.backward(
                vec![None, None, Some(PortCotangent::new(vec![1.0_f32; 2])), None],
                BTreeMap::new(),
            );
            assert!(matches!(
                failure,
                Err(PlanSequenceError::Step { index: 2, .. })
            ));
        }
        let state = gradients.initial_states;
        assert_eq!(
            analytical[0],
            &WindowMemoryGradient {
                keys: vec![0.0],
                values: vec![0.0]
            }
        );
        assert!(
            state["cache"]
                .get::<WindowMemoryGradient>()
                .unwrap()
                .keys
                .is_empty()
        );

        // A terminal cache-only cotangent cannot pass two full
        // replacements in a two-row window.
        let mut session = plan.session().unwrap();
        session.record_sequence(make_inputs(0, 2), 2).unwrap();
        let (_, suffix) = session.record_sequence(make_inputs(2, 4), 2).unwrap();
        let terminal = BTreeMap::from([(
            "cache".into(),
            PortCotangent::new(WindowMemoryGradient {
                keys: vec![1.0, 2.0],
                values: vec![3.0, 4.0],
            }),
        )]);
        let terminal = suffix
            .backward(vec![None, None], terminal)
            .unwrap()
            .initial_states;
        let terminal = terminal["cache"].get::<WindowMemoryGradient>().unwrap();
        assert_eq!(terminal.keys, [0.0, 0.0]);
        assert_eq!(terminal.values, [0.0, 0.0]);

        let loss = |keys: [f32; 4], values: [f32; 4]| {
            let mut session = plan.session().unwrap();
            keys.into_iter()
                .zip(values)
                .zip(seeds)
                .map(|((key, value), seed)| session.run(row(key, value)).unwrap()[0] * seed)
                .sum::<f32>()
        };
        let delta = 0.001;
        for (index, gradient) in analytical.iter().enumerate() {
            let (mut plus_keys, mut minus_keys) = (keys, keys);
            plus_keys[index] += delta;
            minus_keys[index] -= delta;
            let (mut plus_values, mut minus_values) = (values, values);
            plus_values[index] += delta;
            minus_values[index] -= delta;
            let numeric_key = (loss(plus_keys, values) - loss(minus_keys, values)) / (2.0 * delta);
            let numeric_value =
                (loss(keys, plus_values) - loss(keys, minus_values)) / (2.0 * delta);
            assert!(
                (numeric_key - gradient.keys[0]).abs() < 0.0002,
                "{selection:?}, key {index}"
            );
            assert!(
                (numeric_value - gradient.values[0]).abs() < 0.0002,
                "{selection:?}, value {index}"
            );
        }
    }
}
