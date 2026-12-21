#![cfg(feature = "tensor")]

use nerva::compute::tensor::attention::{AttentionError, DiscardedMassBudget, KeyValueWindow};
use nerva::framework::mechanism::{
    ExecutionMode, InstanceError, KeyValueRow, Mechanism, PlanDocument, PlanSpec, PortRegistry,
    PortRunError, WindowAttention, WindowAttentionInput, WindowAttentionSelection, WindowMemory,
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
    let mut session = plan.session().unwrap();
    let row = |key, value| KeyValueRow {
        key: vec![key],
        value: vec![value],
    };
    assert_eq!(&*session.run(row(0.0, 2.0)).unwrap(), &[2.0]);
    assert!(matches!(
        session.run(row(0.0, f32::NAN)),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            AttentionError::NonFinite
        )))
    ));
    assert_eq!(&*session.run(row(0.0, 4.0)).unwrap(), &[3.0]);
    assert_eq!(&*session.run(row(0.0, 8.0)).unwrap(), &[2.0]);
    assert_eq!(&*session.run(row(0.0, 16.0)).unwrap(), &[6.0]);

    let mut independent = plan.session().unwrap();
    assert_eq!(&*independent.run(row(0.0, 16.0)).unwrap(), &[16.0]);
    session.reset().unwrap();
    assert_eq!(&*session.run(row(0.0, 16.0)).unwrap(), &[16.0]);
}
