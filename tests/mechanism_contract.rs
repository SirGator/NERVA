use nerva::framework::mechanism::{
    Effects, ExecutionMode, Instance, InstanceError, Mechanism, RegistrationError, Registry,
};

struct Accumulator(Effects);

impl Mechanism for Accumulator {
    type Input = u8;
    type Output = u8;
    type State = u8;
    type Error = &'static str;

    fn effects(&self) -> Effects {
        self.0
    }

    fn initial_state(&self) -> Result<u8, Self::Error> {
        Ok(0)
    }

    fn transition(&self, input: &u8, state: &u8) -> Result<(u8, u8), Self::Error> {
        let next = state.checked_add(*input).ok_or("state overflow")?;
        Ok((next, next))
    }
}

#[test]
fn instances_isolate_reset_and_commit_state() {
    let mechanism = Accumulator(Effects::default());
    let mut first = Instance::new(&mechanism, ExecutionMode::TokenInference).unwrap();
    let mut second = Instance::new(&mechanism, ExecutionMode::TokenInference).unwrap();
    assert_eq!(first.step(&10), Ok(10));
    assert_eq!(second.step(&2), Ok(2));
    assert_eq!(
        first.step(&255),
        Err(InstanceError::Mechanism("state overflow"))
    );
    assert_eq!(first.state(), &10);
    first.reset().unwrap();
    assert_eq!(first.state(), &0);
    assert_eq!(second.state(), &2);
}

#[test]
fn inference_filters_declared_effects() {
    for effects in [
        Effects {
            writes_parameters: true,
            ..Effects::default()
        },
        Effects {
            writes_topology: true,
            ..Effects::default()
        },
        Effects {
            autonomous: true,
            ..Effects::default()
        },
    ] {
        let mechanism = Accumulator(effects);
        assert!(matches!(
            Instance::new(&mechanism, ExecutionMode::TokenInference),
            Err(InstanceError::ForbiddenEffects(found)) if found == effects
        ));
        assert!(Instance::new(&mechanism, ExecutionMode::Research).is_ok());
    }
}

#[test]
fn registry_preserves_registration_on_conflict() {
    let mut registry = Registry::default();
    assert_eq!(
        registry.register(" ".into(), 6),
        Err(RegistrationError::EmptyName)
    );
    registry.register("z".into(), 3).unwrap();
    registry.register("a".into(), 4).unwrap();
    assert_eq!(
        registry.register("a".into(), 5),
        Err(RegistrationError::DuplicateName)
    );
    assert_eq!(registry.names().collect::<Vec<_>>(), ["a", "z"]);
    assert_eq!(registry.get("a"), Some(&4));
}

#[cfg(feature = "tensor")]
#[test]
fn registered_normalizations_can_be_chained_and_match_native_operations() {
    use nerva::{
        compute::tensor::normalization::Normalization, framework::mechanism::AffineNormalization,
    };

    let mut registry = Registry::default();
    let scale = [1.0, 0.9, 0.7];
    for (name, kind) in [
        ("rms", Normalization::RmsNorm),
        ("layer", Normalization::LayerNorm),
    ] {
        registry
            .register(
                name.into(),
                AffineNormalization {
                    kind,
                    scale: &scale,
                    bias: None,
                    epsilon: 0.001,
                },
            )
            .unwrap();
    }
    let input = [1.0, 2.0, -4.0, 0.5, 1.5, 2.5];
    let mut first =
        Instance::new(registry.get("rms").unwrap(), ExecutionMode::TokenInference).unwrap();
    let mut second = Instance::new(
        registry.get("layer").unwrap(),
        ExecutionMode::TokenInference,
    )
    .unwrap();
    let intermediate = first.step(&input).unwrap();
    let output = second.step(&intermediate).unwrap();
    let expected = Normalization::RmsNorm
        .forward(&input, &scale, None, 0.001)
        .unwrap();
    assert_eq!(intermediate, expected);
    assert_eq!(
        output,
        Normalization::LayerNorm
            .forward(&expected, &scale, None, 0.001)
            .unwrap()
    );
    use nerva::framework::mechanism::{Plan, PlanSpec};
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("rms".into()),
        PlanSpec::Call("layer".into()),
    ]);
    let plan = Plan::compile(&spec, &registry, ExecutionMode::TokenInference, 2).unwrap();
    assert_eq!(plan.session().unwrap().run(input.to_vec()).unwrap(), output);
    assert!(first.step(&[1.0]).is_err());
}

#[test]
fn compiled_plan_reuses_state_across_bounded_calls_and_resets() {
    use nerva::framework::mechanism::{Plan, PlanSpec};
    use std::num::NonZeroUsize;

    let mut registry = Registry::default();
    for name in ["a", "b"] {
        registry
            .register(name.into(), Accumulator(Effects::default()))
            .unwrap();
    }
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Repeat {
            count: NonZeroUsize::new(2).unwrap(),
            body: Box::new(PlanSpec::Call("a".into())),
        },
        PlanSpec::Call("b".into()),
    ]);
    let plan = Plan::compile(&spec, &registry, ExecutionMode::TokenInference, 3).unwrap();
    assert_eq!(plan.calls_per_run(), 3);
    let mut session = plan.session().unwrap();
    assert_eq!(session.run(2), Ok(4));
    assert_eq!(session.run(1), Ok(14));
    assert_eq!(plan.session().unwrap().run(2), Ok(4));
    session.reset().unwrap();
    assert_eq!(session.run(2), Ok(4));
}

#[test]
fn plan_validation_and_late_error_preserve_session_state() {
    use nerva::framework::mechanism::{Plan, PlanError, PlanSpec};
    use std::num::NonZeroUsize;

    let mut registry = Registry::default();
    for name in ["a", "b"] {
        registry
            .register(name.into(), Accumulator(Effects::default()))
            .unwrap();
    }
    registry
        .register(
            "unsafe".into(),
            Accumulator(Effects {
                autonomous: true,
                ..Effects::default()
            }),
        )
        .unwrap();
    let mode = ExecutionMode::TokenInference;
    for (name, error) in [
        ("missing", PlanError::UnknownMechanism("missing".into())),
        (
            "unsafe",
            PlanError::ForbiddenEffects {
                name: "unsafe".into(),
                effects: Effects {
                    autonomous: true,
                    ..Effects::default()
                },
            },
        ),
    ] {
        assert_eq!(
            Plan::compile(&PlanSpec::Call(name.into()), &registry, mode, 2).err(),
            Some(error)
        );
    }
    let spec = PlanSpec::Sequence(vec![PlanSpec::Call("a".into()), PlanSpec::Call("b".into())]);
    assert_eq!(
        Plan::compile(&spec, &registry, mode, 1).err(),
        Some(PlanError::CallBudgetExceeded)
    );
    let huge = |body| PlanSpec::Repeat {
        count: NonZeroUsize::MAX,
        body: Box::new(body),
    };
    assert_eq!(
        Plan::compile(
            &huge(huge(PlanSpec::Call("a".into()))),
            &registry,
            mode,
            usize::MAX
        )
        .err(),
        Some(PlanError::CallBudgetExceeded),
    );
    let identity = Plan::compile(&huge(PlanSpec::Sequence(vec![])), &registry, mode, 0).unwrap();
    assert_eq!(identity.session().unwrap().run(7), Ok(7));
    let plan = Plan::compile(&spec, &registry, mode, 2).unwrap();
    let mut session = plan.session().unwrap();
    assert_eq!(session.run(100), Ok(100));
    assert_eq!(
        session.run(100),
        Err(InstanceError::Mechanism("state overflow"))
    );
    assert_eq!(session.run(1), Ok(201));
}

#[test]
fn branch_resolves_both_paths_and_advances_only_the_selected_state() {
    use nerva::framework::mechanism::{Plan, PlanError, PlanSpec, Predicate};

    let mut registry = Registry::default();
    for name in ["odd", "even"] {
        registry
            .register(name.into(), Accumulator(Effects::default()))
            .unwrap();
    }
    let mut predicates: Registry<Box<Predicate<'_, Accumulator>>> = Registry::default();
    predicates
        .register(
            "odd".into(),
            Box::new(|value| {
                if *value == 255 {
                    return Err("decision failed");
                }
                Ok(value % 2 == 1)
            }),
        )
        .unwrap();
    let spec = PlanSpec::Branch {
        predicate: "odd".into(),
        when_true: Box::new(PlanSpec::Call("odd".into())),
        when_false: Box::new(PlanSpec::Call("even".into())),
    };
    let mode = ExecutionMode::TokenInference;
    assert_eq!(
        Plan::compile(&spec, &registry, mode, 2).err(),
        Some(PlanError::UnknownPredicate("odd".into()))
    );
    assert_eq!(
        Plan::compile_with_predicates(&spec, &registry, &predicates, mode, 1).err(),
        Some(PlanError::CallBudgetExceeded)
    );
    let plan = Plan::compile_with_predicates(&spec, &registry, &predicates, mode, 2).unwrap();
    assert_eq!(plan.calls_per_run(), 2);
    let mut session = plan.session().unwrap();
    assert_eq!(session.run(3), Ok(3));
    assert_eq!(session.run(2), Ok(2));
    assert_eq!(
        session.run(255),
        Err(InstanceError::Mechanism("decision failed"))
    );
    assert_eq!(session.run(5), Ok(8));
    assert_eq!(session.run(4), Ok(6));

    let repeated = PlanSpec::Repeat {
        count: std::num::NonZeroUsize::new(3).unwrap(),
        body: Box::new(spec),
    };
    let repeated = Plan::compile_with_predicates(&repeated, &registry, &predicates, mode, 6)
        .unwrap();
    let (output, stats) = repeated.session().unwrap().run_profiled(3).unwrap();
    assert_eq!(output, repeated.session().unwrap().run(3).unwrap());
    assert_eq!(stats.calls, 6);
    assert_eq!(stats.node_visits, 7);
    assert_eq!(stats.decisions["odd"].when_true, 2);
    assert_eq!(stats.decisions["odd"].when_false, 1);

    let invalid = PlanSpec::Branch {
        predicate: "odd".into(),
        when_true: Box::new(PlanSpec::Call("odd".into())),
        when_false: Box::new(PlanSpec::Call("absent".into())),
    };
    assert_eq!(
        Plan::compile_with_predicates(&invalid, &registry, &predicates, mode, 2).err(),
        Some(PlanError::UnknownMechanism("absent".into())),
    );
}

#[test]
fn parallel_branches_share_input_and_publish_state_after_join() {
    use nerva::framework::mechanism::{Join, Plan, PlanError, PlanSpec};
    use std::num::NonZeroUsize;

    let mut registry = Registry::default();
    for name in ["a", "b"] {
        registry
            .register(name.into(), Accumulator(Effects::default()))
            .unwrap();
    }
    let mut joins: Registry<Box<Join<'_, Accumulator>>> = Registry::default();
    joins
        .register(
            "combine".into(),
            Box::new(|outputs| match outputs.as_slice() {
                [_, 3] => Err("join failed"),
                [left, right] => Ok(left + 2 * right),
                _ => Err("expected two branch outputs"),
            }),
        )
        .unwrap();

    let mode = ExecutionMode::TokenInference;
    let parallel = |branches| PlanSpec::Parallel {
        branches,
        join: "combine".into(),
    };
    let repeat_a = || PlanSpec::Repeat {
        count: NonZeroUsize::new(2).unwrap(),
        body: Box::new(PlanSpec::Call("a".into())),
    };
    let spec = parallel(vec![repeat_a(), PlanSpec::Call("b".into())]);
    assert_eq!(
        Plan::compile(&spec, &registry, mode, 4).err(),
        Some(PlanError::UnknownJoin("combine".into()))
    );
    let compile = |spec: &PlanSpec, budget| {
        Plan::compile_with_joins(spec, &registry, None, &joins, mode, budget)
    };
    assert_eq!(
        compile(&parallel(vec![]), 4).err(),
        Some(PlanError::EmptyParallel)
    );
    assert_eq!(
        compile(&parallel(vec![repeat_a(), PlanSpec::Call("a".into())]), 4).err(),
        Some(PlanError::SharedParallelSlot("a".into()))
    );
    assert_eq!(compile(&spec, 3).err(), Some(PlanError::CallBudgetExceeded));

    let fork = || parallel(vec![PlanSpec::Sequence(vec![]), PlanSpec::Sequence(vec![])]);
    let repeated = |count| PlanSpec::Repeat {
        count: NonZeroUsize::new(count).unwrap(),
        body: Box::new(fork()),
    };
    let wide = compile(&repeated(100), 100).unwrap();
    assert_eq!(wide.calls_per_run(), 100);
    assert_eq!(wide.node_visits_per_run(), Some(301));
    assert_eq!(wide.validate_node_budget(301), Ok(()));
    assert_eq!(
        wide.validate_node_budget(300),
        Err(PlanError::NodeBudgetExceeded)
    );

    let overflowing = compile(&repeated(usize::MAX), usize::MAX).unwrap();
    assert_eq!(overflowing.calls_per_run(), usize::MAX);
    assert_eq!(overflowing.node_visits_per_run(), None);
    assert_eq!(
        overflowing.validate_node_budget(usize::MAX),
        Err(PlanError::NodeBudgetExceeded)
    );

    let plan = compile(&spec, 4).unwrap();
    assert_eq!(plan.calls_per_run(), 4);
    let mut session = plan.session().unwrap();
    assert_eq!(session.run_profiled(3), Err(InstanceError::Mechanism("join failed")));
    let (output, stats) = session.run_profiled(2).unwrap();
    assert_eq!(output, 8);
    assert_eq!(stats.calls, 4);
    assert_eq!(stats.node_visits, 5);
    assert!(stats.decisions.is_empty());
    assert_eq!(session.run(2), Ok(20));
    session.reset().unwrap();
    assert_eq!(session.run(2), Ok(8));
}

#[cfg(feature = "checkpoint")]
#[test]
fn versioned_plan_round_trip_requires_local_validation() {
    use nerva::framework::mechanism::{Plan, PlanDocument, PlanError, PlanSpec};
    use std::num::NonZeroUsize;

    let source = r#"{
        "version": "1",
        "plan": {"op": "repeat", "args": {
            "count": 2,
            "body": {"op": "call", "args": "accumulate"}
        }}
    }"#;
    let document: PlanDocument = serde_json::from_str(source).unwrap();
    assert_eq!(
        document,
        PlanDocument::V1(PlanSpec::Repeat {
            count: NonZeroUsize::new(2).unwrap(),
            body: Box::new(PlanSpec::Call("accumulate".into())),
        })
    );
    let encoded = serde_json::to_value(&document).unwrap();
    assert_eq!(
        encoded,
        serde_json::from_str::<serde_json::Value>(source).unwrap()
    );
    for invalid in [
        source.replace(r#""version": "1""#, r#""version": "2""#),
        source.replace(r#""count": 2"#, r#""count": 0"#),
        source.replace(r#""count": 2"#, r#""count": 2, "extra": true"#),
        source.replace(r#""version": "1""#, r#""version": "1", "extra": true"#),
    ] {
        assert!(serde_json::from_str::<PlanDocument>(&invalid).is_err());
    }

    let nested = serde_json::json!({
        "version": "1",
        "plan": {"op": "sequence", "args": [{
            "op": "branch", "args": {
                "predicate": "select",
                "when_true": encoded["plan"],
                "when_false": {"op": "parallel", "args": {
                    "branches": [{"op": "sequence", "args": []}],
                    "join": "combine"
                }}
            }
        }]}
    });
    let nested_document: PlanDocument = serde_json::from_value(nested.clone()).unwrap();
    assert_eq!(serde_json::to_value(nested_document).unwrap(), nested);

    let mut registry = Registry::default();
    let mode = ExecutionMode::TokenInference;
    let spec = document.specification();
    assert_eq!(
        Plan::compile(spec, &registry, mode, 2).err(),
        Some(PlanError::UnknownMechanism("accumulate".into()))
    );
    registry
        .register("accumulate".into(), Accumulator(Effects::default()))
        .unwrap();
    assert_eq!(
        Plan::compile(spec, &registry, mode, 1).err(),
        Some(PlanError::CallBudgetExceeded)
    );
    let plan = Plan::compile(spec, &registry, mode, 2).unwrap();
    assert_eq!(plan.session().unwrap().run(4), Ok(8));
}

#[test]
fn recorded_plan_links_the_chosen_path_repeat_state_and_join_inputs() {
    use nerva::framework::mechanism::{Join, Plan, PlanSpec, Predicate, TraceEvent, ValueSource};
    use std::num::NonZeroUsize;

    let mut registry = Registry::default();
    for name in ["a", "b", "skipped"] {
        registry
            .register(name.into(), Accumulator(Effects::default()))
            .unwrap();
    }
    let mut predicates: Registry<Box<Predicate<'_, Accumulator>>> = Registry::default();
    predicates
        .register("odd".into(), Box::new(|value| Ok(value % 2 == 1)))
        .unwrap();
    let mut joins: Registry<Box<Join<'_, Accumulator>>> = Registry::default();
    joins
        .register(
            "sum".into(),
            Box::new(|values| {
                values.into_iter().try_fold(0u8, |sum, value| {
                    sum.checked_add(value).ok_or("sum overflow")
                })
            }),
        )
        .unwrap();
    let spec = PlanSpec::Parallel {
        branches: vec![
            PlanSpec::Branch {
                predicate: "odd".into(),
                when_true: Box::new(PlanSpec::Repeat {
                    count: NonZeroUsize::new(2).unwrap(),
                    body: Box::new(PlanSpec::Call("a".into())),
                }),
                when_false: Box::new(PlanSpec::Call("skipped".into())),
            },
            PlanSpec::Call("b".into()),
        ],
        join: "sum".into(),
    };
    let mode = ExecutionMode::TokenInference;
    let plan =
        Plan::compile_with_joins(&spec, &registry, Some(&predicates), &joins, mode, 5).unwrap();
    let mut session = plan.session().unwrap();
    let (output, trace) = session.run_recorded(3).unwrap();
    assert_eq!(output, 9);
    use TraceEvent::{Call, Decision, Join as JoinEvent};
    use ValueSource::{Event, Input};
    assert_eq!(
        trace.events(),
        &[
            Decision {
                predicate: "odd".into(),
                input: Input,
                selected: true
            },
            Call {
                name: "a".into(),
                input: Input,
                previous_call: None,
                previous_state: 0,
                output: 3
            },
            Call {
                name: "a".into(),
                input: Event(1),
                previous_call: Some(1),
                previous_state: 3,
                output: 6
            },
            Call {
                name: "b".into(),
                input: Input,
                previous_call: None,
                previous_state: 0,
                output: 3
            },
            JoinEvent {
                name: "sum".into(),
                inputs: vec![Event(2), Event(3)],
                output: 9
            },
        ]
    );
    assert_eq!(trace.output_source(), Event(4));
    assert_eq!(trace.value(Input), Some(&3));
    assert_eq!(trace.value(Event(0)), None);
    assert_eq!(trace.value(trace.output_source()), Some(&output));

    assert_eq!(
        session.run_recorded(128),
        Err(InstanceError::Mechanism("sum overflow"))
    );
    let mut reference = plan.session().unwrap();
    assert_eq!(reference.run(3), Ok(9));
    assert_eq!(session.run(2), reference.run(2));
}
