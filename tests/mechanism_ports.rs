use nerva::framework::mechanism::{
    Effects, ExecutionMode, InstanceError, Mechanism, PlanError, PlanSpec, PortRegistry,
    PortRunError,
};
use std::num::NonZeroUsize;

struct ToText;

impl Mechanism for ToText {
    type Input = u32;
    type Output = String;
    type State = u32;
    type Error = &'static str;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<u32, Self::Error> {
        Ok(0)
    }

    fn transition(&self, input: &u32, state: &u32) -> Result<(String, u32), Self::Error> {
        Ok((format!("{input}:{state}"), state + 1))
    }
}

fn call(name: &str) -> PlanSpec {
    PlanSpec::Call(name.into())
}

#[test]
fn different_branch_outputs_feed_a_typed_join_and_keep_transactional_state() {
    let mut registry = PortRegistry::default();
    registry.register("text".into(), ToText).unwrap();
    registry
        .register_predicate("positive".into(), |input: &u32| Ok(*input > 0))
        .unwrap();
    registry
        .register_join("combine".into(), |text: &String, number: &u32| {
            if *number == 0 {
                return Err("join failed");
            }
            Ok(format!("{text}/{number}"))
        })
        .unwrap();

    let spec = PlanSpec::Parallel {
        branches: vec![
            PlanSpec::Branch {
                predicate: "positive".into(),
                when_true: Box::new(call("text")),
                when_false: Box::new(call("text")),
            },
            PlanSpec::Sequence(vec![]),
        ],
        join: "combine".into(),
    };
    let plan = registry
        .compile::<u32, String>(&spec, ExecutionMode::TokenInference, 3)
        .unwrap();
    assert_eq!(plan.calls_per_run(), 3);
    let mut session = plan.session().unwrap();
    assert_eq!(
        session.run(0),
        Err(InstanceError::Mechanism(PortRunError::Operation(
            "join failed"
        )))
    );
    let (output, trace) = session.run_recorded(5).unwrap();
    assert_eq!(&*output, "5:0/5");
    assert_eq!(
        trace
            .value(trace.output_source())
            .unwrap()
            .downcast_ref::<String>(),
        Some(output.as_ref())
    );
    let nerva::framework::mechanism::TraceEvent::Call { previous_state, .. } = &trace.events()[1]
    else {
        panic!("branch call missing from trace");
    };
    assert_eq!(previous_state.downcast_ref::<u32>(), Some(&0));
    assert_eq!(&*session.run(6).unwrap(), "6:1/6");
    assert_eq!(&*plan.session().unwrap().run(7).unwrap(), "7:0/7");
    let mut fork = session.fork();
    assert_eq!(&*fork.run(9).unwrap(), "9:2/9");
    assert!(fork.run(0).is_err());
    assert_eq!(&*session.run(8).unwrap(), "8:2/8");
    session.reset().unwrap();
    assert_eq!(&*fork.run(9).unwrap(), "9:3/9");
    assert_eq!(&*session.run(8).unwrap(), "8:0/8");
}

#[test]
fn compiler_rejects_mismatched_composition_edges() {
    let mut registry = PortRegistry::default();
    registry.register("text".into(), ToText).unwrap();
    registry
        .register_predicate("positive".into(), |input: &u32| Ok(*input > 0))
        .unwrap();
    registry
        .register_join("combine".into(), |_: &String, _: &u32| Ok(()))
        .unwrap();
    let mode = ExecutionMode::TokenInference;
    for (spec, location) in [
        (PlanSpec::Sequence(vec![call("text"), call("text")]), "text"),
        (
            PlanSpec::Repeat {
                count: NonZeroUsize::new(2).unwrap(),
                body: Box::new(call("text")),
            },
            "repeat feedback",
        ),
        (
            PlanSpec::Branch {
                predicate: "positive".into(),
                when_true: Box::new(call("text")),
                when_false: Box::new(PlanSpec::Sequence(vec![])),
            },
            "conditional output",
        ),
        (
            PlanSpec::Parallel {
                branches: vec![PlanSpec::Sequence(vec![]), call("text")],
                join: "combine".into(),
            },
            "combine",
        ),
    ] {
        assert!(matches!(
            registry.compile::<u32, String>(&spec, mode, 4),
            Err(PlanError::PortMismatch { location: actual, .. }) if actual == location
        ));
    }
    assert!(matches!(
        registry.compile::<u32, ()>(
            &PlanSpec::Parallel {
                branches: vec![call("text")],
                join: "combine".into()
            },
            mode,
            2
        ),
        Err(PlanError::JoinArity {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        registry.compile::<u32, u32>(&call("text"), mode, 1),
        Err(PlanError::PortMismatch { location, .. }) if location == "plan output"
    ));
}

#[cfg(feature = "tensor")]
#[test]
fn existing_slice_mechanism_runs_over_an_owned_port() {
    use nerva::compute::tensor::normalization::Normalization;
    use nerva::framework::mechanism::AffineNormalization;

    let scale = [1.0, 1.0];
    let input = vec![3.0, 4.0];
    let expected = Normalization::RmsNorm
        .forward(&input, &scale, None, 1e-5)
        .unwrap();
    let mut registry = PortRegistry::default();
    registry
        .register_borrowed::<Vec<f32>, _>(
            "rms".into(),
            AffineNormalization {
                kind: Normalization::RmsNorm,
                scale: &scale,
                bias: None,
                epsilon: 1e-5,
            },
        )
        .unwrap();
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&call("rms"), ExecutionMode::TokenInference, 1)
        .unwrap();
    assert_eq!(*plan.session().unwrap().run(input).unwrap(), expected);
}
