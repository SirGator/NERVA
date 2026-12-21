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
    assert!(first.step(&[1.0]).is_err());
}
