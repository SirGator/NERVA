use nerva::framework::mechanism::{
    ElementwiseFusion, ExecutionMode, FusionError, PlanSpec, PortCotangent, PortRegistry,
};
use std::collections::BTreeMap;

#[test]
fn both_fusions_match_centered_differences() {
    for fusion in [
        ElementwiseFusion::Residual { scale: -0.5 },
        ElementwiseFusion::Product,
    ] {
        let left = [1.5, -0.5];
        let right = [-1.25, 2.0];
        let output_seed = [0.75, -0.25];
        let gradients = fusion.backward(&left, &right, &output_seed).unwrap();
        let objective = |inputs: [[f32; 2]; 2]| -> f32 {
            fusion
                .forward(&inputs[0], &inputs[1])
                .unwrap()
                .into_iter()
                .zip(output_seed)
                .map(|(value, seed)| value * seed)
                .sum()
        };
        let delta = 0.001;
        for branch in 0..2 {
            for coordinate in 0..2 {
                let mut plus = [left, right];
                let mut minus = plus;
                plus[branch][coordinate] += delta;
                minus[branch][coordinate] -= delta;
                let numeric = (objective(plus) - objective(minus)) / (2.0 * delta);
                assert!((numeric - gradients[branch][coordinate]).abs() < 0.0002);
            }
        }
        assert_eq!(fusion.backward(&left, &right, &[]), Err(FusionError::Shape));
        assert_eq!(
            fusion.forward(&[f32::NAN], &[1.0]),
            Err(FusionError::NonFinite)
        );
    }
    assert_eq!(
        ElementwiseFusion::Product.forward(&[f32::MAX], &[2.0]),
        Err(FusionError::NonFinite)
    );
}

#[test]
fn fusions_compose_and_sum_gradients_at_shared_ports() {
    let mut registry = PortRegistry::default();
    ElementwiseFusion::Residual { scale: 0.5 }
        .register(&mut registry, "residual".into())
        .unwrap();
    ElementwiseFusion::Product
        .register(&mut registry, "product".into())
        .unwrap();
    let fork = |join: &str| PlanSpec::Parallel {
        branches: vec![PlanSpec::Sequence(vec![]), PlanSpec::Sequence(vec![])],
        join: join.into(),
    };
    let spec = PlanSpec::Sequence(vec![fork("residual"), fork("product")]);
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let (output, recording) = plan
        .session()
        .unwrap()
        .run_for_backward(vec![2.0, -4.0])
        .unwrap();
    assert_eq!(*output, [9.0, 36.0]);
    let gradients = recording
        .backward(
            Some(PortCotangent::new(vec![1.0_f32, 1.0])),
            BTreeMap::new(),
        )
        .unwrap();
    assert_eq!(
        gradients.input.unwrap().get::<Vec<f32>>().unwrap(),
        &[9.0, -18.0]
    );
}
