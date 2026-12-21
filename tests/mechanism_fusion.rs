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

#[test]
fn rms_gate_matches_centered_differences_for_inputs_and_parameters() {
    use nerva::framework::mechanism::RmsGate;

    let center = 0.8;
    let width = 0.5;
    let inputs = [[0.4_f32, -1.2], [1.25, -0.75], [-0.5, 1.5]];
    let seed = [0.3, -0.8];
    let gate = RmsGate::new(center, width).unwrap();
    let gradients = gate
        .backward(&inputs[0], &inputs[1], &inputs[2], &seed)
        .unwrap();
    let objective = |center, width, rows: [[f32; 2]; 3]| -> f32 {
        RmsGate::new(center, width)
            .unwrap()
            .forward(&rows[0], &rows[1], &rows[2])
            .unwrap()
            .iter()
            .zip(seed)
            .map(|(value, seed)| value * seed)
            .sum()
    };
    let delta = 0.001;
    for (branch, analytic) in [gradients.signal, gradients.low, gradients.high]
        .iter()
        .enumerate()
    {
        for (coordinate, derivative) in analytic.iter().enumerate() {
            let mut plus = inputs;
            let mut minus = inputs;
            plus[branch][coordinate] += delta;
            minus[branch][coordinate] -= delta;
            let numeric =
                (objective(center, width, plus) - objective(center, width, minus)) / (2.0 * delta);
            assert!((numeric - derivative).abs() < 0.0002);
        }
    }
    let center_numeric = (objective(center + delta, width, inputs)
        - objective(center - delta, width, inputs))
        / (2.0 * delta);
    let width_numeric = (objective(center, width + delta, inputs)
        - objective(center, width - delta, inputs))
        / (2.0 * delta);
    assert!((gradients.center - center_numeric).abs() < 0.0002);
    assert!((gradients.width - width_numeric).abs() < 0.0002);
    assert_eq!(
        gate.backward(&[0.0, 0.0], &inputs[1], &inputs[2], &seed)
            .unwrap()
            .signal,
        [0.0, 0.0]
    );
    assert_eq!(
        gate.forward(&[], &inputs[1], &inputs[2]),
        Err(FusionError::Shape)
    );
    assert_eq!(RmsGate::new(0.5, 0.0), Err(FusionError::InvalidGate));
}

#[test]
fn rms_gate_routes_cotangents_back_through_both_fork_arms() {
    use nerva::framework::mechanism::{GateBranches, RmsGate};

    let mut registry = PortRegistry::<FusionError>::default();
    let gate = RmsGate::new(0.5, 0.4).unwrap();
    gate.register(&mut registry, "gate".into()).unwrap();
    GateBranches::register_join(&mut registry, "pair".into()).unwrap();
    ElementwiseFusion::Product
        .register(&mut registry, "square".into())
        .unwrap();
    let identity = || PlanSpec::Sequence(vec![]);
    let square = PlanSpec::Parallel {
        branches: vec![identity(), identity()],
        join: "square".into(),
    };
    let pair = PlanSpec::Parallel {
        branches: vec![identity(), square],
        join: "pair".into(),
    };
    let spec = PlanSpec::Parallel {
        branches: vec![identity(), pair],
        join: "gate".into(),
    };
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::Research, 3)
        .unwrap();
    let input = vec![0.4, -0.8];
    let (_, recording) = plan
        .session()
        .unwrap()
        .run_for_backward(input.clone())
        .unwrap();
    let gradients = recording
        .backward(Some(PortCotangent::new(vec![1.0_f32; 2])), BTreeMap::new())
        .unwrap();
    let analytic = gradients.input.unwrap();
    let evaluate = |row| {
        plan.session()
            .unwrap()
            .run(row)
            .unwrap()
            .iter()
            .sum::<f32>()
    };
    let delta = 0.001;
    for (index, derivative) in analytic.get::<Vec<f32>>().unwrap().iter().enumerate() {
        let mut plus = input.clone();
        let mut minus = input.clone();
        plus[index] += delta;
        minus[index] -= delta;
        let numeric = (evaluate(plus) - evaluate(minus)) / (2.0 * delta);
        assert!((numeric - derivative).abs() < 0.0002);
    }
}
