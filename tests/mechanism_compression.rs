use nerva::framework::mechanism::{
    BlockMean, BlockReconstruct, CompressionError, ExecutionMode, Mechanism, PlanSpec,
    PortCotangent, PortRegistry,
};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[test]
fn compression_reconstructs_block_means_and_keeps_partial_tail() {
    let encoder = BlockMean(NonZeroUsize::new(2).unwrap());
    let (row, ()) = encoder.transition(&[2.0, 4.0, 1.0, 5.0, 8.0], &()).unwrap();
    assert_eq!(row.means(), &[3.0, 3.0, 8.0]);
    assert_eq!(row.original_width(), 5);
    let (expanded, ()) = BlockReconstruct.transition(&row, &()).unwrap();
    assert_eq!(expanded, [3.0, 3.0, 3.0, 3.0, 8.0]);
    assert_eq!(encoder.transition(&expanded, &()).unwrap().0, row);
    assert_eq!(encoder.backward(5, &[1.0]), Err(CompressionError::Shape));
    assert_eq!(
        BlockReconstruct.backward(&row, &[1.0]),
        Err(CompressionError::Shape)
    );
    assert_eq!(
        encoder.transition(&[f32::NAN], &()),
        Err(CompressionError::NonFinite)
    );
    let empty = encoder.transition(&[], &()).unwrap().0;
    assert!(
        BlockReconstruct
            .transition(&empty, &())
            .unwrap()
            .0
            .is_empty()
    );
}

#[test]
fn composed_reconstruction_gradients_match_numerical_differences() {
    let mut registry = PortRegistry::default();
    BlockMean(NonZeroUsize::new(2).unwrap())
        .register(&mut registry, "compress".into())
        .unwrap();
    BlockReconstruct
        .register(&mut registry, "decode".into())
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("compress".into()),
        PlanSpec::Call("decode".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let values = vec![2.0, 4.0, 8.0];
    let seed = vec![1.0_f32, 0.5, -0.5];
    let (_, recording) = plan
        .session()
        .unwrap()
        .run_for_backward(values.clone())
        .unwrap();
    let gradients = recording
        .backward(Some(PortCotangent::new(seed.clone())), BTreeMap::new())
        .unwrap();
    let gradient = gradients.input.unwrap();
    let actual = gradient.get::<Vec<f32>>().unwrap();
    let objective = |input| {
        plan.session()
            .unwrap()
            .run(input)
            .unwrap()
            .iter()
            .zip(&seed)
            .map(|(value, weight)| value * weight)
            .sum::<f32>()
    };
    for (index, &analytic) in actual.iter().enumerate() {
        let mut plus = values.clone();
        let mut minus = values.clone();
        plus[index] += 0.002;
        minus[index] -= 0.002;
        let numeric = (objective(plus) - objective(minus)) / 0.004;
        assert!((numeric - analytic).abs() < 0.0002);
    }
}
