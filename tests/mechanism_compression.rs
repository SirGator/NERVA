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

#[test]
fn affine_compression_reconstructs_trends_and_keeps_singletons() {
    use nerva::framework::mechanism::{BlockAffine, BlockAffineReconstruct};

    let encoder = BlockAffine(NonZeroUsize::new(4).unwrap());
    let signal = [1.0, 3.0, 5.0, 7.0, -2.0];
    let row = encoder.transition(&signal, &()).unwrap().0;
    assert_eq!(row.coefficients(), &[4.0, 3.0, -2.0]);
    assert_eq!(row.original_width(), 5);
    assert_eq!(encoder.encoded_width(5), 3);
    assert_eq!(
        BlockAffineReconstruct.transition(&row, &()).unwrap().0,
        signal
    );
    assert_eq!(encoder.backward(5, &[1.0]), Err(CompressionError::Shape));
    assert_eq!(
        BlockAffineReconstruct.backward(&row, &[1.0]),
        Err(CompressionError::Shape)
    );
    assert_eq!(
        encoder.transition(&[f32::NAN], &()),
        Err(CompressionError::NonFinite)
    );

    let a = [1.0, -1.0, 1.0, -1.0];
    let b = [-1.0, 1.0, -1.0, 1.0];
    let mean = BlockMean(NonZeroUsize::new(2).unwrap());
    assert_eq!(
        mean.transition(&a, &()).unwrap().0,
        mean.transition(&b, &()).unwrap().0
    );
    let affine_a = encoder.transition(&a, &()).unwrap().0;
    let affine_b = encoder.transition(&b, &()).unwrap().0;
    assert_eq!(
        affine_a.coefficients().len(),
        mean.transition(&a, &()).unwrap().0.means().len()
    );
    assert_ne!(affine_a, affine_b);

    // Equal output widths preserve different directions.
    let a = [1.0, 0.0, -3.0, 2.0];
    let b = [0.0; 4];
    assert_eq!(
        encoder.transition(&a, &()).unwrap().0,
        encoder.transition(&b, &()).unwrap().0
    );
    assert_ne!(
        mean.transition(&a, &()).unwrap().0,
        mean.transition(&b, &()).unwrap().0
    );
}

#[test]
fn affine_codec_pullback_matches_centered_differences_in_a_plan() {
    use nerva::framework::mechanism::{BlockAffine, BlockAffineReconstruct};

    let mut registry = PortRegistry::default();
    BlockAffine(NonZeroUsize::new(4).unwrap())
        .register(&mut registry, "fit".into())
        .unwrap();
    BlockAffineReconstruct
        .register(&mut registry, "reconstruct".into())
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("fit".into()),
        PlanSpec::Call("reconstruct".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let row = vec![2.0, 4.0, -3.0, 8.0, 1.5, 0.5];
    let seed = vec![1.0_f32, 0.5, -0.5, 0.3, 0.2, -0.7];
    let (_, recording) = plan
        .session()
        .unwrap()
        .run_for_backward(row.clone())
        .unwrap();
    let gradients = recording
        .backward(Some(PortCotangent::new(seed.clone())), BTreeMap::new())
        .unwrap();
    let input = gradients.input.unwrap();
    let analytic = input.get::<Vec<f32>>().unwrap();
    let score = |input| {
        plan.session()
            .unwrap()
            .run(input)
            .unwrap()
            .iter()
            .zip(&seed)
            .map(|(&value, &weight)| f64::from(value) * f64::from(weight))
            .sum::<f64>()
    };
    for (index, &analytic) in analytic.iter().enumerate() {
        let (mut plus, mut minus) = (row.clone(), row.clone());
        plus[index] += 0.002;
        minus[index] -= 0.002;
        let delta = f64::from(plus[index] - minus[index]);
        assert!(((score(plus) - score(minus)) / delta - f64::from(analytic)).abs() < 0.0002);
    }
}

#[test]
fn affine_residual_is_orthogonal_to_constant_and_linear_terms() {
    use nerva::framework::mechanism::{BlockAffine, BlockAffineReconstruct};

    let input = [2.0_f32, 4.0, -3.0, 8.0];
    let encoder = BlockAffine(NonZeroUsize::new(input.len()).unwrap());
    let encoded = encoder.transition(&input, &()).unwrap().0;
    let fitted = BlockAffineReconstruct.transition(&encoded, &()).unwrap().0;
    let axis = [-1.0, -1.0 / 3.0, 1.0 / 3.0, 1.0];
    let residual: Vec<_> = input
        .iter()
        .zip(&fitted)
        .map(|(&actual, &fit)| f64::from(actual) - f64::from(fit))
        .collect();
    assert!(residual.iter().sum::<f64>().abs() < 1e-6);
    assert!(
        residual
            .iter()
            .zip(axis)
            .map(|(&error, x)| error * x)
            .sum::<f64>()
            .abs()
            < 1e-6
    );

    let candidate = axis.map(|x| 4.0 - 2.0 * x);
    let loss = input
        .iter()
        .zip(candidate)
        .map(|(&value, estimate)| (f64::from(value) - estimate).powi(2))
        .sum::<f64>();
    let fit_loss = residual.iter().map(|error| error.powi(2)).sum::<f64>();
    let fit_difference = fitted
        .iter()
        .zip(candidate)
        .map(|(&value, estimate)| (f64::from(value) - estimate).powi(2))
        .sum::<f64>();
    assert!((loss - fit_loss - fit_difference).abs() < 1e-5);
}
