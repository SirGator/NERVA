use nerva::framework::mechanism::{
    CompressionError, ExecutionMode, Mechanism, PlanSpec, PortCotangent, PortRegistry,
    ScatterSelected, TopK,
};
use std::{collections::BTreeMap, num::NonZeroUsize};

#[test]
fn top_k_preserves_signed_values_and_breaks_ties_by_position() {
    let select = TopK(NonZeroUsize::new(2).unwrap());
    let (row, ()) = select.transition(&[-5.0, 5.0, 5.0, 1.0], &()).unwrap();
    assert_eq!(row.original_width(), 4);
    assert_eq!(row.entries(), &[(0, -5.0), (1, 5.0)]);
    assert_eq!(
        ScatterSelected.transition(&row, &()).unwrap().0,
        [-5.0, 5.0, 0.0, 0.0]
    );
    assert_eq!(
        select.transition(&[f32::INFINITY], &()),
        Err(CompressionError::NonFinite)
    );
    assert_eq!(select.backward(&row, &[]), Err(CompressionError::Shape));
    assert_eq!(
        select.transition(&[-1.0], &()).unwrap().0.entries(),
        &[(0, -1.0)]
    );
    assert!(select.transition(&[], &()).unwrap().0.entries().is_empty());
}

#[test]
fn composed_top_k_pullback_matches_differences_away_from_ties() {
    let mut registry = PortRegistry::default();
    TopK(NonZeroUsize::new(2).unwrap())
        .register(&mut registry, "select".into())
        .unwrap();
    ScatterSelected
        .register(&mut registry, "scatter".into())
        .unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("select".into()),
        PlanSpec::Call("scatter".into()),
    ]);
    let plan = registry
        .compile::<Vec<f32>, Vec<f32>>(&spec, ExecutionMode::TokenInference, 2)
        .unwrap();
    let values = vec![-4.0, 0.5, 2.0];
    let seed = vec![1.0_f32, 3.0, -2.0];
    let (output, trace) = plan
        .session()
        .unwrap()
        .run_for_backward(values.clone())
        .unwrap();
    assert_eq!(*output, [-4.0, 0.0, 2.0]);
    let result = trace
        .backward(Some(PortCotangent::new(seed.clone())), BTreeMap::new())
        .unwrap();
    let input = result.input.unwrap();
    let gradient = input.get::<Vec<f32>>().unwrap();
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
    for (index, &analytic) in gradient.iter().enumerate() {
        let mut plus = values.clone();
        let mut minus = values.clone();
        plus[index] += 0.004;
        minus[index] -= 0.004;
        let numeric = (objective(plus) - objective(minus)) / 0.008;
        assert!((numeric - analytic).abs() < 0.0002);
    }
}
