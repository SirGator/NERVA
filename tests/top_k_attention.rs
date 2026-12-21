#![cfg(feature = "tensor")]

use nerva::compute::tensor::attention::{Attention, AttentionMask, TopKAttention};
use std::num::NonZeroUsize;

#[test]
fn selections_use_signed_biased_logits_and_keep_original_distances() {
    let query = [1.0];
    let keys = [0.8, -9.0, 0.4, 99.0];
    let values = [5.0, 50.0, -2.0, -99.0];
    let bias = [0.1, 0.0, 0.2];
    let mask = AttentionMask::Causal { query_offset: 2 };
    let run = |bias: &[f32]| {
        Attention::forward_top_k(
            &query,
            &keys,
            &values,
            1,
            1,
            TopKAttention {
                mask,
                relative_bias: bias,
                keys: NonZeroUsize::new(2).unwrap(),
            },
        )
        .unwrap()
    };
    let top = run(&bias);
    let expected =
        Attention::forward(&query, &[1.0, 0.5], &[5.0, -2.0], 1, 1, AttentionMask::Full).unwrap();
    assert_eq!(top.output(), expected.output());
    let (gradients, db) = top.backward_with_relative_bias(&[1.0]).unwrap();
    assert_eq!(gradients.key[1], 0.0);
    assert_eq!(gradients.key[3], 0.0);
    assert_eq!(gradients.value[1], 0.0);
    assert_eq!(gradients.value[3], 0.0);
    assert_eq!(db[1], 0.0);
    for (index, &analytic) in db.iter().enumerate() {
        let mut plus = bias;
        let mut minus = bias;
        plus[index] += 0.001;
        minus[index] -= 0.001;
        let numeric = (run(&plus).output()[0] - run(&minus).output()[0]) / 0.002;
        assert!((numeric - analytic).abs() < 0.0002);
    }
}

#[test]
fn full_selection_matches_dense_and_ties_choose_earliest_visible_key() {
    let query = [1.0, 1.0];
    let key = [100.0, 2.0, 2.0, 9.0];
    let value = [4.0, 8.0, 16.0, 32.0];
    let mask = AttentionMask::SlidingCausal {
        query_offset: 2,
        window: NonZeroUsize::new(2).unwrap(),
    };
    let bias = [0.0, 0.0];
    let dense =
        Attention::forward_with_score_bias(&query, &key, &value, 1, 1, mask, &bias).unwrap();
    let run = |keys| {
        Attention::forward_top_k(
            &query,
            &key,
            &value,
            1,
            1,
            TopKAttention {
                mask,
                keys,
                relative_bias: &bias,
            },
        )
        .unwrap()
    };
    let full = run(NonZeroUsize::new(4).unwrap());
    assert_eq!(full.output(), dense.output());
    assert_eq!(
        full.backward_with_relative_bias(&[1.0, -1.0]),
        dense.backward_with_relative_bias(&[1.0, -1.0])
    );
    let selected = run(NonZeroUsize::MIN);
    assert_eq!(selected.output(), &[8.0, 32.0]);
    assert_eq!(
        selected.backward(&[1.0, -1.0]).unwrap().value,
        [0.0, 1.0, 0.0, -1.0]
    );
}

#[test]
fn streaming_top_k_matches_tape_for_every_window_split() {
    use nerva::compute::tensor::attention::AttentionRow;

    let query = [0.2, -0.5];
    let keys = [0.1, 0.6, -0.2, 0.4, 0.9, 0.8];
    let values = [5.0, -2.0, 3.0, 4.0, -5.0, 10.0];
    let bias = [0.4, -0.1, 0.2];
    let mut row = AttentionRow::default();
    for count in 1..=4 {
        let k = NonZeroUsize::new(count).unwrap();
        let tape = Attention::forward_top_k(
            &query,
            &keys,
            &values,
            2,
            2,
            TopKAttention {
                keys: k,
                mask: AttentionMask::Causal { query_offset: 2 },
                relative_bias: &bias,
            },
        )
        .unwrap();
        for split in 0..=3 {
            let (left_keys, right_keys) = keys.split_at(split * 2);
            let (left_values, right_values) = values.split_at(split * 2);
            let output = row
                .forward_top_k(
                    &query,
                    [left_keys, right_keys],
                    [left_values, right_values],
                    2,
                    &bias,
                    k,
                )
                .unwrap();
            assert_eq!(output, tape.output());
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_ring_sparse_selection_matches_cpu_through_growth_and_wrap() {
    use nerva::compute::{
        CudaCompute,
        tensor::attention::{AttentionRow, DiscardedMassBudget, KeyValueWindow},
    };

    let gpu = CudaCompute::new(0).expect("CUDA device for Top-1 comparison");
    for capacity in [7, 33, 129, 512, 513] {
        let bias = [0.2, -0.3, 0.0];
        let mut device = gpu.attention_window(capacity, 3, 2, &bias).unwrap();
        let mut host = KeyValueWindow::new(NonZeroUsize::new(capacity).unwrap(), 3, 2).unwrap();
        let mut scratch = AttentionRow::default();
        assert!(device.attend_top_one(&[1.0; 3]).is_err());
        for pos in 0..(2 * capacity + 3) {
            let key = [pos as f32 * 0.01, (pos % 17) as f32, -0.5];
            let value = [pos as f32, -(pos as f32)];
            let query = [0.25, 1.0, -0.5];
            device.push(&key, &value).unwrap();
            host.push(&key, &value).unwrap();
            let segments = host.segments();
            let expected = scratch
                .forward_top_k(
                    &query,
                    segments.keys,
                    segments.values,
                    2,
                    &bias,
                    NonZeroUsize::MIN,
                )
                .unwrap();
            assert_eq!(device.attend_top_one(&query).unwrap(), expected);
        }
        let query = [0.25, 1.0, -0.5];
        let segments = host.segments();
        for count in [1, 2, 4, 16, 32, capacity] {
            let keys = NonZeroUsize::new(count).unwrap();
            let expected = scratch
                .forward_top_k(&query, segments.keys, segments.values, 2, &bias, keys)
                .unwrap();
            let actual = device.attend_top_k(&query, keys).unwrap();
            for (cpu, cuda) in expected.iter().zip(actual) {
                assert!((cpu - cuda).abs() < 1e-5, "capacity {capacity}, k {count}");
            }
        }
        if capacity > 33 {
            assert!(
                device
                    .attend_top_k(&query, NonZeroUsize::new(33).unwrap())
                    .is_err()
            );
        }
        for limit in [0.0, 0.00001, 0.28, 0.81, 1.0] {
            let budget = DiscardedMassBudget::new(limit).unwrap();
            let result = device.attend_with_mass_budget(&query, budget);
            if capacity > 512 && limit != 0.0 && limit != 1.0 {
                assert!(result.is_err());
                continue;
            }
            let expected = scratch
                .forward_with_mass_budget(&query, segments.keys, segments.values, 2, &bias, budget)
                .unwrap();
            for (cpu, cuda) in expected.iter().zip(result.unwrap()) {
                assert!(
                    (cpu - cuda).abs() < 1e-5,
                    "capacity {capacity}, budget {limit}"
                );
            }
        }
        let mut tie = gpu.attention_window(capacity, 1, 1, &[]).unwrap();
        for pos in 0..(capacity + 2) {
            tie.push(&[1.0], &[pos as f32]).unwrap();
        }
        assert_eq!(tie.attend_top_one(&[1.0]).unwrap(), &[2.0]);
        assert_eq!(
            tie.attend_top_k(&[1.0], NonZeroUsize::new(4).unwrap())
                .unwrap(),
            &[3.5]
        );
        if capacity <= 512 {
            let result = tie
                .attend_with_mass_budget(&[1.0], DiscardedMassBudget::new(0.5).unwrap())
                .unwrap();
            let kept = capacity.div_ceil(2);
            assert_eq!(result, &[2.0 + (kept - 1) as f32 / 2.0]);
        }
        if capacity > 16 {
            assert_eq!(
                tie.attend_top_k(&[1.0], NonZeroUsize::new(16).unwrap())
                    .unwrap(),
                &[9.5]
            );
        }
    }
}

#[test]
fn top_k_gradients_match_finite_differences_away_from_selection_boundary() {
    // One query, four keys and values of width two, then four bias bins.
    let parameters = [
        1.0, -0.5, 1.5, 0.1, -2.0, 0.0, 0.4, -0.3, -0.9, 0.8, 0.5, -0.6, 0.8, 0.1, -0.7, 0.2, 0.1,
        -0.2, -0.1, 0.2, 0.0, 0.15,
    ];
    fn run(p: &[f32]) -> Attention<'_> {
        Attention::forward_top_k(
            &p[..2],
            &p[2..10],
            &p[10..18],
            2,
            2,
            TopKAttention {
                mask: AttentionMask::Causal { query_offset: 3 },
                keys: NonZeroUsize::new(2).unwrap(),
                relative_bias: &p[18..],
            },
        )
        .unwrap()
    }
    let seed = [0.6, -0.4];
    let loss = |p: &[f32]| {
        run(p)
            .output()
            .iter()
            .zip(seed)
            .map(|(y, d)| y * d)
            .sum::<f32>()
    };
    let (analytic, bias) = run(&parameters).backward_with_relative_bias(&seed).unwrap();
    let derivatives = analytic
        .query
        .into_iter()
        .chain(analytic.key)
        .chain(analytic.value)
        .chain(bias);
    for (index, derivative) in derivatives.enumerate() {
        let step = 0.001;
        let mut plus = parameters;
        let mut minus = parameters;
        plus[index] += step;
        minus[index] -= step;
        let numeric = (loss(&plus) - loss(&minus)) / (plus[index] - minus[index]);
        assert!(
            (numeric - derivative).abs() < 0.0002,
            "parameter {index}: {numeric} vs {derivative}"
        );
    }
}

#[test]
fn discarded_dense_mass_bounds_top_k_readout_error() {
    let query = [0.0, 0.0, 0.0];
    let key = [0.0, 0.0, 0.0];
    let values = [2.0, -2.0, -2.0];
    let mask = AttentionMask::Causal { query_offset: 0 };
    let dense = Attention::forward(&query, &key, &values, 1, 1, mask).unwrap();
    let sparse = |keys| {
        Attention::forward_top_k(
            &query,
            &key,
            &values,
            1,
            1,
            TopKAttention {
                mask,
                keys,
                relative_bias: &[],
            },
        )
        .unwrap()
    };
    let top_one = sparse(NonZeroUsize::MIN);
    assert!(top_one.top_k_discarded_mass(NonZeroUsize::MIN).is_none());
    let mass = dense.top_k_discarded_mass(NonZeroUsize::MIN).unwrap();
    assert_eq!(mass, [0.0, 0.5, 2.0 / 3.0]);
    for ((full, truncated), omitted) in dense.output().iter().zip(top_one.output()).zip(mass) {
        let error = f64::from(*full) - f64::from(*truncated);
        // Here the bound is attained: every omitted value is at the
        // opposite end of the interval from the selected value.
        assert!((error.abs() - 4.0 * omitted).abs() < 1e-6);
    }
    let top_two = NonZeroUsize::new(2).unwrap();
    assert_eq!(
        dense.top_k_discarded_mass(top_two).unwrap(),
        [0.0, 0.0, 1.0 / 3.0]
    );
    assert_eq!(
        dense
            .top_k_discarded_mass(NonZeroUsize::new(3).unwrap())
            .unwrap(),
        [0.0; 3]
    );
}

#[test]
fn mass_budget_selects_minimum_count_and_keeps_causal_ties() {
    use nerva::compute::tensor::attention::{AttentionRow, DiscardedMassBudget, MassAttention};

    for invalid in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
        assert!(DiscardedMassBudget::new(invalid).is_none());
    }
    let query = [0.0; 5];
    let key = [0.0; 5];
    let values = [1.0, 3.0, 5.0, 7.0, 9.0];
    let mask = AttentionMask::Causal { query_offset: 0 };
    let run = |budget| {
        Attention::forward_with_mass_budget(
            &query,
            &key,
            &values,
            1,
            1,
            MassAttention {
                mask,
                relative_bias: &[],
                budget,
            },
        )
        .unwrap()
    };
    let budget = DiscardedMassBudget::new(0.25).unwrap();
    let tape = run(budget);
    assert_eq!(
        tape.selected_key_counts().collect::<Vec<_>>(),
        [1, 2, 3, 3, 4]
    );
    assert_eq!(tape.output(), &[1.0, 2.0, 3.0, 3.0, 4.0]);
    assert_eq!(
        run(DiscardedMassBudget::new(0.0).unwrap()).output(),
        &[1.0, 2.0, 3.0, 4.0, 5.0]
    );
    assert_eq!(
        run(DiscardedMassBudget::new(1.0).unwrap()).output(),
        &[1.0; 5]
    );
    let seed = [0.0, 0.0, 0.0, 1.0, 0.0];
    assert_eq!(
        tape.backward(&seed).unwrap().value,
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0, 0.0, 0.0]
    );
    let mut row = AttentionRow::default();
    for end in 1..=key.len() {
        for split in 0..=end {
            let actual = row
                .forward_with_mass_budget(
                    &[0.0],
                    [&key[..split], &key[split..end]],
                    [&values[..split], &values[split..end]],
                    1,
                    &[],
                    budget,
                )
                .unwrap();
            assert_eq!(actual, &tape.output()[end - 1..end]);
        }
    }
}

#[test]
fn mass_budget_matches_ranked_top_k_for_concentrated_scores() {
    use nerva::compute::tensor::attention::{DiscardedMassBudget, MassAttention};

    let query = [1.0];
    let key = [-4.0, 2.0, 0.0, -6.0];
    let values = [100.0, 10.0, -10.0, -100.0];
    let mask = AttentionMask::Causal { query_offset: 3 };
    let bias = [0.0, 0.4, -0.1, 0.5];
    let dense =
        Attention::forward_with_score_bias(&query, &key, &values, 1, 1, mask, &bias).unwrap();
    for limit in [0.002, 0.01, 0.05, 0.2, 0.9] {
        let tape = Attention::forward_with_mass_budget(
            &query,
            &key,
            &values,
            1,
            1,
            MassAttention {
                mask,
                relative_bias: &bias,
                budget: DiscardedMassBudget::new(limit).unwrap(),
            },
        )
        .unwrap();
        let count = tape.selected_key_counts().next().unwrap();
        let keys = NonZeroUsize::new(count).unwrap();
        assert!(dense.top_k_discarded_mass(keys).unwrap()[0] <= limit);
        if let Some(smaller) = NonZeroUsize::new(count - 1) {
            assert!(dense.top_k_discarded_mass(smaller).unwrap()[0] > limit);
        }
        let fixed = Attention::forward_top_k(
            &query,
            &key,
            &values,
            1,
            1,
            TopKAttention {
                mask,
                relative_bias: &bias,
                keys,
            },
        )
        .unwrap();
        assert_eq!(tape.output(), fixed.output());
        assert_eq!(
            tape.backward_with_relative_bias(&[1.0]),
            fixed.backward_with_relative_bias(&[1.0])
        );
    }
}
