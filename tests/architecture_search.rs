use nerva::{
    experiment::architecture_search::{
        ArchitectureSpace, Objectives, SearchError, pareto_frontier,
    },
    framework::mechanism::PlanSpec,
};
use std::collections::BTreeMap;

fn call(name: &str) -> PlanSpec {
    PlanSpec::Call(name.into())
}

#[test]
fn candidates_substitute_repeated_sites_consistently_in_stable_order() {
    let identity = PlanSpec::Sequence(vec![]);
    let space = ArchitectureSpace {
        template: PlanSpec::Sequence(vec![call("second"), call("first"), call("first")]),
        choices: BTreeMap::from([
            ("second".into(), vec![call("fixed"), identity.clone()]),
            ("first".into(), vec![call("mechanism"), identity.clone()]),
        ]),
    };
    assert_eq!(space.candidates(3), Err(SearchError::CandidateLimit));
    let candidates = space.candidates(4).unwrap();
    assert_eq!(candidates, space.candidates(4).unwrap());
    assert_eq!(
        candidates[1].choices,
        BTreeMap::from([("first".into(), 0), ("second".into(), 1)])
    );
    assert_eq!(
        candidates[1].plan.specification(),
        &PlanSpec::Sequence(vec![identity, call("mechanism"), call("mechanism")])
    );
}

#[test]
fn pareto_frontier_keeps_ties_and_tradeoffs_and_checks_losses() {
    let largest = u128::MAX;
    let points = [
        Objectives {
            validation_loss: 0.3,
            resources: [largest, 10],
        },
        Objectives {
            validation_loss: 0.2,
            resources: [largest, 11],
        },
        Objectives {
            validation_loss: 0.2,
            resources: [largest - 1, 11],
        },
        Objectives {
            validation_loss: 0.3,
            resources: [largest, 10],
        },
        Objectives {
            validation_loss: 0.4,
            resources: [largest, 11],
        },
    ];
    assert_eq!(pareto_frontier(&points).unwrap(), [0, 2, 3]);
    assert!(matches!(
        pareto_frontier(&[Objectives {
            validation_loss: f64::NAN,
            resources: [1]
        }]),
        Err(SearchError::InvalidLoss { candidate: 0 })
    ));
}

#[test]
fn scalar_stability_interval_matches_exact_multiplier_and_excludes_boundaries() {
    use nerva::experiment::architecture_search::scalar_stable_inhibition;
    use std::num::NonZeroU32;

    for raw_scale in [1, 2, 8, 16] {
        let scale = NonZeroU32::new(raw_scale).unwrap();
        for excitation in -20..=20 {
            let domain = -40..=40;
            let filtered = scalar_stable_inhibition(excitation, scale, domain.clone());
            let exact = domain.filter(|&inhibition| {
                (i64::from(raw_scale) + excitation - inhibition).abs() < i64::from(raw_scale)
            });
            assert!(filtered.into_iter().flatten().eq(exact));
        }
    }
    assert!(scalar_stable_inhibition(i64::MAX, NonZeroU32::MIN, i64::MIN..=i64::MAX).is_none());
    assert_eq!(
        scalar_stable_inhibition(i64::MIN, NonZeroU32::MIN, i64::MIN..=i64::MAX),
        Some(i64::MIN + 1..=i64::MIN + 1)
    );
}

#[test]
fn interval_certificate_bounds_every_corner_and_preserves_inconclusive_cases() {
    use nerva::experiment::architecture_search::{
        IntervalContraction, interval_matrix_contraction,
    };
    use std::{num::NonZeroU32, ops::RangeInclusive};

    let scale = NonZeroU32::new(8).unwrap();
    let bounds = [[2..=4, -2..=1], [-1..=0, 3..=4]];
    assert_eq!(
        interval_matrix_contraction(&bounds, scale),
        IntervalContraction::Certified { factor_ticks: 6 },
    );
    let mut state = [1.0_f64, -1.0];
    for step in 0..32_u32 {
        // Cycle through every endpoint combination, changing matrices in place.
        let coefficients: [[f64; 2]; 2] = std::array::from_fn(|i| {
            std::array::from_fn(|j| {
                let interval = &bounds[i][j];
                let tick = if step & (1 << (i * 2 + j)) == 0 {
                    *interval.start()
                } else {
                    *interval.end()
                };
                tick as f64 / f64::from(scale.get())
            })
        });
        state = coefficients.map(|row| row[0] * state[0] + row[1] * state[1]);
        assert!(state.into_iter().all(|value| value.abs() <= 0.75_f64.powi(step as i32 + 1)));
    }
    // This matrix squares to zero even though the row bound is two.
    let nilpotent = [[8..=8, 8..=8], [-8..=-8, -8..=-8]];
    assert_eq!(interval_matrix_contraction(&nilpotent, scale), IntervalContraction::Inconclusive);
    assert_eq!(
        interval_matrix_contraction(&[[RangeInclusive::new(2, 1)]], scale),
        IntervalContraction::InvalidInterval,
    );
    assert_eq!(
        interval_matrix_contraction(&[[i64::MIN..=0]], scale),
        IntervalContraction::Inconclusive,
    );
}
