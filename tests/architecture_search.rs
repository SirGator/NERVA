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
