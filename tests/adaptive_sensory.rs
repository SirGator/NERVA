#![cfg(feature = "development")]

use nerva::{
    core::{NeuronId, Polarity, SynapseId},
    development::{
        AdaptiveSensoryTissue, SensoryEvidence, SensoryPool, SensoryRules, SensorySource,
    },
    math::Position3D,
};

fn pos(x: f32) -> Position3D {
    Position3D::new(x, 0.0, 0.0)
}

fn projection(protection: u16) -> AdaptiveSensoryTissue {
    AdaptiveSensoryTissue::nearest(
        (0..5).map(|i| pos(i as f32)).collect(),
        vec![(pos(0.), Polarity::Excitatory)],
        5,
        0,
        SensoryRules {
            receptor_inputs: 3,
            lateral_inputs: 0,
            homeostasis: false,
            stdp: false,
            protection,
            ..SensoryRules::default()
        },
    )
    .unwrap()
}

#[test]
fn same_anatomy_experience_changes_field_and_unseen_response() {
    let a = 0x5555_5555_5555_5555;
    let mut left = projection(8);
    let mut right = left.clone();
    let novel = [0, 1, 0, 1, 0];
    assert_eq!(left.respond(&novel, None).unwrap(), [0]);
    for (tissue, lesson, new_source) in [
        (&mut left, [0, a, a, a, 0], 3),
        (&mut right, [0, a, a, 0, a], 4),
    ] {
        let (activity, turnover) = tissue.develop(&lesson, None).unwrap();
        assert_eq!(activity, [a]);
        assert_eq!(turnover.receptors, 1);
        assert_eq!(
            tissue.incoming().next().unwrap()[0].source,
            SensorySource::Receptor(new_source)
        );
    }
    let saved = left.clone();
    assert_eq!(left.respond(&novel, None).unwrap(), [1]);
    assert_eq!(right.respond(&novel, None).unwrap(), [0]);
    assert_eq!(left, saved);
    // A formerly unused receptor can displace the acquired input.
    for _ in 0..3 {
        left.develop(&[a, a, a, 0, 0], None).unwrap();
    }
    assert_eq!(
        left.incoming().next().unwrap()[0].source,
        SensorySource::Receptor(0)
    );
}

#[test]
fn bounded_protection_delays_replacement_but_never_locks_a_slot() {
    let a = 0x5555_5555_5555_5555;
    let mut slow = projection(1000);
    let mut fast = projection(0);
    for tissue in [&mut slow, &mut fast] {
        for _ in 0..9 {
            tissue.develop(&[a, a, a, 0, 0], None).unwrap();
        }
        assert_eq!(tissue.incoming().next().unwrap()[0].support, 8);
    }
    let changed = [0, a, a, a, 0];
    assert_eq!(slow.develop(&changed, None).unwrap().1.receptors, 0);
    assert_eq!(fast.develop(&changed, None).unwrap().1.receptors, 1);
    for _ in 0..9 {
        slow.develop(&changed, None).unwrap();
    }
    assert_eq!(
        slow.incoming().next().unwrap()[0].source,
        SensorySource::Receptor(3)
    );
}

fn pair(sign: Polarity) -> AdaptiveSensoryTissue {
    AdaptiveSensoryTissue::new(
        vec![pos(0.0); 4],
        vec![(pos(0.), sign), (pos(0.), Polarity::Excitatory)],
        vec![
            SensoryPool {
                receptors: vec![0, 1],
                cells: vec![1],
            },
            SensoryPool {
                receptors: vec![2, 3],
                cells: vec![0],
            },
        ],
        SensoryRules {
            receptor_inputs: 2,
            lateral_inputs: 1,
            ..SensoryRules::default()
        },
    )
    .unwrap()
}

#[test]
fn native_inhibition_feedback_and_delay_are_effective() {
    let mut t = pair(Polarity::Inhibitory);
    let x = [1, 1, 2, 2];
    assert_eq!(t.respond(&x, None).unwrap(), [1, 0]);
    assert_eq!(t.respond(&x, Some(&[0, 2])).unwrap(), [1, 2]);
    assert_eq!(
        pair(Polarity::Excitatory).respond(&x, None).unwrap(),
        [1, 2]
    );
    let a = 0x0101_0101_0101_0101;
    let (observed, changes) = t.develop(&[a, a, a << 2, a << 2], None).unwrap();
    assert_eq!(observed, [a, a << 2]);
    assert_eq!(changes.retimed, 1);
    assert!(changes.weights > 0);
    let net = t.network();
    assert_eq!(net.neuron_count(), 6);
    assert_eq!(net.synapse_count(), 6);
    assert_eq!(
        net.neuron(NeuronId(4)).unwrap().polarity(),
        Polarity::Inhibitory
    );
    assert_eq!(net.synapse(SynapseId(5)).unwrap().delay_us(), 2000);
    assert_eq!(t.respond(&x, None).unwrap(), [1, 2]);
}

#[test]
fn homeostasis_is_local_and_silence_cannot_create_connections() {
    let mut t = pair(Polarity::Excitatory);
    let baseline: Vec<_> = t.incoming().map(|r| r.to_vec()).collect();
    for _ in 0..20 {
        t.develop(&[0; 4], None).unwrap();
    }
    assert_eq!(t.thresholds(), [0.75; 2]);
    assert!(t.incoming().eq(baseline.iter().map(Vec::as_slice)));
    assert_eq!(t.respond(&[1, 0, 0, 0], None).unwrap(), [1, 0]);
    t.develop(&[u64::MAX, u64::MAX, 0, 0], None).unwrap();
    assert!(t.thresholds()[0] > 0.75);
    assert_eq!(t.thresholds()[1], 0.75);
}

#[test]
fn costs_share_a_reference_and_strict_ties_stay_put() {
    let a = SensoryEvidence {
        coincidence: 64,
        distance: 500,
        redundancy: 0,
    };
    let b = SensoryEvidence {
        coincidence: 64,
        distance: 100,
        redundancy: 64,
    };
    let mut rules = SensoryRules {
        redundancy_percent: 50,
        ..SensoryRules::default()
    };
    assert!(a.wins(b, 0, &rules));
    assert!(!a.wins(b, 3, &rules));
    assert!(!a.wins(a, 0, &rules));
    rules.redundancy_percent = 0;
    assert!(!a.wins(b, 0, &rules));
    let zero = SensoryEvidence {
        coincidence: 0,
        distance: 0,
        redundancy: 0,
    };
    assert!(!zero.wins(
        SensoryEvidence {
            coincidence: -1,
            ..zero
        },
        0,
        &rules
    ));
}

#[test]
fn rejects_bad_anatomy_and_observations_atomically() {
    let rules = SensoryRules {
        receptor_inputs: 2,
        lateral_inputs: 0,
        ..SensoryRules::default()
    };
    let build = |r: Vec<usize>, c: Vec<usize>, p: f32| {
        AdaptiveSensoryTissue::new(
            vec![pos(0.0), pos(p)],
            vec![(pos(0.), Polarity::Excitatory)],
            vec![SensoryPool {
                receptors: r,
                cells: c,
            }],
            rules,
        )
    };
    for (r, c, p) in [
        (vec![1, 1], vec![], 1.),
        (vec![0], vec![], 1.),
        (vec![1, 2], vec![], 1.),
        (vec![0, 1], vec![0], 1.),
        (vec![0, 1], vec![], f32::NAN),
        (vec![0, 1], vec![], f32::MAX),
    ] {
        assert!(build(r, c, p).is_err());
    }
    let mut t = projection(8);
    let frozen = t.clone();
    assert!(t.develop(&[1], None).is_err());
    assert!(t.develop(&[1; 5], Some(&[])).is_err());
    assert_eq!(t, frozen);
}

#[test]
fn redundancy_can_select_a_distant_input_at_equal_coincidence() {
    // Two pairs of duplicate spike trains. Both the incumbent and the
    // candidate have 16 spikes, all within the target's 32 active samples.
    // The candidate overlaps each retained source on only eight samples.
    let x = 0xffff;
    let y = x << 16;
    let samples = [x, x, y, y, 0x00ff_00ff];
    let sites = vec![
        pos(0.),
        pos(0.1),
        pos(0.2),
        pos(0.3),
        Position3D::new(0., 3., 4.),
    ];
    for (redundancy_percent, expected) in [(0, 0), (25, 4)] {
        let rules = SensoryRules {
            lateral_inputs: 0,
            redundancy_percent,
            ..SensoryRules::default()
        };
        let mut t = AdaptiveSensoryTissue::nearest(
            sites.clone(),
            vec![(pos(0.), Polarity::Excitatory)],
            5,
            0,
            rules,
        )
        .unwrap();
        let (activity, delta) = t.develop(&samples, None).unwrap();
        assert_eq!(activity, [x | y]);
        assert_eq!(delta.receptors, usize::from(expected == 4));
        assert_eq!(
            t.incoming().next().unwrap()[0].source,
            SensorySource::Receptor(expected)
        );
    }
}
