#![cfg(feature = "development")]

use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    core::{NeuronId, SimTime, Spike},
    development::{
        relay::RelayGain,
        retina::{Retina, RetinalProjection},
    },
};

#[test]
fn exact_replay_preserves_colour_sign_boundary_and_one_level_changes() {
    let a = [0u8, 255, 1, 200, 4, 0, 0, 0, 0, 0, 1, 0];
    let b = [255, 0, 1, 200, 4, 0, 0, 0, 0, 0, 0, 1];
    let mut device = Retina::new(2, 2, &a, SimTime(4)).unwrap();
    let mut replay = device.clone();
    let delta = device.expose(&b, SimTime(7)).unwrap();
    assert_eq!(delta, [(0, [255, -255, 0]), (3, [0, -1, 1])]);
    replay.replay(&delta, SimTime(7)).unwrap();
    assert_eq!(replay.rgb(), b);
    assert_eq!(replay.time(), SimTime(7));
    assert!(replay.expose(&b, SimTime(7)).is_err());
    assert!(
        replay
            .replay(&[(0, [-10, 0, 0]), (3, [-1, 0, 0])], SimTime(8))
            .is_err()
    );
    assert_eq!(replay.rgb(), b);
    assert_eq!(replay.time(), SimTime(7));
    assert!(device.expose(&b, SimTime(8)).unwrap().is_empty());
    assert!(Retina::new(usize::MAX, 2, &a, SimTime(3)).is_err());
}

#[test]
fn fields_overlap_without_row_wrap_or_an_external_threshold() {
    let mut p = RetinalProjection::new(4, 2, vec![NeuronId(0)], 7).unwrap();
    let a = (3, [255, 0, 0]);
    let b = (4, [255, 0, 0]);
    let c = (2, [255, 0, 0]);
    let edge = p.project(&[a, b], SimTime(1)).unwrap();
    assert_eq!(edge.len(), 4);
    assert!(edge.iter().all(|&(_, v)| v == 1.));
    let adjacent = p.project(&[c, a], SimTime(2)).unwrap();
    assert!(adjacent[0].1 < 1. && adjacent[1].1 == 1.);
    let small = p.project(&[(7, [1, -1, 1])], SimTime(3)).unwrap();
    assert_eq!(small.len(), 6);
    assert!(small.iter().all(|x| x.1 > 0.));
    assert!(p.project(&[a, a], SimTime(4)).is_err());
    assert!(p.project(&[b, a], SimTime(4)).is_err());
    assert!(p.project(&[(8, [1, 0, 0])], SimTime(4)).is_err());
    assert!(p.project(&[a], SimTime(3)).is_err());
}

#[test]
fn learning_is_target_and_time_local_and_probes_cannot_leak() {
    let id = NeuronId(42);
    let mut p = RetinalProjection::new(2, 1, vec![id], 8).unwrap();
    let changes = [(0, [255, 0, 0])];
    let spike = Spike::new(id, SimTime(14));
    p.project(&changes, SimTime(10)).unwrap();
    p.finish(&[spike], 5, false);
    p.finish(&[spike], 5, true);
    assert_eq!(p.learned().count(), 0);
    p.project(&changes, SimTime(11)).unwrap();
    p.finish(&[spike, Spike::new(NeuronId(43), SimTime(12))], 3, true);
    assert!(p.learned().all(|(_, f, s)| f < s && s < 1.));
    for t in 15..300 {
        p.project(&changes, SimTime(t)).unwrap();
        p.finish(&[Spike::new(id, SimTime(t))], 1, true);
    }
    let old: Vec<_> = p.learned().collect();
    p.rest();
    assert_eq!(old.len(), 2);
    for ((_, f, s), (_, a, b)) in old.into_iter().zip(p.learned()) {
        assert!(1. < s && s < f && f <= 1.5 && s < b && b < a && a < f);
    }
}

#[test]
fn regulation_uses_the_preceding_voltage_instead_of_the_current_batch() {
    fn count(gain: f64) -> u64 {
        let mut s = NervousSystem::new(SystemConfig {
            fan_in: 0,
            ..Default::default()
        })
        .unwrap();
        s.spawn_region(RegionConfig::new(1)).unwrap();
        let relay = RelayGain::new(s.network(), 0., 1., gain, 0.).unwrap();
        s = s.with_compute_backend(relay);
        for at in [1, 100] {
            s.schedule_external_input(SimTime(at), NeuronId(0), 7.)
                .unwrap();
        }
        s.run_until(SimTime(101)).unwrap();
        s.network().neuron(NeuronId(0)).unwrap().spike_count()
    }
    assert_eq!(count(0.), 0);
    assert_eq!(count(1.), 1);
}

#[test]
fn delays_shift_the_local_learning_window_without_moving_other_targets() {
    let a = NeuronId(4);
    let b = NeuronId(5);
    let mut p = RetinalProjection::new(1, 1, vec![a, b], 37).unwrap();
    let changes = [(0, [255, 255, 255])];
    let pulses = p.project(&changes, SimTime(1)).unwrap();
    assert!(pulses.iter().any(|&(n, _)| n == a));
    assert!(pulses.iter().any(|&(n, _)| n == b));
    let spikes = [Spike::new(a, SimTime(3)), Spike::new(b, SimTime(3))];
    p.finish_after(&spikes, 2, true, |id| if id == b { 3 } else { 2 });
    let updated = p.project(&changes, SimTime(8)).unwrap();
    for (id, current) in updated {
        assert_eq!(current > 1., id == a);
        assert_eq!(current < 1., id == b);
    }
}

#[test]
fn uniform_field_retains_a_graded_response_even_at_the_centre() {
    let mut p = RetinalProjection::new(7, 7, vec![NeuronId(9)], 3).unwrap();
    let changes = (0..49).map(|i| (i, [255, -255, 1])).collect::<Vec<_>>();
    let v = p.project(&changes, SimTime(1)).unwrap();
    assert_eq!(v.len(), 49 * 6);
    assert!(v.iter().all(|x| x.1 > 0.));
    assert!((v[24 * 6].1 - 0.04).abs() < 1e-6);
    assert!(v[0].1 > v[24 * 6].1);
}

#[test]
fn recent_activity_reduces_excitation_and_quiet_time_releases_it() {
    fn count(brake: f64, gap: u64) -> u64 {
        let mut s = NervousSystem::new(SystemConfig {
            fan_in: 0,
            ..Default::default()
        })
        .unwrap();
        let mut r = RegionConfig::new(1);
        r.neurons.base.activity_trace_tau_us = 50_000.;
        r.neurons.base.reset_potential = r.neurons.base.resting_potential;
        r.neurons.base.refractory_period_us = 1_000;
        s.spawn_region(r).unwrap();
        let relay = RelayGain::new(s.network(), 0., 1., 0., brake).unwrap();
        s = s.with_compute_backend(relay);
        for at in [1, 1 + gap] {
            s.schedule_external_input(SimTime(at), NeuronId(0), 16.)
                .unwrap();
        }
        s.run_until(SimTime(gap + 2)).unwrap();
        s.network().neuron(NeuronId(0)).unwrap().spike_count()
    }
    assert_eq!(count(0., 2_000), 2);
    assert_eq!(count(1.6, 2_000), 1);
    assert_eq!(count(1.6, 500_000), 2);
}

#[test]
fn invalid_geometries_and_modulation_are_rejected() {
    let id = NeuronId(1);
    assert!(RetinalProjection::new(2, 2, vec![id, id], 1).is_err());
    assert!(RetinalProjection::new(2, 2, vec![], 1).is_err());
    assert!(RetinalProjection::new(usize::MAX, 1, vec![id], 1).is_err());
    let system = NervousSystem::new(SystemConfig::default()).unwrap();
    for (depth, width, a, b) in [
        (0., 0., 0., 0.),
        (f64::NAN, 1., 1., 0.),
        (1., 1., -0.1, 1.),
        (1., 1., 0., f64::INFINITY),
    ] {
        assert!(RelayGain::new(system.network(), depth, width, a, b).is_err());
    }
}

#[test]
fn current_splits_conservatively_and_repeated_layout_does_not_share_learning() {
    use nerva::development::retina::AfferentLayout;
    let build = |layout| {
        RetinalProjection::with_layout(12, 4, (0..128).map(NeuronId).collect(), 14, layout).unwrap()
    };
    let a = [
        (1, [122, 0, 0]),
        (12, [41, 0, 0]),
        (13, [100, 0, 0]),
        (14, [71, 0, 0]),
        (25, [90, 0, 0]),
    ];
    let b = a.map(|(i, d)| (i + 6, d));
    let unbranched = build(AfferentLayout::Independent)
        .project(&a, SimTime(1))
        .unwrap();
    let sum = |v: &[(NeuronId, f32)]| v.iter().map(|(_, x)| f64::from(*x)).sum::<f64>();
    for layout in [AfferentLayout::Branches, AfferentLayout::RepeatedBranches] {
        let mut p = build(layout);
        let original = p.project(&a, SimTime(1)).unwrap();
        assert!(original.len() > unbranched.len());
        assert!((sum(&original) - sum(&unbranched)).abs() < 1e-6);
        p.finish(&[], 5, true);
        let shifted = p.project(&b, SimTime(7)).unwrap();
        assert_eq!(
            original == shifted,
            layout == AfferentLayout::RepeatedBranches
        );
        assert!(sum(&p.project(&a, SimTime(8)).unwrap()) < sum(&shifted));
    }
}

#[test]
fn branches_share_targets_at_only_the_selected_spatial_scale() {
    use nerva::development::retina::AfferentLayout::{NestedBranches, TiledBranches};
    let project = |layout, x| {
        let mut eye =
            RetinalProjection::with_layout(128, 4, (0..1024).map(NeuronId).collect(), 42, layout)
                .unwrap();
        eye.project(&[(x, [120, 0, 0])], SimTime(1)).unwrap()
    };
    assert_eq!(project(TiledBranches, 0), project(TiledBranches, 15));
    let a = project(NestedBranches, 0);
    let b = project(NestedBranches, 16);
    assert_eq!(a.len(), 2);
    assert_ne!(a[0], b[0]);
    assert_eq!(a[1], b[1]);
    assert_ne!(a[1], project(NestedBranches, 64)[1]);
    assert_ne!(a[1], project(TiledBranches, 16)[1]);
}

#[cfg(feature = "checkpoint")]
#[test]
fn retinal_validation_checks_target_identity_with_pending_contacts() {
    let ports = vec![NeuronId(3), NeuronId(4)];
    let mut eye = RetinalProjection::new(8, 8, ports.clone(), 12).unwrap();
    eye.project(&[(0, [1, 0, 0])], SimTime(1)).unwrap();
    let copy = eye.clone();
    copy.validate_checkpoint(&ports).unwrap();
    assert!(
        copy.validate_checkpoint(&[NeuronId(4), NeuronId(3)])
            .is_err()
    );
}
