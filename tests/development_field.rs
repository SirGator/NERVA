#![cfg(feature = "development")]

use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    core::{NeuronId, SimTime},
    math::Position3D,
    system::{DevelopmentField, GrowthSupply, RadialGrowthConfig},
};

fn run(split: bool) -> (DevelopmentField, Vec<(u64, u64, u64)>) {
    let source = GrowthSupply {
        center: Position3D::ORIGIN,
        radius: 4.,
        capacity: 2,
        refill_per_window: 1,
    };
    let field = DevelopmentField::new([source, source]).unwrap();
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 1,
        ..Default::default()
    })
    .unwrap()
    .with_radial_growth(RadialGrowthConfig {
        min_distance: 0.,
        max_distance: 3.,
        replacements_per_cell: 3,
        max_active_bins: 32,
    })
    .unwrap()
    .with_development_field(field)
    .unwrap();
    let mut site = RegionConfig::new(32);
    site.population.inhibitory_probability = 0.;
    site.growth.adaptation = 1.;
    site.growth.locality = 0.;
    site.synapses.weight = 0.02;
    site.synapses.delay_us = 100;
    site.synapses.plastic = false;
    system.spawn_region(site).unwrap();
    let mut before_pause = None;
    for w in 0..6 {
        if w == 1 {
            before_pause = system.development_field().cloned();
            system.set_learning_enabled(false);
        }
        if w == 4 {
            assert_eq!(before_pause.as_ref(), system.development_field());
            system.set_learning_enabled(true);
        }
        for at in (w * 64_000 + 1000..w * 64_000 + 60_000).step_by(4000) {
            for id in 0..16 {
                system
                    .schedule_external_input(SimTime(at), NeuronId(id), 20.)
                    .unwrap();
            }
            if split {
                system.run_until(SimTime(at + 200)).unwrap();
            }
        }
        system.run_until(SimTime((w + 1) * 64_000)).unwrap();
    }
    let field = system.development_field().unwrap();
    let mut edges = Vec::new();
    for state in field.supplies() {
        assert_eq!(state.spent + u64::from(state.remaining), 2 + state.refilled);
        assert!(state.refilled <= 2);
    }
    assert!(field.supplies().iter().any(|s| s.denied > 0));
    let spent: u64 = field.supplies().iter().map(|s| s.spent).sum();
    assert!(spent > 0);
    system.network().validate_indices().unwrap();
    for edge in system.network().synapses() {
        edges.push((edge.id().0, edge.pre().0, edge.post().0));
    }
    assert_eq!(edges.len(), 32);
    assert_eq!(edges.iter().map(|e| e.0).max().unwrap(), 31 + spent);
    (field.clone(), edges)
}

#[test]
fn live_budget_tracks_committed_edges_across_probes_and_run_partitions() {
    assert_eq!(run(false), run(true));
}

#[test]
fn field_requires_growth_windows_and_cannot_reset_an_existing_supply() {
    let source = GrowthSupply {
        center: Position3D::ORIGIN,
        radius: 2.,
        capacity: 1,
        refill_per_window: 0,
    };
    let field = DevelopmentField::new([source]).unwrap();
    let off = NervousSystem::new(SystemConfig {
        growth_sample_us: None,
        ..Default::default()
    })
    .unwrap();
    assert!(off.with_development_field(field.clone()).is_err());
    let plain = NervousSystem::new(SystemConfig::default()).unwrap();
    assert!(plain.development_field().is_none());
    let supplied = plain.with_development_field(field.clone()).unwrap();
    assert!(supplied.with_development_field(field).is_err());
}
