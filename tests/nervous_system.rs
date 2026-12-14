use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    config::{HomeostasisConfig, NeuronConfig},
    core::{ChemicalSpecies, NeuronId, NeuronRole, ReceptorProfile, SimTime},
    io::{ChannelId, Effector, EffectorSignal, Receptor, ReceptorSignal},
    math::Position3D,
    neuromodulation::ChemicalConfig,
    runtime::ObservationEvent,
    system::{ChannelBinding, EffectorConfig, FieldMode, LinkConfig, SensorConfig, SynapseProfile},
};
use std::{cell::RefCell, collections::VecDeque, rc::Rc};

fn tissue(size: usize, x: f32, threshold: f32) -> RegionConfig {
    let mut config = RegionConfig::new(size);
    config.geometry.center.x = x;
    config.population.inhibitory_probability = 0.;
    config.neurons.base = NeuronConfig {
        resting_potential: 0.,
        reset_potential: 0.,
        threshold,
        refractory_period_us: 500,
        ..NeuronConfig::default()
    };
    config
}

#[test]
fn configured_homeostasis_maintains_the_selected_cells() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    system.spawn_region(tissue(2, 0., 1.)).unwrap();
    let maintained = NeuronId(0);
    let excluded = NeuronId(1);
    system = system
        .with_homeostasis(
            HomeostasisConfig {
                enabled: true,
                update_interval_us: 5_000,
                target_input_rate: 0.,
                intrinsic_adjustment_rate: 10.,
                ..Default::default()
            },
            Some([maintained].into_iter().collect()),
        )
        .unwrap();
    system.run_until(SimTime(10_000)).unwrap();
    assert!(
        system
            .network()
            .neuron(maintained)
            .unwrap()
            .intrinsic_current()
            > 0.
    );
    assert_eq!(
        system
            .network()
            .neuron(excluded)
            .unwrap()
            .intrinsic_current(),
        0.
    );
}

#[test]
fn fields_interpolate_with_a_spatially_matched_sharp_and_homogeneous_control() {
    for mode in [FieldMode::Smooth, FieldMode::Sharp, FieldMode::Homogeneous] {
        let mut left = tissue(3, -1., 1.);
        left.population.inhibitory_probability = 0.1;
        left.plasticity.learning_rate = 0.1;
        left.growth.locality = 1.;
        let mut right = tissue(3, 1., 3.);
        right.population.inhibitory_probability = 0.5;
        right.plasticity.learning_rate = 0.3;
        right.growth.locality = 0.;
        let mut system = NervousSystem::new(SystemConfig {
            field_mode: mode,
            ..Default::default()
        })
        .unwrap();
        system.spawn_regions([left, right]).unwrap();
        assert_eq!(system.network().neuron_count(), 6);
        assert_eq!(system.network().synapse_count(), 6 * 5);
        let x = Position3D::ORIGIN;
        let weights = system.space().influences(x).unwrap();
        let profile = system.space().sample(x).unwrap();
        if mode == FieldMode::Sharp {
            assert_eq!(weights, vec![1., 0.]);
            assert_eq!(profile.excitatory.threshold, 1.);
        } else {
            assert_eq!(weights, vec![0.5, 0.5]);
            assert_eq!(profile.excitatory.threshold, 2.);
            assert_eq!(profile.inhibitory_probability, 0.3);
            assert!((profile.plasticity.learning_rate - 0.2).abs() < 1e-6);
            assert_eq!(profile.growth.locality, 0.5);
        }
        let left_near_boundary = system
            .space()
            .sample(Position3D::new(-0.001, 0., 0.))
            .unwrap();
        let right_near_boundary = system
            .space()
            .sample(Position3D::new(0.001, 0., 0.))
            .unwrap();
        let jump =
            right_near_boundary.excitatory.threshold - left_near_boundary.excitatory.threshold;
        match mode {
            FieldMode::Sharp => assert_eq!(jump, 2.),
            FieldMode::Smooth => assert!((0. ..0.01).contains(&jump) && jump > 0.),
            FieldMode::Homogeneous => assert_eq!(jump, 0.),
        }
        let far = system
            .space()
            .influences(Position3D::new(1e30, 0., 0.))
            .unwrap();
        assert_eq!(far.iter().sum::<f64>(), 1.);
        assert!(far.iter().all(|w| w.is_finite()));
        for site in system.regions() {
            for id in &site.neurons {
                let cell = system.network().neuron(*id).unwrap();
                let expected = system.space().sample(cell.position()).unwrap();
                assert_eq!(system.cell_profile(*id), Some(&expected));
            }
        }
        system.network().validate_indices().unwrap();
    }
}

#[test]
fn expanding_after_a_silent_interval_preserves_learned_state_and_queued_arrivals() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let regions = system
        .spawn_regions([tissue(1, -0.5, 1.), tissue(1, 0.5, 1.)])
        .unwrap();
    let [source, target] = [NeuronId(0), NeuronId(1)];
    let edge = system
        .connect_regions(
            regions[0],
            regions[1],
            LinkConfig {
                synapses: SynapseProfile {
                    weight: 0.8,
                    delay_us: 50,
                    ..Default::default()
                },
                ..Default::default()
            },
        )
        .unwrap()[0];
    system
        .schedule_external_input(SimTime(10), source, 2.)
        .unwrap();
    system
        .schedule_external_input(SimTime(60), target, 0.7)
        .unwrap();
    system
        .schedule_external_input(SimTime(910), source, 2.)
        .unwrap();
    system.run_until(SimTime(940)).unwrap();
    assert_eq!(system.simulation().current_time(), SimTime(910));
    let before = system.network().clone();
    assert!(before.synapse(edge).unwrap().weight().get() > 0.8);
    let rule = system
        .simulation()
        .plasticity_rule()
        .rule_for(target)
        .unwrap()
        .clone();
    assert!(rule.post_trace(target).is_some());
    let mut added = tissue(1, 0.5, 3.);
    added.neurons.base.intrinsic.intrinsic_drive = 10_000.;
    let new_region = system.spawn_region(added).unwrap();
    let new_id = system.region(new_region).unwrap().neurons[0];
    assert_eq!(
        system.network().neuron(new_id).unwrap().last_update(),
        SimTime(940)
    );
    assert!(system.simulation().next_intrinsic_spike(new_id).unwrap() > SimTime(940));
    assert_eq!(system.network().neuron(target), before.neuron(target));
    assert_eq!(system.network().synapse(edge), before.synapse(edge));
    assert_eq!(
        system.simulation().plasticity_rule().rule_for(target),
        Some(&rule)
    );
    assert_eq!(system.simulation().next_event_time(), Some(SimTime(960)));
    assert!(
        system
            .schedule_external_input(SimTime(940), target, 1.)
            .is_err()
    );
    system.run_until(SimTime(960)).unwrap();
    assert!(
        system
            .event_log()
            .iter()
            .any(|e| matches!(e, ObservationEvent::SynapticArrival {
        time: SimTime(960), synapse_id, source: pre, target: post, ..
    } if *synapse_id == edge && *pre == source && *post == target))
    );
}

#[test]
fn volumetric_layout_uses_the_field_along_the_third_axis() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let mut bottom = tissue(2, 0., 1.);
    bottom.geometry.center.z = -1.;
    bottom.geometry.columns = 1;
    bottom.geometry.rows_per_layer = std::num::NonZeroUsize::new(1);
    bottom.geometry.spacing = 0.5;
    let mut top = bottom;
    top.geometry.center.z = 1.;
    top.neurons.base.threshold = 3.;
    system.spawn_regions([bottom, top]).unwrap();
    let cells: Vec<_> = system.network().neurons().collect();
    assert_eq!(
        cells.iter().map(|n| n.position().z).collect::<Vec<_>>(),
        vec![-1.25, -0.75, 0.75, 1.25]
    );
    assert!(
        cells
            .windows(2)
            .all(|pair| pair[0].threshold() < pair[1].threshold())
    );
}

#[test]
fn explicit_bidirectional_projection_and_field_batch_fail_atomically() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let regions = system
        .spawn_regions([tissue(2, 0., 1.), tissue(1, 1., 1.)])
        .unwrap();
    let before = system.network().clone();
    assert!(
        system
            .connect_bidirectional(
                regions[0],
                regions[1],
                LinkConfig {
                    fan_in: 2,
                    ..Default::default()
                }
            )
            .is_err()
    );
    assert_eq!(system.network(), &before);
    let mut invalid = tissue(2, 2., 1.);
    invalid.geometry.spread.x = 0.;
    assert!(system.spawn_regions([tissue(1, 3., 1.), invalid]).is_err());
    assert_eq!(system.space().fields().len(), 2);
    assert_eq!(system.regions().len(), 2);
    assert_eq!(system.network(), &before);
    assert_eq!(
        system
            .connect_bidirectional(regions[0], regions[1], LinkConfig::default())
            .unwrap()
            .len(),
        3
    );
}

#[test]
fn identical_spike_pairs_learn_at_different_local_rates() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let mut left = tissue(1, -1., 1.);
    left.plasticity.learning_rate = 0.02;
    let mut right = tissue(1, 1., 1.);
    right.plasticity.learning_rate = 0.2;
    let ids = system
        .spawn_regions([left, right, tissue(1, 0., 1.)])
        .unwrap();
    let link = LinkConfig {
        synapses: SynapseProfile {
            weight: 0.5,
            delay_us: 100,
            ..Default::default()
        },
        ..Default::default()
    };
    let slow = system.connect_regions(ids[2], ids[0], link).unwrap()[0];
    let fast = system.connect_regions(ids[2], ids[1], link).unwrap()[0];
    for (time, target) in [(0, 2), (100, 0), (100, 1)] {
        system
            .schedule_external_input(SimTime(time), NeuronId(target), 2.)
            .unwrap();
    }
    system.run_until(SimTime(100)).unwrap();
    let weight = |id| system.network().synapse(id).unwrap().weight().get();
    assert!(weight(fast) > weight(slow));
    assert!(weight(slow) > 0.5);
}

#[test]
fn a_new_cell_samples_the_existing_chemical_field_at_birth() {
    let mut system = NervousSystem::new(SystemConfig {
        chemistry: Some(ChemicalConfig::default()),
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let mut config = tissue(1, 0., 1.);
    config.neurons.receptors = Some(ReceptorProfile {
        dopamine_d1_like: 1.,
        ..Default::default()
    });
    system.spawn_region(config).unwrap();
    system
        .schedule_chemical_release(SimTime(10), NeuronId(0), ChemicalSpecies::Dopamine, 1.)
        .unwrap();
    system.run_until(SimTime(50)).unwrap();
    let existing = system.network().neuron(NeuronId(0)).unwrap().clone();
    let field = system.simulation().chemical_field().unwrap().clone();
    system.spawn_region(config).unwrap();
    assert_eq!(system.simulation().chemical_field(), Some(&field));
    assert_eq!(system.network().neuron(NeuronId(0)), Some(&existing));
    assert!(
        system
            .network()
            .neuron(NeuronId(1))
            .unwrap()
            .modulation()
            .learning_signal
            > 0.
    );
}

#[derive(Default)]
struct Input(VecDeque<ReceptorSignal>);
impl Receptor for Input {
    fn observations_until(&mut self, until: SimTime) -> Vec<ReceptorSignal> {
        let count = self.0.partition_point(|event| event.at <= until);
        self.0.drain(..count).collect()
    }
}

#[derive(Clone, Default)]
struct Output(Rc<RefCell<Vec<EffectorSignal>>>);
impl Effector for Output {
    fn apply(&mut self, signal: EffectorSignal) {
        self.0.borrow_mut().push(signal);
    }
}

fn binding(channel: u64, cell: usize) -> ChannelBinding {
    ChannelBinding {
        channel: ChannelId(channel),
        cell,
        delay_us: 10,
        gain: 1.,
    }
}

fn peripheral_link() -> SynapseProfile {
    SynapseProfile {
        weight: 1.1,
        delay_us: 100,
        plastic: false,
        short_term: None,
    }
}

#[test]
fn sensors_and_effectors_attach_as_native_cells_and_keep_delayed_pulses() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 0,
        ..Default::default()
    })
    .unwrap();
    let id = system.spawn_region(tissue(1, 0., 1.)).unwrap();
    let sensor = system
        .attach_sensor(
            id,
            SensorConfig {
                name: "test receptor".into(),
                channels: vec![binding(8, 0)],
                fan_in: 1,
                synapses: peripheral_link(),
                adaptation: 0.,
            },
            Input(VecDeque::from([ReceptorSignal {
                at: SimTime(20),
                channel: ChannelId(8),
                value: 1.,
            }])),
        )
        .unwrap();
    let output = Output::default();
    system
        .attach_effector(
            id,
            EffectorConfig {
                name: "test sink".into(),
                channels: vec![binding(4, 0)],
                synapses: peripheral_link(),
            },
            output.clone(),
        )
        .unwrap();
    let receptor = system
        .mapping()
        .sensory_fiber(sensor, ChannelId(8))
        .unwrap()
        .neuron;
    assert_eq!(
        system.network().neuron(receptor).unwrap().role(),
        Some(NeuronRole::Sensory)
    );
    assert_eq!(system.network().neuron_count(), 3);
    system.run_until(SimTime(230)).unwrap();
    assert!(output.0.borrow().is_empty());
    assert_eq!(
        system.network().neuron(NeuronId(2)).unwrap().last_spike(),
        Some(SimTime(230))
    );
    system.spawn_region(tissue(1, 5., 1.)).unwrap();
    system.run_until(SimTime(240)).unwrap();
    assert_eq!(
        *output.0.borrow(),
        vec![EffectorSignal {
            at: SimTime(240),
            channel: ChannelId(4),
            value: 1.
        }]
    );
    system.run_until(SimTime(240)).unwrap();
    assert_eq!(output.0.borrow().len(), 1);
    system
        .attach_sensor(
            id,
            SensorConfig {
                name: "second receptor".into(),
                channels: vec![binding(8, 0)],
                fan_in: 1,
                synapses: peripheral_link(),
                adaptation: 0.,
            },
            Input(VecDeque::from([ReceptorSignal {
                at: SimTime(3_020),
                channel: ChannelId(8),
                value: 1.,
            }])),
        )
        .unwrap();
    system.run_until(SimTime(3_240)).unwrap();
    assert_eq!(output.0.borrow().len(), 2);
    assert_eq!(output.0.borrow()[1].at, SimTime(3_240));
}

#[cfg(feature = "development")]
#[test]
fn live_sensory_replacement_is_independent_of_run_horizon_partitions() {
    fn build() -> (NervousSystem, NeuronId) {
        let mut system = NervousSystem::new(SystemConfig {
            fan_in: 0,
            ..Default::default()
        })
        .unwrap();
        let id = system.spawn_region(tissue(1, 0., 1.)).unwrap();
        let mut events = VecDeque::new();
        for time in (1_000..60_000).step_by(4_000) {
            for channel in [2, 3] {
                events.push_back(ReceptorSignal {
                    at: SimTime(time),
                    channel: ChannelId(channel),
                    value: 1.,
                });
            }
        }
        let root = system
            .attach_sensor(
                id,
                SensorConfig {
                    name: "adaptive test receptor".into(),
                    channels: (1..=3).map(|id| binding(id, 0)).collect(),
                    fan_in: 2,
                    synapses: peripheral_link(),
                    adaptation: 1.,
                },
                Input(events),
            )
            .unwrap();
        let candidate = system
            .mapping()
            .sensory_fiber(root, ChannelId(3))
            .unwrap()
            .neuron;
        (system, candidate)
    }

    let (mut full, candidate) = build();
    let (mut partial, _) = build();
    full.run_until(SimTime(64_000)).unwrap();
    for time in [900, 2_225, 20_000, 63_999, 64_000] {
        partial.run_until(SimTime(time)).unwrap();
    }
    assert!(full.simulation().same_replay_state(partial.simulation()));
    let edges: Vec<_> = full
        .network()
        .incoming_synapses(NeuronId(0))
        .unwrap()
        .collect();
    assert_eq!(edges.len(), 2);
    assert!(edges.iter().any(|edge| edge.pre() == candidate));
    assert!(edges.iter().all(|edge| edge.pre() != NeuronId(1)));
}

#[cfg(feature = "development")]
#[test]
fn coactive_cells_can_replace_an_input_across_construction_sites() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 1,
        ..Default::default()
    })
    .unwrap();
    let mut near = tissue(2, 0., 1.);
    near.growth.locality = 1.;
    near.growth.length = 0.1;
    near.growth.adaptation = 1.;
    near.synapses = SynapseProfile {
        weight: 0.02,
        ..peripheral_link()
    };
    let mut far = near;
    far.geometry.center.x = 1.;
    system.spawn_regions([near, far]).unwrap();
    let target = NeuronId(0);
    let incumbent = system
        .network()
        .incoming_synapses(target)
        .unwrap()
        .next()
        .unwrap();
    assert_eq!(incumbent.pre(), NeuronId(1));
    let candidate = NeuronId(2);
    for time in (1_000..60_000).step_by(4_000) {
        system
            .schedule_external_input(SimTime(time), target, 2.)
            .unwrap();
        system
            .schedule_external_input(SimTime(time), candidate, 2.)
            .unwrap();
    }
    system.run_until(SimTime(64_000)).unwrap();
    assert_eq!(system.network().synapse_count(), 4);
    assert_eq!(
        system
            .network()
            .incoming_synapses(target)
            .unwrap()
            .next()
            .unwrap()
            .pre(),
        candidate
    );
}

#[cfg(feature = "development")]
#[test]
fn directed_growth_rejects_backward_sources_and_preserves_a_spent_budget() {
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 1,
        ..Default::default()
    })
    .unwrap()
    .with_directed_growth(nerva::system::DirectedGrowthConfig {
        min_dx: 0.75,
        max_distance: 1.4,
        replacements_per_cell: 1,
        max_active_bins: 16,
    })
    .unwrap();
    let mut target_site = tissue(2, 0., 1.);
    target_site.growth.locality = 1.;
    target_site.growth.length = 0.1;
    target_site.growth.adaptation = 1.;
    target_site.synapses = SynapseProfile {
        weight: 0.02,
        ..peripheral_link()
    };
    let mut left = target_site;
    left.geometry.center.x = -1.;
    let mut right = target_site;
    right.geometry.center.x = 1.;
    system.spawn_regions([target_site, left, right]).unwrap();
    let target = NeuronId(0);
    let incoming = |system: &NervousSystem| {
        let edge = system
            .network()
            .incoming_synapses(target)
            .unwrap()
            .next()
            .unwrap();
        (edge.id(), edge.pre())
    };
    let original = incoming(&system);
    for (window, source, spacing) in [
        (0, NeuronId(4), 4_000),
        (1, NeuronId(2), 2_000),
        (2, NeuronId(2), 4_000),
        (3, NeuronId(3), 4_000),
    ] {
        for at in (window * 64_000 + 1_000..window * 64_000 + 60_000).step_by(spacing) {
            system
                .schedule_external_input(SimTime(at), target, 2.)
                .unwrap();
            system
                .schedule_external_input(SimTime(at), source, 2.)
                .unwrap();
        }
        system.run_until(SimTime((window + 1) * 64_000)).unwrap();
        assert_eq!(system.network().synapse_count(), 6);
        match window {
            0 | 1 => assert_eq!(incoming(&system), original),
            2 | 3 => {
                assert_ne!(incoming(&system).0, original.0);
                assert_eq!(incoming(&system).1, NeuronId(2));
            }
            _ => unreachable!(),
        }
    }
}

#[cfg(feature = "development")]
#[test]
fn radial_growth_uses_the_same_distance_bounds_on_either_side() {
    use nerva::system::RadialGrowthConfig;

    for reflection in [-1., 1.] {
        let mut system = NervousSystem::new(SystemConfig {
            fan_in: 1,
            ..Default::default()
        })
        .unwrap()
        .with_radial_growth(RadialGrowthConfig {
            min_distance: 0.75,
            max_distance: 1.4,
            replacements_per_cell: 1,
            max_active_bins: 16,
        })
        .unwrap();
        let mut site = tissue(2, 0., 1.);
        site.growth.locality = 1.;
        site.growth.length = 0.1;
        site.growth.adaptation = 1.;
        site.synapses = SynapseProfile {
            weight: 0.02,
            ..peripheral_link()
        };
        system
            .spawn_regions([0., 0.3, 2., 1., -1.].map(|x| {
                let mut placed = site;
                placed.geometry.center.x = x * reflection;
                placed
            }))
            .unwrap();
        let target = NeuronId(0);
        let incoming = |system: &NervousSystem| {
            let edge = system
                .network()
                .incoming_synapses(target)
                .unwrap()
                .next()
                .unwrap();
            (edge.id(), edge.pre())
        };
        let original = incoming(&system);
        let mut replaced = None;
        for (window, source) in [NeuronId(2), NeuronId(4), NeuronId(6), NeuronId(8)]
            .into_iter()
            .enumerate()
        {
            let start = window as u64 * 64_000;
            for at in (start + 1_000..start + 60_000).step_by(4_000) {
                for id in [target, source] {
                    system.schedule_external_input(SimTime(at), id, 2.).unwrap();
                }
            }
            system.run_until(SimTime(start + 64_000)).unwrap();
            assert_eq!(system.network().synapse_count(), 10);
            match window {
                0 | 1 => assert_eq!(incoming(&system), original),
                2 => {
                    let replacement = incoming(&system);
                    assert_ne!(replacement.0, original.0);
                    assert_eq!(replacement.1, source);
                    replaced = Some(replacement);
                }
                3 => assert_eq!(Some(incoming(&system)), replaced),
                _ => unreachable!(),
            }
        }
    }
}

#[cfg(feature = "development")]
#[test]
fn protected_growth_observes_first_and_keeps_confirmed_inputs() {
    check_growth_protection(false);
    check_growth_protection(true);
}

#[cfg(feature = "development")]
fn check_growth_protection(coactivity: bool) {
    let observation = std::num::NonZeroU16::new(1).unwrap();
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 2,
        ..Default::default()
    })
    .unwrap()
    .with_directed_growth(nerva::system::DirectedGrowthConfig {
        min_dx: 0.75,
        max_distance: 1.4,
        replacements_per_cell: 1,
        max_active_bins: 16,
    })
    .unwrap();
    system = if coactivity {
        system
            .with_growth_coactivity_protection(observation, std::num::NonZeroU8::new(1).unwrap())
            .with_growth_evidence_weight(0.5)
            .unwrap()
    } else {
        system.with_growth_transmission_protection(observation)
    };
    let mut target_site = tissue(3, 0., 1.);
    target_site.growth.locality = 1.;
    target_site.growth.length = 0.1;
    target_site.growth.adaptation = 1.;
    target_site.synapses = SynapseProfile {
        weight: 0.02,
        plastic: coactivity,
        ..peripheral_link()
    };
    let mut left = target_site;
    left.geometry.center.x = -1.;
    system.spawn_regions([target_site, left]).unwrap();
    let target = NeuronId(0);
    let (active, replaceable) = {
        let mut edges = system.network().incoming_synapses(target).unwrap();
        let active = edges.next().unwrap();
        let replaceable = edges.next().unwrap();
        (
            (active.id(), active.pre()),
            (replaceable.id(), replaceable.pre()),
        )
    };
    assert!(active.1.0 < 3);
    let candidate = NeuronId(3);
    system
        .schedule_external_input(SimTime(500), active.1, 2.)
        .unwrap();
    for window in 0..2 {
        for at in (window * 64_000 + 1_000..window * 64_000 + 60_000).step_by(4_000) {
            system
                .schedule_external_input(SimTime(at), target, 2.)
                .unwrap();
            system
                .schedule_external_input(SimTime(at), candidate, 2.)
                .unwrap();
            if coactivity {
                system
                    .schedule_external_input(SimTime(at), active.1, 2.)
                    .unwrap();
                system
                    .schedule_external_input(SimTime(at + 2_000), replaceable.1, 2.)
                    .unwrap();
            }
        }
        system.run_until(SimTime((window + 1) * 64_000)).unwrap();
        assert_eq!(system.network().synapse_count(), 12);
        assert!(
            system
                .network()
                .synapse(active.0)
                .unwrap()
                .transmission_count()
                > 0
        );
        assert_eq!(
            system.network().synapse(replaceable.0).is_some(),
            window == 0
        );
    }
    let new_edge = system
        .network()
        .incoming_synapses(target)
        .unwrap()
        .find(|edge| edge.pre() == candidate)
        .unwrap();
    let expected = if coactivity { 0.51 } else { 0.02 };
    assert!((new_edge.weight().get() - expected).abs() < 1e-6);
}

#[cfg(feature = "development")]
#[test]
fn growth_competition_transfers_only_redundant_weight_within_the_local_cap() {
    use nerva::system::{DirectedGrowthConfig, GrowthCompetitionConfig};
    use std::num::{NonZeroU8, NonZeroU16};

    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 2,
        field_mode: FieldMode::Sharp,
        ..Default::default()
    })
    .unwrap()
    .with_directed_growth(DirectedGrowthConfig {
        min_dx: 0.75,
        max_distance: 1.4,
        replacements_per_cell: 1,
        max_active_bins: 16,
    })
    .unwrap()
    .with_growth_coactivity_protection(NonZeroU16::MIN, NonZeroU8::MIN)
    .with_growth_weight_competition(GrowthCompetitionConfig {
        fraction: 0.75,
        confirmations: NonZeroU8::new(2).unwrap(),
    })
    .unwrap();
    let mut target_site = tissue(1, 0., 1.);
    target_site.growth.locality = 1.;
    target_site.growth.length = 0.1;
    target_site.growth.adaptation = 1.;
    target_site.plasticity.learning_rate = 0.;
    target_site.plasticity.depression_rate = 0.;
    target_site.plasticity.max_weight = 0.3;
    target_site.synapses = SynapseProfile {
        weight: 0.2,
        plastic: true,
        ..peripheral_link()
    };
    let mut left = target_site;
    left.population.size = 3;
    left.geometry.center.x = -1.;
    left.growth.adaptation = 0.;
    left.synapses.weight = 0.;
    system.spawn_regions([left, target_site]).unwrap();
    let target = NeuronId(3);
    let inputs: Vec<_> = system
        .network()
        .incoming_synapses(target)
        .unwrap()
        .map(|edge| (edge.id(), edge.pre()))
        .collect();
    let (donor, donor_source) = inputs[0];
    let replaced = inputs[1].0;
    let candidate = (0..3)
        .map(NeuronId)
        .find(|id| inputs.iter().all(|&(_, source)| source != *id))
        .unwrap();
    system
        .set_synapses_plastic(&[donor, replaced], false)
        .unwrap();

    for window in 0..6 {
        for at in (window * 64_000 + 1_000..window * 64_000 + 60_000).step_by(4_000) {
            for id in [target, donor_source] {
                system.schedule_external_input(SimTime(at), id, 2.).unwrap();
            }
            // In window 3 the incumbent covers an extra target spike alone.
            if window != 3 || at % 64_000 != 1_000 {
                system
                    .schedule_external_input(SimTime(at), candidate, 2.)
                    .unwrap();
            }
        }
        system.run_until(SimTime((window + 1) * 64_000)).unwrap();
        assert_eq!(system.network().synapse_count(), 8);
        let old_weight = system.network().synapse(donor).unwrap().weight().get();
        if window == 0 {
            assert!(system.network().synapse(replaced).is_some());
            assert_eq!(old_weight, 0.2);
            continue;
        }
        let new_weight = system
            .network()
            .incoming_synapses(target)
            .unwrap()
            .find(|edge| edge.pre() == candidate)
            .unwrap()
            .weight()
            .get();
        assert!((old_weight + new_weight - 0.4).abs() < 1e-6);
        if window < 4 {
            assert_eq!((old_weight, new_weight), (0.2, 0.2));
        } else {
            assert!((old_weight - 0.1).abs() < 1e-6);
            assert_eq!(new_weight, 0.3);
        }
    }
}
