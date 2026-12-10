use super::*;
use crate::{
    config::LearningConfig,
    development::{ConfirmedGrowthConfig, ConfirmedGrowthDomain},
    learning::PairStdp,
};

#[test]
fn confirmed_growth_uses_strict_local_timing_and_learns_after_formation() {
    let mut network = Network::new();
    for id in 0..8 {
        network
            .add_neuron(neuron(id, Polarity::Excitatory))
            .unwrap();
    }
    for (id, source, target) in [(0, 4, 5), (1, 6, 7)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(source),
                    NeuronId(target),
                    Weight::new(1.0).unwrap(),
                    1,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut sim = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![30, 10],
            window_us: 10,
            candidates_per_delay: 1,
            potentiation: 0.5,
            depression: 0.1,
            domains: vec![
                ConfirmedGrowthDomain {
                    sources: (0..5).map(NeuronId).collect(),
                    observations: vec![SynapseId(0)],
                },
                ConfirmedGrowthDomain {
                    sources: vec![NeuronId(6)],
                    observations: vec![SynapseId(1)],
                },
            ],
        })
        .unwrap();
    sim.set_development_auditing(true);
    for base in [0, 200, 400] {
        for (offset, source) in [(91, 0), (91, 6), (106, 2), (111, 1), (116, 3), (125, 4)] {
            sim.schedule_external_input(SimTime(base + offset), NeuronId(source), 1.1)
                .unwrap();
        }
    }

    sim.run_until(SimTime(125)).unwrap();
    assert_eq!(sim.network().synapse_count(), 2);
    let mut replay = sim.diagnostic_fork().unwrap();
    sim.run_until(SimTime(126)).unwrap();
    let mut first_contacts = sim
        .network()
        .incoming_synapses(NeuronId(5))
        .unwrap()
        .filter(|edge| edge.is_plastic())
        .map(|edge| (edge.pre().0, edge.delay_us(), edge.weight()))
        .collect::<Vec<_>>();
    first_contacts.sort_by_key(|contact| contact.0);
    assert_eq!(
        first_contacts,
        [(0, 30, Weight::ZERO), (1, 10, Weight::ZERO)]
    );
    assert_eq!(sim.drain_development_changes()[0].additions.len(), 2);
    sim.run().unwrap();
    replay.run().unwrap();
    assert!(sim.same_replay_state(&replay));
    assert_eq!(sim.network().synapse_count(), 4);
    assert!(
        sim.network()
            .synapses()
            .filter(|edge| edge.is_plastic())
            .all(|edge| edge.weight() > Weight::ZERO)
    );
}

#[test]
fn subthreshold_observation_learns_a_route_that_fires_before_the_payload() {
    let mut network = Network::new();
    for id in 0..5 {
        network
            .add_neuron(neuron(id, Polarity::Excitatory))
            .unwrap();
    }
    for (id, source, target) in [(0, 1, 3), (1, 2, 4)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(source),
                    NeuronId(target),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut sim = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50, 150],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.6,
            depression: 0.1,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..3).map(NeuronId).collect(),
                observations: vec![SynapseId(0), SynapseId(1)],
            }],
        })
        .unwrap();
    for frame in [0, 1_000, 2_000, 3_000] {
        for (offset, source) in [(20, 0), (60, 2), (85, 1)] {
            sim.schedule_external_input(SimTime(frame + offset), NeuronId(source), 1.1)
                .unwrap();
        }
    }
    sim.run().unwrap();
    let contacts = sim
        .network()
        .synapses()
        .filter(|edge| edge.is_plastic())
        .collect::<Vec<_>>();
    let [learned] = contacts.as_slice() else {
        panic!("expected exactly one learned route")
    };
    assert_eq!(
        (learned.pre(), learned.post(), learned.delay_us()),
        (NeuronId(0), NeuronId(3), 50)
    );
    assert!(learned.weight().get() >= 1.0);
    assert_eq!(sim.network().neuron(NeuronId(3)).unwrap().spike_count(), 0);
    sim.freeze_learning();
    sim.drain_event_log();
    sim.schedule_external_input(SimTime(4_000), NeuronId(0), 1.1)
        .unwrap();
    sim.run().unwrap();
    let outputs = sim
        .event_log()
        .iter()
        .filter_map(|event| match event {
            ObservationEvent::SpikeEmitted(spike) if spike.neuron_id.0 >= 3 => Some(*spike),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(outputs, [Spike::new(NeuronId(3), SimTime(4_050))]);
}

#[test]
fn exclusive_route_waits_for_the_last_observation_and_rebinds_after_three_windows() {
    let mut network = Network::new();
    for cell in 0..5 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, input, target) in [(0, 1, 3), (1, 2, 4)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(input),
                    NeuronId(target),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..3).map(NeuronId).collect(),
                observations: vec![SynapseId(0), SynapseId(1)],
            }],
        })
        .unwrap()
        .with_exclusive_confirmed_routes(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap();
    runtime.set_development_auditing(true);

    fn schedule(runtime: &mut Simulation<PairStdp>, at: u64, a: bool, b: bool) {
        runtime
            .schedule_external_input(SimTime(at + 20), NeuronId(0), 1.1)
            .unwrap();
        if a {
            runtime
                .schedule_external_input(SimTime(at + 80), NeuronId(1), 1.1)
                .unwrap();
        }
        if b {
            runtime
                .schedule_external_input(SimTime(at + 104), NeuronId(2), 1.1)
                .unwrap();
        }
    }

    schedule(&mut runtime, 0, true, true);
    runtime.run_until(SimTime(85)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 2);
    let mut fork = runtime.diagnostic_fork().unwrap();
    runtime.run().unwrap();
    fork.run().unwrap();
    assert!(runtime.same_replay_state(&fork));
    assert!(runtime.drain_development_changes().is_empty());

    schedule(&mut runtime, 1_000, true, false);
    runtime.run_until(SimTime(1_108)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 2);
    runtime.run_until(SimTime(1_109)).unwrap();
    let first = runtime.drain_development_changes();
    assert_eq!(first.len(), 1);
    let incumbent = first[0].additions[0].id;
    assert_eq!(first[0].additions[0].target, NeuronId(3));
    for (at, a, b) in [
        (2_000, true, false),
        (3_000, true, false),
        (4_000, true, false),
        (5_000, false, true),
        (6_000, true, true),
        (7_000, false, true),
        (8_000, false, true),
        (9_000, false, true),
    ] {
        schedule(&mut runtime, at, a, b);
    }
    runtime.run_until(SimTime(9_108)).unwrap();
    assert!(runtime.drain_development_changes().is_empty());
    assert!(runtime.network().synapse(incumbent).is_some());
    runtime.run().unwrap();
    let shifts = runtime.drain_development_changes();
    assert_eq!(shifts.len(), 1);
    assert_eq!(shifts[0].time, SimTime(9_109));
    assert_eq!(shifts[0].removals[0].id, incumbent);
    assert_eq!(shifts[0].additions[0].target, NeuronId(4));
    assert_eq!(shifts[0].additions[0].weight, Weight::ZERO);
    assert_eq!(runtime.network().synapse_count(), 3);
}

#[test]
fn learned_spike_from_another_domain_confirms_growth_through_a_local_gate() {
    let mut network = Network::new();
    for cell in 0..7 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, source, target, weight) in [
        (0, 2, 3, 0.1),  // Recipient observation.
        (1, 6, 5, 0.1),  // Donor observation.
        (2, 1, 2, 0.55), // Local gate.
        (3, 5, 2, 0.55), // Learned donor output to the gate.
    ] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(source),
                    NeuronId(target),
                    Weight::new(weight).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![
                ConfirmedGrowthDomain {
                    sources: vec![NeuronId(0), NeuronId(2)],
                    observations: vec![SynapseId(0)],
                },
                ConfirmedGrowthDomain {
                    sources: vec![NeuronId(4), NeuronId(6)],
                    observations: vec![SynapseId(1)],
                },
            ],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap();
    for frame in 0..6 {
        for (offset, cell) in [(20, 4), (80, 6)] {
            runtime
                .schedule_external_input(SimTime(1_000 * frame + offset), NeuronId(cell), 1.1)
                .unwrap();
        }
    }
    runtime.run_until(SimTime(6_000)).unwrap();
    assert!(
        runtime
            .network()
            .outgoing_synapses(NeuronId(4))
            .unwrap()
            .any(|edge| {
                edge.is_plastic() && edge.post() == NeuronId(5) && edge.weight().get() >= 1.0
            })
    );
    runtime.drain_event_log();
    let mut cut = runtime.diagnostic_fork().unwrap();
    cut.remove_synapse(SynapseId(3)).unwrap();
    let mut without_gate = runtime.diagnostic_fork().unwrap();
    without_gate.remove_synapse(SynapseId(2)).unwrap();
    for sim in [&mut runtime, &mut cut, &mut without_gate] {
        for (time, cell) in [(6_020, 0), (6_025, 4), (6_075, 1), (6_080, 6)] {
            sim.schedule_external_input(SimTime(time), NeuronId(cell), 1.1)
                .unwrap();
        }
        sim.run().unwrap();
    }
    let observed = |sim: &mut Simulation<PairStdp>| {
        sim.drain_event_log().events().iter().any(|event| {
            matches!(
                event, ObservationEvent::SpikeEmitted(spike)
                    if spike.neuron_id == NeuronId(2) && spike.time == SimTime(6_080)
            )
        })
    };
    assert!(observed(&mut runtime));
    assert!(!observed(&mut cut));
    let learned = |sim: &Simulation<PairStdp>| {
        sim.network()
            .outgoing_synapses(NeuronId(0))
            .unwrap()
            .any(|edge| edge.is_plastic() && edge.post() == NeuronId(3))
    };
    assert!(learned(&runtime));
    assert!(!learned(&cut));
    assert!(!observed(&mut without_gate));
    assert!(!learned(&without_gate));
}

#[test]
fn raw_prefix_trace_gates_feedback_but_late_marker_cannot_confirm_growth() {
    let mut network = Network::new();
    for cell in 0..4 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, source, target, weight, delay) in
        [(0, 0, 1, 0.65, 5), (1, 3, 1, 0.60, 10), (2, 1, 2, 0.10, 5)]
    {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(source),
                    NeuronId(target),
                    Weight::new(weight).unwrap(),
                    delay,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let mut on_time = simulation(network, PairStdp::new(&LearningConfig::default()))
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: vec![NeuronId(0), NeuronId(1)],
                observations: vec![SynapseId(2)],
            }],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap();
    let mut late = on_time.diagnostic_fork().unwrap();
    let bridge = late.remove_synapse(SynapseId(1)).unwrap();
    late.add_synapse(
        Synapse::new(
            bridge.id(),
            bridge.pre(),
            bridge.post(),
            bridge.weight(),
            55,
            false,
        )
        .unwrap(),
    )
    .unwrap();
    let mut cut = on_time.diagnostic_fork().unwrap();
    cut.remove_synapse(SynapseId(0)).unwrap();
    for (sim, marker_time, expected_route) in [
        (&mut on_time, Some(SimTime(80)), true),
        (&mut late, Some(SimTime(125)), false),
        (&mut cut, None, false),
    ] {
        for (time, cell) in [(20, 0), (70, 3)] {
            sim.schedule_external_input(SimTime(time), NeuronId(cell), 1.1)
                .unwrap();
        }
        sim.run().unwrap();
        let marker = sim
            .drain_event_log()
            .events()
            .iter()
            .find_map(|event| match event {
                ObservationEvent::SpikeEmitted(spike) if spike.neuron_id == NeuronId(1) => {
                    Some(spike.time)
                }
                _ => None,
            });
        assert_eq!(marker, marker_time);
        let learned = sim
            .network()
            .outgoing_synapses(NeuronId(0))
            .unwrap()
            .any(|edge| edge.is_plastic() && edge.post() == NeuronId(2));
        assert_eq!(learned, expected_route);
    }
}

#[test]
fn ambiguous_windows_hold_only_the_matched_weight_step_and_reset_the_challenge() {
    let mut network = Network::new();
    for cell in 0..7 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, sensor, relay) in [(0, 1, 4), (1, 2, 5), (2, 3, 6)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(sensor),
                    NeuronId(relay),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..4).map(NeuronId).collect(),
                observations: (0..3).map(SynapseId).collect(),
            }],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap()
        .with_ambiguous_route_weight_hold()
        .unwrap();
    let schedule = |sim: &mut Simulation<PairStdp>, frame: u64, sensors: &[u64]| {
        sim.schedule_external_input(SimTime(frame + 20), NeuronId(0), 1.1)
            .unwrap();
        for (index, &sensor) in sensors.iter().enumerate() {
            sim.schedule_external_input(
                SimTime(frame + 80 + 10 * index as u64),
                NeuronId(sensor),
                1.1,
            )
            .unwrap();
        }
    };
    for frame in 0..6 {
        schedule(&mut runtime, 1_000 * frame, &[1]);
    }
    for frame in 6..8 {
        schedule(&mut runtime, 1_000 * frame, &[2]);
    }
    runtime.run_until(SimTime(8_000)).unwrap();
    let owner = runtime
        .network()
        .outgoing_synapses(NeuronId(0))
        .unwrap()
        .next()
        .unwrap()
        .id();
    let mut silent = runtime.diagnostic_fork().unwrap();
    for frame in 8..20 {
        let sensors = if frame % 2 == 0 { [2, 3] } else { [3, 2] };
        schedule(&mut runtime, frame * 1_000, &sensors);
        schedule(&mut silent, frame * 1_000, &[]);
    }
    runtime.run_until(SimTime(8_109)).unwrap();
    let held = runtime.network().synapse(owner).unwrap().weight();
    runtime.run().unwrap();
    silent.run().unwrap();
    assert_eq!(runtime.network().synapse(owner).unwrap().weight(), held);
    assert!(held.get() > 1.0);
    assert!(silent.network().synapse(owner).unwrap().weight().get() < 1.0);
    for frame in 20..23 {
        schedule(&mut runtime, frame * 1_000, &[2]);
    }
    runtime.run_until(SimTime(22_108)).unwrap();
    assert!(runtime.network().synapse(owner).is_some());
    runtime.run().unwrap();
    assert!(runtime.network().synapse(owner).is_none());
    let new_owner = runtime
        .network()
        .outgoing_synapses(NeuronId(0))
        .unwrap()
        .next()
        .unwrap();
    assert_eq!(new_owner.post(), NeuronId(5));
    assert_eq!(new_owner.weight(), Weight::ZERO);
}

#[test]
fn confirmed_routes_exchange_full_slots_only_after_both_moves_are_eligible() {
    let mut network = Network::new();
    for cell in 0..6 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, sensor, relay) in [(0, 2, 4), (1, 3, 5)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(sensor),
                    NeuronId(relay),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..4).map(NeuronId).collect(),
                observations: vec![SynapseId(0), SynapseId(1)],
            }],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::new(2).unwrap())
        .unwrap();
    runtime.set_development_auditing(true);
    for (frame, source, sensor) in [
        (0, 0, 2),
        (1_000, 1, 3),
        (2_000, 0, 3),
        (3_000, 0, 3),
        (4_000, 0, 2),
        (5_000, 1, 2),
        (6_000, 1, 2),
        (7_000, 0, 3),
        (8_000, 0, 3),
    ] {
        for (offset, cell) in [(20, source), (80, sensor)] {
            runtime
                .schedule_external_input(SimTime(frame + offset), NeuronId(cell), 1.1)
                .unwrap();
        }
    }
    // A newer source spike has an open but silent confirmation window.
    runtime
        .schedule_external_input(SimTime(8_040), NeuronId(0), 1.1)
        .unwrap();
    runtime.run_until(SimTime(1_109)).unwrap();
    let initial = runtime.drain_development_changes();
    let ids = [initial[0].additions[0].id, initial[1].additions[0].id];
    runtime.run_until(SimTime(8_128)).unwrap();
    assert!(runtime.drain_development_changes().is_empty());
    assert!(
        ids.iter()
            .all(|&id| runtime.network().synapse(id).is_some())
    );
    let mut fork = runtime.diagnostic_fork().unwrap();
    runtime.run().unwrap();
    fork.run().unwrap();
    assert!(runtime.same_replay_state(&fork));
    let changes = runtime.drain_development_changes();
    let [exchange] = changes.as_slice() else {
        panic!("expected one atomic exchange")
    };
    assert_eq!(exchange.time, SimTime(8_129));
    assert_eq!(exchange.removals.len(), 2);
    assert_eq!(
        exchange
            .additions
            .iter()
            .map(|edge| (edge.source.0, edge.target.0))
            .collect::<Vec<_>>(),
        [(1, 4), (0, 5)]
    );
    assert!(
        exchange
            .additions
            .iter()
            .all(|edge| edge.weight == Weight::ZERO)
    );
    assert!(
        ids.iter()
            .all(|&id| runtime.network().synapse(id).is_none())
    );
    assert_eq!(runtime.network().synapse_count(), 4);
}

#[test]
fn blocked_exchange_chain_does_not_prevent_a_disjoint_cycle() {
    let mut network = Network::new();
    for cell in 0..15 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for relay in 0..5 {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(relay),
                    NeuronId(5 + relay),
                    NeuronId(10 + relay),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let mut runtime = simulation(network, PairStdp::new(&LearningConfig::default()))
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..10).map(NeuronId).collect(),
                observations: (0..5).map(SynapseId).collect(),
            }],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::MIN)
        .unwrap();
    runtime.set_development_auditing(true);
    let observations = [
        (0, 0),
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (0, 1),
        (1, 2),
        (3, 4),
        (4, 3),
    ];
    for (index, (source, relay)) in observations.into_iter().enumerate() {
        let start = index as u64 * 1_000;
        for (offset, cell) in [(20, source), (80, 5 + relay)] {
            runtime
                .schedule_external_input(SimTime(start + offset), NeuronId(cell), 1.1)
                .unwrap();
        }
    }
    runtime.run_until(SimTime(4_109)).unwrap();
    let boot = runtime.drain_development_changes();
    assert_eq!(boot.len(), 5);
    runtime.run().unwrap();
    let changes = runtime.drain_development_changes();
    let [exchange] = changes.as_slice() else {
        panic!("expected just the disjoint cycle");
    };
    assert_eq!(exchange.time, SimTime(8_109));
    assert_eq!(exchange.removals.len(), 2);
    assert_eq!(
        exchange
            .additions
            .iter()
            .map(|edge| (edge.source.0, edge.target.0))
            .collect::<Vec<_>>(),
        [(4, 13), (3, 14)]
    );
    for initial in &boot[..3] {
        assert!(runtime.network().synapse(initial.additions[0].id).is_some());
    }
    assert_eq!(runtime.network().synapse_count(), 10);
}

fn schedule_shared_slot_observation(
    sim: &mut Simulation<PairStdp>,
    frame: u64,
    source: u64,
    target: u64,
) {
    for (offset, cell) in [(20, source), (80, 8 + target)] {
        sim.schedule_external_input(SimTime(frame + offset), NeuronId(cell), 1.1)
            .unwrap();
    }
}

fn shared_slot_cycle_after_tie(ranked: bool) -> (Simulation<PairStdp>, Vec<SynapseId>) {
    let mut network = Network::new();
    for cell in 0..16 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for slot in 0..4 {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(slot),
                    NeuronId(8 + slot),
                    NeuronId(12 + slot),
                    Weight::new(0.1).unwrap(),
                    5,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let runtime = simulation(network, PairStdp::new(&LearningConfig::default()))
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 2,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..12).map(NeuronId).collect(),
                observations: (0..4).map(SynapseId).collect(),
            }],
        })
        .unwrap();
    let confirmations = std::num::NonZeroUsize::new(3).unwrap();
    let mut runtime = if ranked {
        runtime.with_ranked_confirmed_route_exchanges(confirmations)
    } else {
        runtime.with_confirmed_route_exchanges(confirmations)
    }
    .unwrap();
    runtime.set_development_auditing(true);
    for source in 0..8 {
        schedule_shared_slot_observation(&mut runtime, 1_000 * source, source, source / 2);
    }
    runtime.run_until(SimTime(8_000)).unwrap();
    let mut initial = runtime
        .drain_development_changes()
        .into_iter()
        .flat_map(|change| change.additions)
        .collect::<Vec<_>>();
    initial.sort_by_key(|edge| edge.source);
    assert_eq!(initial.len(), 8);

    // A→B is the shared departure. Make both paths back to A ready first.
    for (index, (source, target)) in [(2, 2), (3, 3), (4, 0), (6, 0), (0, 1)]
        .into_iter()
        .enumerate()
    {
        for round in 0..3 {
            schedule_shared_slot_observation(
                &mut runtime,
                8_000 + 1_000 * (3 * index as u64 + round),
                source,
                target,
            );
        }
    }
    runtime.run_until(SimTime(23_000)).unwrap();
    assert!(runtime.drain_development_changes().is_empty());

    (runtime, initial.into_iter().map(|edge| edge.id).collect())
}

fn assert_shared_slot_exchange(
    branch: &mut Simulation<PairStdp>,
    initial: &[SynapseId],
    time: SimTime,
    moves: [(u64, u64); 3],
) {
    let changes = branch.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].time, time);
    let mut additions = changes[0]
        .additions
        .iter()
        .map(|edge| {
            assert_eq!(edge.weight, Weight::ZERO);
            (edge.source.0, edge.target.0 - 12)
        })
        .collect::<Vec<_>>();
    additions.sort_unstable();
    assert_eq!(additions, moves);
    for (source_index, &id) in initial.iter().enumerate() {
        let removed = moves
            .iter()
            .any(|&(source, _)| source == source_index as u64);
        assert_eq!(branch.network().synapse(id).is_none(), removed);
    }
    for slot in 0..4 {
        let occupied = branch
            .network()
            .incoming_synapses(NeuronId(12 + slot))
            .unwrap()
            .filter(|edge| edge.is_plastic())
            .count();
        assert_eq!(occupied, 2);
    }
}

#[test]
fn shared_departure_cannot_fund_two_cycles_and_a_revoked_branch_releases_the_other() {
    let (mut runtime, initial) = shared_slot_cycle_after_tie(false);
    for (source, incumbent, moves) in [
        (4, 2, [(0, 1), (3, 3), (6, 0)]),
        (6, 3, [(0, 1), (2, 2), (4, 0)]),
    ] {
        let mut branch = runtime.diagnostic_fork().unwrap();
        schedule_shared_slot_observation(&mut branch, 23_000, source, incumbent);
        branch.run().unwrap();
        assert_shared_slot_exchange(&mut branch, &initial, SimTime(23_109), moves);
    }
    schedule_shared_slot_observation(&mut runtime, 23_000, 4, 0);
    runtime.run().unwrap();
    assert!(runtime.drain_development_changes().is_empty());
}

#[test]
fn shared_slot_exchange_waits_for_both_live_windows_then_prefers_strict_evidence() {
    for (first, second) in [(4, 6), (6, 4)] {
        let (mut runtime, initial) = shared_slot_cycle_after_tie(true);
        for (time, cell) in [(23_020, first), (23_032, second), (23_090, 8)] {
            runtime
                .schedule_external_input(SimTime(time), NeuronId(cell), 1.1)
                .unwrap();
        }

        // At the first close one route has four confirmations. The other
        // still has a live window and can reach four at its own close.
        for time in [23_109, 23_121] {
            runtime.run_until(SimTime(time)).unwrap();
            assert!(runtime.drain_development_changes().is_empty());
        }

        for (source, moves) in [(4, [(0, 1), (2, 2), (4, 0)]), (6, [(0, 1), (3, 3), (6, 0)])] {
            let mut branch = runtime.diagnostic_fork().unwrap();
            schedule_shared_slot_observation(&mut branch, 24_000, source, 0);
            branch.run().unwrap();
            assert_shared_slot_exchange(&mut branch, &initial, SimTime(24_109), moves);
        }
    }
}

#[test]
fn ready_route_waits_for_a_close_in_its_own_domain() {
    let mut network = Network::new();
    for cell in 0..10 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (id, sensor, relay, delay) in [(0, 2, 4, 5), (1, 3, 5, 5), (2, 7, 8, 5), (3, 9, 5, 50)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(sensor),
                    NeuronId(relay),
                    Weight::new(0.1).unwrap(),
                    delay,
                    false,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let mut runtime = simulation(network, PairStdp::new(&LearningConfig::default()))
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![50],
            window_us: 40,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: vec![
                ConfirmedGrowthDomain {
                    sources: vec![NeuronId(0), NeuronId(2), NeuronId(3)],
                    observations: vec![SynapseId(0), SynapseId(1)],
                },
                ConfirmedGrowthDomain {
                    sources: vec![NeuronId(6), NeuronId(7)],
                    observations: vec![SynapseId(2)],
                },
            ],
        })
        .unwrap()
        .with_confirmed_route_exchanges(std::num::NonZeroUsize::MIN)
        .unwrap();
    runtime.set_development_auditing(true);
    for (frame, source, sensor) in [(0, 0, 2), (1_000, 0, 3), (2_000, 6, 7), (3_000, 0, 3)] {
        for (offset, cell) in [(20, source), (80, sensor)] {
            runtime
                .schedule_external_input(SimTime(frame + offset), NeuronId(cell), 1.1)
                .unwrap();
        }
    }
    runtime.run_until(SimTime(1_109)).unwrap();
    let boot = runtime.drain_development_changes();
    assert_eq!(boot.len(), 1);
    let initial = boot[0].additions[0].id;
    runtime.remove_synapse(SynapseId(3)).unwrap();
    runtime.run_until(SimTime(2_109)).unwrap();
    assert!(runtime.network().synapse(initial).is_some());
    let remote = runtime.drain_development_changes();
    assert_eq!(remote.len(), 1);
    assert_eq!(remote[0].additions[0].target, NeuronId(8));
    runtime.run().unwrap();
    assert!(runtime.network().synapse(initial).is_none());
    let local = runtime.drain_development_changes();
    assert_eq!(local.len(), 1);
    assert_eq!(local[0].time, SimTime(3_109));
    assert_eq!(local[0].additions[0].target, NeuronId(5));
}

#[test]
fn full_slot_replaces_only_after_repeated_local_evidence_and_cancels_stale_arrivals() {
    let mut network = Network::new();
    for id in 0..5 {
        network
            .add_neuron(neuron(id, Polarity::Excitatory))
            .unwrap();
    }
    network
        .add_synapse(
            Synapse::new(
                SynapseId(0),
                NeuronId(3),
                NeuronId(4),
                Weight::new(1.0).unwrap(),
                1,
                false,
            )
            .unwrap(),
        )
        .unwrap();
    let rule = PairStdp::new(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    });
    let mut sim = simulation(network, rule)
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![10],
            window_us: 10,
            candidates_per_delay: 1,
            potentiation: 0.5,
            depression: 0.1,
            domains: vec![ConfirmedGrowthDomain {
                sources: (0..4).map(NeuronId).collect(),
                observations: vec![SynapseId(0)],
            }],
        })
        .unwrap()
        .with_confirmed_growth_replacement(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap();
    sim.set_development_auditing(true);

    fn present(sim: &mut Simulation<PairStdp>, base: u64, hint: u64, late_old: bool) {
        for (target, offset) in [(hint, 6), (3, 20)] {
            sim.schedule_external_input(SimTime(base + offset), NeuronId(target), 1.1)
                .unwrap();
        }
        if late_old {
            sim.schedule_external_input(SimTime(base + 20), NeuronId(0), 1.1)
                .unwrap();
        }
        sim.run_until(SimTime(base + 21)).unwrap();
    }
    for at in [0, 100, 200] {
        present(&mut sim, at, 0, false);
    }
    let incumbent = sim.drain_development_changes()[0].additions[0].id;
    assert!(sim.network().synapse(incumbent).unwrap().weight() > Weight::ZERO);

    for (at, source) in [(300, 1), (400, 2), (500, 1)] {
        present(&mut sim, at, source, false);
    }
    sim.run_until(SimTime(5_000)).unwrap();
    assert!(sim.drain_development_changes().is_empty());

    sim.freeze_learning();
    sim.set_learning_enabled(true);
    for at in [5_100, 5_200] {
        present(&mut sim, at, 1, false);
    }
    assert!(sim.network().synapse(incumbent).is_some());
    let mut replay = sim.diagnostic_fork().unwrap();
    present(&mut sim, 5_300, 1, true);
    present(&mut replay, 5_300, 1, true);
    assert!(sim.same_replay_state(&replay));
    let changes = sim.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].removals[0].id, incumbent);
    assert_eq!(changes[0].additions[0].source, NeuronId(1));
    assert_eq!(changes[0].additions[0].weight, Weight::ZERO);
    let recruit = changes[0].additions[0].id;
    assert_ne!(incumbent, recruit);
    assert_eq!(sim.network().synapse_count(), 2);
    sim.run_until(SimTime(5_340)).unwrap();
    assert!(!sim.event_log().iter().any(|event| matches!(event,
        ObservationEvent::SynapticArrival { time: SimTime(5_330), synapse_id, .. } if *synapse_id == incumbent
    )));
    for at in [5_400, 5_500] {
        present(&mut sim, at, 1, false);
    }
    assert!(sim.network().synapse(recruit).unwrap().weight() > Weight::ZERO);
}
