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
