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
