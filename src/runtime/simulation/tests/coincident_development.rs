use super::*;
use crate::{
    config::LearningConfig,
    development::{
        CoincidentDevelopmentConfig, CoincidentGrowthPool, DevelopmentPruning, FormationConfig,
        PruningConfig,
    },
    learning::ExcitatoryRecruitmentUtility,
    runtime::RecruitmentMatch,
};
use std::num::NonZeroU64;

fn pool() -> RecruitmentPool {
    RecruitmentPool {
        members: vec![NeuronId(2)],
        minimum_sources: 2,
        match_rule: RecruitmentMatch::EstablishedCovered,
    }
}

fn config(pruning: Option<DevelopmentPruning>) -> CoincidentDevelopmentConfig {
    CoincidentDevelopmentConfig {
        pools: vec![CoincidentGrowthPool {
            recruitment: pool(),
            sources: vec![NeuronId(0), NeuronId(1)],
            max_incoming: 2,
        }],
        formation: FormationConfig {
            growth_threshold: 0.02,
            drive_consumption: 0.025,
            initial_weight: Weight::ZERO,
            delay_us: 10,
            ..Default::default()
        },
        source_age_us: 20,
        coincidence_window_us: 5,
        pruning,
    }
}

fn cells() -> Network {
    let mut network = Network::new();
    for id in 0..4 {
        network
            .add_neuron(neuron(id, Polarity::Excitatory))
            .unwrap();
    }
    network
}

#[test]
fn native_coincident_formation_follows_completed_spikes_and_forks_exactly() {
    let mut network = cells();
    network
        .neuron_mut(NeuronId(2))
        .unwrap()
        .set_structural_drive_clamped(1.0, 0.0, 2.0)
        .unwrap();
    let rule = PairStdp::new(&LearningConfig {
        a_plus: 1.0,
        a_minus: 0.0,
        stdp_window_us: 300,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_recruitment_window(vec![pool()], 10)
        .unwrap()
        .with_coincident_development(config(None))
        .unwrap();
    runtime.set_development_auditing(true);
    for (time, source) in [(50, 0), (55, 1), (100, 0), (105, 1)] {
        runtime
            .schedule_external_input(SimTime(time), NeuronId(source), 1.1)
            .unwrap();
    }
    runtime.run_until(SimTime(54)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 0);
    runtime.run_until(SimTime(55)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 2);
    assert_eq!(
        runtime.network().neuron(NeuronId(2)).unwrap().spike_count(),
        0
    );
    let changes = runtime.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].time, SimTime(55));
    assert!(changes[0].removals.is_empty());
    assert_eq!(changes[0].additions.len(), 2);
    assert!(
        changes[0]
            .additions
            .iter()
            .all(|edge| edge.weight == Weight::ZERO)
    );
    let mut replay = runtime.diagnostic_fork().unwrap();
    replay.set_development_auditing(false);
    runtime.run().unwrap();
    replay.run().unwrap();
    assert!(runtime.same_replay_state(&replay));
    assert_eq!(
        runtime.network().neuron(NeuronId(2)).unwrap().last_spike(),
        Some(SimTime(120))
    );
    assert!(
        runtime
            .network()
            .synapses()
            .all(|edge| edge.weight() > Weight::ZERO)
    );
}

#[test]
fn native_pruning_checks_the_deadline_and_development_target_scope() {
    let mut network = cells();
    for (id, target) in [(0, 2), (1, 3)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(0),
                    NeuronId(target),
                    Weight::ZERO,
                    10,
                    true,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let mut runtime = Simulation::with_utility_rule(
        network,
        NoPlasticity,
        Box::new(ExcitatoryRecruitmentUtility),
        RuntimeConfig::default(),
        1.0,
    )
    .unwrap()
    .with_recruitment_window(vec![pool()], 10)
    .unwrap()
    .with_coincident_development(config(Some(DevelopmentPruning {
        criterion: PruningConfig {
            pruning_threshold: 0.02,
            min_below_duration_us: 100,
            ..Default::default()
        },
        interval_us: NonZeroU64::new(100).unwrap(),
    })))
    .unwrap();
    runtime.set_development_auditing(true);
    runtime
        .schedule_external_input(SimTime(100), NeuronId(0), 0.0)
        .unwrap();
    runtime
        .schedule_external_input(SimTime(200), NeuronId(0), 0.0)
        .unwrap();
    runtime.run_until(SimTime(199)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 2);
    runtime.run().unwrap();
    assert!(runtime.network().synapse(SynapseId(0)).is_none());
    assert!(runtime.network().synapse(SynapseId(1)).is_some());
    let changes = runtime.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].time, SimTime(200));
    assert!(changes[0].additions.is_empty());
    assert_eq!(changes[0].removals[0].id, SynapseId(0));
}
