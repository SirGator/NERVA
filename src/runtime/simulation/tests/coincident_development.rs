use super::*;
use crate::{
    config::LearningConfig,
    development::{
        CoincidentDevelopmentConfig, CoincidentGrowthPool, DevelopmentPruning, FormationConfig,
        PruningConfig, PruningController,
    },
    learning::{ExcitatoryCausalUtility, ExcitatoryRecruitmentUtility, UtilityConsolidationConfig},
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
fn continual_formation_waits_for_the_inclusive_boundary_and_rejects_partials() {
    let mut network = cells();
    network
        .neuron_mut(NeuronId(2))
        .unwrap()
        .set_structural_drive_clamped(1.0, 0.0, 2.0)
        .unwrap();
    let mut configuration = config(None);
    let growth_pool = &mut configuration.pools[0];
    growth_pool.recruitment.match_rule = RecruitmentMatch::ContinualPoolCover;
    growth_pool.sources.push(NeuronId(3));
    let recruitment = growth_pool.recruitment.clone();
    let rule = PairStdp::new(&LearningConfig {
        a_plus: 1.0,
        a_minus: 0.0,
        stdp_window_us: 300,
        ..Default::default()
    });
    let mut runtime = simulation(network, rule)
        .with_recruitment_window(vec![recruitment], 10)
        .unwrap()
        .with_coincident_development(configuration)
        .unwrap();
    runtime.set_development_auditing(true);
    for (time, source) in [
        (50, 0),
        (51, 1),
        (55, 3),
        (100, 0),
        (103, 1),
        (150, 0),
        (152, 1),
        (200, 0),
    ] {
        runtime
            .schedule_external_input(SimTime(time), NeuronId(source), 1.1)
            .unwrap();
    }
    runtime.run_until(SimTime(104)).unwrap();
    assert_eq!(runtime.network().synapse_count(), 0);
    let mut replay = runtime.diagnostic_fork().unwrap();
    runtime.run().unwrap();
    replay.run().unwrap();
    assert!(runtime.same_replay_state(&replay));
    let changes = runtime.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].time, SimTime(105));
    assert_eq!(changes[0].additions.len(), 2);
    assert!(
        runtime
            .network()
            .synapses()
            .all(|edge| edge.weight() > Weight::ZERO)
    );
    let target = runtime.network().neuron(NeuronId(2)).unwrap();
    assert_eq!(target.spike_count(), 1);
    assert_eq!(target.last_spike(), Some(SimTime(170)));
}

#[test]
fn saturated_replacement_requires_repeated_unambiguous_evidence() {
    let mut network = Network::new();
    for cell in 0..7 {
        network
            .add_neuron(neuron(cell, Polarity::Excitatory))
            .unwrap();
    }
    for (offset, (source, target)) in [(0, 5), (1, 5), (2, 6), (3, 6)].into_iter().enumerate() {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(100 + offset as u64),
                    NeuronId(source),
                    NeuronId(target),
                    Weight::new(0.75).unwrap(),
                    10,
                    true,
                )
                .unwrap(),
            )
            .unwrap();
    }
    network
        .neuron_mut(NeuronId(5))
        .unwrap()
        .set_structural_drive_clamped(1.0, 0.0, 2.0)
        .unwrap();
    let mut configuration = config(None);
    let growth = &mut configuration.pools[0];
    growth.recruitment.match_rule = RecruitmentMatch::ContinualPoolCover;
    growth.recruitment.members = vec![NeuronId(5), NeuronId(6)];
    growth.sources = (0..5).map(NeuronId).collect();
    let mut runtime = simulation(network, NoPlasticity)
        .with_recruitment_window(vec![growth.recruitment.clone()], 10)
        .unwrap()
        .with_coincident_development(configuration)
        .unwrap()
        .with_coincident_pool_replacement(std::num::NonZeroUsize::new(3).unwrap())
        .unwrap();
    runtime.set_development_auditing(true);
    for (at, pair) in [
        (50, [0, 2]),
        (100, [0, 2]),
        (150, [0, 2]),
        (200, [0, 4]),
        (250, [0, 1]),
        (300, [0, 4]),
        (350, [0, 4]),
        (400, [0, 4]),
    ] {
        for source in pair {
            runtime
                .schedule_external_input(SimTime(at), NeuronId(source), 1.1)
                .unwrap();
        }
    }
    runtime.run_until(SimTime(399)).unwrap();
    assert!(runtime.drain_development_changes().is_empty());
    runtime.run().unwrap();
    let changes = runtime.drain_development_changes();
    assert_eq!(changes.len(), 1);
    assert_eq!(changes[0].time, SimTime(405));
    let [retired] = changes[0].removals.as_slice() else {
        panic!("expected one retirement")
    };
    let [created] = changes[0].additions.as_slice() else {
        panic!("expected one acquisition")
    };
    assert_eq!(retired.id, SynapseId(101));
    assert_eq!(created.weight, retired.weight);
    assert_eq!(created.source, NeuronId(4));
    assert_eq!(created.target, retired.target);
    assert_eq!(runtime.network().synapse_count(), 4);
    assert!(
        [100, 102, 103]
            .iter()
            .all(|&id| runtime.network().synapse(SynapseId(id)).is_some())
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

#[test]
fn repeated_utility_extends_only_confirmed_edges_and_pruning_remains_finite() {
    let mut network = cells();
    for (id, from, to) in [(0, 0, 2), (1, 1, 3)] {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(from),
                    NeuronId(to),
                    Weight::new(1.1).unwrap(),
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
        Box::new(ExcitatoryCausalUtility::new()),
        RuntimeConfig::default(),
        1.0,
    )
    .unwrap()
    .with_utility_dynamics(UtilityDynamicsConfig {
        utility_tau_us: 2_000.0,
        eta: 0.3,
        eligibility_tau_us: 1.0,
    })
    .unwrap()
    .with_utility_consolidation(UtilityConsolidationConfig {
        threshold: 0.35,
        slow_tau_us: 8_000.0,
    })
    .unwrap();
    for (time, source) in [(100, 0), (100, 1), (200, 1), (300, 1)] {
        runtime
            .schedule_external_input(SimTime(time), NeuronId(source), 1.1)
            .unwrap();
    }
    runtime.run_until(SimTime(110)).unwrap();
    for edge in runtime.network().synapses() {
        assert!(edge.utility() > 0.35);
        assert_eq!(edge.utility_time_constant(2_000.0), 2_000.0);
    }
    runtime.run().unwrap();
    assert_eq!(
        runtime
            .network()
            .synapse(SynapseId(1))
            .unwrap()
            .utility_time_constant(2_000.0),
        8_000.0,
    );
    let mut pruning = PruningController::new(PruningConfig {
        pruning_threshold: 0.05,
        min_below_duration_us: 100,
        ..Default::default()
    })
    .unwrap();
    for (time, expected) in [
        (6_000, vec![SynapseId(0)]),
        (30_000, vec![SynapseId(0), SynapseId(1)]),
    ] {
        runtime
            .schedule_external_input(SimTime(time), NeuronId(0), 0.0)
            .unwrap();
        runtime.run().unwrap();
        pruning.observe(&runtime).unwrap();
        assert_eq!(
            pruning
                .candidates(&runtime)
                .unwrap()
                .iter()
                .map(|candidate| candidate.synapse_id)
                .collect::<Vec<_>>(),
            expected,
        );
    }
}
