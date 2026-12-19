//! The shared pruning policy over a step-based execution.
//!
//! `PruningController` reads its context from a runtime. This test supplies
//! that context from an `IterativeExecution` instead of an event-driven
//! `Simulation`, so both modes judge synapses with the same policy and the
//! same timers.
#![cfg(feature = "development")]

use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    development::{PruningConfig, PruningContext, PruningController},
    learning::{UtilityContext, UtilityRule},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{HaltingConfig, IterativeConfig, IterativeExecution},
};

const TAU_US: f32 = 1_000_000.0;

/// A rule that can judge excitatory sources and nothing else.
struct ExcitatoryOnly;

impl UtilityRule for ExcitatoryOnly {
    fn supports(&self, polarity: Polarity) -> bool {
        polarity == Polarity::Excitatory
    }

    fn evidence(&self, _context: &UtilityContext<'_>) -> Option<f32> {
        None
    }
}

fn neuron(id: u64, polarity: Polarity) -> Neuron {
    Neuron::new(
        NeuronId(id),
        Position3D::new(id as f32, 0.0, 0.0),
        polarity,
        None,
        NeuronConfig::default(),
        SimTime::ZERO,
    )
    .expect("valid neuron")
}

fn synapse(id: u64, pre: u64, post: u64) -> Synapse {
    Synapse::new(
        SynapseId(id),
        NeuronId(pre),
        NeuronId(post),
        Weight::new(0.5).expect("valid magnitude"),
        1,
        true,
    )
    .expect("valid synapse")
}

/// Two excitatory neurons with one connection each, plus an inhibitory
/// neuron whose connection the rule cannot judge.
fn execution() -> IterativeExecution {
    let mut network = Network::new();
    network
        .add_neuron(neuron(1, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_neuron(neuron(2, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_neuron(neuron(3, Polarity::Inhibitory))
        .expect("unique identity");
    for (id, pre, post) in [(1, 1, 2), (2, 2, 1), (3, 3, 1)] {
        network
            .add_synapse(synapse(id, pre, post))
            .expect("endpoints exist");
    }

    IterativeExecution::new(
        network,
        IterativeConfig {
            step_us: 1_000,
            halting: HaltingConfig::fixed(2),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph")
}

fn controller() -> PruningController {
    PruningController::new(PruningConfig {
        pruning_threshold: 0.05,
        min_below_duration_us: 1_000,
        prune_non_plastic: false,
    })
    .expect("valid configuration")
}

#[test]
fn a_step_based_execution_prunes_with_the_shared_policy() {
    let mut execution = execution();
    let rule = ExcitatoryOnly;
    let mut controller = controller();

    // The host writes the utility evidence; the policy only reads it.
    for id in [SynapseId(1), SynapseId(2), SynapseId(3)] {
        execution
            .network_mut()
            .synapse_mut(id)
            .expect("existing synapse")
            .update_utility(0.0, 1.0, SimTime::ZERO, TAU_US)
            .expect("valid sample");
    }

    execution.run(&[]).expect("run completes");
    let context = PruningContext {
        network: execution.network(),
        now: execution.state().time(),
        utility_tau_us: TAU_US,
        utility_rule: &rule,
    };

    controller.observe_in(context).expect("observable");
    let candidates = controller.candidates_in(context).expect("candidates");

    // The rule cannot judge the inhibitory source, so its connection is
    // exempt even though its utility memory is zero.
    assert_eq!(
        candidates.iter().map(|c| c.synapse_id).collect::<Vec<_>>(),
        [SynapseId(1), SynapseId(2)]
    );
    assert!(controller.below_threshold_since(SynapseId(3)).is_none());
}

#[test]
fn utility_above_the_threshold_starts_no_timer() {
    let mut execution = execution();
    let rule = ExcitatoryOnly;
    let mut controller = controller();

    execution
        .network_mut()
        .synapse_mut(SynapseId(1))
        .expect("existing synapse")
        .update_utility(0.5, 1.0, SimTime::ZERO, TAU_US)
        .expect("valid sample");
    execution
        .network_mut()
        .synapse_mut(SynapseId(2))
        .expect("existing synapse")
        .update_utility(0.0, 1.0, SimTime::ZERO, TAU_US)
        .expect("valid sample");

    execution.run(&[]).expect("run completes");
    let context = PruningContext {
        network: execution.network(),
        now: execution.state().time(),
        utility_tau_us: TAU_US,
        utility_rule: &rule,
    };
    controller.observe_in(context).expect("observable");

    assert!(controller.below_threshold_since(SynapseId(1)).is_none());
    assert!(controller.below_threshold_since(SynapseId(2)).is_some());
}
