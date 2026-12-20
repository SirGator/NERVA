//! Atomic structural changes of the step-based execution mode.

use std::collections::BTreeMap;

use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{
        HaltingConfig, IterativeConfig, IterativeExecution, SignalChannel, StructuralError,
        StructuralPlan,
    },
};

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

/// Two excitatory neurons connected in both directions.
fn execution() -> IterativeExecution {
    let mut network = Network::new();
    network
        .add_neuron(neuron(1, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_neuron(neuron(2, Polarity::Excitatory))
        .expect("unique identity");
    for (id, pre, post) in [(1, 1, 2), (2, 2, 1)] {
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

fn topology(execution: &IterativeExecution) -> (usize, usize, Vec<SynapseId>) {
    (
        execution.network().neuron_count(),
        execution.network().synapse_count(),
        execution.edges().synapse_ids().to_vec(),
    )
}

#[test]
fn a_plan_applies_births_and_removals() {
    let mut execution = execution();
    let plan = StructuralPlan {
        neurons: vec![neuron(3, Polarity::Excitatory)],
        synapses: vec![synapse(3, 3, 1)],
        removed_synapses: vec![SynapseId(2)],
        removed_neurons: Vec::new(),
    };

    let outcome = plan.apply(&mut execution).expect("valid plan");

    assert_eq!(outcome.neurons_added, 1);
    assert_eq!(outcome.synapses_added, 1);
    assert_eq!(outcome.synapses_removed, 1);
    assert_eq!(outcome.neurons_removed, 0);
    assert_eq!(
        topology(&execution),
        (3, 2, vec![SynapseId(1), SynapseId(3)])
    );
    assert_eq!(execution.edges().rows(), 3);
    execution.run(&[]).expect("the new topology runs");
}

#[test]
fn a_neuron_leaves_with_its_connections() {
    let mut execution = execution();
    let plan = StructuralPlan {
        neurons: Vec::new(),
        synapses: Vec::new(),
        removed_synapses: vec![SynapseId(1), SynapseId(2)],
        removed_neurons: vec![NeuronId(2)],
    };

    plan.apply(&mut execution).expect("valid plan");

    assert_eq!(topology(&execution), (1, 0, Vec::new()));
    execution.run(&[]).expect("the reduced topology runs");
}

#[test]
fn an_invalid_plan_leaves_the_graph_unchanged() {
    let mut execution = execution();
    let before = topology(&execution);

    let connected = StructuralPlan {
        removed_neurons: vec![NeuronId(2)],
        ..StructuralPlan::default()
    };
    assert_eq!(
        connected.apply(&mut execution),
        Err(StructuralError::NeuronStillConnected {
            neuron_id: NeuronId(2),
            remaining: 2
        })
    );

    let dangling = StructuralPlan {
        synapses: vec![synapse(3, 1, 9)],
        ..StructuralPlan::default()
    };
    assert_eq!(
        dangling.apply(&mut execution),
        Err(StructuralError::UnknownEndpoint {
            synapse: SynapseId(3),
            neuron: NeuronId(9)
        })
    );

    let existing = StructuralPlan {
        neurons: vec![neuron(1, Polarity::Excitatory)],
        ..StructuralPlan::default()
    };
    assert_eq!(
        existing.apply(&mut execution),
        Err(StructuralError::NeuronExists(NeuronId(1)))
    );

    let missing = StructuralPlan {
        removed_synapses: vec![SynapseId(7)],
        ..StructuralPlan::default()
    };
    assert_eq!(
        missing.apply(&mut execution),
        Err(StructuralError::MissingSynapse(SynapseId(7)))
    );

    // A connection into a neuron the plan removes is contradictory.
    let contradictory = StructuralPlan {
        synapses: vec![synapse(3, 1, 2)],
        removed_synapses: vec![SynapseId(1), SynapseId(2)],
        removed_neurons: vec![NeuronId(2)],
        ..StructuralPlan::default()
    };
    assert_eq!(
        contradictory.apply(&mut execution),
        Err(StructuralError::UnknownEndpoint {
            synapse: SynapseId(3),
            neuron: NeuronId(2)
        })
    );

    assert_eq!(topology(&execution), before);
}

#[test]
fn a_failing_edge_table_rolls_the_graph_back() {
    let mut execution = execution();
    let before = topology(&execution);

    // The channel of the upcoming connection contradicts its inhibitory
    // source, so re-reading the edge table fails after the graph changed.
    execution
        .set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Excitatory)]))
        .expect("the current graph stays readable");

    execution.step(&[(NeuronId(1), 0.1)]).unwrap();
    let state = execution.state().clone();

    let plan = StructuralPlan {
        neurons: vec![neuron(3, Polarity::Inhibitory)],
        synapses: vec![synapse(3, 3, 1)],
        ..StructuralPlan::default()
    };

    assert!(matches!(
        plan.apply(&mut execution),
        Err(StructuralError::Execution(_))
    ));
    assert_eq!(topology(&execution), before);
    assert_eq!(execution.state(), &state);
}

#[test]
fn an_empty_plan_changes_nothing() {
    let mut execution = execution();
    let before = topology(&execution);
    let plan = StructuralPlan::default();

    assert!(plan.is_empty());
    assert_eq!(plan.len(), 0);
    assert_eq!(
        plan.apply(&mut execution)
            .expect("empty plan")
            .neurons_added,
        0
    );
    assert_eq!(topology(&execution), before);
}
