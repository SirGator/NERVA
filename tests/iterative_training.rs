//! Training scaffolding over the iterative execution mode.
#![cfg(feature = "training")]

use std::collections::BTreeMap;

use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{
        EdgeTable, HaltingConfig, IterativeConfig, IterativeExecution, IterativeReport,
        RoutingConfig, SignalChannel,
    },
    training::{
        AdamW, BackwardKernel, GradientError, Gradients, Optimizer, OutputGradient,
        ParameterBuffers, StraightThroughBackward, Tape, TrainingCheckpoint,
    },
};

fn neuron(id: u64) -> Neuron {
    Neuron::new(
        NeuronId(id),
        Position3D::new(id as f32, 0.0, 0.0),
        Polarity::Excitatory,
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

fn cyclic_network() -> Network {
    let mut network = Network::new();
    for id in 1..=2 {
        network.add_neuron(neuron(id)).expect("unique identity");
    }
    for (id, pre, post) in [(1, 1, 2), (2, 2, 1)] {
        network
            .add_synapse(synapse(id, pre, post))
            .expect("endpoints exist");
    }
    network
}

/// The cyclic network plus a third neuron that gates the edges into neuron 2.
fn gated_network() -> Network {
    let mut network = cyclic_network();
    network.add_neuron(neuron(3)).expect("unique identity");
    network
        .add_synapse(synapse(3, 3, 2))
        .expect("endpoints exist");
    network
}

fn execution() -> IterativeExecution {
    IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            step_us: 1_000,
            halting: HaltingConfig::fixed(3),
            routing: RoutingConfig::soft(0.0, 1.0),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph")
}

fn kernel(execution: &IterativeExecution) -> StraightThroughBackward {
    StraightThroughBackward::new(execution.edges(), &execution.config().routing)
        .expect("valid routing")
}

fn backward(execution: &IterativeExecution, tape: &Tape) -> Gradients {
    kernel(execution)
        .backward(tape, &OutputGradient::ones(execution.neuron_ids().len()))
        .expect("matching shapes")
}

/// The quantity the reference kernel differentiates per step: the seeded,
/// gated aggregation of every amplitude-carrying connection.
fn gated_loss(
    edges: &EdgeTable,
    routing: &RoutingConfig,
    tape: &Tape,
    seed: &OutputGradient,
) -> f64 {
    let mut total = 0.0_f64;
    for step in tape.steps() {
        let gates = edges.gates(routing, &step.outputs_before);
        for (((channel, gate), (source, target)), amplitude) in edges
            .channels()
            .iter()
            .zip(&gates)
            .zip(edges.sources().iter().zip(edges.targets()))
            .zip(edges.amplitudes())
        {
            if !channel.carries_amplitude() || *gate <= 0.0 {
                continue;
            }
            total += f64::from(
                seed.rows[*target as usize]
                    * gate
                    * amplitude
                    * step.outputs_before[*source as usize],
            );
        }
    }
    total
}

/// The last recorded step on its own.
///
/// Earlier steps receive a transported seed, so a finite difference of the
/// seeded aggregation matches the kernel only for a step that inherits the
/// seed unchanged.
fn last_step_tape(report: &IterativeReport, initial: &[f32]) -> Tape {
    let full = Tape::from_report(report, initial);
    let mut tape = Tape::new();
    if let Some(step) = full.steps().last() {
        tape.push(step.clone());
    }
    tape
}

#[test]
fn a_tape_records_every_step_of_a_run() {
    let mut execution = execution();
    let initial = execution.outputs().to_vec();
    let report = execution
        .run(&[(NeuronId(1), 15.0)])
        .expect("run completes");
    let tape = Tape::from_report(&report, &initial);

    assert_eq!(tape.len(), 3);
    assert_eq!(tape.steps()[0].outputs_before, initial);
    assert_eq!(
        tape.steps()[1].outputs_before,
        tape.steps()[0].outputs_after
    );
    assert_eq!(tape.steps()[2].delivered.len(), 2);
    assert!(tape.steps().iter().all(|step| step.time > SimTime::ZERO));
    assert_eq!(
        tape.steps()[0].gates,
        execution
            .edges()
            .gates(&execution.config().routing, &initial),
        "the tape keeps the gates the first step used"
    );
}

#[test]
fn a_backward_kernel_turns_a_tape_into_gradients() {
    let mut execution = execution();
    let initial = execution.outputs().to_vec();
    let report = execution
        .run(&[(NeuronId(1), 15.0)])
        .expect("run completes");
    let tape = Tape::from_report(&report, &initial);

    let gradients = backward(&execution, &tape);

    assert_eq!(gradients.edges(), 2);
    assert!(gradients.is_finite());
    assert!(gradients.global_norm() > 0.0);
}

#[test]
fn a_kernel_rejects_a_seed_of_another_shape() {
    let mut execution = execution();
    let initial = execution.outputs().to_vec();
    let report = execution
        .run(&[(NeuronId(1), 15.0)])
        .expect("run completes");
    let tape = Tape::from_report(&report, &initial);

    assert_eq!(
        kernel(&execution).backward(&tape, &OutputGradient::ones(3)),
        Err(GradientError::RowMismatch {
            expected: 2,
            found: 3
        })
    );
}

#[test]
fn routing_gradients_match_finite_differences_of_the_gates() {
    let mut execution = IterativeExecution::new(
        gated_network(),
        IterativeConfig {
            step_us: 1_000,
            halting: HaltingConfig::fixed(3),
            // Mid-range gates: a saturated logistic has no slope left to check.
            routing: RoutingConfig::adaptive(0.0, 0.05, 0.05),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph");
    execution
        .set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)]))
        .expect("gate channel accepts any polarity");

    let initial = execution.outputs().to_vec();
    // A sub-threshold drive keeps the outputs positive and the gates open; a
    // spiking run resets the source and closes its gates, which leaves nothing
    // for a finite difference to compare.
    let report = execution
        .run(&[(NeuronId(1), 4.0), (NeuronId(3), 2.0)])
        .expect("run completes");
    let tape = last_step_tape(&report, &initial);
    let seed = OutputGradient::ones(execution.neuron_ids().len());
    let gradients = kernel(&execution)
        .backward(&tape, &seed)
        .expect("matching shapes");
    let edges = execution.edges().clone();
    let base = execution.config().routing;

    let epsilon = 1e-3_f32;
    for index in 0..3 {
        let mut plus = base;
        let mut minus = base;
        match index {
            0 => {
                plus.gate_bias += epsilon;
                minus.gate_bias -= epsilon;
            }
            1 => {
                plus.gate_gain += epsilon;
                minus.gate_gain -= epsilon;
            }
            _ => {
                plus.adaptive_gain += epsilon;
                minus.adaptive_gain -= epsilon;
            }
        }
        let numeric = (gated_loss(&edges, &plus, &tape, &seed)
            - gated_loss(&edges, &minus, &tape, &seed))
            / (2.0 * f64::from(epsilon));
        let analytic = f64::from(gradients.scalars()[index]);
        assert!(
            (numeric - analytic).abs() <= 1e-2 * (1.0 + analytic.abs()),
            "routing scalar {index}: numeric {numeric}, analytic {analytic}"
        );
    }

    assert!(
        gradients.scalars().iter().any(|value| value.abs() > 1e-3),
        "the comparison is vacuous without a gradient of noticeable size: {:?}",
        gradients.scalars()
    );
}

#[test]
fn weight_gradients_match_finite_differences_of_the_amplitudes() {
    let mut execution = IterativeExecution::new(
        gated_network(),
        IterativeConfig {
            step_us: 1_000,
            halting: HaltingConfig::fixed(3),
            // Mid-range gates: a saturated logistic has no slope left to check.
            routing: RoutingConfig::adaptive(0.0, 0.05, 0.05),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph");
    execution
        .set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)]))
        .expect("gate channel accepts any polarity");

    let initial = execution.outputs().to_vec();
    // A sub-threshold drive keeps the outputs positive and the gates open; a
    // spiking run resets the source and closes its gates, which leaves nothing
    // for a finite difference to compare.
    let report = execution
        .run(&[(NeuronId(1), 4.0), (NeuronId(3), 2.0)])
        .expect("run completes");
    let tape = last_step_tape(&report, &initial);
    let seed = OutputGradient::ones(execution.neuron_ids().len());
    let gradients = kernel(&execution)
        .backward(&tape, &seed)
        .expect("matching shapes");
    let edges = execution.edges().clone();
    let routing = execution.config().routing;
    let channels: BTreeMap<SynapseId, SignalChannel> = edges
        .synapse_ids()
        .iter()
        .copied()
        .zip(edges.channels().iter().copied())
        .collect();

    let epsilon = 1e-3_f32;
    for edge in 0..edges.len() {
        let id = edges.synapse_ids()[edge];
        let weight_loss = |delta: f32| {
            let mut network = execution.network().clone();
            let current = network.synapse(id).expect("synapse exists").weight().get();
            network
                .synapse_mut(id)
                .expect("synapse exists")
                .set_weight(Weight::new(current + delta).expect("valid magnitude"))
                .expect("writable weight");
            let table = EdgeTable::from_network(&network, None, &channels).expect("valid graph");
            gated_loss(&table, &routing, &tape, &seed)
        };
        let numeric = (weight_loss(epsilon) - weight_loss(-epsilon)) / (2.0 * f64::from(epsilon));
        let analytic = f64::from(gradients.edge_weights()[edge]);
        assert!(
            (numeric - analytic).abs() <= 1e-3 * (1.0 + analytic.abs()),
            "edge {edge}: numeric {numeric}, analytic {analytic}"
        );
    }

    assert!(
        gradients
            .edge_weights()
            .iter()
            .any(|value| value.abs() > 1e-3),
        "the comparison is vacuous without a gradient of noticeable size: {:?}",
        gradients.edge_weights()
    );
}

#[test]
fn an_optimizer_updates_magnitudes_inside_their_bounds() {
    let mut execution = execution();
    let report = execution
        .run(&[(NeuronId(1), 15.0)])
        .expect("run completes");
    let tape = Tape::from_report(&report, execution.outputs());
    let gradients = backward(&execution, &tape);

    let min = Weight::new(0.0).expect("valid magnitude");
    let max = Weight::new(1.0).expect("valid magnitude");
    let mut routing = execution.config().routing;
    let edges = execution.edges().clone();
    let mut parameters = ParameterBuffers::from_execution(execution.network(), &edges, &routing)
        .expect("readable parameters");
    let mut optimizer = AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");

    optimizer
        .step(&mut parameters, &gradients)
        .expect("matching shapes");
    parameters
        .write_back(execution.network_mut(), &edges, &mut routing, min, max)
        .expect("writable parameters");
    execution
        .set_channels(Default::default())
        .expect("edges refresh");

    for synapse in execution.network().synapses() {
        let weight = synapse.weight().get();
        assert!((0.0..=1.0).contains(&weight));
        assert!(synapse.signed_amplitude(Polarity::Excitatory).get() >= 0.0);
    }
    assert_eq!(optimizer.steps(), 1);
}

#[test]
fn a_checkpoint_round_trips_parameters_and_moments() {
    let mut execution = execution();
    let mut routing = execution.config().routing;
    let mut optimizer = AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
    let parameters =
        ParameterBuffers::from_execution(execution.network(), execution.edges(), &routing)
            .expect("readable parameters");

    let checkpoint =
        TrainingCheckpoint::capture(0, execution.edges(), &parameters, Some(&optimizer));
    assert_eq!(checkpoint.synapse_ids, vec![1, 2]);
    assert_eq!(checkpoint.values.len(), parameters.len());

    let edges = execution.edges().clone();
    let mut trained = parameters.clone();
    let mut gradients = Gradients::zeros(execution.edges().len());
    gradients.edge_weights_mut().copy_from_slice(&[0.5, -0.5]);
    optimizer
        .step(&mut trained, &gradients)
        .expect("matching shapes");

    let min = Weight::new(0.0).expect("valid magnitude");
    let max = Weight::new(1.0).expect("valid magnitude");
    trained
        .write_back(execution.network_mut(), &edges, &mut routing, min, max)
        .expect("writable parameters");
    assert_ne!(
        execution
            .network()
            .synapse(SynapseId(1))
            .expect("exists")
            .weight(),
        Weight::new(0.5).expect("valid magnitude")
    );

    checkpoint
        .restore(execution.network_mut(), &edges, &mut routing, min, max)
        .expect("restorable");
    assert_eq!(
        execution
            .network()
            .synapse(SynapseId(1))
            .expect("exists")
            .weight(),
        Weight::new(0.5).expect("valid magnitude")
    );

    let mut restored = AdamW::new(0.05, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
    checkpoint
        .restore_optimizer(&mut restored)
        .expect("restorable");
    assert_eq!(restored.steps(), 0);
}

#[test]
fn optimizer_state_survives_a_topology_change() {
    let mut execution = execution();
    let routing = execution.config().routing;
    let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");

    let mut parameters =
        ParameterBuffers::from_execution(execution.network(), execution.edges(), &routing)
            .expect("readable");
    let mut gradients = Gradients::zeros(execution.edges().len());
    gradients.edge_weights_mut().copy_from_slice(&[0.5, 0.5]);
    optimizer
        .step(&mut parameters, &gradients)
        .expect("matching shapes");
    optimizer
        .step(&mut parameters, &gradients)
        .expect("matching shapes");
    assert_eq!(optimizer.parameter_updates()[..2], [2, 2]);

    // Prune one connection, add a neuron and a connection into it.
    execution
        .network_mut()
        .remove_synapse(SynapseId(2))
        .expect("existing synapse");
    execution
        .network_mut()
        .add_neuron(neuron(3))
        .expect("unique identity");
    execution
        .network_mut()
        .add_synapse(synapse(3, 3, 1))
        .expect("endpoints exist");
    execution.refresh_edges().expect("re-readable topology");

    let mut parameters =
        ParameterBuffers::from_execution(execution.network(), execution.edges(), &routing)
            .expect("readable");
    let mut gradients = Gradients::zeros(execution.edges().len());
    gradients.edge_weights_mut().copy_from_slice(&[0.5, 0.5]);
    optimizer
        .step(&mut parameters, &gradients)
        .expect("matching shapes");

    // Edge order is the synapse order of the graph: the survivor first, the
    // new connection second.
    assert_eq!(
        execution.edges().synapse_ids(),
        [SynapseId(1), SynapseId(3)]
    );
    assert_eq!(optimizer.parameter_updates()[..2], [3, 1]);
    assert!(
        optimizer.first_moments()[0] > optimizer.first_moments()[1],
        "the surviving connection keeps its accumulated moment: {:?}",
        optimizer.first_moments()
    );
}
