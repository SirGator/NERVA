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

#[test]
fn continuous_bptt_matches_finite_differences_on_a_cycle() {
    use nerva::core::{
        continuous::{ContinuousParams, SlowState},
        gated::UpdateGate,
    };

    let run = |[
        memory,
        bias,
        amplitude,
        weight,
        recurrent,
        gate_input,
        gate_bias,
        retention,
        input_gain,
        coupling,
    ]: [f32; 10],
               gated: bool,
               multistate: bool| {
        let gate = gated.then_some(UpdateGate {
            recurrent,
            input: gate_input,
            bias: gate_bias,
        });
        let mut graph = cyclic_network();
        graph
            .synapse_mut(SynapseId(1))
            .unwrap()
            .set_weight(Weight::new(weight).unwrap())
            .unwrap();
        let mut execution = IterativeExecution::new_continuous(
            graph,
            IterativeConfig {
                halting: HaltingConfig::fixed(4),
                routing: RoutingConfig::adaptive(0.1, 0.7, 0.2),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory,
                bias,
                gate,
                slow: multistate.then_some(SlowState {
                    retention,
                    input_gain,
                    coupling,
                }),
                ..ContinuousParams::default()
            },
        )
        .unwrap();
        let report = execution.run(&[(NeuronId(1), amplitude)]).unwrap();
        assert_eq!(report.steps, 4);
        let tape = Tape::from_report(&report, &[0.0; 2]);
        let loss = report.outputs[1];
        assert_eq!(execution.run(&[(NeuronId(1), amplitude)]).unwrap().steps, 4);
        let derivatives = kernel(&execution)
            .backward_continuous(&tape, &OutputGradient::new(vec![0.0, 1.0]))
            .unwrap();
        (loss, derivatives)
    };

    let values = [0.35, 0.07, 0.4, 0.5, 0.27, -0.3, 0.1, 0.85, 0.3, -0.4];
    let epsilon = 1e-3;
    for (gated, multistate) in [(false, false), (true, false), (false, true), (true, true)] {
        let (loss, gradients) = run(values, gated, multistate);
        assert!(loss > 0.0);
        let analytical = [
            gradients.memory,
            gradients.bias,
            gradients.input_seeds.iter().map(|row| row[0]).sum(),
            gradients.graph.edge_weights()[0],
            gradients.gate[0],
            gradients.gate[1],
            gradients.gate[2],
            gradients.slow[0],
            gradients.slow[1],
            gradients.slow[2],
        ];
        for (index, expected) in analytical.into_iter().enumerate() {
            let mut plus = values;
            let mut minus = values;
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let numerical = (run(plus, gated, multistate).0 - run(minus, gated, multistate).0)
                / (2.0 * epsilon);
            assert!(
                (numerical - expected).abs() < 2e-4,
                "gated={gated}, multistate={multistate}, parameter {index}: {numerical} vs {expected}"
            );
        }
    }
}

#[test]
fn continuous_state_is_remapped_and_invalid_updates_are_rejected() {
    use nerva::core::continuous::{Activation, ContinuousParams, SlowState};

    let params = ContinuousParams {
        activation: Activation::Identity,
        slow: Some(SlowState {
            retention: 0.8,
            input_gain: 0.5,
            coupling: 0.0,
        }),
        ..ContinuousParams::default()
    };
    let mut execution =
        IterativeExecution::new_continuous(cyclic_network(), IterativeConfig::default(), params)
            .unwrap();
    let input_id = NeuronId(2);
    execution.step(&[(input_id, 0.4)]).unwrap();
    let state = execution.state().clone();
    assert!(execution.step(&[(input_id, f32::NAN)]).is_err());
    assert_eq!(*execution.state(), state);
    assert_eq!(execution.slow_states(), &[0.0, 0.2]);
    assert!(
        execution
            .set_continuous_params(ContinuousParams {
                memory: f32::INFINITY,
                ..params
            })
            .is_err()
    );
    assert_eq!(execution.continuous_params(), Some(params));

    for id in [SynapseId(1), SynapseId(2)] {
        execution.network_mut().remove_synapse(id).unwrap();
    }
    execution.network_mut().remove_neuron(NeuronId(1)).unwrap();
    execution.network_mut().add_neuron(neuron(3)).unwrap();
    execution.refresh_edges().unwrap();
    assert_eq!(execution.outputs(), [0.4, 0.0]);
    assert_eq!(execution.slow_states(), &[0.2, 0.0]);
    execution.reset().unwrap();
    assert_eq!(execution.outputs(), [0.0; 2]);
    assert_eq!(execution.slow_states(), &[0.0; 2]);
    assert_eq!(execution.state().time(), state.time());
}

#[test]
fn convergence_accounts_for_the_internal_state() {
    use nerva::core::{
        continuous::{ContinuousParams, SlowState},
        gated::UpdateGate,
    };

    let mut execution = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig::convergence(1, 3, 0.01),
            ..IterativeConfig::default()
        },
        ContinuousParams {
            gate: Some(UpdateGate {
                bias: -1000.0,
                ..UpdateGate::default()
            }),
            slow: Some(SlowState {
                retention: 0.9,
                input_gain: 0.5,
                coupling: 0.2,
            }),
            ..ContinuousParams::default()
        },
    )
    .unwrap();
    let report = execution.run(&[(NeuronId(1), 1.0)]).unwrap();
    assert_eq!(report.outputs, [0.0; 2]);
    assert_eq!(report.steps, 3);
    assert!(execution.slow_states()[0] > 1.0);
}

#[test]
fn stochastic_bptt_uses_replayable_samples_and_differentiates_noise_scale() {
    use nerva::core::{
        continuous::ContinuousParams,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    for distribution in [NoiseDistribution::Uniform, NoiseDistribution::Gaussian] {
        let run = |deviation, seed| {
            let mut execution = IterativeExecution::new_continuous(
                cyclic_network(),
                IterativeConfig {
                    halting: HaltingConfig::fixed(4),
                    routing: RoutingConfig::soft(0.0, 0.7),
                    ..IterativeConfig::default()
                },
                ContinuousParams {
                    memory: 0.3,
                    noise: Some(AdditiveNoise {
                        distribution,
                        deviation,
                    }),
                    ..ContinuousParams::default()
                },
            )
            .unwrap();
            execution.set_noise_stream_state(seed);
            let initial = execution.noise_stream_state();
            // The bad second row must not consume samples drawn for the first.
            assert!(execution.step(&[(NeuronId(2), f32::NAN)]).is_err());
            assert_eq!(execution.noise_stream_state(), initial);
            let report = execution.run(&[(NeuronId(1), 0.25)]).unwrap();
            let tape = Tape::from_report(&report, &[0.0; 2]);
            let gradient = kernel(&execution)
                .backward_continuous(&tape, &OutputGradient::new(vec![0.0, 1.0]))
                .unwrap();
            let advanced = execution.noise_stream_state();
            assert_ne!(advanced, initial);
            execution.reset().unwrap();
            assert_eq!(execution.noise_stream_state(), advanced);
            (report, gradient)
        };

        let deviation = 0.15;
        let (report, gradient) = run(deviation, 31);
        assert_eq!(report, run(deviation, 31).0);
        assert_ne!(report.outputs, run(deviation, 32).0.outputs);
        let epsilon = 1e-3;
        let plus = run(deviation + epsilon, 31).0.outputs[1];
        let minus = run(deviation - epsilon, 31).0.outputs[1];
        assert!(((plus - minus) / (2.0 * epsilon) - gradient.noise).abs() < 2e-4);
    }
}

#[test]
fn budgeted_routing_switches_paths_on_the_same_cycle() {
    use std::num::NonZeroUsize;

    use nerva::core::continuous::{Activation, ContinuousParams};

    let mut graph = gated_network();
    graph.add_neuron(neuron(4)).unwrap();
    graph.add_synapse(synapse(4, 4, 2)).unwrap();

    let mut execution = IterativeExecution::new_continuous(
        graph,
        IterativeConfig {
            halting: HaltingConfig::fixed(1),
            routing: RoutingConfig::adaptive(0.0, 1.0, 0.1).with_incoming_budget(NonZeroUsize::MIN),
            ..IterativeConfig::default()
        },
        ContinuousParams {
            activation: Activation::Identity,
            ..ContinuousParams::default()
        },
    )
    .unwrap();
    execution
        .set_channels(BTreeMap::from([(SynapseId(4), SignalChannel::Gate)]))
        .unwrap();
    // Equal initial activities select the earlier identity. The gate-only edge
    // remains available and does not compete for the single amplitude slot.
    assert!(execution.gates()[0] > 0.0 && execution.gates()[2] == 0.0);
    assert!(execution.gates()[3] > 0.0);
    let ids = execution.edges().synapse_ids().to_vec();

    execution
        .run(&[(NeuronId(1), 0.7), (NeuronId(3), 0.1)])
        .unwrap();
    let initial = execution.outputs().to_vec();
    let first = execution.run(&[(NeuronId(3), 1.0)]).unwrap();
    let first_step = &first.step_reports[0];
    assert!(first_step.delivered[0] > 0.0);
    assert_eq!(first_step.delivered[2], 0.0);

    let gradient = kernel(&execution)
        .backward_continuous(
            &Tape::from_report(&first, &initial),
            &OutputGradient::new(vec![0.0, 1.0, 0.0, 0.0]),
        )
        .unwrap();
    assert!(gradient.graph.edge_weights()[0] > 0.0);
    assert_eq!(gradient.graph.edge_weights()[2], 0.0);

    let second = execution.run(&[]).unwrap();
    let second_step = &second.step_reports[0];
    assert_eq!(second_step.delivered[0], 0.0);
    assert!(second_step.delivered[2] > 0.0);
    assert!(
        second_step.delivered[1] > 0.0,
        "return edge reuses the first neuron"
    );
    assert_eq!(second_step.aggregated_edges, 2);
    assert_eq!(execution.edges().synapse_ids(), ids);
}

#[test]
fn recorded_growth_uses_the_same_birth_time_as_serial_transitions() {
    use nerva::{core::continuous::ContinuousParams, training::GradientGrowth};
    let mut lane = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            step_us: 37,
            start_time: SimTime::from_micros(81),
            ..Default::default()
        },
        ContinuousParams::default(),
    )
    .unwrap();
    let mut g = Gradients::zeros(2);
    g.edge_weights_mut().copy_from_slice(&[-0.2, -0.5]);
    let rule = GradientGrowth {
        minimum_descent: 0.1,
        max_neurons: 3,
        initial_weight: Weight::new(0.05).unwrap(),
    };
    let plan = |ticks| rule.plan_after_recording(
        &lane, &g, NeuronConfig::default(), NeuronId(10), SynapseId(30), ticks,
    );
    let device = plan(32).unwrap();
    assert!(plan(u64::MAX).is_err());
    assert!(plan(u64::MAX / 37).is_err());
    assert_eq!(lane.state().time(), SimTime::from_micros(81));
    for _ in 0..32 {
        lane.tick_inference(&[]).unwrap();
    }
    let serial = rule
        .plan_after(&lane, &g, NeuronConfig::default(), NeuronId(10), SynapseId(30))
        .unwrap();
    assert_eq!(device, serial);
}

#[test]
fn negative_weight_gradient_births_a_relay_and_preserves_optimizer_history() {
    use nerva::{core::continuous::ContinuousParams, training::GradientGrowth};

    let mut execution = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig::default(),
        ContinuousParams::default(),
    )
    .unwrap();
    let mut gradients = Gradients::zeros(2);
    gradients.edge_weights_mut().copy_from_slice(&[-0.2, -0.5]);
    let params = |execution: &IterativeExecution| {
        ParameterBuffers::from_execution(
            execution.network(),
            execution.edges(),
            &execution.config().routing,
        )
        .unwrap()
    };
    let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).unwrap();
    optimizer.step(&mut params(&execution), &gradients).unwrap();

    let growth = GradientGrowth {
        minimum_descent: 0.1,
        max_neurons: 3,
        initial_weight: Weight::new(0.05).unwrap(),
    };
    let plan = growth
        .plan(&execution, &gradients, NeuronConfig::default())
        .unwrap();
    assert_eq!(plan.neurons[0].id(), NeuronId(3));
    assert_eq!(
        (plan.synapses[0].pre(), plan.synapses[0].post()),
        (NeuronId(2), NeuronId(3))
    );
    assert_eq!(
        (plan.synapses[1].pre(), plan.synapses[1].post()),
        (NeuronId(3), NeuronId(1))
    );
    assert_eq!(execution.network().neuron_count(), 2);

    let outcome = plan.apply(&mut execution).unwrap();
    assert_eq!((outcome.neurons_added, outcome.synapses_added), (1, 2));
    assert!(execution.network().synapse(SynapseId(2)).is_some());
    optimizer.align(&params(&execution));
    assert_eq!(optimizer.parameter_updates(), &[1, 1, 0, 0, 1, 1, 1]);
    assert!(
        growth
            .plan(&execution, &Gradients::zeros(4), NeuronConfig::default())
            .unwrap()
            .is_empty()
    );
}

#[test]
fn gradient_pruning_keeps_protected_directions_and_drops_orphan_identity() {
    use nerva::{core::continuous::ContinuousParams, training::GradientPruning};

    let mut graph = cyclic_network();
    graph.add_neuron(neuron(3)).unwrap();
    graph.add_synapse(synapse(3, 1, 3)).unwrap();
    graph.add_synapse(synapse(4, 3, 2)).unwrap();
    let mut execution = IterativeExecution::new_continuous(
        graph,
        IterativeConfig::default(),
        ContinuousParams::default(),
    )
    .unwrap();
    let mut gradients = Gradients::zeros(4);
    gradients
        .edge_weights_mut()
        .copy_from_slice(&[0.9, 0.01, 0.1, 0.15]);

    let parameters = |execution: &IterativeExecution| {
        ParameterBuffers::from_execution(
            execution.network(),
            execution.edges(),
            &execution.config().routing,
        )
        .unwrap()
    };
    let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).unwrap();
    optimizer
        .step(&mut parameters(&execution), &gradients)
        .unwrap();

    let policy = GradientPruning {
        max_weight: Weight::new(0.5).unwrap(),
        max_importance: 0.08,
        max_removals: 2,
    };
    let plan = policy
        .plan(&execution, &gradients, &[NeuronId(1), NeuronId(2)])
        .unwrap();
    assert_eq!(plan.removed_synapses, [SynapseId(3), SynapseId(4)]);
    assert_eq!(plan.removed_neurons, [NeuronId(3)]);
    plan.apply(&mut execution).unwrap();
    optimizer.align(&parameters(&execution));
    assert_eq!(
        optimizer.moment_synapse_ids(),
        &[SynapseId(1), SynapseId(2)]
    );
    assert_eq!(optimizer.parameter_updates(), &[1; 5]);
}

#[test]
fn continuous_gain_bounds_two_trajectories_with_smooth_routing() {
    use nerva::{
        core::{
            continuous::{ContinuousParams, SlowState},
            gated::UpdateGate,
        },
        runtime::iterative::stability::continuous_bounds,
    };

    let make = |routing, gate| {
        let mut execution = IterativeExecution::new_continuous(
            gated_network(),
            IterativeConfig {
                routing,
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory: 0.1,
                gate,
                slow: Some(SlowState {
                    retention: 0.3,
                    input_gain: 0.2,
                    coupling: 0.25,
                }),
                ..ContinuousParams::default()
            },
        )
        .unwrap();
        execution
            .set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)]))
            .unwrap();
        execution
    };

    let routing = RoutingConfig::adaptive(0.1, 0.2, 0.15);
    let update_gate = UpdateGate {
        recurrent: 0.04,
        input: 0.02,
        bias: 0.2,
    };
    for gate in [None, Some(update_gate)] {
        let mut left = make(routing, gate);
        let mut right = make(routing, gate);
        let bounds = continuous_bounds(&left, 0.8).unwrap();
        let factor = bounds.contraction_factor.unwrap();
        assert!(factor < 1.0);
        left.step(&[(NeuronId(1), 0.8), (NeuronId(3), -0.5)])
            .unwrap();
        right
            .step(&[(NeuronId(1), -0.3), (NeuronId(3), 0.4)])
            .unwrap();
        let distance = |left: &IterativeExecution, right: &IterativeExecution| {
            left.outputs()
                .iter()
                .chain(left.slow_states())
                .zip(right.outputs().iter().chain(right.slow_states()))
                .map(|(left, right)| f64::from(*left - *right).abs())
                .fold(0.0, f64::max)
        };
        for _ in 0..8 {
            let before = distance(&left, &right);
            left.step(&[(NeuronId(1), 0.25)]).unwrap();
            right.step(&[(NeuronId(1), 0.25)]).unwrap();
            assert!(distance(&left, &right) <= factor * before + 1e-7);
            assert!(
                left.slow_states()
                    .iter()
                    .all(|value| f64::from(value.abs()) <= bounds.slow_bound.unwrap())
            );
        }
    }

    let budgeted = routing.with_incoming_budget(std::num::NonZeroUsize::MIN);
    let bounds = continuous_bounds(&make(budgeted, Some(update_gate)), 0.8).unwrap();
    assert!(bounds.slow_bound.is_some());
    assert_eq!(bounds.contraction_factor, None);
}

#[test]
fn inference_without_recording_keeps_state_halting_and_noise_exact() {
    use nerva::core::{
        continuous::{ContinuousParams, SlowState},
        gated::UpdateGate,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    let make = || {
        IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                halting: HaltingConfig::fixed(4),
                routing: RoutingConfig::adaptive(0.1, 0.3, 0.1),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                gate: Some(UpdateGate {
                    recurrent: 0.1,
                    input: 0.2,
                    bias: 0.0,
                }),
                slow: Some(SlowState {
                    retention: 0.8,
                    input_gain: 0.3,
                    coupling: 0.1,
                }),
                noise: Some(AdditiveNoise {
                    distribution: NoiseDistribution::Gaussian,
                    deviation: 0.01,
                }),
                ..ContinuousParams::default()
            },
        )
        .unwrap()
    };
    let mut recorded = make();
    let mut lightweight = make();
    for input in [0.2, -0.5, 0.7] {
        let input = [(NeuronId(1), input)];
        let full = recorded.run(&input).unwrap();
        let inference = lightweight.run_inference(&input).unwrap();
        assert_eq!(
            (inference.steps, inference.halt, inference.updates),
            (full.steps, full.halt, full.updates)
        );
        assert_eq!(lightweight.outputs(), full.outputs);
        assert_eq!(lightweight.slow_states(), recorded.slow_states());
        assert_eq!(
            lightweight.noise_stream_state(),
            recorded.noise_stream_state()
        );
    }
}

#[test]
fn continuous_bptt_crosses_run_boundaries_for_both_states() {
    use nerva::core::continuous::{Activation, ContinuousParams, SlowState};

    let run = |first_input| {
        let mut graph = Network::new();
        graph.add_neuron(neuron(1)).unwrap();
        let mut execution = IterativeExecution::new_continuous(
            graph,
            IterativeConfig {
                halting: HaltingConfig::fixed(1),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                activation: Activation::Identity,
                memory: 0.3,
                slow: Some(SlowState {
                    retention: 0.8,
                    input_gain: 0.45,
                    coupling: 0.4,
                }),
                ..ContinuousParams::default()
            },
        )
        .unwrap();
        let first = execution.run(&[(NeuronId(1), first_input)]).unwrap();
        let second = execution.run(&[]).unwrap();
        let kernel = kernel(&execution);
        let suffix = kernel
            .backward_continuous(
                &Tape::from_report(&second, &first.outputs),
                &OutputGradient::ones(1),
            )
            .unwrap();
        assert_ne!(suffix.initial_seed[0], 0.0);
        assert_ne!(suffix.initial_slow_seed[0], 0.0);
        let prefix = kernel
            .backward_continuous_with_state(
                &Tape::from_report(&first, &[0.0]),
                &OutputGradient::new(suffix.initial_seed),
                &suffix.initial_slow_seed,
            )
            .unwrap();
        (second.outputs[0], prefix.input_seeds[0][0])
    };

    let epsilon = 1e-3;
    let numerical = (run(0.7 + epsilon).0 - run(0.7 - epsilon).0) / (2.0 * epsilon);
    assert!((numerical - run(0.7).1).abs() < 5e-5);
}

#[test]
fn continuous_aggregation_preserves_order_and_signed_zero() {
    use nerva::core::continuous::{Activation, ContinuousParams};

    let mut execution = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig::default(),
        ContinuousParams {
            activation: Activation::Identity,
            bias: -0.0,
            ..ContinuousParams::default()
        },
    )
    .unwrap();
    // Row one sees ordered cancellation; row two sees the empty sum's sign.
    let first = execution
        .step(&[
            (NeuronId(1), 1.0e20),
            (NeuronId(1), -1.0e20),
            (NeuronId(1), 0.125),
        ])
        .unwrap();
    assert_eq!(first.outputs[0], 0.125);
    let transitions = first.continuous.unwrap().1;
    let previous = 0.0_f32;
    let expected = 0.0 * previous + std::iter::empty::<f32>().sum::<f32>() + -0.0;
    assert_eq!(transitions[1].pre_activation.to_bits(), expected.to_bits());

    let second = execution
        .step(&[(NeuronId(2), 1.0e20), (NeuronId(2), -1.0e20)])
        .unwrap();
    assert!(second.delivered[0] > 0.0);
    // The synaptic amplitude precedes external contributions to the same row.
    assert_eq!(second.outputs[1], 0.0);
}

#[test]
fn local_oja_updates_only_plastic_weights_and_uses_recorded_gates() {
    use nerva::training::{LocalOja, LocalUpdates, UnrolledStep};

    let mut network = cyclic_network();
    network.synapse_mut(SynapseId(2)).unwrap().set_plastic(false);
    let execution = IterativeExecution::new(network, IterativeConfig::default()).unwrap();
    let mut weights = ParameterBuffers::from_execution(
        execution.network(),
        execution.edges(),
        &execution.config().routing,
    )
    .unwrap();
    weights.weights_mut().fill(0.6);
    let mut tape = Tape::new();
    for (step, gate) in [(1, 0.5), (2, 0.0)] {
        tape.push(UnrolledStep {
            step,
            time: SimTime::ZERO,
            outputs_before: vec![0.75, 0.75],
            outputs_after: vec![0.5, 0.5],
            gates: vec![gate, gate],
            delivered: vec![0.0; 2],
        });
    }

    let mut local = LocalUpdates::new(LocalOja { learning_rate: 0.25 }, &execution).unwrap();
    local.observe(&tape).unwrap();
    local.apply(&mut weights).unwrap();

    let plastic = weights.synapse_ids().iter().position(|&id| id == SynapseId(1)).unwrap();
    let sensitivity = execution.edges().weight_sensitivities()[plastic];
    let expected = 0.6 + 0.25 * 0.5 * 0.5 * (sensitivity * 0.75 - 0.5 * 0.5) / 2.0;
    assert!((weights.weights()[plastic] - expected).abs() < 1e-6);
    assert_eq!(weights.weights()[1 - plastic], 0.6);
}

#[test]
fn weighted_distance_certifies_a_two_state_transition() {
    use nerva::{
        core::continuous::{ContinuousParams, SlowState},
        runtime::iterative::stability::{
            StabilityError, continuous_bounds, continuous_weighted_bounds,
        },
    };

    let make = || {
        IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                routing: RoutingConfig::default(),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory: 0.1,
                slow: Some(SlowState { retention: 0.8, input_gain: 0.04, coupling: 1.0 }),
                ..ContinuousParams::default()
            },
        )
        .unwrap()
    };
    let mut left = make();
    let mut right = make();
    let scale = 0.25;
    let ordinary = continuous_bounds(&left, 0.8).unwrap();
    let weighted = continuous_weighted_bounds(&left, 0.8, scale).unwrap();
    let factor = weighted.contraction_factor.unwrap();
    assert!((ordinary.contraction_factor.unwrap() - 1.42).abs() < 1e-6);
    assert!((factor - 0.88).abs() < 1e-6);
    assert_eq!(ordinary.slow_bound, weighted.slow_bound);
    assert_eq!(
        continuous_weighted_bounds(&left, 0.8, 0.0),
        Err(StabilityError::InvalidSlowScale),
    );

    let distance = |left: &IterativeExecution, right: &IterativeExecution| {
        left.outputs().iter().zip(right.outputs())
            .map(|(&a, &b)| f64::from(a - b).abs())
            .chain(left.slow_states().iter().zip(right.slow_states())
                .map(|(&a, &b)| f64::from(a - b).abs() / f64::from(scale)))
            .fold(0.0, f64::max)
    };
    left.step(&[(NeuronId(1), 0.8)]).unwrap();
    right.step(&[(NeuronId(1), -0.5)]).unwrap();
    for _ in 0..8 {
        let before = distance(&left, &right);
        left.step(&[(NeuronId(2), 0.3)]).unwrap();
        right.step(&[(NeuronId(2), 0.3)]).unwrap();
        assert!(distance(&left, &right) <= factor * before + 1e-7);
    }
}

#[test]
fn fixed_point_stopping_controls_weighted_state_error() {
    use nerva::{
        core::continuous::{ContinuousParams, SlowState},
        runtime::iterative::stability::run_to_fixed_point,
    };

    let make = |steps| {
        IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                halting: HaltingConfig::fixed(steps),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory: 0.1,
                slow: Some(SlowState { retention: 0.8, input_gain: 0.04, coupling: 1.0 }),
                ..ContinuousParams::default()
            },
        )
        .unwrap()
    };
    let input = [(NeuronId(1), 0.3), (NeuronId(1), 0.1)];
    let mut reference = make(150);
    reference.run(&input).unwrap();
    let mut adaptive = make(80);
    let scale = 0.25;
    let tolerance = 1e-4;
    let result = run_to_fixed_point(&mut adaptive, &input, tolerance, scale).unwrap();
    assert!(result.target_reached);
    assert!(result.steps < 80);
    assert!(result.estimated_error_bound <= tolerance);
    let error = reference.outputs().iter().zip(adaptive.outputs())
        .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs())
        .chain(reference.slow_states().iter().zip(adaptive.slow_states())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs() / f64::from(scale)))
        .fold(0.0, f64::max);
    assert!(error <= result.estimated_error_bound + 1e-7);

    let result = run_to_fixed_point(&mut make(2), &input, tolerance, scale).unwrap();
    assert!(!result.target_reached);
    assert_eq!(result.steps, 2);
}

#[test]
fn disabled_edges_keep_their_ids_without_transmitting_or_modulating() {
    use nerva::core::continuous::{Activation, ContinuousParams};

    let mut network = gated_network();
    for id in [SynapseId(2), SynapseId(3)] {
        network.synapse_mut(id).unwrap().set_enabled(false);
    }
    let params = ContinuousParams { activation: Activation::Identity, memory: 0.0, ..ContinuousParams::default() };
    let config = IterativeConfig {
        halting: HaltingConfig::fixed(2),
        ..IterativeConfig::default()
    };
    let mut execution = IterativeExecution::new_continuous(network, config, params).unwrap();
    execution.set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)])).unwrap();
    let input = [(NeuronId(1), 0.8), (NeuronId(3), 0.3)];
    let run = execution.run(&input).unwrap();
    assert_eq!(execution.edges().enabled(), &[true, false, false]);
    assert_eq!(run.step_reports[1].gates, vec![1.0, 0.0, 0.0]);
    assert_eq!(run.step_reports[1].delivered, vec![0.4, 0.0, 0.0]);
    let tape = Tape::from_report(&run, &[0.0; 3]);
    let kernel = StraightThroughBackward::new(execution.edges(), &execution.config().routing).unwrap();
    let gradient = kernel.backward_continuous(&tape, &OutputGradient::new(vec![0.0, 1.0, 0.0])).unwrap();
    assert_eq!(gradient.graph.edge_weights(), &[0.8, 0.0, 0.0]);
    assert_eq!(gradient.input_seeds[0][2], 0.0);

    execution.network_mut().synapse_mut(SynapseId(3)).unwrap().set_enabled(true);
    execution.refresh_edges().unwrap();
    assert_eq!(execution.edges().synapse_ids(), &[SynapseId(1), SynapseId(2), SynapseId(3)]);
    let run = execution.run(&input).unwrap();
    assert!(run.step_reports[1].gates[0] < 1.0);
    assert_eq!(run.step_reports[1].gates[1], 0.0);
}

#[test]
fn continuous_neuron_offset_gradients_match_finite_differences_in_a_cycle() {
    use nerva::core::{continuous::ContinuousParams, gated::UpdateGate};

    let make = |bias: [f32; 2], memory: [f32; 2]| {
        let mut execution = IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                halting: HaltingConfig::fixed(3),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory: 0.2,
                gate: Some(UpdateGate { recurrent: 0.1, input: 0.4, bias: 0.3 }),
                ..ContinuousParams::default()
            },
        ).unwrap();
        execution.set_continuous_bias_offsets(BTreeMap::from([
            (NeuronId(1), bias[0]), (NeuronId(2), bias[1]),
        ])).unwrap();
        execution.set_continuous_memory_offsets(BTreeMap::from([
            (NeuronId(1), memory[0]), (NeuronId(2), memory[1]),
        ])).unwrap();
        execution
    };
    let bias = [0.07, -0.02];
    let memory = [0.16, -0.05];
    let input = [(NeuronId(1), 0.3)];
    let mut execution = make(bias, memory);
    let run = execution.run(&input).unwrap();
    let kernel = StraightThroughBackward::new(execution.edges(), &execution.config().routing).unwrap();
    let tape = Tape::from_report(&run, &[0.0; 2]);
    let derivative = kernel.backward_continuous(&tape, &OutputGradient::new(vec![0.4, 1.0])).unwrap();
    let loss = |bias, memory| {
        let output = make(bias, memory).run(&input).unwrap().outputs;
        0.4 * output[0] + output[1]
    };
    let epsilon = 0.001;
    for row in 0..2 {
        let mut plus = bias;
        let mut minus = bias;
        plus[row] += epsilon;
        minus[row] -= epsilon;
        let measured = (loss(plus, memory) - loss(minus, memory)) / (2.0 * epsilon);
        assert!((measured - derivative.bias_rows[row]).abs() < 1e-4);
        let mut plus = memory;
        let mut minus = memory;
        plus[row] += epsilon;
        minus[row] -= epsilon;
        let measured = (loss(bias, plus) - loss(bias, minus)) / (2.0 * epsilon);
        assert!((measured - derivative.memory_rows[row]).abs() < 1e-4);
    }
    assert!((derivative.bias - derivative.bias_rows.iter().sum::<f32>()).abs() < 1e-6);

    use nerva::runtime::iterative::stability::continuous_bounds;
    assert!(
        continuous_bounds(&execution, 0.3).unwrap().contraction_factor.unwrap()
            > continuous_bounds(&make(bias, [0.0; 2]), 0.3).unwrap().contraction_factor.unwrap()
    );
    let other = [-0.08, 0.21];
    let expected = [make(bias, memory).run(&input).unwrap().outputs, make(other, [0.0, 0.24]).run(&[]).unwrap().outputs];
    let mut lanes = [make(bias, memory), make(other, [0.0, 0.24])];
    IterativeExecution::run_inference_batch(
        &mut lanes, &[input.to_vec(), Vec::new()], &mut nerva::compute::CpuCompute,
    ).unwrap();
    assert_eq!(lanes[0].outputs(), expected[0]);
    assert_eq!(lanes[1].outputs(), expected[1]);
}

#[test]
fn rowwise_stability_combines_each_memory_with_its_own_inputs() {
    use nerva::{
        core::continuous::ContinuousParams,
        runtime::iterative::stability::{continuous_auto_weight_scale, continuous_bounds},
    };

    let make = || {
        let mut network = cyclic_network();
        network.synapse_mut(SynapseId(1)).unwrap().set_weight(Weight::new(0.6).unwrap()).unwrap();
        network.synapse_mut(SynapseId(2)).unwrap().set_weight(Weight::new(0.05).unwrap()).unwrap();
        let mut execution = IterativeExecution::new_continuous(
            network,
            IterativeConfig::default(),
            ContinuousParams { memory: 0.1, ..ContinuousParams::default() },
        ).unwrap();
        execution.set_continuous_memory_offsets(BTreeMap::from([(NeuronId(1), 0.65)])).unwrap();
        execution
    };
    let mut left = make();
    let mut right = make();
    let factor = continuous_bounds(&left, 0.4).unwrap().contraction_factor.unwrap();
    // Row 1 has a bound .75 + .05; row 2 has .1 + .6.
    assert!((factor - 0.8).abs() < 1e-6);
    assert_eq!(continuous_auto_weight_scale(&left, 0.4, 0.85).unwrap(), (1.0, 1.0));
    left.step(&[(NeuronId(1), 0.4)]).unwrap();
    right.step(&[(NeuronId(2), -0.3)]).unwrap();
    let distance = |left: &IterativeExecution, right: &IterativeExecution| {
        left.outputs().iter().zip(right.outputs())
            .map(|(&a, &b)| (f64::from(a) - f64::from(b)).abs()).fold(0.0, f64::max)
    };
    for _ in 0..8 {
        let previous = distance(&left, &right);
        let input = [(NeuronId(2), 0.2)];
        left.step(&input).unwrap();
        right.step(&input).unwrap();
        assert!(distance(&left, &right) <= factor * previous + 1e-7);
    }
}

#[test]
fn slow_retention_offsets_match_numeric_gradients_and_packed_lanes() {
    use nerva::{compute::CpuCompute, core::continuous::{ContinuousParams, SlowState}};

    let make = |offsets: [f32; 2]| {
        let params = ContinuousParams {
            memory: 0.1,
            slow: Some(SlowState { retention: 0.45, input_gain: 0.3, coupling: 0.4 }),
            ..ContinuousParams::default()
        };
        let mut lane = IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                halting: HaltingConfig::fixed(3),
                persistent_state: true,
                ..IterativeConfig::default()
            },
            params,
        ).unwrap();
        lane.set_continuous_slow_retention_offsets(BTreeMap::from([
            (NeuronId(1), offsets[0]), (NeuronId(2), offsets[1]),
        ])).unwrap();
        lane
    };
    let offsets = [0.2, -0.25];
    let first = [(NeuronId(1), 0.35)];
    let second = [(NeuronId(2), -0.2)];
    let evaluate = |lane: &mut IterativeExecution| {
        lane.run(&first).unwrap();
        lane.run(&second).unwrap()
    };
    let mut lane = make(offsets);
    let tape = Tape::from_run(lane.run(&first).unwrap(), &[]);
    let boundary = lane.continuous_replay_point().unwrap();
    let tail_run = lane.run(&second).unwrap();
    let tail = Tape::from_report(&tail_run, &[]);
    let kernel = kernel(&lane);
    let tail = kernel.backward_continuous_with_state(
        &tail, &OutputGradient::new(vec![0.4, 1.0]), &[0.2, -0.1],
    ).unwrap();
    let head = kernel.backward_continuous_with_state(
        &tape, &OutputGradient::new(tail.initial_seed), &tail.initial_slow_seed,
    ).unwrap();
    let loss = |offsets| {
        let mut lane = make(offsets);
        let run = evaluate(&mut lane);
        0.4 * run.outputs[0] + run.outputs[1]
            + 0.2 * lane.slow_states()[0] - 0.1 * lane.slow_states()[1]
    };
    let epsilon = 0.001;
    for row in 0..2 {
        let mut plus = offsets;
        let mut minus = offsets;
        plus[row] += epsilon;
        minus[row] -= epsilon;
        let measured = (loss(plus) - loss(minus)) / (2.0 * epsilon);
        let analytic = head.slow_retention_rows[row] + tail.slow_retention_rows[row];
        assert!((measured - analytic).abs() < 1e-4);
    }

    let template = lane.continuous_template().unwrap();
    let mut replay = template.spawn_from_replay(&boundary).unwrap();
    assert_eq!(replay.run(&second).unwrap(), tail_run);
    replay.set_continuous_slow_retention_offsets(BTreeMap::from([(NeuronId(1), 0.1)])).unwrap();
    assert!(replay.restore_continuous_replay_point(&boundary).is_err());
    let before = replay.continuous_slow_retention_offsets().clone();
    assert!(replay.set_continuous_slow_retention_offsets(
        BTreeMap::from([(NeuronId(1), 0.8)]),
    ).is_err());
    assert_eq!(&before, replay.continuous_slow_retention_offsets());

    let mut packed = [make(offsets), make([-0.15, 0.4])];
    let mut expected = [make(offsets), make([-0.15, 0.4])];
    for input in [first, second] {
        let inputs = vec![input.to_vec(); 2];
        let reports = IterativeExecution::run_recorded_batch(
            &mut packed, &inputs, &mut CpuCompute,
        ).unwrap();
        for (reference, report) in expected.iter_mut().zip(reports) {
            assert_eq!(reference.run(&input).unwrap(), report);
        }
    }

    use nerva::runtime::iterative::stability::continuous_bounds;
    let varied = continuous_bounds(&lane, 0.35).unwrap();
    let shared = continuous_bounds(&make([0.0, 0.0]), 0.35).unwrap();
    assert!(varied.slow_bound.unwrap() > shared.slow_bound.unwrap());
    assert!(varied.contraction_factor.unwrap() > shared.contraction_factor.unwrap());
}

#[test]
fn continuous_lanes_share_topology_and_detach_on_mutation() {
    use nerva::core::continuous::ContinuousParams;

    let mut source = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig::default(),
        ContinuousParams::default(),
    ).unwrap();
    source.set_continuous_memory_offsets(BTreeMap::from([(NeuronId(1), 0.1)])).unwrap();
    source.step(&[(NeuronId(1), 0.8)]).unwrap();
    let template = source.continuous_template().unwrap();
    let mut first = template.spawn(11).unwrap();
    let second = template.spawn(17).unwrap();
    assert!(std::ptr::eq(source.network(), first.network()));
    assert!(std::ptr::eq(first.edges(), second.edges()));
    assert_eq!(first.continuous_memory_offsets(), source.continuous_memory_offsets());
    assert_eq!(first.outputs(), &[0.0, 0.0]);
    assert_eq!(first.noise_stream_state(), 11);
    assert_eq!(second.noise_stream_state(), 17);

    first.step(&[(NeuronId(2), 0.2)]).unwrap();
    assert_eq!(second.outputs(), &[0.0, 0.0]);
    first.network_mut().synapse_mut(SynapseId(1)).unwrap().set_weight(Weight::new(0.1).unwrap()).unwrap();
    first.refresh_edges().unwrap();
    assert!(!std::ptr::eq(first.network(), second.network()));
    assert!(!std::ptr::eq(first.edges(), second.edges()));
    assert_eq!(first.edges().amplitudes()[0], 0.1);
    assert_eq!(second.edges().amplitudes()[0], 0.5);
    assert_eq!(source.edges().amplitudes()[0], 0.5);
}

#[test]
fn consuming_a_run_preserves_tape_values_and_reuses_step_buffers() {
    use nerva::core::continuous::ContinuousParams;

    for continuous in [false, true] {
        let mut execution = if continuous {
            IterativeExecution::new_continuous(
                cyclic_network(), IterativeConfig::default(), ContinuousParams::default(),
            ).unwrap()
        } else {
            execution()
        };
        let initial = execution.outputs().to_vec();
        let report = execution.run(&[(NeuronId(1), 0.6)]).unwrap();
        let reference = Tape::from_report(&report, &initial);
        let gates = report.step_reports[0].gates.as_ptr();
        let delivered = report.step_reports[0].delivered.as_ptr();
        let consumed = Tape::from_run(report, &initial);
        assert_eq!(consumed, reference);
        assert_eq!(consumed.steps()[0].gates.as_ptr(), gates);
        assert_eq!(consumed.steps()[0].delivered.as_ptr(), delivered);

        let kernel = StraightThroughBackward::from_execution(&execution);
        assert!(std::ptr::eq(kernel.edges(), execution.edges()));
        execution.network_mut().synapse_mut(SynapseId(1)).unwrap().set_weight(Weight::new(0.1).unwrap()).unwrap();
        execution.refresh_edges().unwrap();
        assert!(!std::ptr::eq(kernel.edges(), execution.edges()));
        assert_eq!(kernel.edges().amplitudes()[0], 0.5);
    }
}

#[test]
fn continuous_replay_points_restore_a_noisy_slow_state_run() {
    use nerva::core::{
        continuous::{ContinuousParams, SlowState},
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    let mut execution = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig::fixed(3),
            persistent_state: true,
            ..IterativeConfig::default()
        },
        ContinuousParams {
            slow: Some(SlowState { retention: 0.6, input_gain: 0.3, coupling: 0.2 }),
            noise: Some(AdditiveNoise { distribution: NoiseDistribution::Gaussian, deviation: 0.1 }),
            ..ContinuousParams::default()
        },
    ).unwrap();
    execution.run(&[(NeuronId(1), 0.1)]).unwrap();
    let point = execution.continuous_replay_point().unwrap();
    let input = [(NeuronId(2), -0.5)];
    let reference = execution.run(&input).unwrap();
    let rng = execution.noise_stream_state();
    let template = execution.continuous_template().unwrap();
    let mut direct = template.spawn_from_replay(&point).unwrap();
    assert_eq!(reference, direct.run(&input).unwrap());
    assert_eq!(rng, direct.noise_stream_state());
    let mut replay = template.spawn(0).unwrap();
    replay.restore_continuous_replay_point(&point).unwrap();
    assert_eq!(reference, replay.run(&input).unwrap());
    assert_eq!(rng, replay.noise_stream_state());
    replay.set_continuous_memory_offsets(BTreeMap::from([(NeuronId(1), 0.1)])).unwrap();
    assert!(replay.continuous_template().unwrap().spawn_from_replay(&point).is_err());
    let state = replay.state().clone();
    assert!(replay.restore_continuous_replay_point(&point).is_err());
    assert_eq!(replay.state(), &state);
}

#[test]
fn fixed_routing_preserves_continuous_state_and_weight_gradients() {
    use nerva::core::continuous::ContinuousParams;

    let mut execution = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig::fixed(4),
            routing: RoutingConfig::soft(0.0, 0.7),
            ..IterativeConfig::default()
        },
        ContinuousParams { memory: 0.3, ..ContinuousParams::default() },
    ).unwrap();
    let run = execution.run(&[(NeuronId(1), 0.25)]).unwrap();
    let tape = Tape::from_report(&run, &[0.0; 2]);
    let kernel = kernel(&execution);
    let output = OutputGradient::new(vec![0.4, 1.0]);
    let slow = [0.0; 2];
    let mut expected = kernel.backward_continuous_with_state(&tape, &output, &slow).unwrap();
    assert!(expected.graph.scalars().iter().any(|&value| value != 0.0));
    *expected.graph.scalars_mut() = [0.0; 3];
    let actual = kernel.backward_continuous_with_fixed_routing(&tape, &output, &slow).unwrap();
    assert_eq!(expected, actual);
    let allocation = actual.graph.edge_weights().as_ptr();
    let recycled = kernel.backward_continuous_reusing_graph(
        &tape, &output, &slow, actual.graph, false,
    ).unwrap();
    assert_eq!(recycled, expected);
    assert_eq!(recycled.graph.edge_weights().as_ptr(), allocation);
}

#[test]
fn omitting_edge_deliveries_preserves_the_continuous_backward_result() {
    use nerva::core::continuous::ContinuousParams;

    let make_execution = || {
        IterativeExecution::new_continuous(
            cyclic_network(),
            IterativeConfig {
                halting: HaltingConfig::fixed(4),
                routing: RoutingConfig::soft(0.0, 0.7),
                ..IterativeConfig::default()
            },
            ContinuousParams::default(),
        )
        .unwrap()
    };
    let mut full = make_execution();
    let mut compact = make_execution();
    let inputs = [(NeuronId(1), 0.25)];
    let full_run = full.run(&inputs).unwrap();
    let compact_run = compact.run_continuous_for_backward(&inputs).unwrap();
    assert_eq!(full_run.outputs, compact_run.outputs);
    assert_eq!(full_run.halt, compact_run.halt);
    assert_eq!(full_run.step_reports.len(), compact_run.step_reports.len());
    for (full, compact) in full_run.step_reports.iter().zip(&compact_run.step_reports) {
        assert!(!full.delivered.is_empty());
        assert!(compact.delivered.is_empty());
        assert_eq!(full.active_edges, compact.active_edges);
        assert_eq!(full.aggregated_edges, compact.aggregated_edges);
    }

    let seed = OutputGradient::new(vec![0.4, 1.0]);
    let backward = kernel(&full);
    let full = Tape::from_run(full_run, &[]);
    let compact = Tape::from_run(compact_run, &[]);
    assert_eq!(
        backward.backward_continuous(&full, &seed).unwrap(),
        backward.backward_continuous(&compact, &seed).unwrap(),
    );
}

#[test]
fn pooled_local_updates_count_real_steps_and_reject_different_weights() {
    use nerva::training::{LocalOja, LocalUpdates, UnrolledStep};

    let rule = LocalOja { learning_rate: 0.125 };
    let lane = IterativeExecution::new(cyclic_network(), IterativeConfig::default()).unwrap();
    let mut params = ParameterBuffers::from_execution(
        lane.network(), lane.edges(), &lane.config().routing,
    ).unwrap();
    let mut reference = LocalUpdates::new(rule, &lane).unwrap();
    let mut pooled = LocalUpdates::new(rule, &lane).unwrap();
    for (n, value) in [(1, 0.25), (4, 0.75), (2, 0.5)] {
        let mut tape = Tape::new();
        for index in 0..n {
            tape.push(UnrolledStep {
                step: index + 1,
                time: SimTime::ZERO,
                outputs_before: vec![value, -value],
                outputs_after: vec![0.5, 0.25],
                gates: vec![1.0, 0.5],
                delivered: vec![0.0; 2],
            });
        }
        reference.observe(&tape).unwrap();
        let mut one = LocalUpdates::new(rule, &lane).unwrap();
        one.observe(&tape).unwrap();
        pooled.merge(one).unwrap();
    }
    let changed = LocalUpdates::new(LocalOja { learning_rate: 0.25 }, &lane).unwrap();
    assert!(pooled.merge(changed).is_err());
    let mut graph = cyclic_network();
    graph.synapse_mut(SynapseId(1)).unwrap().set_weight(Weight::new(0.7).unwrap()).unwrap();
    let other = IterativeExecution::new(graph, IterativeConfig::default()).unwrap();
    assert!(pooled.merge(LocalUpdates::new(rule, &other).unwrap()).is_err());
    let mut expected = params.clone();
    reference.apply(&mut expected).unwrap();
    assert_ne!(params.weights(), expected.weights());
    pooled.apply(&mut params).unwrap();
    assert_eq!(params.weights(), expected.weights());
}
