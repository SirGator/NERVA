#![cfg(all(feature = "cuda", feature = "training", feature = "tensor"))]
use nerva::{
    compute::cuda::{CudaActivityInput, CudaCompute},
    config::NeuronConfig,
    core::{
        Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId,
        continuous::{ContinuousParams, SlowState},
        gated::UpdateGate,
    },
    learning::{ActivityReleaseConfig, ActivityReleaseDetector},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{IterativeConfig, IterativeExecution, RoutingConfig, SynapticWriteGate},
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const IDS: [NeuronId; 4] = [NeuronId(7), NeuronId(11), NeuronId(31), NeuronId(50)];
const EDGES: [(usize, usize); 7] = [(3, 0), (2, 0), (3, 2), (0, 1), (0, 3), (1, 3), (1, 2)];

fn graph(parameters: &[f32; 15]) -> Result<IterativeExecution> {
    with_frozen(parameters, None)
}

fn with_frozen(parameters: &[f32; 15], frozen: Option<usize>) -> Result<IterativeExecution> {
    connections(parameters, frozen, EDGES)
}

fn connections(
    parameters: &[f32; 15],
    frozen: Option<usize>,
    edges: [(usize, usize); 7],
) -> Result<IterativeExecution> {
    routed(parameters, frozen, edges, RoutingConfig::soft(0.0, 0.5))
}

fn routed(
    parameters: &[f32; 15],
    frozen: Option<usize>,
    edges: [(usize, usize); 7],
    routing: RoutingConfig,
) -> Result<IterativeExecution> {
    let mut net = Network::new();
    for (i, id) in IDS.into_iter().enumerate() {
        let polarity = if i == 2 {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            id,
            Position3D::new(i as f32, 0., 0.),
            polarity,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    for (k, (i, j)) in edges.into_iter().enumerate() {
        net.add_synapse(Synapse::new(
            SynapseId(k as u64 + 20),
            IDS[i],
            IDS[j],
            Weight::new(parameters[k])?,
            1,
            frozen != Some(k),
        )?)?;
    }
    let mut lane = IterativeExecution::new_continuous(
        net,
        IterativeConfig {
            routing,
            persistent_state: true,
            ..Default::default()
        },
        ContinuousParams {
            memory: 0.3,
            ..Default::default()
        },
    )?;
    let offsets = |j| {
        IDS.into_iter()
            .zip(parameters[j..j + 4].iter().copied())
            .collect()
    };
    lane.set_continuous_bias_offsets(offsets(7))?;
    lane.set_continuous_memory_offsets(offsets(11))?;
    Ok(lane)
}

const VALUES: [f32; 15] = [
    0.27, 0.44, 0.56, 0.88, 0.13, 0.19, 0.73, 0.015, 0.07, -0.05, 0.12, -0.07, 0.18, 0.08, -0.02,
];

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_uses_sparse_ids_and_checks_shapes() -> Result<()> {
    let device = CudaCompute::new(0)?;
    let lane = graph(&VALUES)?;
    let spec = CudaActivityInput {
        periods: 2,
        ticks_per_period: 4,
        drives: &[Some(IDS[0]), None],
        amplitude: 0.9,
        observe: &[IDS[2], IDS[1]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    for bad in [
        CudaActivityInput {
            amplitude: f32::NAN,
            ..spec
        },
        CudaActivityInput { periods: 0, ..spec },
        CudaActivityInput { periods: 3, ..spec },
        CudaActivityInput {
            ticks_per_period: usize::MAX,
            ..spec
        },
        CudaActivityInput {
            observe: &[IDS[0], IDS[0]],
            ..spec
        },
        CudaActivityInput {
            drives: &[None, Some(NeuronId(1))],
            ..spec
        },
        CudaActivityInput {
            release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, true)?,
            ..spec
        },
    ] {
        assert!(device.record_activity(&lane, bad).is_err());
        assert!(device.observe_activity(&lane, bad).is_err());
    }
    let tape = device.record_activity(&lane, spec)?;
    assert_eq!(tape.observations().len(), 4);
    assert!(tape.observations().iter().any(|&v| v != 0.));
    assert!(tape.backward(&[0.]).is_err());
    let tape = device.record_activity(&lane, spec)?;
    let g = tape.backward(&[1., 2., 3., 4.])?;
    assert_eq!(g.weights.len(), EDGES.len());
    assert_eq!(g.update_gate, [0.; 3]);
    assert!(g.weights.iter().any(|&v| v.abs() > 0.001));
    Ok(())
}

struct Reference {
    states: Vec<f32>,
    slow: Vec<f32>,
    origins: Vec<u32>,
    terminal: Vec<f32>,
    output: Vec<f32>,
}

fn reference(
    parameters: &[f32; 15],
    spec: CudaActivityInput<'_>,
    routing: RoutingConfig,
) -> Result<Reference> {
    gated_reference(parameters, spec, routing, None, None)
}

fn gated_reference(
    parameters: &[f32; 15],
    spec: CudaActivityInput<'_>,
    routing: RoutingConfig,
    gate: Option<UpdateGate>,
    slow: Option<SlowState>,
) -> Result<Reference> {
    let count = spec.drives.len() / spec.periods;
    let ticks = spec.periods * spec.ticks_per_period;
    let mut record = Reference {
        states: vec![0.; (ticks + 1) * count * 4],
        slow: vec![0.; (ticks + 1) * count * 4],
        origins: vec![u32::MAX; ticks * count * 4],
        terminal: vec![],
        output: vec![],
    };
    for (b, sequence) in spec.drives.chunks_exact(spec.periods).enumerate() {
        let mut lane = routed(parameters, None, EDGES, routing)?;
        lane.set_continuous_params(ContinuousParams {
            gate,
            slow,
            ..lane.continuous_params().unwrap()
        })?;
        lane.set_synaptic_trace_read(true);
        let mut last = [0; 4];
        let mut held = [0.; 4];
        let mut detectors = [ActivityReleaseDetector::default(); 4];
        for t in 0..ticks {
            let at = (t * count + b) * 4;
            let input = sequence[t / spec.ticks_per_period].map(|id| (id, spec.amplitude));
            lane.tick_inference(input.as_slice())?;
            let mut selected = [false; 4];
            for i in 0..4 {
                let change = (lane.outputs()[i] - lane.state().previous_outputs()[i]).abs();
                selected[i] = detectors[i].sample(change, spec.release).released;
            }
            lane.advance_gated_sources_observed(
                &held,
                &selected,
                spec.gate,
                spec.write_scale,
                |_, _, _, _| {},
            )?;
            for i in 0..4 {
                record.states[at + 4 * count + i] = lane.outputs()[i];
                if slow.is_some() {
                    record.slow[at + 4 * count + i] = lane.slow_states()[i];
                }
                if selected[i] {
                    record.origins[at + i] = last[i];
                    held[i] = lane.outputs()[i];
                    last[i] = t as u32 + 1;
                }
            }
            if (t + 1).is_multiple_of(spec.ticks_per_period) {
                for &id in spec.observe {
                    record
                        .output
                        .push(lane.outputs()[lane.edges().row_of(id).unwrap()]);
                }
            }
        }
        record.terminal.extend_from_slice(lane.synaptic_trace());
        record.terminal.resize((b + 1) * EDGES.len(), 0.);
    }
    Ok(record)
}

fn error(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            assert!(x.is_finite() && y.is_finite());
            (x - y).abs()
        })
        .fold(0., f32::max)
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_trajectory_and_adjoint_match_the_live_lane() -> Result<()> {
    check_adjoint(RoutingConfig::soft(0., 0.5))
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_uses_the_graphs_fixed_source_gain_and_offset() -> Result<()> {
    check_adjoint(RoutingConfig::soft(-0.4, 5.))?;
    check_adjoint(RoutingConfig::soft(0.7, -1.5))?;
    check_adjoint(RoutingConfig::sparse(0., 0.5, 0.52))?;
    check_adjoint(RoutingConfig::sparse(-0.4, -1.5, 0.41))
}

/// Evaluate the tiny fixture in f64 on the exact branch of the live CPU
/// trajectory. Perturbing a parameter must not differentiate through a change
/// of release indices. At nearby decision boundaries f32 central differences
/// can otherwise run out of precision before both sides take the same branch.
fn branch_loss(
    weights: [f64; 15],
    [cell, slow]: [Option<[f64; 3]>; 2],
    spec: CudaActivityInput<'_>,
    routing: RoutingConfig,
    origins: &[u32],
    seeds: &[f32],
    mut correct: impl FnMut(usize, f64) -> f64,
) -> f64 {
    let count = spec.drives.len() / spec.periods;
    let logistic = |v: f64| 1. / (1. + (-v).exp());
    let sign = |i| if i == 2 { -1. } else { 1. };
    let [bias, activity, magnitude, agreement] = spec.gate.coefficients().map(f64::from);
    let mut seeds = seeds.iter();
    let mut loss = 0.;
    for (b, seq) in spec.drives.chunks_exact(spec.periods).enumerate() {
        let mut history = vec![[0.; 4]];
        let mut traces = [0.; 7];
        let mut second = [0.; 4];
        for t in 0..spec.periods * spec.ticks_per_period {
            let prev = history[t];
            let mut next = [0.; 4];
            for (k, (i, j)) in EDGES.into_iter().enumerate() {
                let x = prev[i];
                let gate =
                    logistic(f64::from(routing.gate_bias) + f64::from(routing.gate_gain) * x);
                if gate >= f64::from(routing.sparsity_threshold) {
                    next[j] += sign(i) * weights[k] * gate * x * (1. + traces[k]);
                }
            }
            for j in 0..4 {
                if seq[t / spec.ticks_per_period] == Some(IDS[j]) {
                    next[j] += f64::from(spec.amplitude);
                }
                let input = next[j];
                let mut z =
                    input + weights[7 + j] + (f64::from(0.3f32) + weights[11 + j]) * prev[j];
                if let Some([rho, gain, coupling]) = slow {
                    second[j] = rho * second[j] + gain * input;
                    z += coupling * second[j];
                }
                let candidate = z.tanh();
                let mixed = cell.map_or(candidate, |[r, a, b]| {
                    let u = logistic(r * prev[j] + a * input + b);
                    (1. - u) * prev[j] + u * candidate
                });
                next[j] = correct(((t + 1) * count + b) * 4 + j, mixed);
            }
            for (k, (i, j)) in EDGES.into_iter().enumerate() {
                let from = origins[(t * count + b) * 4 + i];
                if from != u32::MAX {
                    let e = sign(i) * history[from as usize][i] * next[j];
                    let s: f64 = traces[k];
                    let z = s / (0.001 + s.abs());
                    let g = logistic(
                        bias + activity * e.abs() + magnitude * z.abs() + agreement * e * z,
                    );
                    traces[k] = (s + 0.225 * f64::from(spec.write_scale) * g * e).clamp(-0.9, 0.9);
                }
            }
            if (t + 1).is_multiple_of(spec.ticks_per_period) {
                for &id in spec.observe {
                    let j = IDS.iter().position(|&i| i == id).unwrap();
                    loss += f64::from(*seeds.next().unwrap()) * next[j];
                }
            }
            history.push(next);
        }
    }
    assert!(seeds.next().is_none());
    loss
}

fn check_adjoint(routing: RoutingConfig) -> Result<()> {
    let device = CudaCompute::new(0)?;
    let lane = routed(&VALUES, None, EDGES, routing)?;
    for (events, period) in [(1, 1), (3, 3), (4, 4), (5, 4), (7, 5), (22, 4)] {
        let stimuli: Vec<_> = (0..events * 2)
            .map(|i| (i % 4 != 2).then_some(IDS[i % 4]))
            .collect();
        let spec = CudaActivityInput {
            periods: events,
            ticks_per_period: period,
            drives: &stimuli,
            amplitude: 0.9,
            observe: &[IDS[3], IDS[2], IDS[0]],
            release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
            gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
            write_scale: 0.65,
        };
        let tape = device.record_activity(&lane, spec)?;
        let cpu = reference(&VALUES, spec, routing)?;
        let states = tape.states()?;
        let state_err = error(&states, &cpu.states);
        let trace_err = error(&tape.terminal_traces()?, &cpu.terminal);
        assert!(
            state_err < 2e-6 && trace_err < 2e-6,
            "states={state_err} traces={trace_err}"
        );
        assert_eq!(
            tape.release_origins()?,
            cpu.origins,
            "discrete releases, t={period}x{events}"
        );
        assert!(error(tape.observations(), &cpu.output) < 2e-6);
        if events >= 5 {
            assert!(cpu.terminal.iter().any(|a| a.abs() > 0.001));
            assert!(tape.trace_slots() < events * period * EDGES.len() * 2);
        }
        let seeds: Vec<_> = (0..cpu.output.len())
            .map(|i| 0.07 * ((i * 13 % 9) as f32 - 4.))
            .collect();
        let adjoint = tape.backward(&seeds)?;
        let gradient = [adjoint.weights, adjoint.biases, adjoint.memories].concat();
        let loss = |r: &Reference| -> f64 {
            r.output
                .iter()
                .zip(&seeds)
                .map(|(&x, &g)| f64::from(x) * f64::from(g))
                .sum()
        };
        let mut max_error = None;
        let mut branch_error = 0f64;
        let base = VALUES.map(f64::from);
        let raw = |w| branch_loss(w, [None; 2], spec, routing, &cpu.origins, &seeds, |_, v| v);
        assert!((raw(base) - loss(&cpu)).abs() < 2e-6);
        // Long trajectories with a cutoff can magnify the difference between
        // a real-valued rollout and the states actually differentiated. Record
        // each FP32 rounding residual only on the unperturbed trajectory.
        // Adding the SAME constants on both sides preserves the derivatives.
        let mut correction = vec![0.; states.len()];
        if routing.sparsity_threshold > 0. {
            branch_loss(
                base,
                [None; 2],
                spec,
                routing,
                &cpu.origins,
                &seeds,
                |i, v| {
                    let recorded = f64::from(states[i]);
                    correction[i] = recorded - v;
                    recorded
                },
            );
            assert!(correction.iter().all(|v| v.abs() < 2e-6));
        }
        let evaluate = |w| {
            branch_loss(w, [None; 2], spec, routing, &cpu.origins, &seeds, |i, v| {
                v + correction[i]
            })
        };
        let mut raw_error = 0f64;
        for i in 0..VALUES.len() {
            let (mut high, mut low) = (base, base);
            high[i] += 1e-6;
            low[i] -= 1e-6;
            let central = (evaluate(high) - evaluate(low)) / (high[i] - low[i]);
            let delta = (central - f64::from(gradient[i])).abs();
            let raw_fd = (raw(high) - raw(low)) / (high[i] - low[i]);
            let discrepancy = (raw_fd - f64::from(gradient[i])).abs();
            raw_error = raw_error.max(discrepancy);
            assert!(
                discrepancy < 1e-5 * (1. + raw_fd.abs()),
                "raw parameter {i}: {raw_fd} vs {}",
                gradient[i]
            );
            assert!(
                delta < 1e-5,
                "parameter {i} on fixed branch, grad={} vs {central}",
                gradient[i]
            );
            branch_error = branch_error.max(delta);
            // Preserve the original live CPU f32 check for the reference.
            if routing != RoutingConfig::soft(0., 0.5) {
                continue;
            }
            // Differentiate only within a region of constant release decisions.
            let mut checked = false;
            for step in [0.001, 0.0003, 0.0001, 0.00003] {
                let (mut plus, mut minus) = (VALUES, VALUES);
                plus[i] += step;
                minus[i] -= step;
                let u = reference(&plus, spec, routing)?;
                let v = reference(&minus, spec, routing)?;
                if u.origins != cpu.origins || v.origins != cpu.origins {
                    continue;
                }
                let numerical = (loss(&u) - loss(&v)) / f64::from(plus[i] - minus[i]);
                let delta = (numerical - f64::from(gradient[i])).abs();
                assert!(
                    delta < 0.001,
                    "i={i} grad={} numerical={numerical} step={step}",
                    gradient[i]
                );
                max_error = Some(max_error.unwrap_or(0f64).max(delta));
                checked = true;
                break;
            }
            assert!(checked, "no stable perturbation for parameter {i}");
        }
        let live = max_error.map_or("n/a".to_string(), |v| format!("{v:.7}"));
        println!(
            "ticks={} states={state_err:.8} traces={trace_err:.8} live_fd={live} branch_fd={branch_error:.9} raw_fd={raw_error:.9}",
            events * period
        );
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_stream_matches_full_recording_after_silence_reobservation_and_reset() -> Result<()>
{
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    let lane = graph(&VALUES)?;
    let sequence: Vec<_> = (0..4096)
        .map(|t| match (t / 4) % 11 {
            2 | 3 | 8 => None,
            n => Some(IDS[n % 4]),
        })
        .collect();
    let spec = CudaActivityInput {
        periods: sequence.len(),
        ticks_per_period: 1,
        drives: &sequence,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[0], IDS[3], IDS[1]],
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let expected = device.record_activity(&lane, spec)?;
    let mut live = device.activity_stream(
        &lane,
        CudaActivityStreamConfig {
            amplitude: spec.amplitude,
            observe: spec.observe,
            release: spec.release,
            gate: spec.gate,
            write_scale: spec.write_scale,
        },
    )?;
    let payload = live.device_bytes();
    assert_eq!(
        payload,
        4 * (10 * IDS.len() + 6 * EDGES.len() + spec.observe.len() + 20)
    );
    for repeat in 0..2 {
        assert_eq!(live.ticks(), 0);
        assert_eq!(live.observe()?, vec![0.; 4]);
        for (index, (&id, reference)) in sequence
            .iter()
            .zip(expected.observations().chunks_exact(4))
            .enumerate()
        {
            live.tick(id)?;
            if repeat == 0 || index + 1 == sequence.len() {
                assert_eq!(live.observe()?, reference);
                if repeat == 0 {
                    assert!(live.tick(Some(NeuronId(49))).is_err());
                    assert_eq!(live.observe()?, reference);
                }
                assert_eq!(live.ticks() as usize, index + 1);
                assert_eq!(live.device_bytes(), payload);
            }
        }
        live.reset()?;
    }
    // Intervene on the two state families independently between pulses.
    let mut replies = Vec::new();
    for (cells, traces) in [(false, false), (true, false), (false, true), (true, true)] {
        live.reset()?;
        for &id in &sequence[..256] {
            live.tick(id)?;
        }
        let current = live.observe()?;
        if traces {
            live.clear_synaptic_trace()?;
            assert_eq!(live.observe()?, current);
        }
        if cells {
            live.reset_activity_keep_trace()?;
            assert_eq!(live.observe()?, vec![0.; 4]);
        }
        assert_eq!(live.ticks(), 256);
        assert_eq!(live.device_bytes(), payload);
        for &id in &sequence[..16] {
            live.tick(id)?;
        }
        replies.push(live.observe()?);
    }
    assert_eq!(replies[3], expected.observations()[60..64]);
    assert_ne!(replies[1], replies[3]);
    assert_ne!(replies[0], replies[2]);
    assert_ne!(replies[2], replies[3]);
    assert_eq!(lane.outputs(), &[0.; 4]);
    assert!(lane.synaptic_trace().is_empty());
    println!(
        "fixed stream payload {payload} bytes over {} ticks",
        sequence.len()
    );
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_uses_one_trajectory_for_both_local_and_global_learning() -> Result<()> {
    use nerva::runtime::iterative::logistic;
    use nerva::training::{LocalOja, LocalUpdates, ParameterBuffers, Tape, UnrolledStep};

    let device = CudaCompute::new(0)?;
    let rule = LocalOja { learning_rate: 0.9 };
    let stimuli = [
        Some(IDS[0]),
        None,
        Some(IDS[2]),
        Some(IDS[3]),
        Some(IDS[0]),
        None,
    ];
    let spec = CudaActivityInput {
        periods: 3,
        ticks_per_period: 4,
        drives: &stimuli,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[1]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let mut largest = 0f32;
    for (frozen, routing) in [
        (None, RoutingConfig::soft(0., 0.5)),
        (Some(0), RoutingConfig::soft(0., 0.5)),
        (Some(1), RoutingConfig::soft(0., 0.5)),
        (Some(0), RoutingConfig::soft(-0.4, 5.)),
        (Some(1), RoutingConfig::soft(0.7, -1.5)),
        (None, RoutingConfig::sparse(0., 0.5, 0.52)),
    ] {
        let lane = routed(&VALUES, frozen, EDGES, routing)?;
        assert!(
            device
                .record_activity_with_oja(&lane, spec, LocalOja { learning_rate: -1. })
                .is_err()
        );
        let (recording, gpu) = device.record_activity_with_oja(&lane, spec, rule)?;
        let states = recording.states()?;
        let n = lane.edges().rows();
        let mut cpu = LocalUpdates::new(rule, &lane)?;
        let ticks = spec.periods * spec.ticks_per_period;
        for b in 0..2 {
            let at = |t| (2 * t + b) * n;
            let mut tape = Tape::new();
            for t in 0..ticks {
                let x = &states[at(t)..at(t) + n];
                tape.push(UnrolledStep {
                    step: (t + 1) as u32,
                    time: SimTime::ZERO,
                    outputs_before: x.to_vec(),
                    outputs_after: states[at(t + 1)..at(t + 1) + n].to_vec(),
                    gates: lane
                        .edges()
                        .sources()
                        .iter()
                        .map(|&i| {
                            let g = logistic(routing.gate_bias + routing.gate_gain * x[i as usize]);
                            if g < routing.sparsity_threshold {
                                0.
                            } else {
                                g
                            }
                        })
                        .collect(),
                    delivered: vec![],
                });
            }
            cpu.observe(&tape)?;
        }
        let mut a =
            ParameterBuffers::from_execution(lane.network(), lane.edges(), &lane.config().routing)?;
        a.weights_mut().fill(0.45);
        let mut b = a.clone();
        cpu.apply(&mut a)?;
        gpu.apply(&mut b)?;
        let gap = error(a.weights(), b.weights());
        largest = largest.max(gap);
        assert!(gap < 2e-7);
        for k in [0, 1] {
            if Some(k) == frozen {
                assert_eq!(b.weights()[k], 0.45);
            } else {
                assert!((b.weights()[k] - 0.45).abs() > 0.0001);
            }
        }
        let ordinary = device.record_activity(&lane, spec)?;
        assert_eq!(ordinary.observations(), recording.observations());
        let seeds = vec![0.2; ordinary.observations().len()];
        let u = ordinary.backward(&seeds)?;
        let v = recording.backward(&seeds)?;
        assert_eq!(u.weights, v.weights);
        assert_eq!(u.memories, v.memories);
        assert_eq!(u.biases, v.biases);
    }
    println!("Maximum CPU/device Oja weight difference {largest:.9}");
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_block_override_is_local_and_preserves_partial_rows() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    for invalid in [0, 1, 16, 33, 96, 1025, u32::MAX] {
        assert!(device.clone().with_activity_block_threads(invalid).is_err());
    }
    // Include empty rows, many distinct CSR lengths, and multiple full
    // chunks followed by a partial chunk even in the 32-lane case.
    let mut net = Network::new();
    let ids: Vec<_> = IDS
        .into_iter()
        .chain((0..63).map(|k| NeuronId(101 + 3 * k)))
        .collect();
    for (i, &id) in ids.iter().enumerate() {
        let polarity = if i % 4 == 2 {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            id,
            Position3D::new(i as f32, 0., 0.),
            polarity,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    for (i, &source) in ids.iter().enumerate() {
        for (j, &target) in ids.iter().enumerate() {
            if i == j || i + j >= ids.len() - 1 {
                continue;
            }
            net.add_synapse(Synapse::new(
                SynapseId((i * ids.len() + j) as u64),
                source,
                target,
                Weight::new(0.002 + 0.001 * ((19 * i + 7 * j) % 31) as f32)?,
                1,
                true,
            )?)?;
        }
    }
    let lane = IterativeExecution::new_continuous(
        net,
        IterativeConfig {
            routing: RoutingConfig::soft(0.0, 0.5),
            persistent_state: true,
            ..Default::default()
        },
        ContinuousParams {
            memory: 0.3,
            ..Default::default()
        },
    )?;
    let drives: Vec<_> = (0..5 * 7)
        .map(|i| (i % 5 != 3).then_some(IDS[i % 4]))
        .collect();
    let spec = CudaActivityInput {
        periods: 7,
        ticks_per_period: 3,
        drives: &drives,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[1]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let run = |gpu: &CudaCompute| -> Result<Vec<u32>> {
        let tape = gpu.record_activity(&lane, spec)?;
        let observed = gpu.observe_activity(&lane, spec)?;
        assert!(
            observed
                .iter()
                .map(|x| x.to_bits())
                .eq(tape.observations().iter().map(|x| x.to_bits()))
        );
        let mut result = tape.release_origins()?;
        let bits = |v: Vec<f32>| v.into_iter().map(f32::to_bits);
        result.extend(bits(tape.states()?));
        let terminal = tape.terminal_traces()?;
        assert!(terminal.iter().any(|&v| v != 0.));
        result.extend(bits(terminal));
        result.extend(bits(tape.observations().to_vec()));
        let seeds: Vec<_> = (0..tape.observations().len())
            .map(|i| (i % 7) as f32 * 0.13 - 0.27)
            .collect();
        let gradient = tape.backward(&seeds)?;
        result.extend(bits(gradient.weights));
        result.extend(bits(gradient.biases));
        result.extend(bits(gradient.memories));
        let mut stream = gpu.activity_stream(
            &lane,
            CudaActivityStreamConfig {
                amplitude: spec.amplitude,
                observe: spec.observe,
                release: spec.release,
                gate: spec.gate,
                write_scale: spec.write_scale,
            },
        )?;
        for &drive in &drives[..33] {
            stream.tick(drive)?;
            result.extend(bits(stream.observe()?));
        }
        Ok(result)
    };
    for invalid in [0, 3, 17, 33, 64, u32::MAX] {
        assert!(device.clone().with_activity_row_lanes(invalid).is_err());
    }
    let expected = run(&device
        .clone()
        .with_activity_block_threads(1024)?
        .with_activity_row_lanes(1)?)?;
    for threads in [32, 64, 128, 256, 512, 1024] {
        for lanes in [1, 2, 4, 8, 16, 32] {
            let actual = run(&device
                .clone()
                .with_activity_block_threads(threads)?
                .with_activity_row_lanes(lanes)?)?;
            assert!(
                actual == expected,
                "mismatched block size {threads} with {lanes} lanes"
            );
        }
    }
    assert!(run(&device)? == expected);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_only_reuses_immutable_indices_across_updates() -> Result<()> {
    use nerva::compute::cuda::{
        CudaActivityIndexStats, CudaActivityStreamConfig, CudaActivityTape,
    };
    let plain = CudaCompute::new(0)?
        .with_activity_block_threads(128)?
        .with_activity_row_lanes(8)?;
    let gpu = plain.clone().with_activity_index_reuse();
    let stats = || gpu.activity_index_stats().map(|s| s.unwrap());
    assert_eq!(plain.activity_index_stats()?, None);
    assert_eq!(stats()?, CudaActivityIndexStats::default());
    let lane = graph(&VALUES)?;
    let spec = CudaActivityInput {
        periods: 4,
        ticks_per_period: 4,
        drives: &[Some(IDS[0]), None, Some(IDS[1]), Some(IDS[2])],
        amplitude: 0.9,
        observe: &[IDS[2], IDS[1]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let values = |tape: CudaActivityTape<'_>| -> Result<Vec<u32>> {
        let mut words = tape.release_origins()?;
        words.extend(tape.states()?.into_iter().map(f32::to_bits));
        words.extend(tape.observations().iter().map(|v| v.to_bits()));
        let g = tape.backward(&[0.4, 0., 0.9, -0.2, 0., 0.1, -0.7, 0.3])?;
        words.extend(
            g.weights
                .into_iter()
                .chain(g.biases)
                .chain(g.memories)
                .map(f32::to_bits),
        );
        Ok(words)
    };
    let original = gpu.record_activity(&lane, spec)?;
    let expected = values(plain.record_activity(&lane, spec)?)?;
    assert_eq!(
        stats()?,
        CudaActivityIndexStats {
            uploads: 1,
            reuses: 0,
            resident_bytes: 4 * (EDGES.len() * 5 + 2 * (IDS.len() + 1))
        }
    );
    let clone = gpu.clone();
    let mut current = graph(&VALUES)?;
    // The device key must not be a row count, edge count, or set of IDs.
    let mut changed = EDGES;
    changed[0] = (2, 1);
    let alternative = connections(&VALUES, None, changed)?;
    let invalid = CudaActivityInput {
        observe: &[IDS[0], IDS[0]],
        ..spec
    };
    assert!(gpu.record_activity(&alternative, invalid).is_err());
    assert_eq!(stats()?.uploads, 1);
    let mut lane = lane;
    let ids = lane.edges().synapse_ids().to_vec();
    let weights = vec![Weight::new(0.016)?; ids.len()];
    lane.commit_continuous_batch(
        &ids,
        &weights,
        lane.continuous_params().unwrap(),
        [(IDS[1], 0.07)].into_iter().collect(),
        Default::default(),
    )?;
    let reordered = CudaActivityInput {
        observe: &[IDS[1], IDS[2]],
        amplitude: 0.6,
        ..spec
    };
    let changed_weights = values(clone.record_activity(&lane, reordered)?)?;
    assert_eq!(
        changed_weights,
        values(plain.record_activity(&lane, reordered)?)?
    );
    assert_ne!(changed_weights, expected);
    assert_eq!((stats()?.uploads, stats()?.reuses), (1, 1));
    let live = gpu.activity_stream(
        &alternative,
        CudaActivityStreamConfig {
            amplitude: spec.amplitude,
            release: spec.release,
            gate: spec.gate,
            write_scale: spec.write_scale,
            observe: spec.observe,
        },
    )?;
    assert_eq!(live.ticks(), 0);
    assert_eq!((stats()?.uploads, stats()?.reuses), (1, 1));
    let rewired = values(gpu.record_activity(&alternative, spec)?)?;
    assert_ne!(rewired, expected);
    assert_eq!(rewired, values(plain.record_activity(&alternative, spec)?)?);
    assert_eq!((stats()?.uploads, stats()?.reuses), (2, 1));
    // Rebuilding an equivalent graph is also a fresh generation.
    current.set_continuous_bias_offsets(Default::default())?;
    let pending = clone.record_activity(&current, spec)?;
    assert_eq!(stats()?.uploads, 3);
    gpu.clear_activity_index()?;
    assert_eq!(stats()?.resident_bytes, 0);
    assert_eq!(values(original)?, expected);
    assert_eq!(
        values(pending)?,
        values(plain.record_activity(&current, spec)?)?
    );
    let _ = gpu.record_activity(&current, spec)?;
    assert_eq!((stats()?.uploads, stats()?.reuses), (4, 1));
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_batch_observation_keeps_independent_streams_in_sample_order() -> Result<()> {
    let gpu = CudaCompute::new(0)?
        .with_activity_index_reuse()
        .with_activity_row_lanes(8)?;
    let lane = graph(&VALUES)?;
    let periods = 19;
    let drives: Vec<_> = (0..periods * 17)
        .map(|i| {
            let b = i / periods;
            if b == 2 || (i + b) % 7 == 0 {
                None
            } else {
                Some(IDS[(i ^ b) % 4])
            }
        })
        .collect();
    let spec = CudaActivityInput {
        periods,
        ticks_per_period: 5,
        drives: &drives,
        amplitude: 0.9,
        observe: &[IDS[3], IDS[0], IDS[2]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let full = gpu.observe_activity(&lane, spec)?;
    assert_eq!(gpu.activity_index_stats()?.unwrap().uploads, 0);
    assert_eq!(full.len(), drives.len() * 3);
    for input in [
        spec,
        CudaActivityInput {
            write_scale: 0.,
            ..spec
        },
    ] {
        let batched = gpu.observe_activity(&lane, input)?;
        let recorded = gpu.record_activity(&lane, input)?;
        assert_eq!(batched, recorded.observations());
        for (one, expected) in drives
            .chunks_exact(periods)
            .zip(batched.chunks_exact(periods * 3))
        {
            let single = gpu.observe_activity(
                &lane,
                CudaActivityInput {
                    drives: one,
                    ..input
                },
            )?;
            assert_eq!(single, expected);
        }
        if input.write_scale == 0. {
            assert_ne!(batched, full);
        }
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_exchange_preserves_time_and_transfers_only_the_edge_trace() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    let lane = graph(&VALUES)?;
    let mut permuted = EDGES;
    permuted.swap(0, 1);
    let incompatible = connections(&VALUES, None, permuted)?;
    let config = CudaActivityStreamConfig {
        amplitude: 0.9,
        observe: &IDS,
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let mut a = device.activity_stream(&lane, config)?;
    let mut b = device.activity_stream(&lane, config)?;
    let mut control = device.activity_stream(&lane, config)?;
    let mut other = device.activity_stream(&incompatible, config)?;
    let size = a.device_bytes();
    for i in 0..55 {
        let x = (i % 7 == 0).then_some(IDS[0]);
        a.tick(x)?;
        assert!(a.exchange_synaptic_traces(&mut b).is_err());
        b.tick((i % 4 == 0).then_some(IDS[1]))?;
        control.tick(x)?;
        other.tick(x)?;
    }
    let before = (a.observe()?, b.observe()?);
    assert_ne!(before.0, before.1);
    assert!(a.exchange_synaptic_traces(&mut other).is_err());
    a.exchange_synaptic_traces(&mut b)?;
    assert_eq!(before, (a.observe()?, b.observe()?));
    assert_eq!((a.ticks(), b.ticks()), (55, 55));
    assert_eq!(size, b.device_bytes());
    // Erase all non-trace history, then probe with the same future input.
    for s in [&mut a, &mut b, &mut control] {
        s.reset_activity_keep_trace()?;
    }
    let mut differs = false;
    for i in 0..12 {
        let drive = Some(IDS[i % 4]);
        a.tick(drive)?;
        b.tick(drive)?;
        control.tick(drive)?;
        assert_eq!(b.observe()?, control.observe()?);
        differs |= a.observe()? != b.observe()?;
    }
    assert!(differs);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_omitting_writes_preserves_trace_and_advances_release_history() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    let lane = graph(&VALUES)?;
    let config = CudaActivityStreamConfig {
        amplitude: 0.9,
        observe: &IDS,
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let mut a = device.activity_stream(&lane, config)?;
    let mut b = device.activity_stream(&lane, config)?;
    let mut off = device.activity_stream(
        &lane,
        CudaActivityStreamConfig {
            write_scale: 0.,
            ..config
        },
    )?;
    let size = a.device_bytes();
    assert!(a.tick_without_trace_writes(Some(NeuronId(49))).is_err());
    assert_eq!(a.ticks(), 0);
    for i in 0..96 {
        let x = (i % 7 == 0).then_some(IDS[0]);
        a.tick_without_trace_writes(x)?;
        off.tick(x)?;
        b.tick(x)?;
        assert_eq!(a.observe()?, off.observe()?);
    }
    assert_ne!(a.observe()?, b.observe()?);
    // Learn the same trace in two streams. Only one sees an intervening
    // series of drives with writing suspended. Removing other histories
    // should then restore identical future responses.
    a.reset()?;
    for i in 0..96 {
        a.tick((i % 7 == 0).then_some(IDS[0]))?;
    }
    assert_eq!(a.observe()?, b.observe()?);
    for i in 0..50 {
        a.tick_without_trace_writes(Some(IDS[i % 4]))?;
    }
    assert_ne!(a.observe()?, b.observe()?);
    a.reset_activity_keep_trace()?;
    b.reset_activity_keep_trace()?;
    assert_eq!((a.ticks(), b.ticks()), (146, 96));
    off.reset()?;
    let mut reads = false;
    for i in 0..20 {
        let x = Some(IDS[i % 4]);
        a.tick(x)?;
        b.tick(x)?;
        off.tick(x)?;
        assert_eq!(a.observe()?, b.observe()?);
        reads |= a.observe()? != off.observe()?;
    }
    assert!(reads);
    assert_eq!(size, a.device_bytes());
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn resident_point_restores_echoes_and_observations_without_replaying_the_prefix() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    let lane = graph(&VALUES)?;
    let config = CudaActivityStreamConfig {
        amplitude: 0.9,
        observe: &IDS[1..3],
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let mut a = device.activity_stream(&lane, config)?;
    let mut b = device.activity_stream(&lane, config)?;
    let start = a.point()?;
    for i in 0..55 {
        a.tick((i % 7 < 2).then_some(IDS[i % 4]))?;
    }
    let at = a.point()?;
    let y = a.observe()?;
    assert_eq!(at.device_bytes(), 4 * (4 * IDS.len() + EDGES.len() + 2));
    assert_eq!(start.device_bytes(), at.device_bytes());
    assert!(b.restore_point(&at).is_err());
    assert_eq!((b.ticks(), b.observe()?), (0, vec![0.; 2]));
    let mut expected = Vec::new();
    for pass in 0..4 {
        if pass > 0 {
            a.reset()?;
            a.tick(Some(IDS[0]))?;
            a.restore_point(&at)?;
        }
        assert_eq!(a.ticks(), 55);
        assert_eq!(a.observe()?, y);
        for i in 0..100 {
            let input = (i % 5 == 0).then_some(IDS[i % 4]);
            if i % 7 == 0 {
                a.tick_without_trace_writes(input)?;
            } else {
                a.tick(input)?;
            }
            if pass == 0 {
                expected.push(a.observe()?);
            } else {
                assert_eq!(a.observe()?, expected[i]);
            }
        }
        a.clear_synaptic_trace()?;
    }
    a.restore_point(&start)?;
    assert_eq!(a.ticks(), 0);
    assert_eq!(a.observe()?, vec![0.; 2]);
    for i in 0..64 {
        a.tick(Some(IDS[i % 4]))?;
        b.tick(Some(IDS[i % 4]))?;
        assert_eq!(a.observe()?, b.observe()?);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_mixes_the_prior_and_candidate_and_trains_all_three_coefficients() -> Result<()> {
    let device = CudaCompute::new(0)?;
    let gate = UpdateGate {
        recurrent: -0.75,
        input: 1.4,
        bias: -0.45,
    };
    let routing = RoutingConfig::soft(-0.2, 1.);
    let mut lane = routed(&VALUES, None, EDGES, routing)?;
    lane.set_continuous_params(ContinuousParams {
        gate: Some(gate),
        ..lane.continuous_params().unwrap()
    })?;
    let stimuli: Vec<_> = (0..24)
        .map(|i| (i % 5 != 3).then_some(IDS[i % 4]))
        .collect();
    let spec = CudaActivityInput {
        periods: 8,
        ticks_per_period: 4,
        drives: &stimuli,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[0], IDS[3]],
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    let cpu = gated_reference(&VALUES, spec, routing, Some(gate), None)?;
    assert!(cpu.terminal.iter().any(|a| a.abs() > 0.001));
    let seeds: Vec<_> = (0..cpu.output.len())
        .map(|i| 0.07 * ((i * 13 % 9) as f32 - 4.))
        .collect();
    for lanes in [1, 8, 32] {
        let backend = device.clone().with_activity_row_lanes(lanes)?;
        let tape = backend.record_activity(&lane, spec)?;
        assert!(error(&tape.states()?, &cpu.states) < 2e-6);
        assert!(error(&tape.terminal_traces()?, &cpu.terminal) < 2e-6);
        assert_eq!(tape.release_origins()?, cpu.origins);
        assert!(error(tape.observations(), &cpu.output) < 2e-6);
        assert_eq!(tape.observations(), backend.observe_activity(&lane, spec)?);
        let g = tape.backward(&seeds)?;
        assert!(g.update_gate.iter().all(|v| v.abs() > 1e-5));
        let gradient = [g.weights, g.biases, g.memories, g.update_gate.to_vec()].concat();
        let base = [VALUES.to_vec(), vec![gate.recurrent, gate.input, gate.bias]].concat();
        let loss = |i, delta| {
            let mut p: Vec<_> = base.iter().copied().map(f64::from).collect();
            p[i] += delta;
            branch_loss(
                p[..15].try_into().unwrap(),
                [Some(p[15..].try_into().unwrap()), None],
                spec,
                routing,
                &cpu.origins,
                &seeds,
                |_, v| v,
            )
        };
        let mut max_error = 0f64;
        for (i, &derivative) in gradient.iter().enumerate() {
            let numerical = (loss(i, 1e-6) - loss(i, -1e-6)) / 2e-6;
            let difference = (numerical - f64::from(derivative)).abs();
            assert!(
                difference < 1e-5,
                "derivative {i} {derivative} vs {numerical}"
            );
            max_error = max_error.max(difference);
        }
        println!("cell gate lanes={lanes} branch_fd={max_error:.9}");
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_activity_uses_only_real_periods_for_local_learning() -> Result<()> {
    use nerva::training::{LocalOja, ParameterBuffers};
    let lane = graph(&VALUES)?;
    let device = CudaCompute::new(0)?;
    let rule = LocalOja { learning_rate: 0.9 };
    // An unused strong pulse is deliberately not silent. The valid None in
    // the second sequence still contributes four real learning transitions.
    let drives = [
        Some(IDS[0]),
        Some(IDS[0]),
        Some(IDS[0]),
        Some(IDS[3]),
        None,
        Some(IDS[2]),
    ];
    let spec = CudaActivityInput {
        periods: 3,
        ticks_per_period: 4,
        drives: &drives,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[1]],
        release: ActivityReleaseConfig::new(0.5, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    for bad in [&[][..], &[1], &[0, 2], &[3, 4], &[usize::MAX, 1]] {
        assert!(
            device
                .record_activity_with_oja_prefixes(&lane, spec, rule, bad)
                .is_err()
        );
    }
    let (_, actual) = device.record_activity_with_oja_prefixes(&lane, spec, rule, &[1, 3])?;
    let (_, full) = device.record_activity_with_oja(&lane, spec, rule)?;
    let (_, mut expected) = device.record_activity_with_oja(
        &lane,
        CudaActivityInput {
            periods: 1,
            drives: &drives[..1],
            ..spec
        },
        rule,
    )?;
    let (_, second) = device.record_activity_with_oja(
        &lane,
        CudaActivityInput {
            drives: &drives[3..],
            ..spec
        },
        rule,
    )?;
    expected.merge(second)?;
    let mut a =
        ParameterBuffers::from_execution(lane.network(), lane.edges(), &lane.config().routing)?;
    a.weights_mut().fill(0.45);
    let mut b = a.clone();
    let mut c = a.clone();
    expected.apply(&mut a)?;
    actual.apply(&mut b)?;
    full.apply(&mut c)?;
    assert!(error(a.weights(), b.weights()) < 2e-7);
    assert!(error(a.weights(), c.weights()) > 1e-6);
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_activity_backward_groups_preserve_the_original_fp32_reductions() -> Result<()> {
    let device = CudaCompute::new(0)?;
    let mut lane = graph(&VALUES)?;
    lane.set_continuous_params(ContinuousParams {
        gate: Some(UpdateGate {
            recurrent: -1.,
            input: 4.,
            bias: -0.5,
        }),
        ..lane.continuous_params().unwrap()
    })?;
    let lengths = [3usize, 3, 7, 5];
    let mut drives = Vec::new();
    let mut seeds = Vec::new();
    for (b, &n) in lengths.iter().enumerate() {
        for t in 0..7 {
            // Different end stimuli, zero derivatives beyond the true end.
            drives.push(Some(IDS[(b + 2 * t) % 4]));
            let x = if t < n {
                0.019 * (2 + b + t) as f32
            } else {
                0.
            };
            seeds.extend([x, -x]);
        }
    }
    let spec = CudaActivityInput {
        periods: 7,
        ticks_per_period: 3,
        drives: &drives,
        amplitude: 0.9,
        observe: &[IDS[2], IDS[0]],
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    for bad in [&[][..], &[3], &[4, 0], &[usize::MAX, 5], &[1, 2, 2]] {
        assert!(
            device
                .record_activity(&lane, spec)?
                .backward_groups(&seeds, bad)
                .is_err()
        );
    }
    let got = device
        .record_activity(&lane, spec)?
        .backward_groups(&seeds, &[2, 1, 1])?;
    assert_eq!(got.len(), 3);
    for (g, (start, end, n)) in got.iter().zip([(0, 2, 3), (2, 3, 7), (3, 4, 5)]) {
        let compact: Vec<_> = (start..end)
            .flat_map(|i| drives[i * 7..i * 7 + n].iter().copied())
            .collect();
        let delta: Vec<_> = (start..end)
            .flat_map(|i| seeds[i * 14..i * 14 + 2 * n].iter().copied())
            .collect();
        let reference = device
            .record_activity(
                &lane,
                CudaActivityInput {
                    periods: n,
                    drives: &compact,
                    ..spec
                },
            )?
            .backward(&delta)?;
        assert_eq!(reference.weights, g.weights);
        assert_eq!(reference.memories, g.memories);
        assert_eq!(reference.biases, g.biases);
        assert_eq!(reference.update_gate, g.update_gate);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_slow_branch_matches_cpu_and_all_parameter_derivatives() -> Result<()> {
    let device = CudaCompute::new(0)?;
    let routing = RoutingConfig::soft(-0.2, 1.);
    let mut lane = routed(&VALUES, None, EDGES, routing)?;
    let slow = SlowState {
        retention: 0.91,
        input_gain: 0.09,
        coupling: -0.8,
    };
    let stimuli: Vec<_> = (0..27)
        .map(|i| (i % 6 != 1).then_some(IDS[i % 4]))
        .collect();
    let spec = CudaActivityInput {
        periods: 9,
        ticks_per_period: 3,
        drives: &stimuli,
        amplitude: 0.9,
        observe: &IDS[0..3],
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., -6., -12.])?,
        write_scale: 0.65,
    };
    let base_tape = device.record_activity(&lane, spec)?;
    assert!(base_tape.slow_states()?.is_empty());
    assert_eq!(base_tape.backward(&[0.; 81])?.slow, [0.; 3]);
    for gate in [
        None,
        Some(UpdateGate {
            recurrent: -0.75,
            input: 1.4,
            bias: -0.45,
        }),
    ] {
        lane.set_continuous_params(ContinuousParams {
            gate,
            slow: Some(slow),
            ..lane.continuous_params().unwrap()
        })?;
        let cpu = gated_reference(&VALUES, spec, routing, gate, Some(slow))?;
        assert!(cpu.terminal.iter().any(|a| a.abs() > 1e-4));
        let seeds: Vec<_> = (0..cpu.output.len())
            .map(|i| 0.07 * ((i * 13 % 9) as f32 - 4.))
            .collect();
        for lanes in [1, 8, 32] {
            let backend = device.clone().with_activity_row_lanes(lanes)?;
            let tape = backend.record_activity(&lane, spec)?;
            let observed = tape.observations().to_vec();
            let slow_error = error(&tape.slow_states()?, &cpu.slow);
            assert!(slow_error < 2e-6);
            assert!(error(&tape.states()?, &cpu.states) < 2e-6);
            assert!(error(tape.observations(), &cpu.output) < 2e-6);
            assert!(error(&tape.terminal_traces()?, &cpu.terminal) < 2e-6);
            assert_eq!(tape.release_origins()?, cpu.origins);
            assert_eq!(observed, backend.observe_activity(&lane, spec)?);
            let g = tape.backward(&seeds)?;
            assert!(g.slow.iter().all(|v| v.abs() > 1e-6));
            let mut base = VALUES.to_vec();
            let mut gradient = [g.weights, g.biases, g.memories].concat();
            if let Some(u) = gate {
                base.extend([u.recurrent, u.input, u.bias]);
                gradient.extend(g.update_gate);
            } else {
                assert_eq!(g.update_gate, [0.; 3]);
            }
            base.extend([slow.retention, slow.input_gain, slow.coupling]);
            gradient.extend(g.slow);
            let loss = |i, delta| {
                let mut p: Vec<_> = base.iter().copied().map(f64::from).collect();
                p[i] += delta;
                let shared = gate.map(|_| p[15..18].try_into().unwrap());
                let filter = p[p.len() - 3..].try_into().unwrap();
                branch_loss(
                    p[..15].try_into().unwrap(),
                    [shared, Some(filter)],
                    spec,
                    routing,
                    &cpu.origins,
                    &seeds,
                    |_, y| y,
                )
            };
            let mut fd = 0f64;
            for (i, &analytical) in gradient.iter().enumerate() {
                let numerical = (loss(i, 1e-6) - loss(i, -1e-6)) / 2e-6;
                let diff = (numerical - f64::from(analytical)).abs();
                assert!(diff < 1e-5, "derivative {i} {analytical} vs {numerical}");
                fd = fd.max(diff);
            }
            println!(
                "slow cell lanes={lanes} params={} state={slow_error:.9} branch_fd={fd:.9}",
                gradient.len()
            );
            let groups = backend
                .record_activity(&lane, spec)?
                .backward_groups(&seeds, &[1, 2])?;
            for ((drives, seed), group) in
                [(&stimuli[..9], &seeds[..27]), (&stimuli[9..], &seeds[27..])]
                    .into_iter()
                    .zip(groups)
            {
                let solo = backend
                    .record_activity(&lane, CudaActivityInput { drives, ..spec })?
                    .backward(seed)?;
                assert_eq!(group.slow, solo.slow);
                assert_eq!(group.weights, solo.weights);
                assert_eq!(group.update_gate, solo.update_gate);
            }
        }
    }
    lane.set_continuous_slow_retention_offsets([(IDS[0], 0.01)].into_iter().collect())?;
    assert!(device.record_activity(&lane, spec).is_err());
    assert!(device.observe_activity(&lane, spec).is_err());
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_slow_state_survives_points_and_follows_cell_resets() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?.with_activity_row_lanes(8)?;
    let mut lane = graph(&VALUES)?;
    let config = CudaActivityStreamConfig {
        amplitude: 1.,
        observe: &IDS,
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., -6., -12.])?,
        write_scale: 0.65,
    };
    let sizes = {
        let a = device.activity_stream(&lane, config)?;
        (a.device_bytes(), a.point()?.device_bytes())
    };
    lane.set_continuous_params(ContinuousParams {
        slow: Some(SlowState {
            retention: 0.99,
            input_gain: 0.01,
            coupling: 0.8,
        }),
        ..lane.continuous_params().unwrap()
    })?;
    let mut a = device.activity_stream(&lane, config)?;
    let fresh = a.observe()?;
    for _ in 0..53 {
        a.tick(Some(IDS[0]))?;
    }
    let at = a.point()?;
    assert_eq!(a.device_bytes(), sizes.0 + 4 * (IDS.len() + 3));
    assert_eq!(at.device_bytes(), sizes.1 + 4 * IDS.len());
    let mut history = Vec::new();
    for pass in 0..3 {
        if pass > 0 {
            a.restore_point(&at)?;
        }
        a.clear_synaptic_trace()?;
        for i in 0..64 {
            a.tick_without_trace_writes(None)?;
            let y = a.observe()?;
            if pass == 0 {
                history.push(y);
            } else {
                assert_eq!(y, history[i]);
            }
        }
        assert!(history[63][0] > 0.05);
        if pass == 1 {
            a.reset()?;
        } else {
            a.reset_activity_keep_trace()?;
        }
        a.clear_synaptic_trace()?;
        a.tick(None)?;
        let mut b = device.activity_stream(&lane, config)?;
        assert_eq!(b.observe()?, fresh);
        b.tick(None)?;
        assert_eq!(a.observe()?, b.observe()?);
    }
    Ok(())
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC"]
fn cuda_activity_edge_interleaving_preserves_sample_order_and_group_boundaries() -> Result<()> {
    use nerva::training::{LocalOja, ParameterBuffers};
    let device = CudaCompute::new(0)?.with_activity_index_reuse();
    let interleaved = device.clone().with_activity_interleaved_edges();
    let forced = interleaved.clone().with_activity_row_lanes(8)?;
    for batch in [7usize, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65] {
        let mut lane = graph(&VALUES)?;
        for flags in 0..4 {
            let extended = flags & 2 != 0;
            lane.set_continuous_params(ContinuousParams {
                gate: (flags & 1 != 0).then_some(UpdateGate {
                    recurrent: -1.,
                    input: 4.,
                    bias: -0.5,
                }),
                slow: extended.then_some(SlowState {
                    retention: 0.9,
                    input_gain: 0.1,
                    coupling: -0.6,
                }),
                ..lane.continuous_params().unwrap()
            })?;
            let periods = 9 + flags;
            let lengths: Vec<_> = (0..batch).map(|i| periods - i % 4).collect();
            let drives: Vec<_> = (0..batch * periods)
                .map(|j| ((j * 31 + j / periods) % 7 < 5).then_some(IDS[(j + j / 7) % 4]))
                .collect();
            let spec = CudaActivityInput {
                periods,
                ticks_per_period: 3,
                drives: &drives,
                amplitude: 0.9,
                observe: &IDS[0..3],
                release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
                gate: SynapticWriteGate::new([-0.5, 12., -6., -12.])?,
                write_scale: 0.65,
            };
            let seeds: Vec<_> = (0..drives.len() * 3)
                .map(|i| {
                    if i / 3 % periods < lengths[i / 3 / periods] {
                        (i * 37 % 137) as f32 * 0.003 - 0.21
                    } else {
                        0.
                    }
                })
                .collect();
            let run = |gpu: &CudaCompute, packed: bool| -> Result<Vec<u32>> {
                let (tape, oja) = gpu.record_activity_with_oja_prefixes(
                    &lane,
                    spec,
                    LocalOja { learning_rate: 0.5 },
                    &lengths,
                )?;
                assert_eq!(tape.interleaved_edges(), packed);
                let mut params = ParameterBuffers::from_execution(
                    lane.network(),
                    lane.edges(),
                    &lane.config().routing,
                )?;
                oja.apply(&mut params)?;
                let mut result = tape.release_origins()?;
                let mut push = |v: &[f32]| result.extend(v.iter().map(|x| x.to_bits()));
                push(params.weights());
                push(tape.observations());
                push(&tape.states()?);
                push(&tape.slow_states()?);
                let traces = tape.terminal_traces()?;
                assert!(traces.iter().any(|&v| v != 0.));
                push(&traces);
                let groups = match flags {
                    0 => vec![batch],
                    1 => vec![1; batch],
                    2 => vec![batch - 1, 1],
                    _ => vec![1, 3, batch - 5, 1],
                };
                for g in tape.backward_groups(&seeds, &groups)? {
                    push(&g.weights);
                    push(&g.biases);
                    push(&g.memories);
                    push(&g.update_gate);
                    push(&g.slow);
                }
                Ok(result)
            };
            let reference = run(&device, false)?;
            let packed = matches!(batch, 8 | 16 | 32 | 64);
            assert!(reference == run(&interleaved, packed)?);
            if packed {
                assert!(reference == run(&forced, false)?);
            }
        }
    }
    Ok(())
}
#[test]
#[ignore = "requires NVIDIA driver and NVRTC"]
fn cuda_activity_cell_transfer_keeps_recipient_edges_and_refreshes_ports() -> Result<()> {
    use nerva::compute::cuda::CudaActivityStreamConfig;
    let device = CudaCompute::new(0)?;
    let observed = [IDS[3], IDS[0], IDS[2]];
    let config = CudaActivityStreamConfig {
        amplitude: 0.9,
        observe: &observed,
        release: ActivityReleaseConfig::new(0.65, 1e-5, 0.5, false)?,
        gate: SynapticWriteGate::new([-0.5, 12., 9., 8.])?,
        write_scale: 0.65,
    };
    for slow in [false, true] {
        let mut lane = graph(&VALUES)?;
        if slow {
            lane.set_continuous_params(ContinuousParams {
                slow: Some(SlowState {
                    retention: 0.97,
                    input_gain: 0.03,
                    coupling: 0.8,
                }),
                ..lane.continuous_params().unwrap()
            })?;
        }
        let mut stream = device.activity_stream(&lane, config)?;
        let other = device.activity_stream(&lane, config)?.point()?;
        let initial = stream.point()?;
        let all = [true; 4];
        assert!(stream.copy_cells_from(&other, &all).is_err());
        let mut starts = Vec::new();
        for j in [0, 2] {
            stream.reset()?;
            for t in 0..55 {
                stream.tick((t % 7 < 3).then_some(IDS[j]))?;
            }
            starts.push((stream.point()?, stream.observe()?));
        }
        let [(a, x), (b, y)] = starts.as_slice() else {
            unreachable!()
        };
        assert_ne!(x, y);
        assert!(stream.copy_cells_from(&initial, &all).is_err());
        assert!(stream.copy_cells_from(a, &all[..3]).is_err());
        assert_eq!(&stream.observe()?, y);

        for mask in 0..16 {
            stream.restore_point(a)?;
            let selected: [bool; 4] = std::array::from_fn(|i| (mask & (1 << i)) != 0);
            stream.copy_cells_from(b, &selected)?;
            assert_eq!(stream.ticks(), 55);
            let mixed = stream.observe()?;
            for (p, j) in [3, 0, 2].into_iter().enumerate() {
                assert_eq!(mixed[p], if selected[j] { y[p] } else { x[p] });
            }
        }

        // Without any edges carrying traces or new releases written back,
        // two complementary transfers must also reproduce the slow dynamics.
        let mut expected = Vec::new();
        for (i, start) in [b, a].into_iter().enumerate() {
            stream.restore_point(start)?;
            stream.clear_synaptic_trace()?;
            if i == 1 {
                stream.copy_cells_from(b, &[true, false, false, true])?;
                stream.copy_cells_from(b, &[false, true, true, false])?;
            }
            for t in 0..24 {
                stream.tick_without_trace_writes(None)?;
                if i == 0 {
                    expected.push(stream.observe()?);
                } else {
                    assert_eq!(stream.observe()?, expected[t]);
                }
            }
        }

        // With the same cells but a different recipient trace, the next
        // signal must be different. The donor point is never consumed.
        stream.restore_point(a)?;
        stream.copy_cells_from(b, &all)?;
        assert_eq!(&stream.observe()?, y);
        stream.tick_without_trace_writes(None)?;
        let mixed = stream.observe()?;
        stream.restore_point(b)?;
        assert_eq!(&stream.observe()?, y);
        stream.tick_without_trace_writes(None)?;
        assert_ne!(stream.observe()?, mixed);
    }
    Ok(())
}
