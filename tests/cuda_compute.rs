#![cfg(feature = "cuda")]

use nerva::{
    compute::{
        ComputeBackend, ComputeNeuronState, CpuCompute, CudaCompute, DenseNeuronBatch,
        FlatNeuronInputs,
        cuda::{ABS_TOLERANCE, REL_TOLERANCE},
    },
    config::{IntrinsicDynamicsConfig, LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::{ExcitatoryCausalUtility, PairStdp},
    math::Position3D,
    primitives::Weight,
    runtime::Simulation,
};

#[cfg(feature = "tensor")]
#[test]
#[ignore = "requires NVIDIA GPU and cuBLAS; run explicitly with --ignored"]
fn rectangular_linear_projection_and_accumulated_gradients() {
    use nerva::compute::cuda::CudaLinear;

    let linear = CudaLinear::new(0).expect("CUDA linear validation requires cuBLAS");
    let input = [1.0, 2.0, 3.0, -1.0, 0.0, 2.0];
    let weights = [2.0, -1.0, 0.0, 1.0, 1.0, -1.0, 0.0, 2.0, 3.0, -2.0, 1.0, 1.0];
    let seed = [1.0, -2.0, 3.0, 4.0, 0.0, 1.0, -1.0, 2.0];
    let mut gradient = [0.5; 12];
    assert_eq!(
        linear.forward(&input, &weights, 3).unwrap(),
        [0., 0., 13., 3., -2., -3., 6., 4.]
    );
    assert_eq!(
        linear.backward(&input, &weights, 3, &seed, &mut gradient).unwrap(),
        [-8., 7., 15., -3., 1., -2.]
    );
    assert_eq!(
        gradient,
        [1.5, 2.5, 3.5, -2.5, -3.5, -3.5, 4.5, 6.5, 7.5, 2.5, 8.5, 16.5]
    );
    assert!(linear.forward(&input, &weights, 4).is_err());
    assert!(linear.backward(&input, &weights, 3, &seed[..7], &mut gradient).is_err());
}

fn floats(s: &ComputeNeuronState) -> [f32; 12] {
    [
        s.membrane_potential,
        s.activity_trace,
        s.input_trace,
        s.threshold,
        s.burst_drive,
        s.adaptation_drive,
        s.rebound_drive,
        s.threshold_adaptation,
        s.intrinsic_current,
        s.structural_drive,
        s.threshold_modulation,
        s.current_modulation,
    ]
}

fn close(cpu: &[ComputeNeuronState], gpu: &[ComputeNeuronState]) -> f32 {
    assert_eq!(cpu.len(), gpu.len());
    let mut max_error = 0.0_f32;
    for (row, (cpu, gpu)) in cpu.iter().zip(gpu).enumerate() {
        assert_eq!(
            (
                cpu.last_update,
                cpu.refractory_until,
                cpu.last_spike_time,
                cpu.last_spike_valid,
                cpu.spike_count,
                cpu.last_homeostasis_update
            ),
            (
                gpu.last_update,
                gpu.refractory_until,
                gpu.last_spike_time,
                gpu.last_spike_valid,
                gpu.spike_count,
                gpu.last_homeostasis_update
            ),
            "discrete state row {row}"
        );
        for (column, (a, b)) in floats(cpu).into_iter().zip(floats(gpu)).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            let error = (a - b).abs();
            max_error = max_error.max(error);
            assert!(
                error <= ABS_TOLERANCE + REL_TOLERANCE * a.abs().max(b.abs()),
                "row={row} field={column} CPU={a} GPU={b} error={error}"
            );
        }
    }
    max_error
}

struct Random(u64);
impl Random {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 40) as f32 / 16777216.0
    }
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn thousands_of_seeded_states_match_cpu_and_replay_on_cuda() {
    let mut gpu =
        CudaCompute::new(0).expect("GPU validation requires working CUDA, never skip silently");
    println!("device={}", gpu.device_name());
    let start = SimTime((1_u64 << 53) + 17);
    let at = start.checked_add_us(777).unwrap();
    let mut random = Random(0xc0da_5eed);
    let mut network = Network::new();
    let mut rows = Vec::new();
    for id in 0..8_192_u64 {
        let tau = 200.0 + random.next() * 20_000.0;
        let config = NeuronConfig {
            resting_potential: 0.0,
            reset_potential: -0.1,
            threshold: 1.0 + random.next(),
            membrane_tau_us: tau,
            activity_trace_tau_us: 500.0 + random.next() * 100_000.0,
            refractory_period_us: (random.next() * 100.0) as u64,
            intrinsic: if id % 2 == 0 {
                IntrinsicDynamicsConfig {
                    intrinsic_drive: random.next() * 200.0,
                    burst_gain: random.next() * 200.0,
                    adaptation_gain: random.next() * 100.0,
                    threshold_adaptation_gain: random.next() * 0.2,
                    rebound_gain: random.next() * 100.0,
                    burst_tau_us: if id % 3 == 0 { tau } else { tau * 1.7 },
                    adaptation_tau_us: tau * 0.7,
                    rebound_tau_us: tau * 2.0,
                    ..Default::default()
                }
            } else {
                Default::default()
            },
        };
        let mut cell = Neuron::new(
            NeuronId(id * 17 + 2),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            config,
            start,
        )
        .unwrap();
        let mut state = cell.numerical_state();
        state.membrane_potential = random.next() * 1.5 - 0.5;
        state.threshold += 0.1;
        state.threshold_modulation = (id as i32 % 7 - 3) as f32 * 0.05;
        state.current_modulation = (id as i32 % 11 - 5) as f32 * 0.5;
        state.activity_trace = random.next() * 3.0;
        state.input_trace = random.next() * 5.0;
        state.burst_drive = random.next() * 100.0;
        state.adaptation_drive = random.next() * 50.0;
        state.rebound_drive = random.next() * 80.0;
        state.threshold_adaptation = random.next() * 0.2;
        state.intrinsic_current = random.next() * 20.0 - 10.0;
        state.structural_drive = random.next();
        if id % 4 == 0 {
            state.refractory_until = at.checked_add_us(100).unwrap();
        }
        if id % 3 == 0 {
            state.last_spike_valid = 1;
            state.last_spike_time = start.as_micros();
            state.spike_count = 3;
        }
        cell.apply_numerical_state(state).unwrap();
        let amplitudes = if id % 257 == 0 && id % 2 != 0 {
            vec![f32::MAX, -f32::MAX, 1.0]
        } else {
            (0..id % 6).map(|_| random.next() * 1.2 - 0.4).collect()
        };
        rows.push((cell.id(), amplitudes));
        network.add_neuron(cell).unwrap();
    }
    let ids: Vec<_> = network.neuron_ids().collect();
    let original = DenseNeuronBatch::from_network(&network, &ids).unwrap();
    let mut cpu = original.clone();
    let mut cuda = original.clone();
    let mut replay = original;
    CpuCompute.advance_neurons(&mut cpu, at).unwrap();
    gpu.advance_neurons(&mut cuda, at).unwrap();
    gpu.advance_neurons(&mut replay, at).unwrap();
    println!(
        "advance rows=8192 max_abs_error={}",
        close(cpu.states(), cuda.states())
    );
    for (a, b) in cuda.states().iter().zip(replay.states()) {
        assert_eq!(floats(a).map(f32::to_bits), floats(b).map(f32::to_bits));
    }
    let mut inputs = FlatNeuronInputs::from_rows(rows).unwrap();
    let mut gpu_inputs = inputs.clone();
    let mut replay_inputs = inputs.clone();
    let cpu_spikes = CpuCompute
        .integrate_neurons(&mut cpu, &mut inputs, at)
        .unwrap();
    let gpu_spikes = gpu
        .integrate_neurons(&mut cuda, &mut gpu_inputs, at)
        .unwrap();
    let replay_spikes = gpu
        .integrate_neurons(&mut replay, &mut replay_inputs, at)
        .unwrap();
    assert_eq!(cpu_spikes, gpu_spikes);
    assert_eq!(gpu_spikes, replay_spikes);
    println!(
        "integrate rows=8192 spikes={} max_abs_error={}",
        cpu_spikes.len(),
        close(cpu.states(), cuda.states())
    );
    for (a, b) in cuda.states().iter().zip(replay.states()) {
        assert_eq!(floats(a).map(f32::to_bits), floats(b).map(f32::to_bits));
    }
    cuda.write_back(&mut network).unwrap();
}

fn small_network() -> Network {
    let mut network = Network::new();
    for id in 0..16 {
        network
            .add_neuron(
                Neuron::new(
                    NeuronId(id),
                    Position3D::ORIGIN,
                    Polarity::Excitatory,
                    None,
                    NeuronConfig {
                        resting_potential: 0.0,
                        reset_potential: 0.0,
                        threshold: 1.0,
                        refractory_period_us: 10,
                        ..Default::default()
                    },
                    SimTime::ZERO,
                )
                .unwrap(),
            )
            .unwrap();
    }
    for id in 0..16 {
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(id),
                    NeuronId((id + 1) % 16),
                    Weight::new(0.3).unwrap(),
                    7,
                    true,
                )
                .unwrap(),
            )
            .unwrap();
    }
    network
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn cuda_runs_real_simulation_with_stdp_and_utility() {
    let network = small_network();
    let make = |network| {
        Simulation::with_utility_rule(
            network,
            PairStdp::new(&LearningConfig::default()),
            Box::new(ExcitatoryCausalUtility),
            RuntimeConfig::default(),
            1.0,
        )
        .unwrap()
        .with_profiling()
    };
    let mut cpu = make(network.clone());
    let mut gpu = make(network).with_compute_backend(CudaCompute::new(0).unwrap());
    for round in 0..12_u64 {
        for (offset, id, amplitude) in [(0, round % 16, 1.1), (10, (round + 1) % 16, 0.8)] {
            let at = SimTime(round * 1_000 + offset);
            cpu.schedule_external_input(at, NeuronId(id), amplitude)
                .unwrap();
            gpu.schedule_external_input(at, NeuronId(id), amplitude)
                .unwrap();
        }
    }
    let report = cpu.run().unwrap();
    assert_eq!(report, gpu.run().unwrap());
    assert_eq!(cpu.event_log(), gpu.event_log());
    let cpu_cells: Vec<_> = cpu
        .network()
        .neurons()
        .map(Neuron::numerical_state)
        .collect();
    let gpu_cells: Vec<_> = gpu
        .network()
        .neurons()
        .map(Neuron::numerical_state)
        .collect();
    close(&cpu_cells, &gpu_cells);
    assert_eq!(
        cpu.network().synapses().collect::<Vec<_>>(),
        gpu.network().synapses().collect::<Vec<_>>()
    );
    println!(
        "simulation batches={} spikes={} identical event log and synapses",
        report.batches_processed, report.spikes_emitted
    );
    println!(
        "CPU batch total_us={:.3}; CUDA batch total_us={:.3}",
        cpu.profile()
            .unwrap()
            .phase(nerva::runtime::ProfilePhase::Batch)
            .total
            .as_secs_f64()
            * 1e6,
        gpu.profile()
            .unwrap()
            .phase(nerva::runtime::ProfilePhase::Batch)
            .total
            .as_secs_f64()
            * 1e6
    );
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn cuda_preserves_numerical_error_prefix_and_handles_empty_batches() {
    let mut gpu = CudaCompute::new(0).unwrap();
    let network = small_network();
    let mut empty = DenseNeuronBatch::from_network(&network, &[]).unwrap();
    gpu.advance_neurons(&mut empty, SimTime::ZERO).unwrap();
    assert!(
        gpu.integrate_neurons(
            &mut empty,
            &mut FlatNeuronInputs::from_rows([]).unwrap(),
            SimTime::ZERO
        )
        .unwrap()
        .is_empty()
    );
    let mut cpu = DenseNeuronBatch::from_network(&network, &[NeuronId(0), NeuronId(1)]).unwrap();
    let mut cuda = cpu.clone();
    // GPU detects refractory overflow on both cells; CPU replay preserves the
    // exact first failing cell state/error instead of publishing parallel work.
    let mut inputs =
        FlatNeuronInputs::from_rows([(NeuronId(0), vec![1.1]), (NeuronId(1), vec![1.1])]).unwrap();
    let mut gpu_inputs = inputs.clone();
    assert_eq!(
        CpuCompute.integrate_neurons(&mut cpu, &mut inputs, SimTime(u64::MAX)),
        gpu.integrate_neurons(&mut cuda, &mut gpu_inputs, SimTime(u64::MAX))
    );
    assert_eq!(cpu, cuda);
    assert_eq!(inputs, gpu_inputs);
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn cuda_runs_endogenous_chemistry_delayed_learning_and_short_term_release() {
    use nerva::{
        core::ShortTermConfig,
        learning::ThreeFactorConfig,
        neuromodulation::{ChemicalConfig, ModulationState, ReceptorProfile, ReleaseProfile},
    };
    let mut network = small_network();
    for id in 0..16 {
        network
            .neuron_mut(NeuronId(id))
            .unwrap()
            .set_receptor_profile(ReceptorProfile {
                dopamine_d1_like: if id % 2 == 1 { 0.75 } else { 0.25 },
                dopamine_d2_like: 0.1,
                acetylcholine: 0.2,
                noradrenaline: 0.2,
            })
            .unwrap();
        if id % 3 == 0 {
            network
                .synapse_mut(SynapseId(id))
                .unwrap()
                .set_short_term(Some(ShortTermConfig {
                    utilization: 0.2,
                    facilitation_increment: 0.15,
                    recovery_tau_us: 100_000.,
                    facilitation_tau_us: 500_000.,
                }))
                .unwrap();
        }
    }
    for id in [0, 8] {
        network
            .neuron_mut(NeuronId(id))
            .unwrap()
            .set_release_profile(ReleaseProfile {
                dopamine: 0.001,
                acetylcholine: 0.001,
                noradrenaline: 0.001,
            })
            .unwrap();
    }
    let initial: Vec<_> = network.synapses().map(|edge| edge.weight()).collect();
    let make = |network| {
        Simulation::new(
            network,
            PairStdp::new(&LearningConfig::default())
                .with_three_factor(ThreeFactorConfig::default())
                .unwrap(),
            RuntimeConfig::default(),
            1.,
        )
        .unwrap()
        .with_neuromodulation(ChemicalConfig::default())
        .unwrap()
    };
    let mut cpu = make(network.clone());
    let mut gpu = make(network).with_compute_backend(CudaCompute::new(0).unwrap());
    for round in 0..8 {
        for (offset, id) in [(1_000, 0), (6_000, 1), (10_000, 8), (15_000, 9)] {
            let at = SimTime(round * 20_000 + offset);
            cpu.schedule_external_input(at, NeuronId(id), 1.3).unwrap();
            gpu.schedule_external_input(at, NeuronId(id), 1.3).unwrap();
        }
    }
    let report = cpu.run_until(SimTime(400_000)).unwrap();
    assert_eq!(report, gpu.run_until(SimTime(400_000)).unwrap());
    assert_eq!(cpu.event_log(), gpu.event_log());
    assert_eq!(cpu.chemical_field(), gpu.chemical_field());
    assert!(cpu.chemical_field().unwrap().pulse_count() > 0);
    assert_ne!(
        cpu.network().neuron(NeuronId(1)).unwrap().modulation(),
        ModulationState::default()
    );
    let cells = |sim: &Simulation<PairStdp>| {
        sim.network()
            .neurons()
            .map(Neuron::numerical_state)
            .collect::<Vec<_>>()
    };
    let max_error = close(&cells(&cpu), &cells(&gpu));
    let cpu_edges: Vec<_> = cpu.network().synapses().collect();
    assert_eq!(cpu_edges, gpu.network().synapses().collect::<Vec<_>>());
    assert!(cpu_edges.iter().any(|e| {
        e.short_term()
            .is_some_and(|(_, state)| state.updated_at.is_some())
    }));
    assert!(cpu_edges.iter().zip(initial).any(|(e, w)| e.weight() != w));
    assert!(
        cpu.event_log()
            .iter()
            .any(|e| matches!(e, nerva::runtime::ObservationEvent::WeightChanged { .. }))
    );
    println!(
        "neuromodulated batches={} spikes={} pulses={} identical events/synapses/chemistry; max_abs_error={}",
        report.batches_processed,
        report.spikes_emitted,
        cpu.chemical_field().unwrap().pulse_count(),
        max_error
    );
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn continuous_tensors_match_cpu_for_every_activation() {
    use nerva::core::{
        continuous::{Activation, ContinuousInput, ContinuousParams, SlowState},
        gated::UpdateGate,
        stochastic::{AdditiveNoise, NoiseDistribution},
    };

    let mut gpu = CudaCompute::new(0).expect("working CUDA");
    let mut random = Random(31);
    let inputs: Vec<_> = (0..4097)
        .map(|_| ContinuousInput {
            previous: 2.0 * random.next() - 1.0,
            previous_slow: 2.0 * random.next() - 1.0,
            input: 4.0 * random.next() - 2.0,
            noise_sample: 2.0 * random.next() - 1.0,
        })
        .collect();
    for activation in [
        Activation::Identity,
        Activation::Tanh,
        Activation::Relu,
        Activation::Silu,
    ] {
        let params = ContinuousParams {
            activation,
            memory: 0.4,
            bias: 0.05,
            slow: Some(SlowState {
                retention: 0.8,
                input_gain: 0.3,
                coupling: 0.2,
            }),
            gate: Some(UpdateGate {
                recurrent: -0.5,
                input: 0.4,
                bias: 0.03,
            }),
            noise: Some(AdditiveNoise {
                distribution: NoiseDistribution::Uniform,
                deviation: 0.1,
            }),
        };
        let cpu = CpuCompute.continuous_step(params, &inputs).unwrap();
        let device = gpu.continuous_step(params, &inputs).unwrap();
        assert_eq!(device, gpu.continuous_step(params, &inputs).unwrap());
        for (reference, actual) in cpu.into_iter().zip(device) {
            assert!(reference.is_finite() && actual.is_finite());
            let expected = params.backward_state(reference, 0.8, -0.2);
            let gradient = params.backward_state(actual, 0.8, -0.2);
            for (a, b) in [
                (reference.output, actual.output),
                (reference.pre_activation, actual.pre_activation),
                (reference.slow, actual.slow),
                (expected.previous, gradient.previous),
                (expected.input, gradient.input),
                (expected.previous_slow, gradient.previous_slow),
                (expected.noise, gradient.noise),
            ]
            .into_iter()
            .chain(expected.gate.into_iter().zip(gradient.gate))
            .chain(expected.slow.into_iter().zip(gradient.slow))
            {
                assert!(
                    (a - b).abs() <= ABS_TOLERANCE + REL_TOLERANCE * a.abs(),
                    "{activation:?}: {a} vs {b}"
                );
            }
        }
    }
    assert!(
        gpu.continuous_step(ContinuousParams::default(), &[])
            .unwrap()
            .is_empty()
    );
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn continuous_cuda_runs_the_synchronous_runtime() {
    use nerva::{
        core::continuous::ContinuousParams,
        runtime::iterative::{HaltingConfig, IterativeConfig, IterativeExecution, RoutingConfig},
    };

    let mut graph = Network::new();
    for id in 1..=2 {
        graph
            .add_neuron(
                Neuron::new(
                    NeuronId(id),
                    Position3D::ORIGIN,
                    Polarity::Excitatory,
                    None,
                    NeuronConfig::default(),
                    SimTime::ZERO,
                )
                .unwrap(),
            )
            .unwrap();
    }
    for (id, from, to) in [(1, 1, 2), (2, 2, 1)] {
        graph
            .add_synapse(
                Synapse::new(
                    SynapseId(id),
                    NeuronId(from),
                    NeuronId(to),
                    Weight::new(0.3).unwrap(),
                    1,
                    true,
                )
                .unwrap(),
            )
            .unwrap();
    }
    let config = IterativeConfig {
        halting: HaltingConfig::fixed(4),
        routing: RoutingConfig::adaptive(0.3, 0.5, 0.1),
        ..IterativeConfig::default()
    };
    let params = ContinuousParams {
        memory: 0.4,
        ..ContinuousParams::default()
    };
    let mut cpu =
        IterativeExecution::new_continuous(graph.clone(), config.clone(), params).unwrap();
    let mut gpu = IterativeExecution::new_continuous(graph, config, params)
        .unwrap()
        .with_backend(Box::new(CudaCompute::new(0).expect("working CUDA")));

    let input = [(NeuronId(1), 0.7)];
    let a = cpu.run(&input).unwrap();
    let b = gpu.run(&input).unwrap();
    assert_eq!((a.steps, a.updates, a.halt), (b.steps, b.updates, b.halt));
    for (a, b) in a.step_reports.iter().zip(&b.step_reports) {
        assert_eq!(a.aggregated_edges, b.aggregated_edges);
        for (&a, &b) in a.outputs.iter().zip(&b.outputs) {
            assert!((a - b).abs() <= ABS_TOLERANCE + REL_TOLERANCE * a.abs());
        }
    }
}

#[cfg(feature = "tensor")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn spiking_tensor_transitions_match_the_cpu_reference() {
    use nerva::compute::tensor::{CpuTensorKernel, CudaTensorKernel, TensorBatch, TensorKernel};

    let mut network = Network::new();
    let id = NeuronId(1);
    network
        .add_neuron(
            Neuron::new(
                id,
                Position3D::ORIGIN,
                Polarity::Excitatory,
                None,
                NeuronConfig::default(),
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    let mut cpu = TensorBatch::from_network(&network, &[id]).unwrap();
    let mut gpu = cpu.clone();
    let mut cpu_kernel = CpuTensorKernel::new();
    let mut gpu_kernel = CudaTensorKernel::new(0).expect("working CUDA");
    let time = SimTime::from_micros(1000);
    cpu_kernel.advance(&mut cpu, time).unwrap();
    gpu_kernel.advance(&mut gpu, time).unwrap();
    let mut cpu_input = FlatNeuronInputs::from_rows([(id, vec![25.0])]).unwrap();
    let mut gpu_input = cpu_input.clone();
    assert_eq!(
        cpu_kernel
            .integrate(&mut cpu, &mut cpu_input, time)
            .unwrap(),
        gpu_kernel
            .integrate(&mut gpu, &mut gpu_input, time)
            .unwrap(),
    );
    close(cpu.states(), gpu.states());
}

#[cfg(feature = "tensor")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn affine_normalization_and_gradients_match_cpu_on_cuda() {
    use nerva::compute::tensor::normalization::Normalization;

    let gpu = CudaCompute::new(0).expect("working CUDA");
    let mut random = Random(231);
    let input: Vec<_> = (0..259 * 31).map(|_| 3.0 * random.next() - 0.9).collect();
    let seed: Vec<_> = (0..input.len())
        .map(|_| 2.0 * random.next() - 1.0)
        .collect();
    let scale: Vec<_> = (0..31).map(|_| random.next()).collect();
    let shift: Vec<_> = (0..31).map(|_| random.next() - 0.5).collect();
    let check = |actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() <= ABS_TOLERANCE + REL_TOLERANCE * b.abs(),
                "{a} vs {b}"
            );
        }
    };
    for kind in [Normalization::RmsNorm, Normalization::LayerNorm] {
        for bias in [None, Some(shift.as_slice())] {
            let epsilon = 1e-5;
            let expected = kind.forward(&input, &scale, bias, epsilon).unwrap();
            let actual = gpu.normalize(kind, &input, &scale, bias, epsilon).unwrap();
            check(&actual, &expected);
            let expected = kind.backward(&input, &scale, bias, epsilon, &seed).unwrap();
            let actual = gpu
                .normalize_backward(kind, &input, &scale, bias, epsilon, &seed)
                .unwrap();
            check(&actual.input, &expected.input);
            check(&actual.scale, &expected.scale);
            assert_eq!(actual.bias.is_some(), expected.bias.is_some());
            if let (Some(a), Some(b)) = (actual.bias, expected.bias) {
                check(&a, &b);
            }
        }
        let empty = gpu
            .normalize_backward(kind, &[], &scale, None, 1e-5, &[])
            .unwrap();
        assert_eq!(empty.scale, vec![0.0; scale.len()]);
        assert!(
            gpu.normalize(kind, &[f32::NAN], &[1.0], None, 1e-5)
                .is_err()
        );
    }
}

#[cfg(feature = "tensor")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn full_and_causal_attention_match_cpu_on_cuda() {
    use nerva::compute::tensor::attention::{Attention, AttentionMask};

    let gpu = CudaCompute::new(0).expect("working CUDA");
    let mut random = Random(87);
    let mut data = |len| {
        (0..len)
            .map(|_| 2.0 * random.next() - 0.9)
            .collect::<Vec<_>>()
    };
    let query = data(17 * 7);
    let key = data(23 * 7);
    let value = data(23 * 5);
    let seed = data(17 * 5);
    let check = |actual: &[f32], expected: &[f32]| {
        assert_eq!(actual.len(), expected.len());
        for (&a, &b) in actual.iter().zip(expected) {
            assert!(
                (a - b).abs() <= ABS_TOLERANCE + REL_TOLERANCE * b.abs(),
                "{a} vs {b}"
            );
        }
    };
    for mask in [
        AttentionMask::Full,
        AttentionMask::Causal { query_offset: 2 },
    ] {
        let expected = Attention::forward(&query, &key, &value, 7, 5, mask).unwrap();
        let actual = gpu.attention(&query, &key, &value, 7, 5, mask).unwrap();
        check(actual.output(), expected.output());
        let reference = expected.backward(&seed).unwrap();
        let result = actual.backward(&seed).unwrap();
        check(&result.query, &reference.query);
        check(&result.key, &reference.key);
        check(&result.value, &reference.value);
        if matches!(mask, AttentionMask::Causal { .. }) {
            assert!(result.key[19 * 7..].iter().all(|&value| value == 0.0));
            assert!(result.value[19 * 5..].iter().all(|&value| value == 0.0));
        }
    }
    for bias_len in [1, 4, 24] {
        let bias = data(bias_len);
        let expected = Attention::forward_with_relative_bias(
            &query, &key, &value, 7, 5, 2, &bias,
        ).unwrap();
        let actual = gpu.attention_with_relative_bias(
            &query, &key, &value, 7, 5, 2, &bias,
        ).unwrap();
        check(actual.output(), expected.output());
        let (reference, reference_bias) = expected.backward_with_relative_bias(&seed).unwrap();
        let (result, result_bias) = actual.backward_with_relative_bias(&seed).unwrap();
        check(&result.query, &reference.query);
        check(&result.key, &reference.key);
        check(&result.value, &reference.value);
        check(&result_bias, &reference_bias);
    }
    let bias = [0.2, -0.4, 0.1];
    let row = &query[..7];
    for oldest in [0, 1, 11, 22] {
        let chronological_keys = [&key[oldest * 7..], &key[..oldest * 7]].concat();
        let chronological_values = [&value[oldest * 5..], &value[..oldest * 5]].concat();
        let expected = gpu.attention_with_relative_bias(
            row, &chronological_keys, &chronological_values, 7, 5, 22, &bias,
        ).unwrap();
        let actual = gpu.attention_ring_row(row, &key, &value, 5, oldest, &bias).unwrap();
        assert_eq!(actual, expected.output());
    }
    assert!(gpu.attention_ring_row(row, &key, &value, 5, 23, &bias).is_err());
    assert!(gpu.attention_ring_row(row, &key[..key.len() - 1], &value, 5, 0, &bias).is_err());
    let mut long_window = gpu.attention_window(1_048_576, 7, 5, &bias).unwrap();
    long_window.push(&key[..7], &value[..5]).unwrap();
    assert_eq!(long_window.allocated_rows(), 16);
    assert_eq!(long_window.attend(row).unwrap(), &value[..5]);
    for capacity in [1, 4, 23, 65, 129] {
        let mut ring = gpu.attention_window(capacity, 7, 5, &bias).unwrap();
        assert_eq!(ring.allocated_rows(), capacity.min(16));
        assert!(ring.attend(row).is_err());
        assert!(ring.push(row, &[0.0; 4]).is_err());
        for pos in 0..2 * capacity + 2 {
            let source = pos % 23;
            ring.push(&key[source * 7..][..7], &value[source * 5..][..5]).unwrap();
            let start = (pos + 1).saturating_sub(capacity);
            let keys: Vec<_> = (start..=pos)
                .flat_map(|i| key[i % 23 * 7..][..7].iter().copied()).collect();
            let values: Vec<_> = (start..=pos)
                .flat_map(|i| value[i % 23 * 5..][..5].iter().copied()).collect();
            let expected = gpu.attention_with_relative_bias(
                row, &keys, &values, 7, 5, pos - start, &bias,
            ).unwrap();
            assert_eq!(ring.attend(row).unwrap(), expected.output());
            let expected_rows = (pos + 1).max(16).next_power_of_two().min(capacity);
            assert_eq!(ring.allocated_rows(), expected_rows);
        }
    }
    for window in [1, 4, 12, 32] {
        let mask = AttentionMask::SlidingCausal {
            query_offset: 2,
            window: std::num::NonZeroUsize::new(window).unwrap(),
        };
        let bias = [0.2, -0.4, 0.1];
        let expected = Attention::forward_with_score_bias(&query, &key, &value, 7, 5, mask, &bias)
            .unwrap();
        let actual = gpu.attention_with_score_bias(&query, &key, &value, 7, 5, mask, &bias)
            .unwrap();
        check(actual.output(), expected.output());
        let (reference, reference_bias) = expected.backward_with_relative_bias(&seed).unwrap();
        let (result, result_bias) = actual.backward_with_relative_bias(&seed).unwrap();
        check(&result.query, &reference.query);
        check(&result.key, &reference.key);
        check(&result.value, &reference.value);
        check(&result_bias, &reference_bias);
    }
    {
        // Exercise multiple lane strides per row and a partial final block.
        let query = data(37 * 37);
        let key = data(83 * 37);
        let value = data(83 * 35);
        let seed = data(37 * 35);
        let bias = data(65);
        let mask = AttentionMask::SlidingCausal {
            query_offset: 40,
            window: std::num::NonZeroUsize::new(72).unwrap(),
        };
        let expected = Attention::forward_with_score_bias(&query, &key, &value, 37, 35, mask, &bias)
            .unwrap();
        let actual = gpu.attention_with_score_bias(&query, &key, &value, 37, 35, mask, &bias)
            .unwrap();
        check(actual.output(), expected.output());
        let (reference, reference_bias) = expected.backward_with_relative_bias(&seed).unwrap();
        let (result, result_bias) = actual.backward_with_relative_bias(&seed).unwrap();
        check(&result.query, &reference.query);
        check(&result.key, &reference.key);
        check(&result.value, &reference.value);
        check(&result_bias, &reference_bias);
    }
    let empty = gpu
        .attention(&[], &key, &value, 7, 5, AttentionMask::Full)
        .unwrap();
    assert!(empty.output().is_empty());
    assert_eq!(empty.backward(&[]).unwrap().key, vec![0.0; key.len()]);
    let bad = AttentionMask::Causal { query_offset: 8 };
    assert!(gpu.attention(&query, &key, &value, 7, 5, bad).is_err());
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn packed_cuda_lanes_match_independent_runs_with_different_depths() {
    use nerva::{
        core::{
            continuous::{ContinuousParams, SlowState},
            stochastic::{AdditiveNoise, NoiseDistribution},
        },
        runtime::iterative::{HaltingConfig, IterativeConfig, IterativeExecution},
    };

    let make = |rows, steps, seed| {
        let mut graph = Network::new();
        for index in 1..=rows {
            graph
                .add_neuron(
                    Neuron::new(
                        NeuronId(index),
                        Position3D::ORIGIN,
                        Polarity::Excitatory,
                        None,
                        NeuronConfig::default(),
                        SimTime::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let mut execution = IterativeExecution::new_continuous(
            graph,
            IterativeConfig {
                halting: HaltingConfig::fixed(steps),
                ..IterativeConfig::default()
            },
            ContinuousParams {
                memory: 0.3,
                slow: Some(SlowState {
                    retention: 0.7,
                    input_gain: 0.5,
                    coupling: 0.2,
                }),
                noise: Some(AdditiveNoise {
                    distribution: NoiseDistribution::Uniform,
                    deviation: 0.03,
                }),
                ..ContinuousParams::default()
            },
        )
        .unwrap();
        execution.set_noise_stream_state(seed);
        execution
    };
    let mut gpu = CudaCompute::new(0).expect("working CUDA");
    let mut packed = [make(2, 1, 4), make(5, 4, 43), make(3, 2, 74)];
    let mut reference = [make(2, 1, 4), make(5, 4, 43), make(3, 2, 74)];
    let inputs = [
        vec![(NeuronId(2), 0.7)],
        vec![(NeuronId(4), 0.3)],
        Vec::new(),
    ];
    let reports = IterativeExecution::run_inference_batch(&mut packed, &inputs, &mut gpu).unwrap();
    for (((lane, reference), input), report) in
        packed.iter().zip(&mut reference).zip(&inputs).zip(reports)
    {
        assert_eq!(report, reference.run_inference(input).unwrap());
        assert_eq!(lane.noise_stream_state(), reference.noise_stream_state());
        for (&a, &b) in lane
            .outputs()
            .iter()
            .chain(lane.slow_states())
            .zip(reference.outputs().iter().chain(reference.slow_states()))
        {
            assert!((a - b).abs() <= ABS_TOLERANCE + REL_TOLERANCE * b.abs());
        }
    }
    let mut packed = [make(2, 1, 4), make(5, 4, 43), make(3, 2, 74)];
    let reports = IterativeExecution::run_recorded_batch(&mut packed, &inputs, &mut gpu).unwrap();
    for (((rows, steps, seed), input), report) in [(2, 1, 4), (5, 4, 43), (3, 2, 74)]
        .into_iter()
        .zip(&inputs)
        .zip(reports)
    {
        let expected = make(rows, steps, seed)
            .with_backend(Box::new(gpu.clone()))
            .run(input)
            .unwrap();
        assert_eq!(report, expected);
    }
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn continuous_cuda_clones_reuse_scratch_across_batch_sizes() {
    use nerva::core::continuous::{ContinuousInput, ContinuousParams};

    let backend = CudaCompute::new(0).expect("CUDA device");
    std::thread::scope(|scope| {
        for worker in 0..3 {
            let mut device = backend.clone();
            scope.spawn(move || {
                let mut cpu = CpuCompute;
                for (round, count) in [4, 97, 3, 257, 1, 84].into_iter().enumerate() {
                    let params = ContinuousParams {
                        memory: 0.1 * (round + 1) as f32,
                        bias: (worker as f32 - 1.0) * 0.2,
                        ..ContinuousParams::default()
                    };
                    let input: Vec<_> = (0..count)
                        .map(|index| ContinuousInput {
                            previous: index as f32 / count as f32,
                            previous_slow: 0.0,
                            input: 0.03 * (worker + index % 7) as f32,
                            noise_sample: 0.0,
                        })
                        .collect();
                    let reference = cpu.continuous_step(params, &input).unwrap();
                    let observed = device.continuous_step(params, &input).unwrap();
                    assert_eq!(observed.len(), count);
                    for (reference, observed) in reference.iter().zip(observed) {
                        assert!((reference.output - observed.output).abs() <= ABS_TOLERANCE);
                    }
                }
            });
        }
    });
}

#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn continuous_row_offsets_match_cpu_on_cuda() {
    use nerva::core::continuous::{ContinuousInput, ContinuousParams, SlowState};

    let mut cuda = CudaCompute::new(0).expect("CUDA device");
    let mut cpu = CpuCompute;
    let params = ContinuousParams {
        bias: 0.1,
        slow: Some(SlowState { retention: 0.35, input_gain: 0.4, coupling: 0.5 }),
        ..ContinuousParams::default()
    };
    let rows = [ContinuousInput {
        previous: 0.4,
        previous_slow: 0.6,
        input: 0.2,
        noise_sample: 0.0,
    }; 8];
    for count in [1, 8, 3] {
        let offsets: Vec<_> = (0..count).map(|row| row as f32 * -0.11).collect();
        let memory: Vec<_> = (0..count).map(|row| row as f32 * 0.13).collect();
        let retention: Vec<_> = (0..count).map(|row| row as f32 * 0.05 - 0.1).collect();
        for (bias_offsets, memory_offsets, slow_offsets) in [
            (offsets.as_slice(), memory.as_slice(), retention.as_slice()),
            (&[], memory.as_slice(), retention.as_slice()),
            (offsets.as_slice(), &[], retention.as_slice()),
            (&[], &[], retention.as_slice()),
            (&[], &[], &[]),
        ] {
            let host = cpu
                .continuous_step_with_slow_offsets(params, &rows[..count], bias_offsets, memory_offsets, slow_offsets)
                .unwrap();
            let device = cuda
                .continuous_step_with_slow_offsets(params, &rows[..count], bias_offsets, memory_offsets, slow_offsets)
                .unwrap();
            assert_eq!(host.len(), device.len());
            for (reference, observed) in host.iter().zip(device) {
                assert!((reference.pre_activation - observed.pre_activation).abs() <= ABS_TOLERANCE);
                assert!((reference.output - observed.output).abs() <= ABS_TOLERANCE);
                assert!((reference.slow - observed.slow).abs() <= ABS_TOLERANCE);
                let host_gradient = params.backward_state(*reference, 0.25, 0.5);
                let device_gradient = params.backward_state(observed, 0.25, 0.5);
                assert!((host_gradient.previous_slow - device_gradient.previous_slow).abs() <= ABS_TOLERANCE);
            }
        }
    }
}

#[cfg(feature = "tensor")]
#[test]
#[ignore = "requires NVIDIA GPU and NVRTC; run explicitly with --ignored --nocapture"]
fn affine_projection_preserves_rows_across_batch_sizes() {
    use std::num::NonZeroUsize;

    let gpu = CudaCompute::new(0).expect("working CUDA");
    let width = NonZeroUsize::new(31).unwrap();
    let capacity = NonZeroUsize::new(3).unwrap();
    let mut random = Random(647);
    let weights: Vec<_> = (0..259 * width.get()).map(|_| random.next() - 0.5).collect();
    let bias: Vec<_> = (0..259).map(|_| random.next() - 0.5).collect();
    let input: Vec<_> = (0..4 * width.get()).map(|_| random.next() - 0.5).collect();
    assert!(gpu.prepare_projection(&weights[..weights.len() - 1], &bias, width, capacity).is_err());
    let mut projection = gpu.prepare_projection(&weights, &bias, width, capacity).unwrap();
    let mut inference = gpu.prepare_inference_projection(&weights, &bias, width, capacity).unwrap();
    assert!(projection.project(&input).is_err());
    assert!(inference.project(&input).is_err());
    assert!(projection.project(&input[..1]).is_err());
    assert!(projection.project(&[f32::NAN; 31]).is_err());
    let seed: Vec<_> = (0..259 * 4).map(|_| random.next() - 0.5).collect();
    assert!(projection.input_gradients(&seed).is_err());
    assert!(projection.input_gradients(&seed[..1]).is_err());
    for rows in [3, 1, 0, 2, 3] {
        let input = &input[..rows * width.get()];
        let expected: Vec<_> = input.chunks_exact(width.get()).flat_map(|features| {
            weights.chunks_exact(width.get()).zip(&bias).map(move |(row, bias)| {
                bias + row.iter().zip(features).map(|(a, b)| a * b).sum::<f32>()
            })
        }).collect();
        assert_eq!(projection.project(input).unwrap(), expected);
        assert_eq!(inference.project(input).unwrap(), expected);
        let seed = &seed[..rows * bias.len()];
        let expected_input: Vec<_> = seed.chunks_exact(bias.len()).flat_map(|row_seed| {
            let weights = &weights;
            (0..width.get()).map(move |feature| {
                weights.chunks_exact(width.get()).zip(row_seed)
                    .map(|(row, derivative)| row[feature] * derivative)
                    .sum::<f32>()
            })
        }).collect();
        assert_eq!(projection.input_gradients(seed).unwrap(), expected_input);
    }
    assert!(projection.weight_gradients().unwrap().is_none());
    assert!(projection.accumulate_weight_gradients(
        &input[..2 * width.get()], &seed[..2 * bias.len()], &[1, 1],
    ).is_err());
    let mut expected = vec![0.0; capacity.get() * weights.len()];
    let mut backward = gpu.prepare_projection(&weights, &bias, width, capacity).unwrap();
    for slots in [&[2, 0][..], &[1][..], &[2, 1][..], &[][..]] {
        let input = &input[..slots.len() * width.get()];
        let seed = &seed[..slots.len() * bias.len()];
        projection.accumulate_weight_gradients(input, seed, slots).unwrap();
        assert_eq!(
            backward.backward(input, seed, slots).unwrap(),
            projection.input_gradients(seed).unwrap(),
        );
        for ((&slot, features), derivatives) in slots.iter()
            .zip(input.chunks_exact(width.get())).zip(seed.chunks_exact(bias.len()))
        {
            for (row, &derivative) in expected[slot * weights.len()..(slot + 1) * weights.len()]
                .chunks_exact_mut(width.get()).zip(derivatives)
            {
                for (gradient, &feature) in row.iter_mut().zip(features) {
                    *gradient += derivative * feature;
                }
            }
        }
        assert_eq!(projection.weight_gradients().unwrap().unwrap(), expected);
        assert_eq!(backward.weight_gradients().unwrap().unwrap(), expected);
    }

    let mut replay = gpu.prepare_projection_with_weight_slots(
        &weights, &bias, width, capacity, NonZeroUsize::MIN,
    ).unwrap();
    let batch_seed = &seed[..capacity.get() * bias.len()];
    let batch_features = replay.input_gradients(batch_seed).unwrap();
    let mut serial_features = Vec::new();
    for (features, delta) in input.chunks_exact(width.get()).zip(batch_seed.chunks_exact(bias.len())) {
        serial_features.extend(replay.backward(features, delta, &[0]).unwrap());
    }
    assert_eq!(serial_features, batch_features);
    assert_eq!(replay.weight_gradients().unwrap().unwrap().len(), weights.len());
    assert!(replay.accumulate_weight_gradients(&input[..width.get()], &seed[..bias.len()], &[1]).is_err());

    let mut ordered = gpu.prepare_projection_with_weight_slots(
        &weights, &bias, width, capacity, NonZeroUsize::MIN,
    ).unwrap();
    ordered.accumulate_weight_gradients_in_order(&[], &[], 0).unwrap();
    assert!(ordered.weight_gradients().unwrap().is_none());
    assert!(ordered.accumulate_weight_gradients_in_order(&input[..width.get()], &[], 0).is_err());
    assert!(ordered.accumulate_weight_gradients_in_order(&input[..width.get()], &seed[..bias.len()], 1).is_err());
    ordered.accumulate_weight_gradients_in_order(&input[..capacity.get() * width.get()], batch_seed, 0).unwrap();
    assert_eq!(ordered.weight_gradients().unwrap(), replay.weight_gradients().unwrap());

    // The existing accumulator is part of the ordered sum and cannot be added at the end.
    let mut ordered = gpu.prepare_projection(&[0.0], &[0.0], NonZeroUsize::MIN, capacity).unwrap();
    ordered.accumulate_weight_gradients(&[1.0], &[1.0], &[0]).unwrap();
    ordered.accumulate_weight_gradients_in_order(&[1.0e20, -1.0e20, 2.0], &[1.0; 3], 0).unwrap();
    assert_eq!(ordered.weight_gradients().unwrap().unwrap(), [2.0, 0.0, 0.0]);

}
