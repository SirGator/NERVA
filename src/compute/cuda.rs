//! Synchronous CUDA backend for analytical neuron transitions.
//!
//! Canonical input reduction stays on the host. CUDA computes analytical cell
//! transitions; CPU scheduling, learning, propagation and prediction stay intact.
//! Numerical failures replay the original CPU error path to preserve prefix
//! mutation and poisoning semantics. The separate explicit activity batch API
//! keeps sparse trace recordings and their adjoints on-device for fixed graphs.
//! Driver/transfer failures never silently
//! fall back. This prototype makes no speed or bit-identical replay promise.

use std::sync::{Arc, Mutex};

use cudarc::{
    driver::{CudaContext, CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg},
    nvrtc::{CompileOptions, compile_ptx_with_opts},
};

use super::{
    ComputeBackend, ComputeError, ComputeNeuronState, CpuCompute, DenseNeuronBatch,
    FlatNeuronInputs,
    backend::{continuous_row_params, validate_continuous_offsets, validate_slow_retention_offsets},
    cpu::canonical_input_summary,
};
use crate::core::{
    SimTime, Spike,
    continuous::{Activation, ContinuousInput, ContinuousParams, ContinuousStep},
};

#[cfg(all(feature = "tensor", feature = "training"))]
mod activity;
#[cfg(all(feature = "tensor", feature = "training"))]
pub use activity::{
    CudaActivityGradient, CudaActivityIndexStats, CudaActivityInput, CudaActivityPoint,
    CudaActivityStream, CudaActivityStreamConfig, CudaActivityTape,
};
#[cfg(feature = "tensor")]
mod attention;
#[cfg(feature = "tensor")]
pub use attention::{CudaAttention, CudaAttentionWindow};
#[cfg(feature = "tensor")]
mod linear;
#[cfg(feature = "tensor")]
pub use linear::CudaLinear;
#[cfg(feature = "tensor")]
mod normalization;
#[cfg(feature = "tensor")]
mod projection;
#[cfg(feature = "tensor")]
pub use projection::{CudaInferenceProjection, CudaProjection};
#[cfg(feature = "tensor")]
mod synapse_aggregation;

/// Tested comparison envelope; discrete state and spike decisions are checked exactly.
pub const ABS_TOLERANCE: f32 = 2.0e-5;
pub const REL_TOLERANCE: f32 = 2.0e-6;

/// Optional accelerator with reusable continuous-step staging buffers.
#[derive(Clone)]
pub struct CudaCompute {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    continuous: CudaFunction,
    #[cfg(all(feature = "tensor", feature = "training"))]
    activity: activity::Kernels,
    continuous_scratch: Arc<Mutex<Option<ContinuousScratch>>>,
    #[cfg(feature = "tensor")]
    normalize: CudaFunction,
    #[cfg(feature = "tensor")]
    attention: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_ring_scores: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_ring_top_one: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_ring_top_k: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_ring_top_k_sorted: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_query: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_bias: CudaFunction,
    #[cfg(feature = "tensor")]
    attention_key_value: CudaFunction,
    #[cfg(feature = "tensor")]
    normalize_affine: CudaFunction,
    #[cfg(feature = "tensor")]
    compact_synapse_kernel: CudaFunction,
    #[cfg(feature = "tensor")]
    projection: CudaFunction,
    #[cfg(feature = "tensor")]
    projection_input_gradients: CudaFunction,
    #[cfg(feature = "tensor")]
    projection_weight_gradients: CudaFunction,
    #[cfg(feature = "tensor")]
    projection_weight_gradients_in_order: CudaFunction,
    #[cfg(feature = "tensor")]
    compact_synapse_scratch: Option<Arc<Mutex<Option<synapse_aggregation::DeviceGraph>>>>,
    device_name: String,
}

struct ContinuousScratch {
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    host_input: Vec<f32>,
    host_output: Vec<f32>,
}

fn failure(operation: &'static str, error: impl std::fmt::Display) -> ComputeError {
    ComputeError::Backend {
        operation,
        detail: error.to_string(),
    }
}

impl CudaCompute {
    /// Loads the NVIDIA driver and NVRTC dynamically and compiles for the device.
    /// Missing libraries or inaccessible hardware return an error.
    pub fn new(ordinal: usize) -> Result<Self, ComputeError> {
        // SAFETY: cudarc probes trusted native CUDA library names; no pointers
        // or borrowed memory are passed to these library-presence checks.
        if !unsafe {
            cudarc::driver::sys::is_culib_present() && cudarc::nvrtc::sys::is_culib_present()
        } {
            return Err(failure(
                "initialization",
                "NVIDIA driver and NVRTC shared libraries are required",
            ));
        }
        let context = CudaContext::new(ordinal).map_err(|e| failure("context", e))?;
        let device_name = context.name().map_err(|e| failure("device name", e))?;
        let (major, minor) = context
            .compute_capability()
            .map_err(|e| failure("device architecture", e))?;
        let src = concat!(
            include_str!("cuda_kernel.cu"),
            "\n",
            include_str!("continuous_kernel.cu"),
            "\n",
            include_str!("cuda/normalization.cu"),
            "\n",
            include_str!("cuda/attention.cu"),
            "\n",
            include_str!("cuda/synapse_aggregation.cu"),
            "\n",
            include_str!("cuda/projection.cu")
        );
        #[cfg(all(feature = "tensor", feature = "training"))]
        let src = [src, "\n", include_str!("cuda/activity.cu")].concat();
        let ptx = compile_ptx_with_opts(
            src,
            CompileOptions {
                fmad: Some(false),
                ftz: Some(false),
                use_fast_math: Some(false),
                options: vec![format!("--gpu-architecture=compute_{major}{minor}")],
                ..Default::default()
            },
        )
        .map_err(|e| failure("NVRTC compilation", e))?;
        let module = context
            .load_module(ptx)
            .map_err(|e| failure("module load", e))?;
        let kernel = module
            .load_function("nerva_compute")
            .map_err(|e| failure("kernel load", e))?;
        let continuous = module
            .load_function("nerva_continuous")
            .map_err(|e| failure("continuous kernel load", e))?;
        Ok(Self {
            stream: context.default_stream(),
            kernel,
            continuous,
            #[cfg(all(feature = "tensor", feature = "training"))]
            activity: activity::Kernels::load(&module)?,
            continuous_scratch: Arc::default(),
            #[cfg(feature = "tensor")]
            attention: module
                .load_function("nerva_attention")
                .map_err(|e| failure("attention kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_ring_top_one: module
                .load_function("nerva_attention_ring_top_one")
                .map_err(|e| failure("attention Top-1 kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_ring_top_k: module
                .load_function("nerva_attention_ring_top_k")
                .map_err(|e| failure("attention Top-k kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_ring_top_k_sorted: module
                .load_function("nerva_attention_ring_top_k_sorted")
                .map_err(|e| failure("sorted attention Top-k kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_ring_scores: module
                .load_function("nerva_attention_ring_scores")
                .map_err(|e| failure("attention ring scores kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_query: module
                .load_function("nerva_attention_query")
                .map_err(|e| failure("attention query kernel load", e))?,
            #[cfg(feature = "tensor")]
            attention_bias: module
                .load_function("nerva_attention_bias")
                .map_err(|e| failure("load attention bias kernel", e))?,
            #[cfg(feature = "tensor")]
            attention_key_value: module
                .load_function("nerva_attention_key_value")
                .map_err(|e| failure("attention key/value kernel load", e))?,
            #[cfg(feature = "tensor")]
            normalize: module
                .load_function("nerva_normalize")
                .map_err(|e| failure("normalization kernel load", e))?,
            #[cfg(feature = "tensor")]
            normalize_affine: module
                .load_function("nerva_normalize_affine")
                .map_err(|e| failure("affine kernel load", e))?,
            #[cfg(feature = "tensor")]
            compact_synapse_kernel: module.load_function("nerva_compact_continuous")
                .map_err(|e| failure("compact synapse kernel load", e))?,
            #[cfg(feature = "tensor")]
            compact_synapse_scratch: None,
            #[cfg(feature = "tensor")]
            projection: module.load_function("nerva_project_rows")
                .map_err(|e| failure("projection kernel load", e))?,
            #[cfg(feature = "tensor")]
            projection_input_gradients: module.load_function("nerva_projection_input_gradients")
                .map_err(|e| failure("projection input gradient kernel load", e))?,
            #[cfg(feature = "tensor")]
            projection_weight_gradients: module.load_function("nerva_projection_weight_gradients")
                .map_err(|e| failure("projection weight gradient kernel load", e))?,
            #[cfg(feature = "tensor")]
            projection_weight_gradients_in_order: module.load_function("nerva_projection_weight_gradients_in_order")
                .map_err(|e| failure("ordered projection weight gradient kernel load", e))?,
            device_name,
        })
    }

    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    fn execute(
        &self,
        neurons: &DenseNeuronBatch,
        time: SimTime,
        mode: u32,
        inputs: &[f32],
    ) -> Result<(Vec<ComputeNeuronState>, Vec<u32>), ComputeError> {
        let n = neurons.states().len();
        if n == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let count = u32::try_from(n)
            .ok()
            .filter(|n| n.checked_mul(14).is_some())
            .ok_or(ComputeError::InvalidBatch {
                reason: "CUDA batch exceeds device indexing range",
            })?;
        let mut sf = vec![0.0_f32; n * 12];
        let mut st = vec![0_u64; n * 6];
        let mut pf = vec![0.0_f32; n * 14];
        let mut pt = Vec::with_capacity(n);
        for (row, (s, p)) in neurons.states().iter().zip(neurons.params()).enumerate() {
            for (column, value) in [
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
            .into_iter()
            .enumerate()
            {
                sf[column * n + row] = value;
            }
            for (column, value) in [
                s.last_update.as_micros(),
                s.refractory_until.as_micros(),
                s.last_spike_time,
                u64::from(s.last_spike_valid),
                s.spike_count,
                s.last_homeostasis_update.as_micros(),
            ]
            .into_iter()
            .enumerate()
            {
                st[column * n + row] = value;
            }
            for (column, value) in [
                p.resting_potential,
                p.reset_potential,
                p.threshold,
                p.membrane_tau_us,
                p.activity_trace_tau_us,
                p.intrinsic_drive,
                p.burst_gain,
                p.burst_tau_us,
                p.adaptation_gain,
                p.adaptation_tau_us,
                p.threshold_adaptation_gain,
                p.threshold_adaptation_tau_us,
                p.rebound_gain,
                p.rebound_tau_us,
            ]
            .into_iter()
            .enumerate()
            {
                pf[column * n + row] = value;
            }
            pt.push(p.refractory_period_us);
        }
        let mut dsf = self
            .stream
            .clone_htod(&sf)
            .map_err(|e| failure("state upload", e))?;
        let mut dst = self
            .stream
            .clone_htod(&st)
            .map_err(|e| failure("time upload", e))?;
        let dpf = self
            .stream
            .clone_htod(&pf)
            .map_err(|e| failure("parameter upload", e))?;
        let dpt = self
            .stream
            .clone_htod(&pt)
            .map_err(|e| failure("duration upload", e))?;
        let di = self
            .stream
            .clone_htod(inputs)
            .map_err(|e| failure("input upload", e))?;
        let mut flags = self
            .stream
            .alloc_zeros::<u32>(n)
            .map_err(|e| failure("flag allocation", e))?;
        let at = time.as_micros();
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(&mut dsf)
            .arg(&mut dst)
            .arg(&dpf)
            .arg(&dpt)
            .arg(&di)
            .arg(&mut flags)
            .arg(&count)
            .arg(&at)
            .arg(&mode);
        // SAFETY: kernel signature matches these primitive pointers/scalars.
        // Each SoA buffer has its documented column count times n elements;
        // inputs has 3*n entries. The kernel bounds-checks every row. cudarc
        // keeps allocations alive and tracks stream read/write dependencies.
        // Analytical intrinsic dynamics use many registers; a small block also
        // works for sparse batches and avoids oversized default launch blocks.
        let config = LaunchConfig {
            grid_dim: (count.div_ceil(64), 1, 1),
            block_dim: (64, 1, 1),
            shared_mem_bytes: 0,
        };
        unsafe { launch.launch(config) }.map_err(|e| failure("kernel launch", e))?;
        let sf = self
            .stream
            .clone_dtoh(&dsf)
            .map_err(|e| failure("state download", e))?;
        let st = self
            .stream
            .clone_dtoh(&dst)
            .map_err(|e| failure("time download", e))?;
        let flags = self
            .stream
            .clone_dtoh(&flags)
            .map_err(|e| failure("flag download", e))?;
        self.stream
            .synchronize()
            .map_err(|e| failure("synchronize", e))?;
        let mut states = neurons.states().to_vec();
        for (row, s) in states.iter_mut().enumerate() {
            s.membrane_potential = sf[row];
            s.activity_trace = sf[n + row];
            s.input_trace = sf[2 * n + row];
            s.threshold = sf[3 * n + row];
            s.burst_drive = sf[4 * n + row];
            s.adaptation_drive = sf[5 * n + row];
            s.rebound_drive = sf[6 * n + row];
            s.threshold_adaptation = sf[7 * n + row];
            s.intrinsic_current = sf[8 * n + row];
            s.structural_drive = sf[9 * n + row];
            s.threshold_modulation = sf[10 * n + row];
            s.current_modulation = sf[11 * n + row];
            s.last_update = SimTime(st[row]);
            s.refractory_until = SimTime(st[n + row]);
            s.last_spike_time = st[2 * n + row];
            s.last_spike_valid = st[3 * n + row] as u32;
            s.spike_count = st[4 * n + row];
            s.last_homeostasis_update = SimTime(st[5 * n + row]);
        }
        Ok((states, flags))
    }
}

fn continuous_coefficients(
    params: ContinuousParams,
    custom_bias: bool,
    custom_memory: bool,
) -> ([f32; 9], u32, u32) {
    let slow = params.slow.unwrap_or_default();
    let gate = params.gate.unwrap_or_default();
    let coefficients = [
        params.memory,
        params.bias,
        params.noise.map_or(0.0, |noise| noise.deviation),
        slow.retention,
        slow.input_gain,
        slow.coupling,
        gate.recurrent,
        gate.input,
        gate.bias,
    ];
    let activation: u32 = match params.activation {
        Activation::Identity => 0,
        Activation::Tanh => 1,
        Activation::Relu => 2,
        Activation::Silu => 3,
    };
    let options = u32::from(params.noise.is_some())
        | (u32::from(params.slow.is_some()) << 1)
        | (u32::from(params.gate.is_some()) << 2)
        | (u32::from(custom_bias) << 3)
        | (u32::from(custom_memory) << 4);
    (coefficients, activation, options)
}

impl ComputeBackend for CudaCompute {
    #[cfg(feature = "tensor")]
    fn supports_compact_continuous_inference(&self) -> bool {
        self.compact_synapse_scratch.is_some()
    }

    #[cfg(feature = "tensor")]
    fn compact_continuous_step(
        &self,
        edges: &Arc<crate::runtime::iterative::EdgeTable>,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        gates: &[f32],
        external: &[(usize, f32)],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
    ) -> Result<Option<(Vec<ContinuousStep>, usize)>, ComputeError> {
        self.fused_compact_step(edges, params, rows, gates, external, bias_offsets, memory_offsets)
    }

    fn continuous_step(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        self.continuous_step_with_offsets(params, rows, &[], &[])
    }

    fn continuous_step_with_offsets(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        self.continuous_step_with_slow_offsets(params, rows, bias_offsets, memory_offsets, &[])
    }

    fn continuous_step_with_slow_offsets(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
        slow_offsets: &[f32],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        validate_continuous_offsets(params, rows.len(), bias_offsets, memory_offsets)?;
        validate_slow_retention_offsets(params, rows.len(), slow_offsets)?;
        let custom_bias = !bias_offsets.is_empty();
        let custom_memory = !memory_offsets.is_empty();
        let custom_slow = !slow_offsets.is_empty();
        let input_width = 4 + u32::from(custom_bias) + u32::from(custom_memory) + u32::from(custom_slow);
        if rows.is_empty() {
            return Ok(Vec::new());
        }
        let count = u32::try_from(rows.len())
            .ok()
            .filter(|n| n.checked_mul(input_width).is_some())
            .ok_or(ComputeError::InvalidBatch {
                reason: "CUDA batch exceeds device indexing range",
            })?;
        let (coefficients, activation, options) = continuous_coefficients(params, custom_bias, custom_memory);
        let options = options | (u32::from(custom_slow) << 5);

        let mut scratch = self.continuous_scratch.lock()
            .map_err(|error| failure("continuous scratch lock", error))?;
        let len = rows.len() * 4;
        let input_len = len + bias_offsets.len() + memory_offsets.len() + slow_offsets.len() + coefficients.len();
        if scratch.as_ref().is_none_or(|buffers| buffers.input.len() < input_len || buffers.output.len() < len) {
            let allocation = |error| failure("continuous scratch allocation", error);
            *scratch = Some(ContinuousScratch {
                input: self.stream.alloc_zeros(input_len).map_err(allocation)?,
                output: self.stream.alloc_zeros(len).map_err(allocation)?,
                host_input: Vec::with_capacity(input_len),
                host_output: vec![0.0; len],
            });
        }
        let buffers = scratch.as_mut().expect("continuous staging buffers are allocated");
        buffers.host_input.clear();
        buffers.host_input.extend(rows.iter().flat_map(|row| {
            [row.previous, row.previous_slow, row.input, row.noise_sample]
        }));
        buffers.host_input.extend_from_slice(bias_offsets);
        buffers.host_input.extend_from_slice(memory_offsets);
        buffers.host_input.extend_from_slice(slow_offsets);
        buffers.host_input.extend_from_slice(&coefficients);
        self.stream.memcpy_htod(&buffers.host_input, &mut buffers.input)
            .map_err(|e| failure("continuous input upload", e))?;
        let mut launch = self.stream.launch_builder(&self.continuous);
        launch
            .arg(&buffers.input)
            .arg(&mut buffers.output)
            .arg(&count)
            .arg(&activation)
            .arg(&options);
        // SAFETY: the input holds four floats per row, any requested offset
        // vectors, and nine coefficients, in that order. The kernel checks
        // the row bounds before reading input or writing four result floats.
        // cudarc tracks the allocation lifetimes and stream dependencies.
        unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|e| failure("continuous kernel launch", e))?;
        self.stream.memcpy_dtoh(&buffers.output.slice(..len), &mut buffers.host_output[..len])
            .map_err(|e| failure("continuous output download", e))?;
        self.stream
            .synchronize()
            .map_err(|e| failure("continuous synchronize", e))?;
        Ok(rows
            .iter()
            .copied()
            .zip(buffers.host_output[..len].chunks_exact(4))
            .enumerate()
            .map(|(index, (row, result))| {
                ContinuousStep::from_device(
                    row,
                    [result[0], result[1], result[2], result[3]],
                    continuous_row_params(params, index, bias_offsets, memory_offsets, slow_offsets),
                )
            })
            .collect())
    }

    fn advance_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        time: SimTime,
    ) -> Result<(), ComputeError> {
        let inputs = vec![0.0; neurons.states().len() * 3];
        let (states, flags) = self.execute(neurons, time, 0, &inputs)?;
        if flags.contains(&2) {
            return match CpuCompute.advance_neurons(neurons, time) {
                Err(error) => Err(error),
                Ok(()) => Err(failure(
                    "advance",
                    "GPU numerical failure not reproduced by CPU",
                )),
            };
        }
        neurons.states_mut().copy_from_slice(&states);
        Ok(())
    }

    fn integrate_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError> {
        if neurons.neuron_ids() != inputs.neuron_ids() {
            return Err(ComputeError::InvalidBatch {
                reason: "input IDs differ from dense state IDs",
            });
        }
        let original_inputs = inputs.clone();
        let n = neurons.states().len();
        let mut summaries = vec![0.0; n * 3];
        for row in 0..n {
            let summary = canonical_input_summary(
                neurons.neuron_ids()[row],
                inputs.row_mut(row).expect("validated layout"),
            );
            let Ok(summary) = summary else {
                *inputs = original_inputs;
                return CpuCompute.integrate_neurons(neurons, inputs, time);
            };
            summaries[row] = summary.summed_input;
            summaries[n + row] = summary.input_magnitude;
            summaries[2 * n + row] = summary.inhibitory_input_magnitude;
        }
        let (states, flags) = self.execute(neurons, time, 1, &summaries)?;
        if flags.contains(&2) {
            *inputs = original_inputs;
            return match CpuCompute.integrate_neurons(neurons, inputs, time) {
                Err(error) => Err(error),
                Ok(_) => Err(failure(
                    "integrate",
                    "GPU numerical failure not reproduced by CPU",
                )),
            };
        }
        neurons.states_mut().copy_from_slice(&states);
        Ok(neurons
            .neuron_ids()
            .iter()
            .zip(flags)
            .filter_map(|(&id, flag)| (flag == 1).then_some(Spike::new(id, time)))
            .collect())
    }
}
