//! Narrow numerical operations used between runtime phases.

use std::{error::Error, fmt};

use crate::core::{
    NeuronError, NeuronId, SimTime, Spike,
    continuous::{ContinuousInput, ContinuousParams, ContinuousStep},
};

use super::{DenseNeuronBatch, FlatNeuronInputs};

/// Synchronous numerical phases over contiguous exported records.
///
/// Batches contain unique, ascending stable IDs and complete numerical state,
/// with immutable flattened parameters. Backends never receive Network,
/// Neuron, event queues, learning rules, I/O or topology mutation methods.
/// Results and errors must preserve row order. The runtime publishes state
/// before pre-arrival learning (advance) and post-spike learning (integration).
/// A fresh export for each call observes live state changes without an
/// authoritative backend cache. On failure partial records are published
/// before runtime poisoning, preserving the original CPU error semantics.
///
/// CpuCompute preserves the original CPU arithmetic exactly. Future backends
/// must declare numerical tolerances and replay guarantees explicitly.
pub trait ComputeBackend {
    /// Identify a stateless built-in when saving. Never persist a vtable or an address.
    #[cfg(feature = "checkpoint")]
    fn checkpoint_type(&self) -> std::any::TypeId
    where
        Self: 'static,
    {
        std::any::TypeId::of::<Self>()
    }

    /// Independent exact diagnostic copy; unsupported backends return `None`.
    fn diagnostic_fork(&self) -> Option<Box<dyn ComputeBackend>> {
        None
    }

    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn supports_compact_continuous_inference(&self) -> bool {
        false
    }

    /// Optional fused compact-graph reduction and transition. Input rows
    /// contain pre-step state and noise. External amplitudes are appended
    /// to the ordered gated sum on the device.
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    fn compact_continuous_step(
        &self,
        _edges: &std::sync::Arc<crate::runtime::iterative::EdgeTable>,
        _params: ContinuousParams,
        _rows: &[ContinuousInput],
        _gates: &[f32],
        _external: &[(usize, f32)],
        _bias_offsets: &[f32],
        _memory_offsets: &[f32],
    ) -> Result<Option<(Vec<ContinuousStep>, usize)>, ComputeError> {
        Ok(None)
    }

    /// Advances a batch of continuous cells and records the transition data
    /// used by the backward pass. The default uses the core reference.
    fn continuous_step(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        Ok(rows
            .iter()
            .map(|row| {
                params.forward_sample(row.previous, row.previous_slow, row.input, row.noise_sample)
            })
            .collect())
    }

    /// Runs one continuous batch with additional per-row bias offsets.
    /// An empty slice selects the ordinary shared-parameter path.
    fn continuous_step_with_biases(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        bias_offsets: &[f32],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        self.continuous_step_with_offsets(params, rows, bias_offsets, &[])
    }

    /// Runs a continuous batch with optional additive bias and memory
    /// offsets. Each nonempty offset slice follows the input row order.
    fn continuous_step_with_offsets(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        if bias_offsets.is_empty() && memory_offsets.is_empty() {
            return self.continuous_step(params, rows);
        }
        validate_continuous_offsets(params, rows.len(), bias_offsets, memory_offsets)?;
        Ok(rows.iter().enumerate().map(|(index, row)| {
            continuous_row_params(params, index, bias_offsets, memory_offsets, &[])
                .forward_sample(row.previous, row.previous_slow, row.input, row.noise_sample)
        }).collect())
    }

    /// Advances a batch with additional per-row offsets on slow retention.
    /// Each effective retention with an offset must be in `[0, 1]`.
    fn continuous_step_with_slow_offsets(
        &mut self,
        params: ContinuousParams,
        rows: &[ContinuousInput],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
        slow_offsets: &[f32],
    ) -> Result<Vec<ContinuousStep>, ComputeError> {
        if slow_offsets.is_empty() {
            return self.continuous_step_with_offsets(params, rows, bias_offsets, memory_offsets);
        }
        validate_continuous_offsets(params, rows.len(), bias_offsets, memory_offsets)?;
        validate_slow_retention_offsets(params, rows.len(), slow_offsets)?;
        Ok(rows
            .iter()
            .enumerate()
            .map(|(index, row)| {
                continuous_row_params(params, index, bias_offsets, memory_offsets, slow_offsets)
                    .forward_sample(row.previous, row.previous_slow, row.input, row.noise_sample)
            })
            .collect())
    }

    /// Analytically advances all exported cells to the shared timestamp.
    fn advance_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        time: SimTime,
    ) -> Result<(), ComputeError>;

    /// Canonically aggregates each flat input row and checks that cell once.
    /// Input IDs must match state IDs exactly, including empty autonomous rows.
    /// Maintenance-only cells are excluded from this phase.
    fn integrate_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError>;
}

/// Numerical failures without knowledge of runtime or scheduler types.
#[derive(Clone, Debug, PartialEq)]
pub enum ComputeError {
    /// Optional accelerator initialization, transfer or kernel failure.
    Backend {
        operation: &'static str,
        detail: String,
    },
    /// Dense state or input layout violated its contract.
    InvalidBatch { reason: &'static str },
    /// A requested cell is absent.
    UnknownNeuron(NeuronId),
    /// Cell dynamics rejected the operation.
    Neuron(NeuronError),
    /// One amplitude was not finite.
    NonFiniteInput { target: NeuronId, amplitude: f32 },
    /// Signed accumulation exceeded the scalar domain.
    NonFiniteSummedInput { target: NeuronId },
    /// Absolute accumulation exceeded the numerical domain.
    NonFiniteInputMagnitude { target: NeuronId },
}

impl From<NeuronError> for ComputeError {
    fn from(error: NeuronError) -> Self {
        Self::Neuron(error)
    }
}

impl fmt::Display for ComputeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend { operation, detail } => {
                write!(formatter, "compute backend {operation}: {detail}")
            }
            Self::InvalidBatch { reason } => write!(formatter, "invalid compute batch: {reason}"),
            Self::UnknownNeuron(id) => write!(formatter, "compute references unknown neuron {id}"),
            Self::Neuron(error) => write!(formatter, "neuron compute error: {error}"),
            Self::NonFiniteInput { target, amplitude } => write!(
                formatter,
                "input for neuron {target} must be finite, got {amplitude}"
            ),
            Self::NonFiniteSummedInput { target } => write!(
                formatter,
                "simultaneous input sum for neuron {target} became non-finite"
            ),
            Self::NonFiniteInputMagnitude { target } => write!(
                formatter,
                "simultaneous input magnitude for neuron {target} became non-finite"
            ),
        }
    }
}

impl Error for ComputeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Neuron(error) => Some(error),
            _ => None,
        }
    }
}


pub(super) fn validate_continuous_offsets(
    params: ContinuousParams,
    rows: usize,
    bias_offsets: &[f32],
    memory_offsets: &[f32],
) -> Result<(), ComputeError> {
    for (offsets, base) in [(bias_offsets, params.bias), (memory_offsets, params.memory)] {
        if !offsets.is_empty()
            && (offsets.len() != rows || offsets.iter().any(|offset| !(base + offset).is_finite()))
        {
            return Err(ComputeError::InvalidBatch { reason: "invalid continuous parameter offsets" });
        }
    }
    Ok(())
}

pub(super) fn validate_slow_retention_offsets(
    params: ContinuousParams,
    rows: usize,
    offsets: &[f32],
) -> Result<(), ComputeError> {
    if offsets.is_empty() {
        return Ok(());
    }
    if offsets.len() == rows
        && params.slow.is_some_and(|slow| {
            offsets.iter().all(|offset| (0.0..=1.0).contains(&(slow.retention + offset)))
        })
    {
        return Ok(());
    }
    Err(ComputeError::InvalidBatch { reason: "invalid slow retention offsets" })
}

pub(super) fn continuous_row_params(
    mut params: ContinuousParams,
    index: usize,
    bias_offsets: &[f32],
    memory_offsets: &[f32],
    slow_offsets: &[f32],
) -> ContinuousParams {
    params.bias += bias_offsets.get(index).copied().unwrap_or_default();
    params.memory += memory_offsets.get(index).copied().unwrap_or_default();
    if let (Some(slow), Some(&offset)) = (&mut params.slow, slow_offsets.get(index)) {
        slow.retention += offset;
    }
    params
}
