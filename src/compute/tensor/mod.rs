//! Tensor-shaped batches over the existing numerical cell records.
//!
//! This layer adds a layout and a batch dimension, not a second neuron physics.
//! Every row is a [`NeuronDynamicsState`](crate::core::NeuronDynamicsState)
//! record with its [`NeuronDynamicsParams`](crate::core::NeuronDynamicsParams),
//! and every transition runs through the existing
//! [`ComputeBackend`](crate::compute::ComputeBackend). The tensor types exist so
//! states, parameters and edges can be transferred as flat arrays
//! (`[rows, fields]`) and executed in explicit batches.
//!
//! CPU reference first: [`kernels::CpuTensorKernel`] delegates to
//! [`CpuCompute`](crate::compute::CpuCompute). A device backend may later
//! consume the same buffers without changing the record semantics.

/// Edge topology and per-target scatter of amplitudes.
pub mod aggregation;
/// Independent items sharing one execution contract.
pub mod batching;
/// Backend contract for tensor-shaped execution.
pub mod kernels;
/// Flat immutable parameter arrays.
pub mod parameters;
/// Flat state arrays mirroring the numerical cell record.
pub mod state;
/// Advance and integrate transitions over a tensor batch.
pub mod transition;

pub use aggregation::{EdgeIndex, scatter_inputs};
pub use batching::{BatchedTensors, TensorBatch};
pub use kernels::{CpuTensorKernel, TensorKernel};
pub use parameters::{ParameterTensor, parameter_field_count};
pub use state::{StateTensor, float_field_count, time_field_count};
pub use transition::{advance, integrate};
