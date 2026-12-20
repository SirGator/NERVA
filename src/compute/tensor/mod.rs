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
/// Scaled dot-product attention and its backward pass.
pub mod attention;
/// Independent items sharing one execution contract.
pub mod batching;
/// Backend contract for tensor-shaped execution.
pub mod kernels;
/// Row-wise RMSNorm and LayerNorm with affine gradients.
pub mod normalization;
/// Flat immutable parameter arrays.
pub mod parameters;
/// Rotary positions and their backward pass.
pub mod positions;
/// Per-row INT8 weight representation for inference.
pub mod quantization;
/// Flat state arrays mirroring the numerical cell record.
pub mod state;
/// Advance and integrate transitions over a tensor batch.
pub mod transition;

pub use aggregation::{EdgeIndex, scatter_inputs};
pub use batching::{BatchedTensors, TensorBatch};
pub use kernels::{CpuTensorKernel, TensorKernel};
#[cfg(feature = "cuda")]
pub use kernels::CudaTensorKernel;
pub use parameters::{ParameterTensor, parameter_field_count};
pub use state::{StateTensor, float_field_count, time_field_count};
pub use transition::{advance, integrate};
