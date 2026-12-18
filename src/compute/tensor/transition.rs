//! Advance and integrate transitions over a tensor batch.
//!
//! Both functions are thin adapters: they hand the batch to the existing
//! [`ComputeBackend`], which owns the analytical advance, the canonical input
//! summary and the firing decision. Tensor execution therefore cannot diverge
//! from the event-driven runtime's arithmetic.

use crate::{
    compute::{ComputeBackend, ComputeError, FlatNeuronInputs},
    core::{SimTime, Spike},
};

use super::batching::TensorBatch;

/// Analytically advances every row to `time`.
pub fn advance(
    batch: &mut TensorBatch,
    backend: &mut dyn ComputeBackend,
    time: SimTime,
) -> Result<(), ComputeError> {
    backend.advance_neurons(batch.dense_mut(), time)
}

/// Integrates one simultaneous input batch at `time` and returns emitted spikes.
///
/// Rows must already be advanced to `time`; the backend contract rejects
/// anything else. Input identities must match the batch identities exactly.
pub fn integrate(
    batch: &mut TensorBatch,
    backend: &mut dyn ComputeBackend,
    inputs: &mut FlatNeuronInputs,
    time: SimTime,
) -> Result<Vec<Spike>, ComputeError> {
    backend.integrate_neurons(batch.dense_mut(), inputs, time)
}
