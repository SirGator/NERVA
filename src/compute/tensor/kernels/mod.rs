//! Backend contract for tensor-shaped execution.
//!
//! A kernel executes the two numerical phases of one step over a
//! [`TensorBatch`]. The CPU reference delegates to
//! [`CpuCompute`](crate::compute::CpuCompute); a device kernel may consume the
//! flat buffers of [`StateTensor`](super::state::StateTensor) and
//! [`ParameterTensor`](super::parameters::ParameterTensor) instead, but must
//! declare its numerical tolerance and replay guarantees explicitly.

use crate::{
    compute::{ComputeError, CpuCompute, FlatNeuronInputs},
    core::{SimTime, Spike},
};

use super::{batching::TensorBatch, transition};

/// Numerical phases of one tensor step.
pub trait TensorKernel {
    /// Analytically advances every row to `time`.
    fn advance(&mut self, batch: &mut TensorBatch, time: SimTime) -> Result<(), ComputeError>;

    /// Integrates one simultaneous input batch and returns emitted spikes.
    fn integrate(
        &mut self,
        batch: &mut TensorBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError>;
}

/// Deterministic CPU reference over tensor batches.
#[derive(Clone, Copy, Debug, Default)]
pub struct CpuTensorKernel {
    backend: CpuCompute,
}

impl CpuTensorKernel {
    /// Creates the stateless reference kernel.
    pub const fn new() -> Self {
        Self {
            backend: CpuCompute,
        }
    }
}

impl TensorKernel for CpuTensorKernel {
    fn advance(&mut self, batch: &mut TensorBatch, time: SimTime) -> Result<(), ComputeError> {
        transition::advance(batch, &mut self.backend, time)
    }

    fn integrate(
        &mut self,
        batch: &mut TensorBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError> {
        transition::integrate(batch, &mut self.backend, inputs, time)
    }
}

/// CUDA implementation of the tensor transition contract.
#[cfg(feature = "cuda")]
pub struct CudaTensorKernel {
    backend: crate::compute::CudaCompute,
}

#[cfg(feature = "cuda")]
impl CudaTensorKernel {
    pub fn new(ordinal: usize) -> Result<Self, ComputeError> {
        Ok(Self {
            backend: crate::compute::CudaCompute::new(ordinal)?,
        })
    }
}

#[cfg(feature = "cuda")]
impl TensorKernel for CudaTensorKernel {
    fn advance(&mut self, batch: &mut TensorBatch, time: SimTime) -> Result<(), ComputeError> {
        transition::advance(batch, &mut self.backend, time)
    }

    fn integrate(
        &mut self,
        batch: &mut TensorBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError> {
        transition::integrate(batch, &mut self.backend, inputs, time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        compute::tensor::{EdgeIndex, scatter_inputs},
        config::NeuronConfig,
        core::{Neuron, NeuronId, Polarity},
        math::Position3D,
    };

    #[test]
    fn reference_kernel_matches_the_dense_backend_arithmetic() {
        let mut network = crate::core::Network::new();
        for id in 1..=2 {
            network
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::ORIGIN,
                        Polarity::Excitatory,
                        None,
                        NeuronConfig::default(),
                        SimTime::ZERO,
                    )
                    .expect("valid neuron"),
                )
                .expect("unique identity");
        }

        let ids = [NeuronId(1), NeuronId(2)];
        let mut batch = TensorBatch::from_network(&network, &ids).expect("export");
        let mut kernel = CpuTensorKernel::new();
        let edges = EdgeIndex::new(vec![0], vec![1]).expect("equal lengths");

        let mut subthreshold = scatter_inputs(&ids, &edges, &[5.0]).expect("valid rows");
        kernel
            .advance(&mut batch, SimTime::from_micros(1_000))
            .expect("advance");
        let spikes = kernel
            .integrate(&mut batch, &mut subthreshold, SimTime::from_micros(1_000))
            .expect("integrate");

        assert!(spikes.is_empty());
        assert_eq!(batch.states()[0].last_update, SimTime::from_micros(1_000));
        assert!(batch.states()[1].input_trace > 0.0);
        assert!(batch.states()[1].membrane_potential > batch.states()[0].membrane_potential);

        let mut suprathreshold = scatter_inputs(&ids, &edges, &[25.0]).expect("valid rows");
        kernel
            .advance(&mut batch, SimTime::from_micros(2_000))
            .expect("advance");
        let spikes = kernel
            .integrate(&mut batch, &mut suprathreshold, SimTime::from_micros(2_000))
            .expect("integrate");

        assert_eq!(
            spikes,
            vec![Spike::new(NeuronId(2), SimTime::from_micros(2_000))]
        );
    }
}
