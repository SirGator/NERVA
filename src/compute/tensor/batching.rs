//! Independent items sharing one execution contract.
//!
//! A [`TensorBatch`] is one item: ordered rows of numerical records with their
//! immutable parameters. [`BatchedTensors`] groups items that are executed with
//! the same contract but never exchange signals, which is what a batch of
//! independent sequences requires.

use crate::{
    compute::{ComputeError, DenseNeuronBatch},
    core::{Network, NeuronDynamicsParams, NeuronDynamicsState, NeuronId},
};

use super::{parameters::ParameterTensor, state::StateTensor};

/// One independent item of tensor execution.
#[derive(Clone, Debug, PartialEq)]
pub struct TensorBatch {
    dense: DenseNeuronBatch,
}

impl TensorBatch {
    /// Builds an item from exported records.
    pub fn from_records(
        neuron_ids: Vec<NeuronId>,
        params: Vec<NeuronDynamicsParams>,
        states: Vec<NeuronDynamicsState>,
    ) -> Result<Self, ComputeError> {
        Ok(Self {
            dense: DenseNeuronBatch::from_records(neuron_ids, params, states)?,
        })
    }

    /// Exports an item from the authoritative graph without modifying it.
    pub fn from_network(network: &Network, neuron_ids: &[NeuronId]) -> Result<Self, ComputeError> {
        Ok(Self {
            dense: DenseNeuronBatch::from_network(network, neuron_ids)?,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.dense.neuron_ids().len()
    }

    /// Stable identities in row order.
    pub fn neuron_ids(&self) -> &[NeuronId] {
        self.dense.neuron_ids()
    }

    /// Immutable parameters in row order.
    pub fn params(&self) -> &[NeuronDynamicsParams] {
        self.dense.params()
    }

    /// Current state records in row order.
    pub fn states(&self) -> &[NeuronDynamicsState] {
        self.dense.states()
    }

    /// Mutable state records; identities and parameters stay fixed.
    pub fn states_mut(&mut self) -> &mut [NeuronDynamicsState] {
        self.dense.states_mut()
    }

    /// The underlying dense batch, for backends that speak the existing contract.
    pub fn dense_mut(&mut self) -> &mut DenseNeuronBatch {
        &mut self.dense
    }

    /// Flat state mirror of the current rows.
    pub fn state_tensor(&self) -> StateTensor {
        StateTensor::from_states(self.dense.states())
    }

    /// Flat parameter mirror of the current rows.
    pub fn parameter_tensor(&self) -> ParameterTensor {
        ParameterTensor::from_params(self.dense.params())
    }

    /// Replaces every row with a validated state tensor.
    ///
    /// The tensor must have exactly one row per neuron and every record must
    /// satisfy its parameters, so a device buffer cannot publish an invalid
    /// state into the batch.
    pub fn load_states(&mut self, tensor: &StateTensor) -> Result<(), ComputeError> {
        tensor.validate(self.dense.params())?;
        self.dense.states_mut().copy_from_slice(&tensor.to_states());
        Ok(())
    }
}

/// Ordered items executed independently under one contract.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct BatchedTensors {
    items: Vec<TensorBatch>,
}

impl BatchedTensors {
    /// An empty batch of items.
    pub fn new() -> Self {
        Self::default()
    }

    /// Appends one item, preserving submission order.
    pub fn push(&mut self, item: TensorBatch) {
        self.items.push(item);
    }

    /// Number of items.
    pub fn len(&self) -> usize {
        self.items.len()
    }

    /// Whether the batch holds no items.
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// Items in submission order.
    pub fn items(&self) -> &[TensorBatch] {
        &self.items
    }

    /// Mutable items in submission order.
    pub fn items_mut(&mut self) -> &mut [TensorBatch] {
        &mut self.items
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::NeuronConfig,
        core::{Neuron, Polarity, SimTime},
        math::Position3D,
    };

    fn network(width: u64) -> Network {
        let mut network = Network::new();
        for id in 1..=width {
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
        network
    }

    #[test]
    fn state_tensor_round_trips_through_a_batch() {
        let network = network(2);
        let ids = [NeuronId(1), NeuronId(2)];
        let mut batch = TensorBatch::from_network(&network, &ids).expect("export");

        let exported = batch.state_tensor();
        batch
            .load_states(&exported)
            .expect("exported states are valid");

        assert_eq!(batch.rows(), 2);
        assert_eq!(batch.state_tensor(), exported);
        assert_eq!(batch.parameter_tensor().rows(), 2);
    }

    #[test]
    fn loading_a_mismatched_tensor_is_rejected() {
        let network = network(2);
        let ids = [NeuronId(1), NeuronId(2)];
        let mut batch = TensorBatch::from_network(&network, &ids).expect("export");
        let foreign = TensorBatch::from_network(&network, &[NeuronId(1)]).expect("export");

        assert!(batch.load_states(&foreign.state_tensor()).is_err());
    }

    #[test]
    fn items_stay_independent_and_ordered() {
        let network = network(1);
        let mut batches = BatchedTensors::new();
        batches.push(TensorBatch::from_network(&network, &[NeuronId(1)]).expect("export"));

        assert_eq!(batches.len(), 1);
        assert!(!batches.is_empty());
        batches.items_mut()[0].states_mut()[0].membrane_potential = -60.0;
        assert_eq!(batches.items()[0].states()[0].membrane_potential, -60.0);
    }
}
