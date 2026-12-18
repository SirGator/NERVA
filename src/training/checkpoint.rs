//! Parameter and optimizer state of one training position.

use std::{error::Error, fmt};

use crate::{
    core::{Network, SynapseError, SynapseId},
    primitives::{Weight, WeightError},
    runtime::iterative::{EdgeTable, RoutingConfig, RoutingError},
};

use super::optimizer::{AdamW, OptimizerError, ParameterBuffers};

/// Snapshot of trainable parameters and AdamW moments.
///
/// The snapshot stores plain values, so it can be written to any host format.
/// Restoring re-applies the same magnitude bounds as a live update.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct TrainingCheckpoint {
    /// Number of applied optimizer updates.
    pub step: u64,
    /// Synapse identities in edge order.
    pub synapse_ids: Vec<u64>,
    /// Weight magnitudes followed by the three routing scalars.
    pub values: Vec<f32>,
    /// First AdamW moments in parameter order.
    pub first_moments: Vec<f32>,
    /// Second AdamW moments in parameter order.
    pub second_moments: Vec<f32>,
}

impl TrainingCheckpoint {
    /// Captures the current parameters and, optionally, the optimizer state.
    pub fn capture(
        step: u64,
        edges: &EdgeTable,
        parameters: &ParameterBuffers,
        optimizer: Option<&AdamW>,
    ) -> Self {
        Self {
            step,
            synapse_ids: edges.synapse_ids().iter().map(|id| id.get()).collect(),
            values: parameters.values().to_vec(),
            first_moments: optimizer.map(|state| state.first_moments().to_vec()).unwrap_or_default(),
            second_moments: optimizer
                .map(|state| state.second_moments().to_vec())
                .unwrap_or_default(),
        }
    }

    /// Restores parameters into a graph and routing configuration.
    ///
    /// The checkpoint must describe exactly the synapses of the current edge
    /// table, in the same order.
    pub fn restore(
        &self,
        network: &mut Network,
        edges: &EdgeTable,
        routing: &mut RoutingConfig,
        min: Weight,
        max: Weight,
    ) -> Result<(), CheckpointError> {
        let expected: Vec<u64> = edges.synapse_ids().iter().map(|id| id.get()).collect();
        if expected != self.synapse_ids {
            return Err(CheckpointError::TopologyMismatch);
        }
        if self.values.len() != edges.len() + 3 {
            return Err(CheckpointError::Shape {
                expected: edges.len() + 3,
                found: self.values.len(),
            });
        }
        let parameters = ParameterBuffers::from_values(self.values.clone(), edges.len());
        parameters
            .write_back(network, edges, routing, min, max)
            .map_err(CheckpointError::Optimizer)
    }

    /// Restores AdamW moments and step count.
    pub fn restore_optimizer(&self, optimizer: &mut AdamW) -> Result<(), CheckpointError> {
        optimizer
            .restore_state(
                self.step,
                self.first_moments.clone(),
                self.second_moments.clone(),
            )
            .map_err(CheckpointError::Optimizer)
    }
}

/// Why a checkpoint could not be restored.
#[derive(Clone, Debug, PartialEq)]
pub enum CheckpointError {
    /// The checkpoint describes a different edge order or topology.
    TopologyMismatch,
    /// The checkpoint holds a different number of values.
    Shape {
        /// Expected number of values.
        expected: usize,
        /// Provided number of values.
        found: usize,
    },
    /// Applying the parameters failed.
    Optimizer(OptimizerError),
    /// A weight candidate was rejected.
    Weight(WeightError),
    /// A synapse rejected the update.
    Synapse(SynapseError),
    /// An edge references a synapse that is absent from the graph.
    UnknownSynapse(SynapseId),
    /// The routing configuration became invalid.
    Routing(RoutingError),
}

impl fmt::Display for CheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TopologyMismatch => {
                write!(formatter, "checkpoint does not match the current edge table")
            }
            Self::Shape { expected, found } => write!(
                formatter,
                "checkpoint shape mismatch: expected {expected} values, found {found}"
            ),
            Self::Optimizer(error) => write!(formatter, "{error}"),
            Self::Weight(error) => write!(formatter, "{error}"),
            Self::Synapse(error) => write!(formatter, "{error}"),
            Self::UnknownSynapse(id) => write!(formatter, "unknown synapse {id}"),
            Self::Routing(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for CheckpointError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Optimizer(error) => Some(error),
            Self::Weight(error) => Some(error),
            Self::Synapse(error) => Some(error),
            Self::Routing(error) => Some(error),
            _ => None,
        }
    }
}
