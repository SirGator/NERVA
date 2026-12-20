//! Atomic structural changes for the step-based execution mode.
//!
//! [`StructuralPlan`] is the counterpart of the event-driven
//! [`GeometryUpdate`](crate::runtime::GeometryUpdate) for the second execution
//! mode: a host collects births, new connections and removals, and the plan
//! applies them in one step or not at all. It carries no policy. Growth signals
//! stay with the host, and pruning candidates come from
//! [`PruningController`](crate::development::PruningController), whose
//! `PlannedPruning::synapse_id` maps directly onto
//! [`StructuralPlan::removed_synapses`].
//!
//! The plan is validated against the unmodified graph, so an invalid request
//! leaves the network untouched, and a failure while re-reading the edge table
//! restores the previous graph.

use std::{collections::BTreeSet, error::Error, fmt};

use crate::core::{Network, NetworkError, Neuron, NeuronId, Synapse, SynapseId};

use super::{IterativeError, IterativeExecution};

/// One structural change set of the step-based execution mode.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StructuralPlan {
    /// Neurons to add. Their identities must be fresh.
    pub neurons: Vec<Neuron>,
    /// Synapses to add. They may reference neurons born in the same plan.
    pub synapses: Vec<Synapse>,
    /// Synapses to remove.
    pub removed_synapses: Vec<SynapseId>,
    /// Neurons to remove. Every connection of theirs must be removed in the
    /// same plan, because the graph deletes connections explicitly.
    pub removed_neurons: Vec<NeuronId>,
}

impl StructuralPlan {
    /// Whether the plan would change no topology.
    pub fn is_empty(&self) -> bool {
        self.neurons.is_empty()
            && self.synapses.is_empty()
            && self.removed_synapses.is_empty()
            && self.removed_neurons.is_empty()
    }

    /// Number of individual topology changes in this plan.
    pub fn len(&self) -> usize {
        self.neurons.len()
            + self.synapses.len()
            + self.removed_synapses.len()
            + self.removed_neurons.len()
    }

    /// Checks the plan against an unmodified graph.
    ///
    /// Every condition that could make a later mutation fail is checked here,
    /// so a validated plan can be committed without a partial state.
    pub fn validate(&self, network: &Network) -> Result<(), StructuralError> {
        let mut born = BTreeSet::new();
        for neuron in &self.neurons {
            if !born.insert(neuron.id()) {
                return Err(StructuralError::DuplicateNeuron(neuron.id()));
            }
            if network.neuron(neuron.id()).is_some() {
                return Err(StructuralError::NeuronExists(neuron.id()));
            }
        }

        let mut dying = BTreeSet::new();
        for id in &self.removed_neurons {
            if !dying.insert(*id) {
                return Err(StructuralError::DuplicateNeuron(*id));
            }
            if born.contains(id) {
                return Err(StructuralError::ConflictingNeuron(*id));
            }
            if network.neuron(*id).is_none() {
                return Err(StructuralError::MissingNeuron(*id));
            }
        }

        let mut created = BTreeSet::new();
        for synapse in &self.synapses {
            if !created.insert(synapse.id()) {
                return Err(StructuralError::DuplicateSynapse(synapse.id()));
            }
            if network.synapse(synapse.id()).is_some() {
                return Err(StructuralError::SynapseExists(synapse.id()));
            }
            for endpoint in [synapse.pre(), synapse.post()] {
                let survives = network.neuron(endpoint).is_some() && !dying.contains(&endpoint);
                if !survives && !born.contains(&endpoint) {
                    return Err(StructuralError::UnknownEndpoint {
                        synapse: synapse.id(),
                        neuron: endpoint,
                    });
                }
            }
        }

        let mut pruned = BTreeSet::new();
        for id in &self.removed_synapses {
            if !pruned.insert(*id) {
                return Err(StructuralError::DuplicateSynapse(*id));
            }
            if created.contains(id) {
                return Err(StructuralError::ConflictingSynapse(*id));
            }
            if network.synapse(*id).is_none() {
                return Err(StructuralError::MissingSynapse(*id));
            }
        }

        for id in &self.removed_neurons {
            let remaining = network
                .incoming_synapse_ids(*id)
                .iter()
                .chain(network.outgoing_synapse_ids(*id))
                .filter(|synapse| !pruned.contains(synapse))
                .count();
            if remaining > 0 {
                return Err(StructuralError::NeuronStillConnected {
                    neuron_id: *id,
                    remaining,
                });
            }
        }

        Ok(())
    }

    /// Applies the plan atomically and re-reads the edge table.
    ///
    /// A rejected plan leaves the execution untouched. If re-reading the edge
    /// table fails, the previous graph is restored, so the execution never
    /// keeps a half-applied change.
    pub fn apply(
        &self,
        execution: &mut IterativeExecution,
    ) -> Result<StructuralOutcome, StructuralError> {
        self.validate(execution.network())?;
        if self.is_empty() {
            return Ok(StructuralOutcome::default());
        }

        let snapshot = execution.network().clone();
        match self.commit(execution) {
            Ok(outcome) => Ok(outcome),
            Err(error) => {
                execution
                    .replace_network(snapshot)
                    .map_err(StructuralError::Execution)?;
                Err(error)
            }
        }
    }

    fn commit(
        &self,
        execution: &mut IterativeExecution,
    ) -> Result<StructuralOutcome, StructuralError> {
        let outcome = StructuralOutcome {
            neurons_added: self.neurons.len(),
            neurons_removed: self.removed_neurons.len(),
            synapses_added: self.synapses.len(),
            synapses_removed: self.removed_synapses.len(),
        };

        let network = execution.network_mut();
        for id in &self.removed_synapses {
            network
                .remove_synapse(*id)
                .map_err(StructuralError::Network)?;
        }
        for id in &self.removed_neurons {
            network
                .remove_neuron(*id)
                .map_err(StructuralError::Network)?;
        }
        for neuron in &self.neurons {
            network
                .add_neuron(neuron.clone())
                .map_err(StructuralError::Network)?;
        }
        for synapse in &self.synapses {
            network
                .add_synapse(synapse.clone())
                .map_err(StructuralError::Network)?;
        }

        execution
            .refresh_edges()
            .map_err(StructuralError::Execution)?;
        Ok(outcome)
    }
}

/// What an applied plan changed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct StructuralOutcome {
    /// Neurons added to the graph.
    pub neurons_added: usize,
    /// Neurons removed from the graph.
    pub neurons_removed: usize,
    /// Synapses added to the graph.
    pub synapses_added: usize,
    /// Synapses removed from the graph.
    pub synapses_removed: usize,
}

/// Why a structural plan was rejected or could not be applied.
#[derive(Clone, Debug, PartialEq)]
pub enum StructuralError {
    /// The plan lists the same neuron twice.
    DuplicateNeuron(NeuronId),
    /// The plan lists the same synapse twice.
    DuplicateSynapse(SynapseId),
    /// A neuron to add already exists in the graph.
    NeuronExists(NeuronId),
    /// A synapse to add already exists in the graph.
    SynapseExists(SynapseId),
    /// The plan both creates and removes the same neuron.
    ConflictingNeuron(NeuronId),
    /// The plan both creates and removes the same synapse.
    ConflictingSynapse(SynapseId),
    /// A neuron to remove does not exist.
    MissingNeuron(NeuronId),
    /// A synapse to remove does not exist.
    MissingSynapse(SynapseId),
    /// A new synapse references a neuron that neither survives nor is born.
    UnknownEndpoint {
        /// Offending synapse.
        synapse: SynapseId,
        /// Endpoint that is absent after the plan.
        neuron: NeuronId,
    },
    /// A neuron to remove keeps connections the plan does not remove.
    NeuronStillConnected {
        /// Neuron requested for removal.
        neuron_id: NeuronId,
        /// Connections that would survive.
        remaining: usize,
    },
    /// The graph rejected a mutation.
    Network(NetworkError),
    /// Re-reading the edge table failed.
    Execution(IterativeError),
}

impl fmt::Display for StructuralError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DuplicateNeuron(id) => write!(formatter, "plan lists neuron {id} twice"),
            Self::DuplicateSynapse(id) => write!(formatter, "plan lists synapse {id} twice"),
            Self::NeuronExists(id) => write!(formatter, "neuron {id} already exists"),
            Self::SynapseExists(id) => write!(formatter, "synapse {id} already exists"),
            Self::ConflictingNeuron(id) => {
                write!(formatter, "plan creates and removes neuron {id}")
            }
            Self::ConflictingSynapse(id) => {
                write!(formatter, "plan creates and removes synapse {id}")
            }
            Self::MissingNeuron(id) => write!(formatter, "neuron {id} does not exist"),
            Self::MissingSynapse(id) => write!(formatter, "synapse {id} does not exist"),
            Self::UnknownEndpoint { synapse, neuron } => write!(
                formatter,
                "synapse {synapse} references neuron {neuron}, which the plan neither keeps nor creates"
            ),
            Self::NeuronStillConnected {
                neuron_id,
                remaining,
            } => write!(
                formatter,
                "neuron {neuron_id} keeps {remaining} connections the plan does not remove"
            ),
            Self::Network(error) => write!(formatter, "{error}"),
            Self::Execution(error) => write!(formatter, "{error}"),
        }
    }
}

impl Error for StructuralError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Network(error) => Some(error),
            Self::Execution(error) => Some(error),
            _ => None,
        }
    }
}
