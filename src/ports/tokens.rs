//! Direct one-cell symbolic ports. Both spiking and iterative models use
//! these ordered identities, independently of how the graph is executed.
use super::{NeuronDrive, NeuronPortError, indexed_neuron_drive, validate_indexed_neuron_ports};
use crate::core::{Network, NeuronId, SimTime};

/// The only persistent data is the two ordered lists of neuron identities.
/// The owner chooses the token numbering. Revalidate after loading or editing
/// the graph. Deleting a port cell never silently retargets a token.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenPorts {
    inputs: Vec<NeuronId>,
    outputs: Vec<NeuronId>,
}

impl TokenPorts {
    /// Bind one distinct input and one distinct output per token.
    pub fn new(
        graph: &Network,
        inputs: Vec<NeuronId>,
        outputs: Vec<NeuronId>,
    ) -> Result<Self, NeuronPortError> {
        if inputs.is_empty() || inputs.len() != outputs.len() {
            return Err(NeuronPortError::InvalidTokenWidth);
        }
        let ports = Self { inputs, outputs };
        ports.validate(graph)?;
        Ok(ports)
    }

    pub fn validate(&self, graph: &Network) -> Result<(), NeuronPortError> {
        validate_indexed_neuron_ports(graph, &self.inputs, &self.outputs)
    }

    pub fn inputs(&self) -> &[NeuronId] {
        &self.inputs
    }

    pub fn outputs(&self) -> &[NeuronId] {
        &self.outputs
    }

    /// Transfer the lists into an existing graph layout without a second copy.
    pub fn into_lists(self) -> (Vec<NeuronId>, Vec<NeuronId>) {
        (self.inputs, self.outputs)
    }

    pub fn drive(&self, token: usize, amplitude: f32) -> Result<NeuronDrive, NeuronPortError> {
        indexed_neuron_drive(&self.inputs, token, amplitude)
    }

    /// Observe the current activity traces in an event-driven graph without
    /// advancing any neuron. For iterative graphs read their live output
    /// rows with [`super::read_neuron_activities`] instead.
    pub fn spike_traces(&self, graph: &Network, now: SimTime) -> Result<Vec<f32>, NeuronPortError> {
        read_spike_traces(graph, &self.outputs, now)
    }
}

/// Sample the decayed traces of an ordered set of event-driven neurons.
/// A trace cannot be reconstructed before that cell's last update.
pub fn read_spike_traces(
    graph: &Network,
    ids: &[NeuronId],
    now: SimTime,
) -> Result<Vec<f32>, NeuronPortError> {
    ids.iter()
        .map(|&id| {
            let n = graph.neuron(id).ok_or(NeuronPortError::MissingNeuron(id))?;
            if now < n.last_update() {
                return Err(NeuronPortError::StaleObservation(id));
            }
            Ok(n.activity_trace_at(now))
        })
        .collect()
}
