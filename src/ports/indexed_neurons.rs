//! Ordered neuron ports for fixed symbolic inputs and direct observations.
use crate::core::{Network, NeuronId};
use std::{collections::BTreeSet, error::Error, fmt};

/// One external stimulus for a neuron, independent of the execution backend.
pub type NeuronDrive = (NeuronId, f32);

/// Invalid graph binding, external value or activity layout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NeuronPortError {
    MissingNeuron(NeuronId),
    DuplicateNeuron(NeuronId),
    InvalidInputIndex(usize),
    NonFiniteAmplitude,
    MissingActivityRow(usize),
    InvalidTokenWidth,
    StaleObservation(NeuronId),
}

impl fmt::Display for NeuronPortError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingNeuron(id) => write!(out, "port neuron {id:?} is missing from the graph"),
            Self::DuplicateNeuron(id) => write!(out, "port neuron {id:?} is assigned twice"),
            Self::InvalidInputIndex(index) => write!(out, "input port {index} is out of range"),
            Self::NonFiniteAmplitude => out.write_str("port input amplitude is not finite"),
            Self::InvalidTokenWidth => out.write_str("token ports require equal nonzero widths"),
            Self::StaleObservation(id) => {
                write!(out, "observation precedes the last update of {id:?}")
            }
            Self::MissingActivityRow(row) => write!(out, "activity row {row} is missing"),
        }
    }
}

impl Error for NeuronPortError {}

/// Validate live, distinct neuron identities across both ordered port lists.
/// Caller-owned lists can be reused after a graph edit and validated again.
/// Input and output widths may differ.
pub fn validate_indexed_neuron_ports(
    network: &Network,
    inputs: &[NeuronId],
    outputs: &[NeuronId],
) -> Result<(), NeuronPortError> {
    let mut seen = BTreeSet::new();
    for &id in inputs.iter().chain(outputs) {
        if !seen.insert(id) {
            return Err(NeuronPortError::DuplicateNeuron(id));
        }
        if network.neuron(id).is_none() {
            return Err(NeuronPortError::MissingNeuron(id));
        }
    }
    Ok(())
}

/// Translate an external index to one drive, without allocating a dense row.
pub fn indexed_neuron_drive(
    inputs: &[NeuronId],
    index: usize,
    amplitude: f32,
) -> Result<NeuronDrive, NeuronPortError> {
    let &id = inputs
        .get(index)
        .ok_or(NeuronPortError::InvalidInputIndex(index))?;
    if !amplitude.is_finite() {
        return Err(NeuronPortError::NonFiniteAmplitude);
    }
    Ok((id, amplitude))
}

/// Resolve stable port IDs to the current dense activity layout. The execution
/// layout must be sorted by neuron ID, as in iterative execution. Rebind after
/// changing that layout. Port order is preserved.
pub fn resolve_neuron_port_rows(
    layout: &[NeuronId],
    ids: &[NeuronId],
) -> Result<Vec<usize>, NeuronPortError> {
    ids.iter()
        .map(|&id| {
            layout
                .binary_search(&id)
                .map_err(|_| NeuronPortError::MissingNeuron(id))
        })
        .collect()
}

/// Passively sample the activity at previously resolved port rows.
/// Time, graph, neuron state and ordering of the source slice are unaffected.
pub fn read_neuron_activities(
    activities: &[f32],
    rows: &[usize],
) -> Result<Vec<f32>, NeuronPortError> {
    rows.iter()
        .map(|&row| {
            activities
                .get(row)
                .copied()
                .ok_or(NeuronPortError::MissingActivityRow(row))
        })
        .collect()
}
