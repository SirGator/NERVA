//! Graph-facing neuron ports shared across execution backends.
//!
//! External channel metadata and device transport live in
//! [`crate::io`] and [`crate::nerves`].

mod indexed_neurons;
mod sparse_pulse;
mod tokens;

pub use indexed_neurons::{
    NeuronDrive, NeuronPortError, indexed_neuron_drive, read_neuron_activities,
    resolve_neuron_port_rows, validate_indexed_neuron_ports,
};
pub use sparse_pulse::{SparseNeuronPulse, SparseNeuronPulseError};
pub use tokens::{TokenPorts, read_spike_traces};
