//! State model for neurons, synapses, spikes, and the sparse directed graph.
//!
//! The core has no scheduler and knows no concrete learning rule. It exposes
//! validated state transitions that the runtime may compose deterministically.

/// Continuous differentiable neuron dynamics.
pub mod continuous;
/// Backend-neutral numerical state and shared analytical cell kernels.
pub mod dynamics;
/// Timestamped input events and simulation time.
pub mod event;
/// Stable identity wrapper types.
pub mod ids;
/// Update gates for continuous neurons.
pub mod gated;
/// Continuous intrinsic state and analytical local dynamics helpers.
pub mod intrinsic;
/// Sparse directed graph and synchronized adjacency indices.
pub mod network;
/// Leaky integrate-and-fire neuron state.
pub mod neuron;
/// Optional synapse-local release dynamics.
pub mod short_term;
/// Emitted spike records.
pub mod spike;
/// Directed synaptic connection state.
pub mod synapse;

pub use dynamics::{NeuronDynamicsParams, NeuronDynamicsState};
pub use event::{Event, EventKind, SimTime, SimTimeError};
pub use ids::{NeuronId, SynapseId};
pub use intrinsic::IntrinsicState;
pub use network::{Network, NetworkError};
pub use neuron::{HomeostaticState, Neuron, NeuronError, NeuronRole, Polarity};
pub use short_term::{ShortTermConfig, ShortTermError, ShortTermState};
pub use spike::Spike;
pub use synapse::{Synapse, SynapseError};

/// Additive noise for continuous neurons.
pub mod stochastic;

/// Passive receptor profiles, chemical identities and held cellular effects.
pub mod modulation;
pub use modulation::{
    ChemicalError, ChemicalSpecies, Concentrations, ModulationState, ReceptorProfile,
    ReleaseProfile,
};
