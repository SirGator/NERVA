//! Second execution mode: synchronous iterative steps over the same graph.
//!
//! The event-driven runtime stays authoritative for spike-based experiments.
//! This module adds a step-based mode that reuses the same [`Network`](crate::core::Network),
//! the same neuron records and the same numerical backend, and adds only what
//! step-based processing needs: gates, a halting rule and a continuous readout.

/// Step loop, configuration and reports.
pub mod execution;
/// Termination control with a hard step limit in every mode.
pub mod halting;
/// Connection roles and gate computation.
pub mod routing;
/// Real-arithmetic bounds for continuous execution.
pub mod stability;
/// Read-only observation carried between steps.
pub mod state;
/// Atomic births, connections and removals for the step mode.
pub mod structure;
mod transmission;

pub use execution::{
    ContinuousExecutionTemplate, ContinuousReplayPoint, ContinuousTickPoint, InferenceReport, IterativeConfig,
    IterativeError, IterativeExecution, IterativeReport, StepReport, SynapticReadGate,
    SynapticWriteGate, WriteDamping,
};
pub use halting::{
    HaltReason, HaltScorer, HaltingConfig, HaltingController, HaltingDecision, HaltingError,
    HaltingMode,
};
pub use routing::{
    EdgeTable, FixedSourceGate, RoutingConfig, RoutingError, RoutingMode, SignalChannel, logistic,
};
pub use state::{OutputReadout, StepState};
pub use structure::{StructuralError, StructuralOutcome, StructuralPlan};
pub use transmission::TransmissionDynamics;
