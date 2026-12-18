//! Deterministic event orchestration with a separate numerical compute backend.

/// Complete equal-timestamp event batches.
pub mod event_batch;
/// Synchronous iterative execution over the same graph.
pub mod iterative;
/// Runtime-only recurring-maintenance booking registry.
mod homeostasis_booking;
/// Runtime-only autonomous-spike booking registry.
mod intrinsic_booking;
/// Optional bounded local-learning observations.
pub mod learning_audit;
/// Opt-in distributions and host wall-clock measurements.
pub mod profile;
/// Delayed and distance-attenuated spike propagation.
pub mod propagation;
/// Local coincidence recruitment and ranked lateral inhibition.
pub mod recruitment;
/// Technical `(timestamp, insertion_sequence)` scheduler.
pub mod scheduler;
/// Network execution, learning hooks, observations, and replay log.
pub mod simulation;

pub use event_batch::{EventBatch, ScheduledEvent};
pub use iterative::{
    EdgeTable, HaltReason, HaltScorer, HaltingConfig, HaltingController, HaltingDecision,
    HaltingError, HaltingMode, IterativeConfig, IterativeError, IterativeExecution,
    IterativeReport, OutputReadout, RoutingConfig, RoutingError, RoutingMode, SignalChannel,
    StepReport, StepState,
};
pub use profile::{HISTOGRAM_LABELS, Histogram, PhaseProfile, ProfilePhase, RuntimeProfile};
pub use propagation::{PlannedTransmission, PropagationError, plan_spike_propagation};
pub use recruitment::{RecruitmentMatch, RecruitmentPool};
pub use scheduler::{EventScheduler, SchedulerError};
#[cfg(feature = "development")]
pub use simulation::GeometryUpdate;
pub use simulation::{
    BatchReport, EventLog, ObservationEvent, RunReport, Simulation, SimulationError,
};

#[cfg(test)]
mod competition_tests;

pub use learning_audit::{
    DelayedLearningSummary, LearningAuditError, LearningAuditEvent, LearningAuditLog, LearningPhase,
};
