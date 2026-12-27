//! Optional gradient-training scaffolding over iterative execution.
//!
//! The framework contributes what is independent of a concrete model: forward
//! tapes, gradient buffers, optimizers and checkpoints. The reference backward
//! pass reuses the forward cell's derivative for continuous execution. For
//! biological cells, [`StraightThroughBackward`] uses an identity cell Jacobian.
//! Models can also supply a custom [`BackwardKernel`].
//!
//! Weight updates respect the core invariants: magnitudes stay non-negative,
//! polarity stays with the source neuron, and every candidate is clamped into
//! caller-provided bounds.

/// Adaptive updates to intrinsic cell properties by stable neuron identity.
pub mod cells;
/// Parameter and optimizer snapshots.
pub mod checkpoint;
/// Gradient buffers over trainable parameters.
pub mod gradients;
/// Local plasticity from recorded forward activity.
pub mod local;
/// Optimization of memory parameters shared across recurrent steps.
pub mod memory;
/// Growth proposals driven by gradients of existing pathways.
pub mod neurogenesis;
/// Parameter buffers and update rules.
pub mod optimizer;
/// Phase scheduling for a developing model.
pub mod phases;
/// Parameter identities and optimizer updates for composed plans.
pub mod plan_parameters;
/// Bounded pruning from batch gradients.
pub mod pruning;
/// Reference backward kernel over recorded tapes.
pub mod reference;
/// Forward tapes for backpropagation through steps.
pub mod unrolling;

pub use cells::{CellAdam, CellUpdateError};
pub use checkpoint::{CheckpointError, TrainingCheckpoint};
pub use gradients::{GradientError, Gradients};
pub use memory::MemoryTrainingError;
pub use local::{LocalLearningError, LocalOja, LocalUpdates};
pub use neurogenesis::{GradientGrowth, GrowthError};
pub use optimizer::{AdamW, Optimizer, OptimizerError, ParameterBuffers, Sgd};
pub use phases::{
    PhaseBudgets, PhaseError, PhaseEvidence, PhasePolicy, PhaseScheduler, PhaseSettings, PlasticityLevel,
    RoutingDynamics, TopologyMode, TrainingPhase, Transition, TransitionConfig, TransitionReason,
};
pub use plan_parameters::{
    MaterializedPlan, NamedGradient, NamedGradients, PlanAdamW, PlanBuildError, PlanFactories, PlanCheckpointError, PlanParameterError,
    PlanParameters, PlanTrainingCheckpoint, RestoredPlanTraining, SlotParameters,
};
pub use pruning::{GradientPruning, GradientPruningError};
pub use reference::{ContinuousBackward, StraightThroughBackward};
pub use unrolling::{BackwardKernel, OutputGradient, Tape, UnrolledStep};
