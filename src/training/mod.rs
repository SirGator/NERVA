//! Optional gradient-training scaffolding over iterative execution.
//!
//! The framework contributes what is independent of a concrete model: forward
//! tapes, gradient buffers, optimizers and checkpoints. It deliberately does
//! not contain a differentiable copy of the neuron physics. A model supplies a
//! [`BackwardKernel`] that maps a recorded tape and a loss seed to gradients,
//! so training and inference keep sharing one cell implementation.
//! [`StraightThroughBackward`] is the reference kernel for that contract: exact
//! in aggregation and routing, straight-through in the cell.
//!
//! Weight updates respect the core invariants: magnitudes stay non-negative,
//! polarity stays with the source neuron, and every candidate is clamped into
//! caller-provided bounds.

/// Parameter and optimizer snapshots.
pub mod checkpoint;
/// Gradient buffers over trainable parameters.
pub mod gradients;
/// Parameter buffers and update rules.
pub mod optimizer;
/// Phase scheduling for a developing model.
pub mod phases;
/// Reference backward kernel over recorded tapes.
pub mod reference;
/// Forward tapes for backpropagation through steps.
pub mod unrolling;

pub use checkpoint::{CheckpointError, TrainingCheckpoint};
pub use gradients::{GradientError, Gradients};
pub use optimizer::{AdamW, Optimizer, OptimizerError, ParameterBuffers, Sgd};
pub use phases::{
    PhaseError, PhaseEvidence, PhasePolicy, PhaseScheduler, PhaseSettings, PlasticityLevel,
    RoutingDynamics, TopologyMode, TrainingPhase, Transition, TransitionConfig, TransitionReason,
};
pub use reference::StraightThroughBackward;
pub use unrolling::{BackwardKernel, OutputGradient, Tape, UnrolledStep};
