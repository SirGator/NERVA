//! Forward tapes for backpropagation through iterative steps.
//!
//! The framework records what a backward pass needs — outputs before and after
//! each step, the gates that were used and the amplitude every edge delivered —
//! and leaves the derivative of the shared neuron physics to the host. This
//! keeps a single neuron implementation: a model supplies a [`BackwardKernel`]
//! instead of a second differentiable cell.

use crate::{
    core::SimTime,
    runtime::iterative::IterativeReport,
};

use super::gradients::{GradientError, Gradients};

/// One recorded step of an unrolled run.
#[derive(Clone, Debug, PartialEq)]
pub struct UnrolledStep {
    /// Number of steps executed so far, including this one.
    pub step: u32,
    /// Timestamp this step integrated at.
    pub time: SimTime,
    /// Outputs the step read, in row order.
    pub outputs_before: Vec<f32>,
    /// Outputs the step produced, in row order.
    pub outputs_after: Vec<f32>,
    /// Gates the step used, in edge order.
    pub gates: Vec<f32>,
    /// Amplitude every edge delivered during this step, in edge order.
    pub delivered: Vec<f32>,
}

/// Ordered record of one unrolled run.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Tape {
    steps: Vec<UnrolledStep>,
}

impl Tape {
    /// An empty tape.
    pub fn new() -> Self {
        Self::default()
    }

    /// Builds a tape from a completed run.
    ///
    /// `initial_outputs` are the outputs observed before the first step; every
    /// later step reads the outputs of its predecessor.
    pub fn from_report(report: &IterativeReport, initial_outputs: &[f32]) -> Self {
        let mut steps = Vec::with_capacity(report.step_reports.len());
        let mut previous = initial_outputs.to_vec();
        for step in &report.step_reports {
            steps.push(UnrolledStep {
                step: step.step,
                time: step.time,
                outputs_before: previous.clone(),
                outputs_after: step.outputs.clone(),
                gates: step.gates.clone(),
                delivered: step.delivered.clone(),
            });
            previous = step.outputs.clone();
        }
        Self { steps }
    }

    /// Appends one recorded step.
    pub fn push(&mut self, step: UnrolledStep) {
        self.steps.push(step);
    }

    /// Recorded steps in execution order.
    pub fn steps(&self) -> &[UnrolledStep] {
        &self.steps
    }

    /// Number of recorded steps.
    pub fn len(&self) -> usize {
        self.steps.len()
    }

    /// Whether the tape holds no steps.
    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }

    /// Drops every recorded step.
    pub fn clear(&mut self) {
        self.steps.clear();
    }
}

/// Seed of a backward pass: `dL/d(output)` per row after the last step.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct OutputGradient {
    /// One entry per neuron row.
    pub rows: Vec<f32>,
}

impl OutputGradient {
    /// A seed of `rows` entries.
    pub fn new(rows: Vec<f32>) -> Self {
        Self { rows }
    }

    /// A seed that treats every output as a loss contribution of `1.0`.
    pub fn ones(rows: usize) -> Self {
        Self {
            rows: vec![1.0; rows],
        }
    }
}

/// Host-supplied derivative of a loss with respect to the trained parameters.
pub trait BackwardKernel {
    /// Propagates `seed` backwards through `tape`.
    fn backward(&self, tape: &Tape, seed: &OutputGradient) -> Result<Gradients, GradientError>;
}
