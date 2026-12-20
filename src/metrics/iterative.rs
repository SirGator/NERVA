//! Read-only measurements over iterative runs.

use crate::runtime::iterative::{HaltReason, IterativeReport};

/// Aggregate measurements of one completed iterative run.
///
/// Every value is derived from a report and a gate vector; nothing here can
/// change simulation state.
#[derive(Clone, Debug, PartialEq)]
pub struct IterativeMetrics {
    steps: u32,
    halt: HaltReason,
    updates: u64,
    spikes: usize,
    mean_delta: f32,
    max_delta: f32,
    output_min: f32,
    output_max: f32,
    mean_gate: f32,
    inactive_gates: usize,
    edges: usize,
}

impl IterativeMetrics {
    /// Measures a run and the gates the next step would use.
    pub fn from_report(report: &IterativeReport, gates: &[f32]) -> Self {
        let deltas: Vec<f32> = report
            .step_reports
            .iter()
            .map(|step| step.max_output_delta)
            .collect();
        let steps = report.steps;
        let mean_delta = if deltas.is_empty() {
            0.0
        } else {
            deltas.iter().sum::<f32>() / deltas.len() as f32
        };
        let max_delta = deltas.iter().copied().fold(0.0_f32, f32::max);
        let output_min = report.outputs.iter().copied().fold(f32::INFINITY, f32::min);
        let output_max = report
            .outputs
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        let mean_gate = if gates.is_empty() {
            0.0
        } else {
            gates.iter().sum::<f32>() / gates.len() as f32
        };

        Self {
            steps,
            halt: report.halt,
            updates: report.updates,
            spikes: report
                .step_reports
                .iter()
                .map(|step| step.spikes.len())
                .sum(),
            mean_delta,
            max_delta,
            output_min: if report.outputs.is_empty() {
                0.0
            } else {
                output_min
            },
            output_max: if report.outputs.is_empty() {
                0.0
            } else {
                output_max
            },
            mean_gate,
            inactive_gates: gates.iter().filter(|gate| **gate <= 0.0).count(),
            edges: gates.len(),
        }
    }

    /// Number of executed steps.
    pub fn steps(&self) -> u32 {
        self.steps
    }

    /// Why the run stopped.
    pub fn halt(&self) -> HaltReason {
        self.halt
    }

    /// Neuron updates spent by the run.
    pub fn updates(&self) -> u64 {
        self.updates
    }

    /// Spikes emitted during the run.
    pub fn spikes(&self) -> usize {
        self.spikes
    }

    /// Mean largest output change per step.
    pub fn mean_delta(&self) -> f32 {
        self.mean_delta
    }

    /// Largest output change of any step.
    pub fn max_delta(&self) -> f32 {
        self.max_delta
    }

    /// Smallest final output.
    pub fn output_min(&self) -> f32 {
        self.output_min
    }

    /// Largest final output.
    pub fn output_max(&self) -> f32 {
        self.output_max
    }

    /// Mean gate of the next step.
    pub fn mean_gate(&self) -> f32 {
        self.mean_gate
    }

    /// Number of gates that contribute nothing.
    pub fn inactive_gates(&self) -> usize {
        self.inactive_gates
    }

    /// Number of edges the gates describe.
    pub fn edges(&self) -> usize {
        self.edges
    }

    /// Fraction of gates that contribute nothing.
    pub fn gate_sparsity(&self) -> f32 {
        if self.edges == 0 {
            0.0
        } else {
            self.inactive_gates as f32 / self.edges as f32
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::SimTime;
    use crate::runtime::iterative::{HaltingDecision, StepReport};

    fn report() -> IterativeReport {
        IterativeReport {
            steps: 2,
            halt: HaltReason::Converged,
            step_reports: vec![
                StepReport {
                    continuous: None,
                    step: 1,
                    time: SimTime::from_micros(1_000),
                    max_output_delta: 2.0,
                    spikes: Vec::new(),
                    decision: HaltingDecision::Continue,
                    active_edges: 2,
                    aggregated_edges: 1,
                    updates: 2,
                    gates: vec![1.0, 0.0],
                    delivered: vec![0.5, 0.0],
                    outputs: vec![1.0, -1.0],
                },
                StepReport {
                    continuous: None,
                    step: 2,
                    time: SimTime::from_micros(2_000),
                    max_output_delta: 0.0,
                    spikes: Vec::new(),
                    decision: HaltingDecision::Halt(HaltReason::Converged),
                    active_edges: 2,
                    aggregated_edges: 0,
                    updates: 4,
                    gates: vec![0.0, 0.0],
                    delivered: vec![0.0, 0.0],
                    outputs: vec![1.0, -1.0],
                },
            ],
            outputs: vec![1.0, -1.0],
            updates: 4,
        }
    }

    #[test]
    fn aggregates_steps_deltas_and_gates() {
        let metrics = IterativeMetrics::from_report(&report(), &[1.0, 0.0]);

        assert_eq!(metrics.steps(), 2);
        assert_eq!(metrics.halt(), HaltReason::Converged);
        assert_eq!(metrics.updates(), 4);
        assert_eq!(metrics.mean_delta(), 1.0);
        assert_eq!(metrics.max_delta(), 2.0);
        assert_eq!(metrics.output_min(), -1.0);
        assert_eq!(metrics.output_max(), 1.0);
        assert_eq!(metrics.mean_gate(), 0.5);
        assert_eq!(metrics.inactive_gates(), 1);
        assert_eq!(metrics.gate_sparsity(), 0.5);
    }

    #[test]
    fn empty_runs_and_gate_lists_stay_defined() {
        let empty = IterativeReport {
            steps: 0,
            halt: HaltReason::MaxStepsReached,
            step_reports: Vec::new(),
            outputs: Vec::new(),
            updates: 0,
        };
        let metrics = IterativeMetrics::from_report(&empty, &[]);

        assert_eq!(metrics.steps(), 0);
        assert_eq!(metrics.output_min(), 0.0);
        assert_eq!(metrics.output_max(), 0.0);
        assert_eq!(metrics.gate_sparsity(), 0.0);
    }
}
