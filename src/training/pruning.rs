//! Batch-boundary pruning using a first-order estimate of edge importance.

use std::{collections::BTreeSet, error::Error, fmt};

use crate::{
    core::NeuronId,
    primitives::Weight,
    runtime::iterative::{IterativeExecution, StructuralPlan},
};

use super::Gradients;

/// Prunes weak amplitude connections with low estimated removal cost.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientPruning {
    pub max_weight: Weight,
    /// Maximum absolute first-order loss change, `|weight * gradient|`.
    pub max_importance: f32,
    pub max_removals: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GradientPruningError {
    Configuration,
    Gradients,
    InvalidGraph,
}

impl fmt::Display for GradientPruningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Configuration => "pruning requires a finite nonnegative importance limit",
            Self::Gradients => "pruning requires finite gradients in current edge order",
            Self::InvalidGraph => "pruning edge is missing from the graph",
        })
    }
}

impl Error for GradientPruningError {}

impl GradientPruning {
    /// Proposes bounded removals, keeping existing input and output directions
    /// on protected neurons. Unprotected neurons isolated by these removals
    /// are pruned in the same plan. Gate-only channels stay in the graph.
    pub fn plan(
        self,
        execution: &IterativeExecution,
        gradients: &Gradients,
        protected: &[NeuronId],
    ) -> Result<StructuralPlan, GradientPruningError> {
        if !self.max_importance.is_finite() || self.max_importance < 0.0 {
            return Err(GradientPruningError::Configuration);
        }
        let edges = execution.edges();
        if gradients.edges() != edges.len() || !gradients.is_finite() {
            return Err(GradientPruningError::Gradients);
        }

        let protected: BTreeSet<_> = protected.iter().copied().collect();
        let network = execution.network();
        let mut incoming = vec![0_usize; edges.rows()];
        let mut outgoing = vec![0_usize; edges.rows()];
        let mut remaining = vec![0_usize; edges.rows()];
        let mut candidates = Vec::new();
        for (index, &id) in edges.synapse_ids().iter().enumerate() {
            let from = edges.sources()[index] as usize;
            let to = edges.targets()[index] as usize;
            remaining[from] += 1;
            remaining[to] += 1;
            if !edges.enabled()[index] || !edges.channels()[index].carries_amplitude() {
                continue;
            }
            outgoing[from] += 1;
            incoming[to] += 1;
            let synapse = network
                .synapse(id)
                .ok_or(GradientPruningError::InvalidGraph)?;
            if !synapse.is_plastic() {
                continue;
            }
            let weight = synapse.weight();
            let importance =
                (f64::from(weight.get()) * f64::from(gradients.edge_weights()[index])).abs();
            if weight.get() <= self.max_weight.get() && importance <= f64::from(self.max_importance)
            {
                candidates.push((importance, index));
            }
        }
        candidates.sort_unstable_by(|left, right| {
            left.0
                .total_cmp(&right.0)
                .then_with(|| left.1.cmp(&right.1))
        });

        let mut plan = StructuralPlan::default();
        let mut touched = BTreeSet::new();
        for (_, index) in candidates {
            if plan.removed_synapses.len() == self.max_removals {
                break;
            }
            let from = edges.sources()[index] as usize;
            let to = edges.targets()[index] as usize;
            if (outgoing[from] == 1 && protected.contains(&edges.neuron_ids()[from]))
                || (incoming[to] == 1 && protected.contains(&edges.neuron_ids()[to]))
            {
                continue;
            }
            outgoing[from] -= 1;
            incoming[to] -= 1;
            remaining[from] -= 1;
            remaining[to] -= 1;
            touched.extend([from, to]);
            plan.removed_synapses.push(edges.synapse_ids()[index]);
        }
        for row in touched {
            let id = edges.neuron_ids()[row];
            if remaining[row] == 0 && !protected.contains(&id) {
                plan.removed_neurons.push(id);
            }
        }
        Ok(plan)
    }
}
