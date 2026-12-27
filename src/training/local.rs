//! Local Oja-style updates from the same recurrent tape used by BPTT.

use std::{error::Error, fmt};

use crate::runtime::iterative::{EdgeTable, IterativeExecution};

use super::{ParameterBuffers, Tape};

/// Step size for a signed, gate-aware local weight rule.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalOja {
    pub learning_rate: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LocalLearningError {
    Rate,
    Layout,
    NonFinite,
}

impl fmt::Display for LocalLearningError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Rate => "local learning rate must be finite and nonnegative",
            Self::Layout => "local learning requires the observed forward edge and row layout",
            Self::NonFinite => "local learning encountered a non-finite value",
        })
    }
}

impl Error for LocalLearningError {}

/// Batch-local updates computed from fixed forward weights. Application uses
/// the recorded synapse identities, independently of the global optimizer.
pub struct LocalUpdates {
    rule: LocalOja,
    edges: EdgeTable,
    magnitudes: Vec<Option<f64>>,
    deltas: Vec<f64>,
    steps: usize,
}

impl LocalUpdates {
    pub fn new(rule: LocalOja, execution: &IterativeExecution) -> Result<Self, LocalLearningError> {
        if !rule.learning_rate.is_finite() || rule.learning_rate < 0.0 {
            return Err(LocalLearningError::Rate);
        }
        let edges = execution.edges().clone();
        let magnitudes = edges
            .synapse_ids()
            .iter()
            .zip(edges.channels())
            .map(|(&id, channel)| {
                let synapse = execution
                    .network()
                    .synapse(id)
                    .ok_or(LocalLearningError::Layout)?;
                Ok((synapse.is_plastic() && channel.carries_amplitude())
                    .then(|| f64::from(synapse.weight().get())))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            rule,
            deltas: vec![0.0; edges.len()],
            edges,
            magnitudes,
            steps: 0,
        })
    }

    /// Initialize from one device reduction over the bound graph. Eligibility
    /// stays a property of the original synapses, including frozen ones.
    #[cfg(all(feature = "cuda", feature = "tensor"))]
    pub(crate) fn with_recorded_sums(
        mut self,
        sums: Vec<f64>,
        steps: usize,
    ) -> Result<Self, LocalLearningError> {
        if self.steps != 0 || steps == 0 || sums.len() != self.deltas.len() {
            return Err(LocalLearningError::Layout);
        }
        for ((delta, weight), sum) in self.deltas.iter_mut().zip(&self.magnitudes).zip(sums) {
            if !sum.is_finite() {
                return Err(LocalLearningError::NonFinite);
            }
            if weight.is_some() {
                *delta = sum;
            }
        }
        self.steps = steps;
        Ok(self)
    }

    /// Observes a tape from the execution used to create the accumulator.
    /// Each active plastic edge uses its source signal and target activity.
    pub fn observe(&mut self, tape: &Tape) -> Result<(), LocalLearningError> {
        for step in tape.steps() {
            if step.outputs_before.len() != self.edges.rows()
                || step.outputs_after.len() != self.edges.rows()
                || step.gates.len() != self.edges.len()
            {
                return Err(LocalLearningError::Layout);
            }
            if !step
                .outputs_before
                .iter()
                .chain(&step.outputs_after)
                .chain(&step.gates)
                .all(|value| value.is_finite())
            {
                return Err(LocalLearningError::NonFinite);
            }
        }
        for step in tape.steps() {
            for (edge, magnitude) in self.magnitudes.iter().enumerate() {
                let Some(weight) = magnitude else { continue };
                let gate = f64::from(step.gates[edge]);
                if gate <= 0.0 {
                    continue;
                }
                let pre = f64::from(step.outputs_before[self.edges.sources()[edge] as usize]);
                let post = f64::from(step.outputs_after[self.edges.targets()[edge] as usize]);
                let sensitivity = f64::from(self.edges.weight_sensitivities()[edge]);
                self.deltas[edge] += gate * post * (sensitivity * pre - weight * post);
            }
        }
        self.steps = self.steps.saturating_add(tape.len());
        Ok(())
    }

    /// Pool unnormalised local sums from disjoint recordings of the same
    /// frozen forward graph. A short sequence contributes only its actual
    /// steps. Normalize once in `apply`, after every recording has joined.
    /// Validation completes before any sum or count changes.
    pub fn merge(&mut self, other: Self) -> Result<(), LocalLearningError> {
        if self.rule != other.rule
            || self.magnitudes != other.magnitudes
            || self.edges != other.edges
        {
            return Err(LocalLearningError::Layout);
        }
        let steps = self.steps.checked_add(other.steps).ok_or(LocalLearningError::Layout)?;
        if self.deltas.iter().zip(&other.deltas).any(|(a, b)| !(a + b).is_finite()) {
            return Err(LocalLearningError::NonFinite);
        }
        for (sum, increment) in self.deltas.iter_mut().zip(other.deltas) {
            *sum += increment;
        }
        self.steps = steps;
        Ok(())
    }

    /// Adds the average local update to optimizer candidates. The caller
    /// applies the same magnitude bounds as for ordinary global updates.
    pub fn apply(&self, parameters: &mut ParameterBuffers) -> Result<(), LocalLearningError> {
        if parameters.synapse_ids() != self.edges.synapse_ids() {
            return Err(LocalLearningError::Layout);
        }
        if self.steps == 0 || self.rule.learning_rate == 0.0 {
            return Ok(());
        }
        let factor = f64::from(self.rule.learning_rate) / self.steps as f64;
        let weights: Vec<f32> = parameters
            .weights()
            .iter()
            .zip(&self.deltas)
            .map(|(&weight, &delta)| (f64::from(weight) + factor * delta) as f32)
            .collect();
        if weights.iter().any(|value| !value.is_finite()) {
            return Err(LocalLearningError::NonFinite);
        }
        parameters.weights_mut().copy_from_slice(&weights);
        Ok(())
    }
}
