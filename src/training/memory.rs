//! Projected updates for shared retentions of differentiable memories.

use super::{GradientError, OptimizerError, Sgd};
use crate::framework::mechanism::{
    AssociativeGradients, LinearAssociativeMemory, MemoryError, MultiScaleGradients,
    MultiScaleMemory,
};
use std::{error::Error, fmt};

#[derive(Debug)]
pub enum MemoryTrainingError {
    Optimizer(OptimizerError),
    Configuration(MemoryError),
}

impl fmt::Display for MemoryTrainingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Optimizer(error) => error.fmt(formatter),
            Self::Configuration(error) => error.fmt(formatter),
        }
    }
}

impl Error for MemoryTrainingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Optimizer(error) => Some(error),
            Self::Configuration(error) => Some(error),
        }
    }
}

impl From<OptimizerError> for MemoryTrainingError {
    fn from(error: OptimizerError) -> Self {
        Self::Optimizer(error)
    }
}

impl Sgd {
    /// Sum all per-step contributions to each shared retention and apply
    /// one projected SGD update. Choose sum or mean loss in the tape seeds.
    /// The caller can install the returned configuration for the next run.
    pub fn update_multi_scale_memory(
        self,
        memory: &MultiScaleMemory,
        gradients: &[MultiScaleGradients],
    ) -> Result<MultiScaleMemory, MemoryTrainingError> {
        let retentions = memory.retentions();
        let mut totals = vec![0.0; retentions.len()];
        for gradient in gradients {
            if gradient.retentions.len() != totals.len() {
                return Err(OptimizerError::ValueShape {
                    expected: totals.len(),
                    found: gradient.retentions.len(),
                }
                .into());
            }
            for (total, &contribution) in totals.iter_mut().zip(&gradient.retentions) {
                *total += f64::from(contribution);
            }
        }
        let updated = retentions
            .iter()
            .zip(totals)
            .map(|(&value, total)| self.step_retention(value, retention_gradient(total)?))
            .collect::<Result<Vec<_>, _>>()?;
        MultiScaleMemory::new(memory.width(), updated).map_err(MemoryTrainingError::Configuration)
    }

    /// A read-only associative step contributes no retention gradient.
    pub fn update_associative_memory(
        self,
        memory: &LinearAssociativeMemory,
        gradients: &[AssociativeGradients],
    ) -> Result<LinearAssociativeMemory, MemoryTrainingError> {
        let total = gradients
            .iter()
            .filter_map(|step| step.write.as_ref())
            .map(|write| f64::from(write.retention))
            .sum();
        let updated = self.step_retention(memory.retention(), retention_gradient(total)?)?;
        LinearAssociativeMemory::new(memory.key_width(), memory.value_width(), updated)
            .map(|next| next.with_write_rule(memory.write_rule()))
            .map_err(MemoryTrainingError::Configuration)
    }
}

fn retention_gradient(total: f64) -> Result<f32, OptimizerError> {
    let gradient = total as f32;
    if gradient.is_finite() {
        Ok(gradient)
    } else {
        Err(GradientError::NonFinite.into())
    }
}
