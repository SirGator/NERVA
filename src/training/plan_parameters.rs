//! Stable parameter identities and projected updates for composed plans.

use super::{OptimizerError, Sgd};
use crate::framework::mechanism::RegisteredPlanGradients;
use std::{collections::BTreeMap, error::Error, fmt, ops::RangeInclusive};

/// One scalar gradient and the value used by its recorded forward call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NamedGradient {
    pub value: f32,
    pub derivative: f32,
}

/// Parameter contributions returned by one registered pullback. Keys are
/// local to its mechanism slot, and each name occurs at most once per call.
pub type NamedGradients = BTreeMap<String, NamedGradient>;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Parameter {
    value: f32,
    lower: f32,
    upper: f32,
}

/// Parameter values keyed by registered mechanism name and local parameter
/// name. A new snapshot is returned only after every update succeeds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanParameters {
    slots: BTreeMap<String, BTreeMap<String, Parameter>>,
}

#[derive(Debug)]
pub enum PlanParameterError {
    EmptyName,
    Duplicate {
        slot: String,
        parameter: String,
    },
    InvalidValue {
        slot: String,
        parameter: String,
    },
    Unknown {
        slot: String,
        parameter: String,
    },
    Stale {
        slot: String,
        parameter: String,
        expected: f32,
        recorded: f32,
    },
    InvalidContribution {
        event: usize,
        slot: String,
    },
    Optimizer(OptimizerError),
}

impl fmt::Display for PlanParameterError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyName => formatter.write_str("parameter and slot names must be nonempty"),
            Self::Duplicate { slot, parameter } => {
                write!(formatter, "duplicate parameter {slot}.{parameter}")
            }
            Self::InvalidValue { slot, parameter } => {
                write!(formatter, "invalid value or bounds for {slot}.{parameter}")
            }
            Self::Unknown { slot, parameter } => {
                write!(formatter, "unknown parameter {slot}.{parameter}")
            }
            Self::Stale {
                slot,
                parameter,
                expected,
                recorded,
            } => {
                write!(
                    formatter,
                    "{slot}.{parameter} is {expected}, but the recorded value was {recorded}"
                )
            }
            Self::InvalidContribution { event, slot } => {
                write!(
                    formatter,
                    "event {event} for {slot} did not return named parameter gradients"
                )
            }
            Self::Optimizer(error) => error.fmt(formatter),
        }
    }
}

impl Error for PlanParameterError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Optimizer(error) => Some(error),
            _ => None,
        }
    }
}

impl PlanParameters {
    pub fn register(
        &mut self,
        slot: impl Into<String>,
        parameter: impl Into<String>,
        value: f32,
        bounds: RangeInclusive<f32>,
    ) -> Result<(), PlanParameterError> {
        let slot = slot.into();
        let parameter = parameter.into();
        if slot.trim().is_empty() || parameter.trim().is_empty() {
            return Err(PlanParameterError::EmptyName);
        }
        let (&lower, &upper) = (bounds.start(), bounds.end());
        if !lower.is_finite() || !upper.is_finite() || !bounds.contains(&value) {
            return Err(PlanParameterError::InvalidValue { slot, parameter });
        }
        let entries = self.slots.entry(slot.clone()).or_default();
        match entries.entry(parameter) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(Parameter {
                    value,
                    lower,
                    upper,
                });
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(entry) => {
                Err(PlanParameterError::Duplicate {
                    slot,
                    parameter: entry.key().clone(),
                })
            }
        }
    }

    pub fn value(&self, slot: &str, parameter: &str) -> Option<f32> {
        Some(self.slots.get(slot)?.get(parameter)?.value)
    }
}

impl Sgd {
    /// Sum per-call contributions for each parameter across this batch of
    /// traces. A caller can scale output seeds to train on a mean loss.
    /// Parameters absent from all executed paths keep their values.
    pub fn update_plan_parameters(
        self,
        parameters: &PlanParameters,
        batch: &[RegisteredPlanGradients],
    ) -> Result<PlanParameters, PlanParameterError> {
        let mut totals: BTreeMap<(&str, &str), f64> = BTreeMap::new();
        for gradients in batch {
            for call in &gradients.parameters {
                let contributions =
                    call.gradient
                        .downcast_ref::<NamedGradients>()
                        .ok_or_else(|| PlanParameterError::InvalidContribution {
                            event: call.event,
                            slot: call.name.clone(),
                        })?;
                for (name, gradient) in contributions {
                    let parameter = parameters.value(&call.name, name).ok_or_else(|| {
                        PlanParameterError::Unknown {
                            slot: call.name.clone(),
                            parameter: name.clone(),
                        }
                    })?;
                    if parameter != gradient.value {
                        return Err(PlanParameterError::Stale {
                            slot: call.name.clone(),
                            parameter: name.clone(),
                            expected: parameter,
                            recorded: gradient.value,
                        });
                    }
                    *totals.entry((&call.name, name)).or_default() +=
                        f64::from(gradient.derivative);
                }
            }
        }

        let mut updated = parameters.clone();
        for ((slot, name), total) in totals {
            let parameter = updated
                .slots
                .get_mut(slot)
                .and_then(|row| row.get_mut(name))
                .expect("all contribution identities were validated");
            parameter.value = self
                .step_projected(
                    "plan parameter",
                    parameter.value,
                    total as f32,
                    parameter.lower,
                    parameter.upper,
                )
                .map_err(PlanParameterError::Optimizer)?;
        }
        Ok(updated)
    }
}
