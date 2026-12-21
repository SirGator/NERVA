//! Stable parameter identities and projected updates for composed plans.

use super::{AdamW, GradientError, OptimizerError, Sgd, optimizer::AdamMoments};
use crate::framework::mechanism::RegisteredPlanGradients;
use std::{collections::BTreeMap, error::Error, fmt, ops::RangeInclusive};

mod factory;
pub use factory::{MaterializedPlan, PlanBuildError, PlanFactories, SlotParameters};

mod checkpoint;
pub use checkpoint::{PlanCheckpointError, PlanTrainingCheckpoint, RestoredPlanTraining};

/// One scalar gradient and the value used by its recorded forward call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct NamedGradient {
    pub value: f32,
    pub derivative: f32,
}

/// Parameter contributions returned by one registered pullback. Keys are
/// local to its mechanism slot, and each name occurs at most once per call.
pub type NamedGradients = BTreeMap<String, NamedGradient>;

type GradientTotals<'a> = BTreeMap<(&'a str, &'a str), f64>;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Parameter {
    value: f32,
    lower: f32,
    upper: f32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ParameterIdentity {
    slot: String,
    name: String,
}

/// Parameter values keyed by registered mechanism name and local parameter
/// name. A new snapshot is returned only after every update succeeds.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct PlanParameters {
    slots: BTreeMap<String, BTreeMap<String, Parameter>>,
    aliases: BTreeMap<String, BTreeMap<String, ParameterIdentity>>,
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
    UpdateCountOverflow {
        slot: String,
        parameter: String,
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
            Self::UpdateCountOverflow { slot, parameter } => {
                write!(
                    formatter,
                    "optimizer update count overflow for {slot}.{parameter}"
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
        self.ensure_available(&slot, &parameter)?;
        self.slots.entry(slot).or_default().insert(
            parameter,
            Parameter {
                value,
                lower,
                upper,
            },
        );
        Ok(())
    }

    /// Bind a local name to an existing parameter, sharing its value, bounds
    /// and optimizer history. Binding through another alias is flattened.
    pub fn bind(
        &mut self,
        slot: impl Into<String>,
        parameter: impl Into<String>,
        target_slot: &str,
        target_parameter: &str,
    ) -> Result<(), PlanParameterError> {
        let slot = slot.into();
        let parameter = parameter.into();
        if slot.trim().is_empty() || parameter.trim().is_empty() {
            return Err(PlanParameterError::EmptyName);
        }
        self.ensure_available(&slot, &parameter)?;
        let (target_slot, target_parameter) = self
            .canonical_name(target_slot, target_parameter)
            .ok_or_else(|| PlanParameterError::Unknown {
                slot: target_slot.to_owned(),
                parameter: target_parameter.to_owned(),
            })?;
        let target = ParameterIdentity {
            slot: target_slot.to_owned(),
            name: target_parameter.to_owned(),
        };
        self.aliases
            .entry(slot)
            .or_default()
            .insert(parameter, target);
        Ok(())
    }

    /// Resolve a parameter to the identity used by the optimizer.
    pub fn canonical_name(&self, slot: &str, parameter: &str) -> Option<(&str, &str)> {
        self.parameter(slot, parameter)
            .map(|(slot, name, _)| (slot, name))
    }

    pub fn value(&self, slot: &str, parameter: &str) -> Option<f32> {
        self.parameter(slot, parameter)
            .map(|(_, _, parameter)| parameter.value)
    }

    fn ensure_available(&self, slot: &str, parameter: &str) -> Result<(), PlanParameterError> {
        if self.parameter(slot, parameter).is_some() {
            return Err(PlanParameterError::Duplicate {
                slot: slot.to_owned(),
                parameter: parameter.to_owned(),
            });
        }
        Ok(())
    }

    fn canonical_parameter(&self, slot: &str, parameter: &str) -> Option<(&str, &str, &Parameter)> {
        let (slot, entries) = self.slots.get_key_value(slot)?;
        let (name, value) = entries.get_key_value(parameter)?;
        Some((slot, name, value))
    }

    fn parameter(&self, slot: &str, parameter: &str) -> Option<(&str, &str, &Parameter)> {
        if let Some(target) = self.aliases.get(slot).and_then(|row| row.get(parameter)) {
            self.canonical_parameter(&target.slot, &target.name)
        } else {
            self.canonical_parameter(slot, parameter)
        }
    }

    fn accumulate(
        &self,
        batch: &[RegisteredPlanGradients],
    ) -> Result<GradientTotals<'_>, PlanParameterError> {
        let mut totals: GradientTotals<'_> = BTreeMap::new();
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
                    let (slot, parameter_name, parameter) = self
                        .parameter(&call.name, name)
                        .ok_or_else(|| PlanParameterError::Unknown {
                            slot: call.name.clone(),
                            parameter: name.clone(),
                        })?;
                    if parameter.value != gradient.value {
                        return Err(PlanParameterError::Stale {
                            slot: call.name.clone(),
                            parameter: name.clone(),
                            expected: parameter.value,
                            recorded: gradient.value,
                        });
                    }
                    *totals.entry((slot, parameter_name)).or_default() +=
                        f64::from(gradient.derivative);
                }
            }
        }

        Ok(totals)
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
        let totals = parameters.accumulate(batch)?;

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

#[derive(Clone, Copy, Debug, PartialEq)]
struct NamedMoments {
    moments: AdamMoments,
    last_value: f32,
}

/// AdamW with optimizer history keyed by named plan parameters.
#[derive(Clone, Debug)]
pub struct PlanAdamW {
    kernel: AdamW,
    history: BTreeMap<String, BTreeMap<String, NamedMoments>>,
}

impl PlanAdamW {
    pub fn new(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
    ) -> Result<Self, OptimizerError> {
        Ok(Self {
            kernel: AdamW::new(learning_rate, beta1, beta2, epsilon, weight_decay)?,
            history: BTreeMap::new(),
        })
    }

    /// Look up the update count using the canonical parameter identity.
    pub fn parameter_updates(&self, slot: &str, parameter: &str) -> u64 {
        self.history
            .get(slot)
            .and_then(|row| row.get(parameter))
            .map_or(0, |row| row.moments.count)
    }

    /// Apply one update per active parameter. Inactive parameters retain
    /// history without decay or count advancement. A changed value supplied
    /// externally starts fresh history when next updated.
    pub fn update_plan_parameters(
        &mut self,
        parameters: &PlanParameters,
        batch: &[RegisteredPlanGradients],
    ) -> Result<PlanParameters, PlanParameterError> {
        let totals = parameters.accumulate(batch)?;
        let mut updated = parameters.clone();
        let mut pending = Vec::with_capacity(totals.len());
        for ((slot, name), total) in totals {
            let gradient = total as f32;
            if !gradient.is_finite() {
                return Err(PlanParameterError::Optimizer(
                    GradientError::NonFinite.into(),
                ));
            }
            let parameter = updated
                .slots
                .get_mut(slot)
                .and_then(|row| row.get_mut(name))
                .expect("all contribution identities were validated");
            let mut moments = self
                .history
                .get(slot)
                .and_then(|row| row.get(name))
                .filter(|record| record.last_value == parameter.value)
                .map_or_else(AdamMoments::default, |record| record.moments);
            moments.count = moments.count.checked_add(1).ok_or_else(|| {
                PlanParameterError::UpdateCountOverflow {
                    slot: slot.to_owned(),
                    parameter: name.to_owned(),
                }
            })?;
            let (value, moments) = self
                .kernel
                .scalar_update(parameter.value, gradient, moments);
            for (field, value) in [
                ("plan parameter", value),
                ("first moment", moments.first),
                ("second moment", moments.second),
            ] {
                if !value.is_finite() {
                    return Err(PlanParameterError::Optimizer(
                        OptimizerError::NonFiniteParameter { field, value },
                    ));
                }
            }
            parameter.value = value.clamp(parameter.lower, parameter.upper);
            pending.push((
                slot,
                name,
                NamedMoments {
                    moments,
                    last_value: parameter.value,
                },
            ));
        }

        for (slot, name, record) in pending {
            self.history
                .entry(slot.to_owned())
                .or_default()
                .insert(name.to_owned(), record);
        }
        Ok(updated)
    }
}
