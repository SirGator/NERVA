use super::{AdamMoments, NamedMoments, PlanAdamW, PlanParameterError, PlanParameters};
use crate::{framework::mechanism::PlanDocument, training::OptimizerError};
use std::{collections::btree_map::Entry, error::Error, fmt};

/// Versioned snapshot of a training position for a declarative plan.
/// Registered implementations and session activations are supplied separately.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(transparent)
)]
pub struct PlanTrainingCheckpoint(VersionedCheckpoint);

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "version", content = "training", deny_unknown_fields)
)]
enum VersionedCheckpoint {
    #[cfg_attr(feature = "checkpoint", serde(rename = "1"))]
    V1(Snapshot),
    #[cfg_attr(feature = "checkpoint", serde(rename = "2"))]
    V2(SharedSnapshot),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct Snapshot {
    plan: PlanDocument,
    completed_batches: u64,
    parameters: Vec<ParameterRecord>,
    adamw: Option<AdamRecord>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct SharedSnapshot {
    snapshot: Snapshot,
    aliases: Vec<AliasRecord>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct AliasRecord {
    slot: String,
    name: String,
    target_slot: String,
    target_name: String,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct ParameterRecord {
    slot: String,
    name: String,
    value: f32,
    lower: f32,
    upper: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct AdamRecord {
    learning_rate: f32,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    weight_decay: f32,
    history: Vec<MomentRecord>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
struct MomentRecord {
    slot: String,
    name: String,
    first: f32,
    second: f32,
    updates: u64,
}

pub struct RestoredPlanTraining {
    pub plan: PlanDocument,
    pub completed_batches: u64,
    pub parameters: PlanParameters,
    pub adamw: Option<PlanAdamW>,
}

#[derive(Debug)]
pub enum PlanCheckpointError {
    Parameter(PlanParameterError),
    Optimizer(OptimizerError),
    UnknownMoment { slot: String, name: String },
    DuplicateMoment { slot: String, name: String },
    InvalidMoment { slot: String, name: String },
}

impl fmt::Display for PlanCheckpointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Parameter(error) => error.fmt(formatter),
            Self::Optimizer(error) => error.fmt(formatter),
            Self::UnknownMoment { slot, name } => {
                write!(formatter, "unknown moment identity {slot}.{name}")
            }
            Self::DuplicateMoment { slot, name } => {
                write!(formatter, "duplicate moments for {slot}.{name}")
            }
            Self::InvalidMoment { slot, name } => {
                write!(formatter, "invalid moments for {slot}.{name}")
            }
        }
    }
}

impl Error for PlanCheckpointError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Parameter(error) => Some(error),
            Self::Optimizer(error) => Some(error),
            _ => None,
        }
    }
}

impl PlanTrainingCheckpoint {
    /// Capture at a batch boundary. Histories for absent or externally
    /// replaced parameters are excluded from the snapshot.
    pub fn capture(
        plan: PlanDocument,
        completed_batches: u64,
        parameters: &PlanParameters,
        adamw: Option<&PlanAdamW>,
    ) -> Self {
        let mut history = Vec::new();
        let mut parameter_records = Vec::new();
        for (slot, row) in &parameters.slots {
            for (name, parameter) in row {
                parameter_records.push(ParameterRecord {
                    slot: slot.clone(),
                    name: name.clone(),
                    value: parameter.value,
                    lower: parameter.lower,
                    upper: parameter.upper,
                });
                let moment = adamw
                    .and_then(|optimizer| optimizer.history.get(slot))
                    .and_then(|row| row.get(name))
                    .filter(|moment| moment.last_value == parameter.value);
                if let Some(moment) = moment {
                    history.push(MomentRecord {
                        slot: slot.clone(),
                        name: name.clone(),
                        first: moment.moments.first,
                        second: moment.moments.second,
                        updates: moment.moments.count,
                    });
                }
            }
        }
        let adamw = adamw.map(|optimizer| AdamRecord {
            learning_rate: optimizer.kernel.learning_rate,
            beta1: optimizer.kernel.beta1,
            beta2: optimizer.kernel.beta2,
            epsilon: optimizer.kernel.epsilon,
            weight_decay: optimizer.kernel.weight_decay,
            history,
        });

        let snapshot = Snapshot {
            plan,
            completed_batches,
            parameters: parameter_records,
            adamw,
        };
        if parameters.aliases.is_empty() {
            return Self(VersionedCheckpoint::V1(snapshot));
        }
        let aliases = parameters
            .aliases
            .iter()
            .flat_map(|(slot, row)| {
                row.iter().map(|(name, target)| AliasRecord {
                    slot: slot.clone(),
                    name: name.clone(),
                    target_slot: target.slot.clone(),
                    target_name: target.name.clone(),
                })
            })
            .collect();
        Self(VersionedCheckpoint::V2(SharedSnapshot {
            snapshot,
            aliases,
        }))
    }

    /// Validate saved values and optimizer state before returning live
    /// objects. Compile the returned plan against the local registry.
    pub fn restore(self) -> Result<RestoredPlanTraining, PlanCheckpointError> {
        let (snapshot, aliases) = match self.0 {
            VersionedCheckpoint::V1(snapshot) => (snapshot, Vec::new()),
            VersionedCheckpoint::V2(shared) => (shared.snapshot, shared.aliases),
        };
        let mut parameters = PlanParameters::default();
        for record in snapshot.parameters {
            parameters
                .register(
                    record.slot,
                    record.name,
                    record.value,
                    record.lower..=record.upper,
                )
                .map_err(PlanCheckpointError::Parameter)?;
        }
        for alias in aliases {
            if parameters
                .canonical_parameter(&alias.target_slot, &alias.target_name)
                .is_none()
            {
                return Err(PlanCheckpointError::Parameter(
                    PlanParameterError::Unknown {
                        slot: alias.target_slot,
                        parameter: alias.target_name,
                    },
                ));
            }
            parameters
                .bind(
                    alias.slot,
                    alias.name,
                    &alias.target_slot,
                    &alias.target_name,
                )
                .map_err(PlanCheckpointError::Parameter)?;
        }
        let adamw = snapshot
            .adamw
            .map(|saved| saved.restore(&parameters))
            .transpose()?;
        Ok(RestoredPlanTraining {
            plan: snapshot.plan,
            completed_batches: snapshot.completed_batches,
            parameters,
            adamw,
        })
    }
}

impl AdamRecord {
    fn restore(self, parameters: &PlanParameters) -> Result<PlanAdamW, PlanCheckpointError> {
        let mut optimizer = PlanAdamW::new(
            self.learning_rate,
            self.beta1,
            self.beta2,
            self.epsilon,
            self.weight_decay,
        )
        .map_err(PlanCheckpointError::Optimizer)?;
        for record in self.history {
            let MomentRecord {
                slot,
                name,
                first,
                second,
                updates,
            } = record;
            let Some((_, _, parameter)) = parameters.canonical_parameter(&slot, &name) else {
                return Err(PlanCheckpointError::UnknownMoment { slot, name });
            };
            if !first.is_finite() || !second.is_finite() || second < 0.0 || updates == 0 {
                return Err(PlanCheckpointError::InvalidMoment { slot, name });
            }
            match optimizer
                .history
                .entry(slot.clone())
                .or_default()
                .entry(name)
            {
                Entry::Vacant(entry) => {
                    entry.insert(NamedMoments {
                        moments: AdamMoments {
                            first,
                            second,
                            count: updates,
                        },
                        last_value: parameter.value,
                    });
                }
                Entry::Occupied(entry) => {
                    return Err(PlanCheckpointError::DuplicateMoment {
                        slot,
                        name: entry.key().clone(),
                    });
                }
            }
        }
        Ok(optimizer)
    }
}
