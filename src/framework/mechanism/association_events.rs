use super::{AssociativeInput, Effects, KeyValueRow, Mechanism, MemoryError, memory::validate_row};
use std::{error::Error, fmt, num::NonZeroUsize, rc::Rc};

/// Runtime input for staging a write across two calls or reading without a write.
#[derive(Clone, Debug)]
pub enum AssociationEvent {
    Key(Vec<f32>),
    Value(Vec<f32>),
    Query(Vec<f32>),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssociationEventError {
    MissingKey,
    PendingKey,
    InvalidRow(MemoryError),
}

impl fmt::Display for AssociationEventError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingKey => formatter.write_str("association value requires a staged key"),
            Self::PendingKey => {
                formatter.write_str("the staged association key still needs a value")
            }
            Self::InvalidRow(error) => error.fmt(formatter),
        }
    }
}

impl Error for AssociationEventError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidRow(error) => Some(error),
            _ => None,
        }
    }
}

impl From<MemoryError> for AssociationEventError {
    fn from(error: MemoryError) -> Self {
        Self::InvalidRow(error)
    }
}

/// Convert explicit key, value and query events into typed associative-memory
/// inputs. A query leaves any pending key untouched. Only a value with a
/// pending key emits a write. The event variant is a discrete control input.
pub struct AssociationEvents {
    key_width: NonZeroUsize,
    value_width: NonZeroUsize,
}

impl AssociationEvents {
    pub fn new(key_width: NonZeroUsize, value_width: NonZeroUsize) -> Self {
        Self {
            key_width,
            value_width,
        }
    }
}

impl Mechanism for AssociationEvents {
    type Input = AssociationEvent;
    type Output = AssociativeInput;
    type State = Option<Rc<[f32]>>;
    type Error = AssociationEventError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(None)
    }

    fn transition(
        &self,
        event: &AssociationEvent,
        pending: &Self::State,
    ) -> Result<(AssociativeInput, Self::State), Self::Error> {
        match event {
            AssociationEvent::Key(key) => {
                if pending.is_some() {
                    return Err(AssociationEventError::PendingKey);
                }
                validate_row(key, self.key_width.get())?;
                Ok((
                    AssociativeInput {
                        query: vec![0.0; self.key_width.get()],
                        write: None,
                    },
                    Some(Rc::from(key.as_slice())),
                ))
            }
            AssociationEvent::Value(value) => {
                let key = pending.as_ref().ok_or(AssociationEventError::MissingKey)?;
                validate_row(value, self.value_width.get())?;
                Ok((
                    AssociativeInput {
                        query: vec![0.0; self.key_width.get()],
                        write: Some(KeyValueRow {
                            key: key.to_vec(),
                            value: value.clone(),
                        }),
                    },
                    None,
                ))
            }
            AssociationEvent::Query(query) => {
                validate_row(query, self.key_width.get())?;
                Ok((
                    AssociativeInput {
                        query: query.clone(),
                        write: None,
                    },
                    pending.clone(),
                ))
            }
        }
    }
}
