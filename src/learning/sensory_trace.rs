//! Transient, local confirmation of a sensory change following a motor event.
//!
//! Each input retains its own original value. The three observations in
//! [`SensoryTransition`] may be shared across a receptive field. Their
//! coincidence cannot establish that the motor event caused the change.

/// Observations for the interval ending at the current sample.
///
/// The prediction must precede the observation. The change detector may
/// integrate other inputs and may have a different threshold from this input.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SensoryTransition {
    /// An internal copy of an executed motor event arrived.
    pub motor_copy: bool,
    /// The preceding sample predicted no sensory change.
    pub predicted_quiet: bool,
    /// The change detector fired at the current sample.
    pub sensory_change: bool,
}

impl SensoryTransition {
    /// A quiet prediction was followed by quiet in the absence of a motor copy.
    /// Only unchanged, marked inputs can use this evidence.
    pub fn is_confirmation(self) -> bool {
        self.predicted_quiet && !self.motor_copy && !self.sensory_change
    }

    /// The change detector fired despite a quiet prediction and no motor copy.
    pub fn is_surprise(self) -> bool {
        self.predicted_quiet && !self.motor_copy && self.sensory_change
    }
}

/// Short-lived memory for one input, independent of the input's representation.
///
/// A change coinciding with a motor copy marks the preceding raw value.
/// Two successive confirmations on an unchanged input stabilize the mark.
/// A later surprise at an unchanged input lets that original value through
/// until the input changes. Returning to the original value or changing
/// without a motor copy clears the mark. No weights or motor outputs are set.
///
/// Pass raw samples to [`advance`](Self::advance), including on quiet steps.
/// Keep the returned value on the projection that uses this trace.
///
/// ```
/// use nerva::learning::{SensoryTrace, SensoryTransition};
///
/// let mut trace = SensoryTrace::default();
/// let own = SensoryTransition { motor_copy: true, ..Default::default() };
/// let quiet = SensoryTransition { predicted_quiet: true, ..Default::default() };
/// let surprise = SensoryTransition { sensory_change: true, ..quiet };
/// assert_eq!(trace.advance(3, 7, own), 7);
/// assert_eq!(trace.advance(7, 7, quiet), 7);
/// assert_eq!(trace.advance(7, 7, quiet), 7);
/// // A different input changes while this one still reads 7.
/// assert_eq!(trace.advance(7, 7, surprise), 3);
/// assert_eq!(trace.advance(7, 9, quiet), 9);
/// assert_eq!(trace.parts(), None);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum SensoryTrace<T> {
    /// No pending effect.
    #[default]
    Empty,
    /// An observed change without subsequent confirmation.
    Marked(T),
    /// One confirmation in the current run.
    Once(T),
    /// Two confirmations. The current raw value still passes through.
    Confirmed(T),
    /// The stored value currently passes through.
    Active(T),
}

impl<T: Copy + Eq> SensoryTrace<T> {
    /// Restore a mark from its original value, confirmation count and activity.
    /// Rejects counts above two and activity without two confirmations.
    pub fn from_parts(origin: T, count: u8, active: bool) -> Option<Self> {
        match (count, active) {
            (0, false) => Some(Self::Marked(origin)),
            (1, false) => Some(Self::Once(origin)),
            (2, false) => Some(Self::Confirmed(origin)),
            (2, true) => Some(Self::Active(origin)),
            _ => None,
        }
    }

    /// Original value, confirmation count and activity for sparse storage.
    /// An empty trace can be omitted from the store.
    pub fn parts(&self) -> Option<(T, u8, bool)> {
        match *self {
            Self::Empty => None,
            Self::Marked(v) => Some((v, 0, false)),
            Self::Once(v) => Some((v, 1, false)),
            Self::Confirmed(v) => Some((v, 2, false)),
            Self::Active(v) => Some((v, 2, true)),
        }
    }

    /// Advance by one sensory interval and return the projected value.
    ///
    /// A local change takes precedence over confirmation or surprise, even
    /// when the change falls below the shared detector's threshold.
    pub fn advance(&mut self, previous: T, raw: T, signal: SensoryTransition) -> T {
        if raw != previous {
            let origin = self.parts().map_or(previous, |(v, _, _)| v);
            *self = if signal.motor_copy && origin != raw {
                Self::Marked(origin)
            } else {
                Self::Empty
            };
            return raw;
        }

        *self = match *self {
            Self::Marked(v) if signal.is_confirmation() => Self::Once(v),
            Self::Once(v) if signal.is_confirmation() => Self::Confirmed(v),
            Self::Once(v) => Self::Marked(v),
            Self::Confirmed(v) if signal.is_surprise() => Self::Active(v),
            other => other,
        };
        match *self {
            Self::Active(v) => v,
            _ => raw,
        }
    }
}
