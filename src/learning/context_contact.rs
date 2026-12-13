//! Local metaplasticity for a single context and target.

/// A one-byte gate whose sensitivity to a mismatch depends on its history.
///
/// Two matching observations open the gate. A third protects it against
/// one mismatch. A subsequent match restores protection, while a second
/// mismatch closes the gate. Observations without the context are ignored.
///
/// The caller supplies both local signals and chooses which contexts to
/// connect. During recall, read [`active`](Self::active) without updating.
///
/// ```
/// use nerva::learning::ContextContact;
///
/// let mut gate = ContextContact::default();
/// for _ in 0..3 {
///     gate.update(true, true);
/// }
/// gate.update(true, false);
/// assert!(gate.active());
/// gate.update(true, false);
/// assert!(!gate.active());
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum ContextContact {
    /// No evidence retained.
    #[default]
    Empty,
    /// One match, still closed.
    Tentative,
    /// Two matches, open until a mismatch or further confirmation.
    Open,
    /// Open with one mismatch tolerated.
    Protected,
    /// Still open after consuming protection.
    Disputed,
}

impl ContextContact {
    /// Observe context presence and target coincidence. Returns whether
    /// the internal state changed, even if the gate remained active.
    pub fn update(&mut self, present: bool, coincident: bool) -> bool {
        if !present {
            return false;
        }
        let next = match (*self, coincident) {
            (Self::Empty, true) => Self::Tentative,
            (Self::Tentative, true) => Self::Open,
            (Self::Open | Self::Protected | Self::Disputed, true) => Self::Protected,
            (Self::Protected, false) => Self::Disputed,
            (_, false) => Self::Empty,
        };
        let changed = next != *self;
        *self = next;
        changed
    }

    /// Whether this contact passes activity during recall.
    pub const fn active(self) -> bool {
        matches!(self, Self::Open | Self::Protected | Self::Disputed)
    }
}

#[cfg(test)]
mod tests {
    use super::ContextContact::{self, *};

    #[test]
    fn all_local_transitions_and_activity() {
        assert_eq!(size_of::<ContextContact>(), 1);
        assert_eq!(ContextContact::default(), Empty);
        for (start, active, mismatch, matched) in [
            (Empty, false, Empty, Tentative),
            (Tentative, false, Empty, Open),
            (Open, true, Empty, Protected),
            (Protected, true, Disputed, Protected),
            (Disputed, true, Empty, Protected),
        ] {
            assert_eq!(start.active(), active);
            for (present, coincident, expected) in [
                (false, false, start),
                (false, true, start),
                (true, false, mismatch),
                (true, true, matched),
            ] {
                let mut gate = start;
                assert_eq!(gate.update(present, coincident), start != expected);
                assert_eq!(gate, expected);
            }
        }
    }

    #[test]
    fn protection_can_recover_and_then_be_revoked() {
        let mut gate = Empty;
        for matched in [true, true, true, false, true, false] {
            gate.update(true, matched);
        }
        assert_eq!(gate, Disputed);
        gate.update(false, true);
        gate.update(true, false);
        assert_eq!(gate, Empty);
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn checkpoint_preserves_each_state_and_rejects_unknown_indices() {
        use serde::Deserialize;
        use serde::de::value::{Error, U32Deserializer};

        let restore = |index| ContextContact::deserialize(U32Deserializer::<Error>::new(index));
        for (index, state) in [Empty, Tentative, Open, Protected, Disputed]
            .into_iter()
            .enumerate()
        {
            assert_eq!(restore(index as u32).unwrap(), state);
        }
        assert!(restore(5).is_err());
    }
}
