//! Optional shared evidence for a group of context contacts.

/// A bounded local coincidence counter, independent of the fast gates.
///
/// A host can place one counter on an afferent shared by several
/// [context contacts](super::ContextContact) and require a minimum score
/// during recall. Update once per observed event, only when this input
/// is present. The host chooses how to wire the afferent and which
/// threshold to test. No normalization or reward signal is needed.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize))]
#[cfg_attr(feature = "checkpoint", serde(transparent))]
pub struct ContextSupport(u8);

impl ContextSupport {
    /// Add two for coincidence, subtract one for mismatch, stay in 0..=31.
    pub fn observe(&mut self, coincident: bool) {
        self.0 = if coincident {
            (self.0 + 2).min(31)
        } else {
            self.0.saturating_sub(1)
        };
    }

    /// Current support. Reading it does not change the counter.
    pub const fn score(self) -> u8 {
        self.0
    }
}

#[cfg(feature = "checkpoint")]
impl<'de> serde::Deserialize<'de> for ContextSupport {
    fn deserialize<D: serde::Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        use serde::de::{Error, Unexpected};
        let score = u8::deserialize(input)?;
        if score <= 31 {
            Ok(Self(score))
        } else {
            Err(D::Error::invalid_value(
                Unexpected::Unsigned(score.into()),
                &"support in 0..=31",
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn all_local_steps_match_the_bounded_counter() {
        assert_eq!(size_of::<ContextSupport>(), 1);
        assert_eq!(ContextSupport::default().score(), 0);
        for s in 0..=31 {
            for hit in [true, false] {
                let mut counter = ContextSupport(s);
                counter.observe(hit);
                let delta = if hit { 2 } else { -1 };
                assert_eq!(
                    i32::from(counter.score()),
                    (i32::from(s) + delta).clamp(0, 31)
                );
            }
        }
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn invalid_scores_cannot_enter_through_checkpoint() {
        use serde::Deserialize;
        use serde::de::value::{Error, U8Deserializer};
        for s in 0..=u8::MAX {
            let restored = ContextSupport::deserialize(U8Deserializer::<Error>::new(s));
            assert_eq!(restored.ok(), (s <= 31).then_some(ContextSupport(s)));
        }
    }
}
