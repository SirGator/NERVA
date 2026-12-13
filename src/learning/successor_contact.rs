//! Local confirmation of a directed event pair.

/// One byte of evidence for a single source and target.
///
/// The caller supplies both observations. Two coincidences confirm this
/// contact permanently, even if other observations occurred between them.
/// Supply source activity from the preceding observation and target
/// activity from the current one. During recall, omit `update`.
///
/// ```
/// use nerva::learning::SuccessorContact;
///
/// let mut pair = SuccessorContact::default();
/// assert!(pair.update(true, true));
/// assert!(!pair.update(true, false));
/// assert!(!pair.confirmed());
/// assert!(pair.update(true, true));
/// assert!(pair.confirmed());
/// assert!(!pair.update(true, true));
/// assert_eq!(pair.count(), 2);
/// ```
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(transparent)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize))]
#[cfg_attr(feature = "checkpoint", serde(transparent))]
pub struct SuccessorContact(u8);

impl SuccessorContact {
    /// Record one pair and return whether the count increased.
    pub fn update(&mut self, previous: bool, current: bool) -> bool {
        if previous && current && !self.confirmed() {
            self.0 += 1;
            true
        } else {
            false
        }
    }

    /// Whether this contact has reached two coincidences.
    pub const fn confirmed(self) -> bool {
        self.0 == 2
    }

    /// Number of coincidences, capped at two.
    pub const fn count(self) -> u8 {
        self.0
    }
}

#[cfg(feature = "checkpoint")]
impl<'de> serde::Deserialize<'de> for SuccessorContact {
    fn deserialize<D: serde::Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        match u8::deserialize(input)? {
            count @ 0..=2 => Ok(Self(count)),
            other => Err(serde::de::Error::invalid_value(
                serde::de::Unexpected::Unsigned(other.into()),
                &"a successor contact count from 0 to 2",
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::SuccessorContact;

    #[test]
    fn one_byte_and_zero_initial_evidence() {
        assert_eq!(size_of::<SuccessorContact>(), 1);
        assert_eq!(SuccessorContact::default().count(), 0);
    }

    #[test]
    fn all_local_transitions_report_exactly_the_increments() {
        for count in 0..=2 {
            for previous in [false, true] {
                for current in [false, true] {
                    let mut contact = SuccessorContact(count);
                    let expected = (count + u8::from(previous && current)).min(2);
                    assert_eq!(contact.update(previous, current), expected != count);
                    assert_eq!(contact.count(), expected);
                    assert_eq!(contact.confirmed(), expected == 2);
                }
            }
        }
    }

    #[test]
    fn interrupted_evidence_is_local_to_each_contact() {
        let mut contacts = [SuccessorContact::default(); 2];
        assert!(contacts[0].update(true, true));
        assert!(contacts[1].update(true, true));
        assert!(!contacts[0].update(true, false));
        assert!(!contacts[0].confirmed());
        assert!(contacts[0].update(true, true));
        assert!(contacts[0].confirmed());
        assert!(!contacts[1].confirmed());
    }

    #[cfg(feature = "checkpoint")]
    #[test]
    fn checkpoint_accepts_only_valid_counts() {
        use serde::Deserialize;
        use serde::de::value::{Error, U8Deserializer};

        for count in 0..=u8::MAX {
            let input = U8Deserializer::<Error>::new(count);
            let saved = SuccessorContact::deserialize(input);
            if count <= 2 {
                assert_eq!(saved.unwrap().count(), count);
            } else {
                assert!(saved.is_err());
            }
        }
    }
}
