//! Local coincidence gates shared across sites of a one-dimensional array.

use super::ContextContact;

/// Four local contacts for one context or cue.
///
/// Each side has separate contacts for active and inactive neighbors. Only
/// an active center supplies evidence. The caller chooses which cells share
/// the contacts, the observation order, and the source of coincidence.
/// No position, segment length, or direction of the desired output enters
/// the update. A detector can have zero, one, or two active projections.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct AdjacentContacts([[ContextContact; 2]; 2]);

impl AdjacentContacts {
    /// Observe one center and its neighbors in [left, right] order.
    pub fn observe(&mut self, center: bool, neighbors: [bool; 2], coincident: bool) {
        for (pair, neighbor) in self.0.iter_mut().zip(neighbors) {
            pair[usize::from(neighbor)].update(center, coincident);
        }
    }

    /// The two gates per side, indexed first by side, then neighbor activity.
    pub fn gates(&self) -> [[bool; 2]; 2] {
        self.0.map(|pair| pair.map(ContextContact::active))
    }

    /// Independent, non-mutating projections in [left, right] order.
    pub fn project(&self, center: bool, neighbors: [bool; 2]) -> [bool; 2] {
        std::array::from_fn(|i| center && self.0[i][usize::from(neighbors[i])].active())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_observed_states_change_and_duplicate_outputs_survive() {
        for neighbors in [[false, false], [false, true], [true, false], [true, true]] {
            let mut cells = AdjacentContacts::default();
            for _ in 0..2 {
                cells.observe(true, neighbors, true);
            }
            let saved = cells;
            cells.observe(false, neighbors, false);
            assert_eq!(saved, cells);
            assert_eq!(cells.project(false, neighbors), [false; 2]);
            assert_eq!(cells.project(true, neighbors), [true; 2]);
            assert_eq!(
                cells.project(true, [!neighbors[0], neighbors[1]]),
                [false, true]
            );
            assert_eq!(
                cells.project(true, [neighbors[0], !neighbors[1]]),
                [true, false]
            );
            assert_eq!(cells.project(true, neighbors.map(|x| !x)), [false; 2]);
            assert_eq!(saved, cells);
        }
    }
}
