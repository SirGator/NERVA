//! Local structural competition. Compare both options to the same retained
//! inputs. No information about groups or tasks is collected here.

use super::{AdaptiveSensoryTissue, SensoryChanges, SensoryContact, SensoryRules, SensorySource};
use crate::math::Position3D;

/// Sufficient statistics for one structural comparison. See
/// [`SensoryEvidence::score`] for the fixed-point units.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryEvidence {
    /// n times joint count minus the product of the two spike counts.
    pub coincidence: i32,
    /// Euclidean distance rounded to hundredths of one position unit.
    pub distance: u32,
    /// Largest positive coincidence with another retained input in this pool.
    pub redundancy: u16,
}

impl SensoryEvidence {
    /// Signed merit in hundredths of a coincidence point. Bounds on the
    /// integer field types leave ample room for all products in i64.
    pub fn score(self, rules: &SensoryRules) -> i64 {
        100 * i64::from(self.coincidence)
            - i64::from(rules.distance_cost) * i64::from(self.distance)
            - i64::from(rules.redundancy_percent) * i64::from(self.redundancy)
    }

    /// The candidate must beat both zero and the protected incumbent.
    pub fn wins(self, old: Self, support: u8, rules: &SensoryRules) -> bool {
        let margin = 100 * i64::from(rules.protection) * i64::from(support);
        self.score(rules) > (old.score(rules) + margin).max(0)
    }
}

// Ignore the prefix with no predecessor. Do not wrap at the episode boundary.
fn coincidence(x: u64, y: u64, skip: u8) -> i32 {
    let (a, b) = (x >> skip, y >> skip);
    (64 - i32::from(skip)) * (a & b).count_ones() as i32
        - a.count_ones() as i32 * b.count_ones() as i32
}

struct PoolView<'a> {
    spikes: &'a [u64],
    positions: &'a [Position3D],
    candidates: &'a [usize],
    target: Position3D,
    response: u64,
    lateral: bool,
}

impl PoolView<'_> {
    fn arrivals(&self, edge: SensoryContact) -> u64 {
        self.spikes[edge.index()] << edge.lag
    }

    fn evidence(
        &self,
        edge: SensoryContact,
        row: &[SensoryContact],
        slot: usize,
    ) -> SensoryEvidence {
        let x = self.arrivals(edge);
        let redundancy = row
            .iter()
            .enumerate()
            .filter(|(k, _)| *k != slot)
            .map(|(_, &other)| coincidence(x, self.arrivals(other), edge.lag.max(other.lag)))
            .max()
            .unwrap_or(0)
            .max(0) as u16;
        let distance = self.target.distance_to(self.positions[edge.index()]);
        SensoryEvidence {
            coincidence: coincidence(x, self.response, edge.lag),
            distance: (100.0 * f64::from(distance)).round() as u32,
            redundancy,
        }
    }

    /// One rotating slot per bank. Every proposal competes with the *same*
    /// protected incumbent. A tie between proposals goes to the first one.
    fn adapt(
        &self,
        row: &mut [SensoryContact],
        rules: &SensoryRules,
        round: usize,
        changes: &mut SensoryChanges,
    ) {
        if row.is_empty() {
            return;
        }
        for edge in row.iter_mut() {
            let hit = coincidence(self.arrivals(*edge), self.response, edge.lag) > 0;
            edge.support = if hit {
                (edge.support + 1).min(8)
            } else {
                edge.support.saturating_sub(1)
            };
        }
        let slot = round % row.len();
        let old = row[slot];
        let current = self.evidence(old, row, slot);
        let mut best = None;
        let mut best_score = 0;
        for &j in self.candidates {
            if row
                .iter()
                .enumerate()
                .any(|(k, e)| k != slot && e.index() == j)
            {
                continue;
            }
            let (source, lags) = if self.lateral {
                (SensorySource::Cell(j), 1..=2)
            } else {
                (SensorySource::Receptor(j), 0..=0)
            };
            for lag in lags {
                if source == old.source && lag == old.lag {
                    continue;
                }
                let candidate = SensoryContact::new(source, lag);
                let evidence = self.evidence(candidate, row, slot);
                let score = evidence.score(rules);
                if score > best_score && evidence.wins(current, old.support, rules) {
                    best = Some(candidate);
                    best_score = score;
                }
            }
        }
        if let Some(mut edge) = best {
            if edge.source == old.source {
                edge.weight = old.weight;
                changes.retimed += 1;
            } else if self.lateral {
                changes.lateral += 1;
            } else {
                changes.receptors += 1;
            }
            row[slot] = edge;
        }
    }
}

impl SensoryContact {
    fn index(self) -> usize {
        match self.source {
            SensorySource::Receptor(j) | SensorySource::Cell(j) => j,
        }
    }
}

impl AdaptiveSensoryTissue {
    pub(super) fn rewire(
        &mut self,
        receptors: &[u64],
        spikes: &[u64],
        changes: &mut SensoryChanges,
    ) {
        let positions: Vec<_> = self.cells.iter().map(|c| c.0).collect();
        for (i, row) in self.contacts.iter_mut().enumerate() {
            let (external, internal) = row.split_at_mut(self.rules.receptor_inputs);
            let sensors = PoolView {
                spikes: receptors,
                positions: &self.receptors,
                candidates: &self.pools[i].receptors,
                target: positions[i],
                response: spikes[i],
                lateral: false,
            };
            if self.rules.adapt_projection {
                sensors.adapt(external, &self.rules, self.round, changes);
            }
            if self.rules.adapt_lateral {
                let lateral = PoolView {
                    spikes,
                    positions: &positions,
                    candidates: &self.pools[i].cells,
                    lateral: true,
                    ..sensors
                };
                lateral.adapt(internal, &self.rules, self.round, changes);
            }
        }
    }
}
