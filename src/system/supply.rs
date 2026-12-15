//! Overlapping resource fields for live, activity-driven contact replacement.
//! A source has no cell membership, functional label or projection list.

use super::{SystemError, topology};
use crate::{core::NeuronId, math::Position3D, rng::DeterministicRng};

/// One renewable supply. A successful tissue replacement costs one unit.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct GrowthSupply {
    pub center: Position3D,
    pub radius: f32,
    pub capacity: u32,
    pub refill_per_window: u32,
}

impl GrowthSupply {
    fn kernel(&self, x: Position3D) -> f64 {
        let d = topology::distance(x, self.center) / f64::from(self.radius);
        (1. - d * d).max(0.)
    }
}

/// Cumulative counters for one supply. Refills count only units actually added.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SupplyState {
    pub source: GrowthSupply,
    pub remaining: u32,
    pub refilled: u64,
    pub spent: u64,
    pub denied: u64,
}

/// Tissue-wide development conditions, independent of the construction sites.
/// Access is continuous, allocation is discrete. Overlap changes the probability
/// of drawing a particular source. No retry at another source on depletion.
#[derive(Clone, Debug, PartialEq)]
pub struct DevelopmentField {
    supplies: Vec<SupplyState>,
    missed: u64,
    started: bool,
}

impl DevelopmentField {
    /// Each source starts full. Zero refill models a finite developmental reserve.
    pub fn new(sources: impl IntoIterator<Item = GrowthSupply>) -> Result<Self, SystemError> {
        let mut supplies = Vec::new();
        for source in sources {
            if !source.center.is_finite()
                || !source.radius.is_finite()
                || source.radius <= 0.
                || source.capacity == 0
            {
                return Err(SystemError::Invalid("invalid growth supply"));
            }
            supplies.push(SupplyState {
                remaining: source.capacity,
                source,
                refilled: 0,
                spent: 0,
                denied: 0,
            });
        }
        if supplies.is_empty() {
            return Err(SystemError::Invalid("empty development field"));
        }
        Ok(Self {
            supplies,
            missed: 0,
            started: false,
        })
    }

    pub fn supplies(&self) -> &[SupplyState] {
        &self.supplies
    }

    /// Proposals that drew no source, including positions outside all supports.
    pub fn missed(&self) -> u64 {
        self.missed
    }

    /// Source probabilities k_i / max(1, sum k) before checking availability.
    /// The missing probability mass means that the proposal gets no supply.
    pub fn access(&self, x: Position3D) -> Result<Vec<f64>, SystemError> {
        if !x.is_finite() {
            return Err(SystemError::Invalid("non-finite sampling position"));
        }
        let norm = self.normalizer(x);
        Ok(self
            .supplies
            .iter()
            .map(|s| s.source.kernel(x) / norm)
            .collect())
    }

    fn normalizer(&self, x: Position3D) -> f64 {
        self.supplies
            .iter()
            .map(|s| s.source.kernel(x))
            .sum::<f64>()
            .max(1.)
    }

    // Empty intervals under active learning are folded into the next observed
    // window. After a freeze the first new window advances by one step only.
    pub(super) fn replenish(&mut self, elapsed: Option<u64>) {
        if self.started {
            for s in &mut self.supplies {
                let refill = elapsed
                    .unwrap_or(1)
                    .saturating_mul(u64::from(s.source.refill_per_window));
                let gain = refill.min(u64::from(s.source.capacity - s.remaining));
                s.remaining += gain as u32;
                s.refilled = s.refilled.saturating_add(gain);
            }
        }
        self.started = true;
    }

    /// Resolve simultaneous claims in a reproducible lottery. A proposal's
    /// source draw does not depend on which other cells submitted proposals.
    pub(super) fn allocate(
        &mut self,
        requests: &[(NeuronId, Position3D)],
        seed: u64,
        window: u64,
    ) -> Vec<bool> {
        let key = DeterministicRng::new(seed ^ window.rotate_left(31)).next_u64();
        let mut order: Vec<_> = (0..requests.len()).collect();
        // Preserve the relative order even if distant requests disappear.
        order.sort_unstable_by_key(|&i| {
            let id = requests[i].0.0;
            (
                DeterministicRng::new(key ^ id ^ 0xdb4f0b9175ae2165).next_u64(),
                id,
            )
        });
        let mut grants = vec![false; requests.len()];
        for i in order {
            let (cell, x) = requests[i];
            let mut draw = DeterministicRng::new(key ^ cell.0).unit_f64() * self.normalizer(x);
            let chosen = self.supplies.iter_mut().find(|s| {
                draw -= s.source.kernel(x);
                draw < 0.
            });
            if let Some(s) = chosen {
                if s.remaining == 0 {
                    s.denied = s.denied.saturating_add(1);
                } else {
                    s.remaining -= 1;
                    s.spent = s.spent.saturating_add(1);
                    grants[i] = true;
                }
            } else {
                self.missed = self.missed.saturating_add(1);
            }
        }
        grants
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    const SOURCE: GrowthSupply = GrowthSupply {
        center: Position3D::ORIGIN,
        radius: 2.,
        capacity: 2,
        refill_per_window: 1,
    };

    #[test]
    fn rejects_invalid_and_empty_supplies() {
        assert!(DevelopmentField::new([]).is_err());
        for source in [
            GrowthSupply {
                radius: 0.,
                ..SOURCE
            },
            GrowthSupply {
                radius: f32::NAN,
                ..SOURCE
            },
            GrowthSupply {
                capacity: 0,
                ..SOURCE
            },
            GrowthSupply {
                center: Position3D::new(f32::INFINITY, 0., 0.),
                ..SOURCE
            },
        ] {
            assert!(DevelopmentField::new([source]).is_err());
        }
    }

    #[test]
    fn overlap_uses_all_three_axes_and_respects_uncovered_space() {
        let other = GrowthSupply {
            center: Position3D::new(0., 0., 2.),
            ..SOURCE
        };
        let f = DevelopmentField::new([SOURCE, other]).unwrap();
        assert_eq!(f.access(Position3D::new(0., 0., 1.)).unwrap(), [0.5, 0.5]);
        assert_eq!(f.access(Position3D::new(1., 0., 0.)).unwrap(), [0.75, 0.]);
        assert_eq!(f.access(Position3D::new(0., 2., 0.)).unwrap(), [0., 0.]);
        assert!(f.access(Position3D::new(0., f32::NAN, 1.)).is_err());
    }

    #[test]
    fn no_cross_subsidy_or_insertion_order_effect() {
        let far = GrowthSupply {
            center: Position3D::new(20., 0., 0.),
            ..SOURCE
        };
        let mut f = DevelopmentField::new([SOURCE, far]).unwrap();
        let mut g = f.clone();
        let mut near: Vec<_> = (0..10).map(|id| (NeuronId(id), SOURCE.center)).collect();
        let a = f.allocate(&near, 17, 0);
        near.reverse();
        near.push((NeuronId(10), far.center));
        near.push((NeuronId(11), Position3D::new(10., 0., 0.)));
        let b = g.allocate(&near, 17, 0);
        assert!(a.iter().rev().eq(&b[..10]));
        assert!(b[10] && !b[11]);
        assert_eq!(f.supplies[0], g.supplies[0]);
        assert_eq!(
            (g.supplies[0].spent, g.supplies[0].denied, g.missed()),
            (2, 8, 1)
        );
        assert_eq!(g.supplies[1].remaining, 1);
    }

    #[test]
    fn refill_is_capped_even_across_large_idle_gaps() {
        let mut f = DevelopmentField::new([SOURCE]).unwrap();
        let requests = [(NeuronId(1), SOURCE.center), (NeuronId(2), SOURCE.center)];
        f.replenish(None);
        assert_eq!(f.allocate(&requests, 9, 0), [true; 2]);
        f.replenish(None);
        assert_eq!(f.supplies[0].remaining, 1);
        f.replenish(Some(u64::MAX));
        assert_eq!(f.supplies[0].remaining, 2);
        assert_eq!(f.supplies[0].refilled, 2);
    }
}
