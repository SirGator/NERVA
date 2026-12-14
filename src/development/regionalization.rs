//! Unlabelled structural adaptation on a directed graph of unit contacts.
//!
//! The host supplies two 64-sample spike histories per cell. Bit zero is
//! earliest. A proposal compares a few sources with one existing afferent.
//! Slot zero is the predecessor on a directed cycle and cannot be displaced.
//! Graph construction and all replacements are independent of task labels.
//! This is an opt-in graph for experiments, separate from a live Simulation.

use std::{error::Error, fmt};

mod relay;
pub use relay::{CoincidenceBank, Drive};

/// Increasing sets of local developmental rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Growth {
    /// Preserve the random graph.
    Fixed,
    /// Compare local spike coincidences.
    Coactive,
    /// Also penalize crowded sources and diffuse a rate signal.
    Competitive,
    /// Also adapt thresholds, protect repeated evidence and sample lagged contacts.
    Regulated,
    /// Slow the decay of repeated evidence and increase the cost of displacement.
    Consolidating,
    /// Control for consolidation, with the extra cost rotated within each row.
    Rotated,
}

/// Rejected construction or spike history, with no change to the graph.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GrowthError(pub &'static str);
impl fmt::Display for GrowthError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}
impl Error for GrowthError {}

/// Edge changes and threshold changes during one observation window.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct Turnover {
    /// Displacements, each removing and adding exactly one contact.
    pub replaced: usize,
    /// Number of cells with a new recurrent threshold.
    pub thresholds: usize,
}

/// Each cell owns one contiguous row of distinct incoming sources.
#[derive(Clone, Debug)]
pub struct Tissue {
    mode: Growth,
    width: usize,
    sources: Vec<usize>,
    strength: Vec<u8>,
    threshold: Vec<u8>,
    field: Vec<i32>,
    seed: u64,
    age: u64,
}

fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

// Signed covariance scaled by the square of the window size.
fn association(x: u64, y: u64) -> i32 {
    covariance(x, y, 0)
}

/// Count-based covariance on the valid suffix after applying a delay.
pub(crate) fn covariance(x: u64, y: u64, skip: u32) -> i32 {
    if skip >= u64::BITS {
        return 0;
    }
    let (a, b) = (x >> skip, y >> skip);
    (u64::BITS - skip) as i32 * (a & b).count_ones() as i32
        - a.count_ones() as i32 * b.count_ones() as i32
}

impl Tissue {
    /// Start with the same graph for a given seed, independent of the mode.
    /// A sparse budget ensures bounded placement work and leaves spare sources.
    pub fn new(cells: usize, width: usize, seed: u64, mode: Growth) -> Result<Self, GrowthError> {
        if !(8..=1_000_000).contains(&cells) || !(3..=64).contains(&width) || width > cells / 2 {
            return Err(GrowthError(
                "expected 8..=1000000 cells and 3..=min(64,n/2) inputs",
            ));
        }
        let mut sources = Vec::with_capacity(cells * width);
        let mut state = seed;
        for i in 0..cells {
            sources.push((i + cells - 1) % cells);
            for _ in 1..width {
                state = state.wrapping_add(0x9e3779b97f4a7c15);
                let mut j = (mix(state) % cells as u64) as usize;
                while j == i || sources[i * width..].contains(&j) {
                    j = (j + 1) % cells;
                }
                sources.push(j);
            }
        }
        Ok(Self {
            mode,
            width,
            sources,
            strength: vec![0; cells * width],
            threshold: vec![4.min(width as u8); cells],
            field: vec![0; cells],
            seed,
            age: 0,
        })
    }

    /// The incoming source indices, one immutable slice per target. The
    /// first source in each row is on the protected cycle.
    pub fn incoming(&self) -> impl ExactSizeIterator<Item = &[usize]> {
        self.sources.chunks_exact(self.width)
    }

    /// Spike counts required for a recurrent response on the next presentation.
    pub fn thresholds(&self) -> &[u8] {
        &self.threshold
    }

    /// Transported activity concentration, scaled to 64 samples.
    pub fn field(&self) -> &[i32] {
        &self.field
    }

    /// Observe 64 successive presentation and response volleys. Replacements
    /// use only the old graph and the current block. The direction is pre → post.
    pub fn develop(&mut self, pre: &[u64], post: &[u64]) -> Result<Turnover, GrowthError> {
        let n = self.threshold.len();
        if pre.len() != n || post.len() != n {
            return Err(GrowthError("one history per cell required"));
        }
        let mut report = Turnover::default();
        if self.mode == Growth::Fixed {
            return Ok(report);
        }
        let slow = matches!(self.mode, Growth::Consolidating | Growth::Rotated);
        let full = self.mode == Growth::Regulated || slow;
        let field = self.mode == Growth::Competitive || full;
        let mut loads = vec![0i32; n];
        if field {
            for &j in &self.sources {
                loads[j] += 1;
            }
            let mut next = Vec::with_capacity(n);
            for (i, row) in self.incoming().enumerate() {
                let transport = row.iter().map(|&j| self.field[j]).sum::<i32>() / self.width as i32;
                next.push((2 * self.field[i] + transport + post[i].count_ones() as i32 + 2) / 4);
            }
            self.field = next;
        }
        let mut plan = Vec::with_capacity(n);
        for i in 0..n {
            if full {
                let t = self.threshold[i];
                let high = (self.width as u8).min(8);
                self.threshold[i] = match post[i].count_ones() {
                    0..=3 => t.saturating_sub(1).max(2),
                    18.. => t.saturating_add(1).min(high),
                    _ => t,
                };
                report.thresholds += usize::from(self.threshold[i] != t);
            }
            let start = i * self.width;
            let row = &self.sources[start..start + self.width];
            let lag = full && self.age % 4 == 3;
            let activity = pre[i] | post[i];
            let value = |j: usize| {
                let raw = if lag {
                    association(pre[j] << 1, pre[i] & !1)
                } else {
                    association(pre[j], activity)
                };
                if !field {
                    return raw;
                }
                let excess = (loads[j] - self.width as i32).max(0);
                raw - 6 * excess - 2 * (self.field[i] - self.field[j]).abs()
            };
            let last = self.width - 1;
            let slots = if lag {
                last..self.width
            } else if full {
                1..last
            } else {
                1..self.width
            };
            let mut low = i32::MAX;
            let mut slot = 1;
            let mut merits = [0; 64];
            for k in slots.clone() {
                let v = value(row[k]);
                let count = &mut self.strength[start + k];
                if full {
                    *count = if v > 24 {
                        count.saturating_add(1).min(6)
                    } else if slow && !lag && *count >= 3 && !self.age.is_multiple_of(5) {
                        *count
                    } else {
                        count.saturating_sub(1)
                    };
                }
                merits[k] = v + 8 * i32::from(*count);
            }
            for k in slots {
                let mut merit = merits[k];
                if slow && !lag {
                    let evidence = if self.mode == Growth::Rotated {
                        1 + k % (last - 1)
                    } else {
                        k
                    };
                    if self.strength[start + evidence] >= 3 {
                        merit += 192;
                    }
                }
                if merit < low {
                    low = merit;
                    slot = k;
                }
            }
            let mut chosen = None;
            let key = self.seed ^ mix((i as u64).wrapping_add(31)) ^ mix(self.age.wrapping_add(7));
            for attempt in 0..12 {
                let j = (mix(key.wrapping_add(attempt)) % n as u64) as usize;
                let dist = i.abs_diff(j);
                if i == j || row.contains(&j) || (lag && dist.min(n - dist) < n / 4) {
                    continue;
                }
                let v = value(j);
                if v > low.max(0) {
                    low = v;
                    chosen = Some(j);
                }
            }
            if let Some(j) = chosen {
                plan.push((start + slot, j));
            }
        }
        report.replaced = plan.len();
        for (k, j) in plan {
            self.sources[k] = j;
            self.strength[k] = 0;
        }
        self.age = self.age.wrapping_add(1);
        Ok(report)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn bounded_sparse_directed_graph() {
        for n in [8, 31, 1024] {
            for mode in [
                Growth::Fixed,
                Growth::Coactive,
                Growth::Competitive,
                Growth::Regulated,
                Growth::Consolidating,
                Growth::Rotated,
            ] {
                let w = 12.min(n / 2);
                let mut g = Tissue::new(n, w, 19, mode).unwrap();
                let a: Vec<_> = (0..n).map(|k| mix(k as u64)).collect();
                for _ in 0..24 {
                    let mut before = g.clone();
                    let t = g.develop(&a, &a).unwrap();
                    assert_eq!(before.develop(&a, &a).unwrap(), t);
                    assert_eq!(before.sources, g.sources);
                    assert!(t.replaced == 0 || mode != Growth::Fixed);
                    for (i, row) in g.incoming().enumerate() {
                        assert_eq!(row[0], (i + n - 1) % n);
                        assert!(!row.contains(&i));
                        assert_eq!(row.len(), w);
                        for (k, s) in row.iter().enumerate() {
                            assert!(*s < n && !row[..k].contains(s));
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn repeated_evidence_weakens_slowly_but_is_not_permanent() {
        let mut g = Tissue::new(16, 5, 0, Growth::Consolidating).unwrap();
        let hot = [0x5555_5555_5555_5555; 16];
        for _ in 0..3 {
            g.develop(&hot, &hot).unwrap();
        }
        // Competition may have replaced some of the original contacts.
        let held = g.strength.iter().position(|&count| count == 3).unwrap();
        for _ in 0..2 {
            g.develop(&[0; 16], &[0; 16]).unwrap();
        }
        assert_eq!(g.strength[held], 3);
        g.develop(&[0; 16], &[0; 16]).unwrap();
        assert_eq!(g.strength[held], 2);
    }

    #[test]
    fn invalid_history_is_atomic() {
        assert!(Tissue::new(8, 5, 0, Growth::Fixed).is_err());
        let mut g = Tissue::new(8, 4, 0, Growth::Regulated).unwrap();
        let initial = g.clone();
        assert!(g.develop(&[0; 7], &[0; 8]).is_err());
        assert_eq!(g.sources, initial.sources);
        assert_eq!(g.thresholds(), initial.thresholds());
        assert_eq!(g.age, 0);
    }

    #[test]
    fn no_evidence_does_not_create_contacts() {
        let mut g = Tissue::new(50, 5, 0, Growth::Regulated).unwrap();
        for _ in 0..20 {
            assert_eq!(g.develop(&[0; 50], &[0; 50]).unwrap().replaced, 0);
        }
        assert!(g.thresholds().iter().all(|&x| x == 2));
        assert_eq!(association(u64::MAX, u64::MAX), 0);
        assert!(association(0x5555, 0xaaaa) < 0);
    }
}
