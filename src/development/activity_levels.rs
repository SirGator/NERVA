//! Causal reference levels for nearby signals. A sample can finish a
//! window, but never changes the reference used to classify itself.
use super::PairingError;

/// Statistic of the most recently completed observation window.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LevelStatistic {
    /// Arithmetic mean. A frequent event can move the reference.
    Mean,
    /// Midpoint of the observed range. Sensitive to isolated outliers.
    Midrange,
}

/// Fixed-size activity statistics. A caller supplies simultaneous local
/// observations, with no labels or assumptions about neuron identities.
/// Only the running aggregates and the last completed levels are retained.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActivityLevels<const K: usize> {
    length: usize,
    count: usize,
    previous: Option<[f32; K]>,
    current: Accumulator<K>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Accumulator<const K: usize> {
    Mean([f64; K]),
    Range { low: [f32; K], high: [f32; K] },
}

impl<const K: usize> ActivityLevels<K> {
    /// Start without a reference. Both the channel count and length
    /// must be positive.
    pub fn new(length: usize, statistic: LevelStatistic) -> Result<Self, PairingError> {
        if K == 0 || length == 0 {
            return Err(PairingError::InvalidRule);
        }
        let current = match statistic {
            LevelStatistic::Mean => Accumulator::Mean([0.; K]),
            LevelStatistic::Midrange => Accumulator::Range {
                low: [0.; K],
                high: [0.; K],
            },
        };
        Ok(Self {
            length,
            count: 0,
            previous: None,
            current,
        })
    }

    /// The reference that will apply to the next observation.
    pub const fn levels(&self) -> Option<[f32; K]> {
        self.previous
    }

    /// Classify each component by strict exceedance of its own previous
    /// level. Every sample of the first window returns `None`. Rejected
    /// observations leave all channels and the window position untouched.
    pub fn observe(&mut self, values: [f32; K]) -> Result<Option<[bool; K]>, PairingError> {
        if !values.into_iter().all(f32::is_finite) {
            return Err(PairingError::NonFiniteObservation);
        }
        let result = self
            .previous
            .map(|p| std::array::from_fn(|i| values[i] > p[i]));
        // count < length before increment, including for length = usize::MAX.
        self.count += 1;
        let done = self.count == self.length;
        match &mut self.current {
            Accumulator::Mean(mean) => {
                for (m, v) in mean.iter_mut().zip(values) {
                    *m += (f64::from(v) - *m) / self.count as f64;
                }
                if done {
                    self.previous = Some(mean.map(|m| m as f32));
                    *mean = [0.; K];
                }
            }
            Accumulator::Range { low, high } => {
                if self.count == 1 {
                    *low = values;
                    *high = values;
                } else {
                    for i in 0..K {
                        low[i] = low[i].min(values[i]);
                        high[i] = high[i].max(values[i]);
                    }
                }
                if done {
                    self.previous = Some(std::array::from_fn(|i| low[i].midpoint(high[i])));
                }
            }
        }
        if done {
            self.count = 0;
        }
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::{ActivityLevels, LevelStatistic::*, PairingError};

    #[test]
    fn only_a_complete_previous_window_affects_classification() {
        for (stat, reference, above) in [
            (Mean, [1., 2.], [true, false]),
            (Midrange, [1.5, 1.5], [false, true]),
        ] {
            let mut l = ActivityLevels::new(3, stat).unwrap();
            for x in [[0., 3.], [0., 3.], [3., 0.]] {
                assert_eq!(l.observe(x), Ok(None));
            }
            assert_eq!(l.levels(), Some(reference));
            for _ in 0..3 {
                assert_eq!(l.observe([1.25, 1.75]), Ok(Some(above)));
            }
            assert_eq!(l.levels(), Some([1.25, 1.75]));
            assert_eq!(l.observe([1.25, 1.75]), Ok(Some([false; 2])));
        }
    }

    #[test]
    fn invalid_sample_has_no_partial_effect() {
        for stat in [Mean, Midrange] {
            assert!(ActivityLevels::<0>::new(1, stat).is_err());
            assert!(ActivityLevels::<2>::new(0, stat).is_err());
            let mut l = ActivityLevels::new(2, stat).unwrap();
            l.observe([1., -2.]).unwrap();
            let saved = l;
            for x in [f32::INFINITY, f32::NAN, f32::NEG_INFINITY] {
                assert_eq!(
                    l.observe([1e10, x]),
                    Err(PairingError::NonFiniteObservation)
                );
                assert_eq!(l, saved);
            }
            l.observe([-1., 2.]).unwrap();
            assert_eq!(l.levels(), Some([0., 0.]));
        }
    }

    #[test]
    fn large_finite_signals_and_single_sample_windows() {
        for stat in [Mean, Midrange] {
            let mut l = ActivityLevels::new(1, stat).unwrap();
            assert_eq!(l.observe([f32::MAX]), Ok(None));
            assert_eq!(l.levels(), Some([f32::MAX]));
            assert_eq!(l.observe([-f32::MAX]), Ok(Some([false])));
            assert_eq!(l.levels(), Some([-f32::MAX]));
        }
    }
}
