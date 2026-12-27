//! Source-local release timing based on the magnitude of an activity change.
use std::{error::Error, fmt};

/// Validated timing for a source-local release detector.
#[derive(Clone, Copy, Debug)]
pub struct ActivityReleaseConfig {
    peak_retention: f32,
    threshold: f32,
    release_fraction: f32,
    delayed: bool,
}

/// Invalid timing or threshold for activity release.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InvalidActivityRelease;

impl fmt::Display for InvalidActivityRelease {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str("invalid source-local activity release configuration")
    }
}

impl Error for InvalidActivityRelease {}

impl ActivityReleaseConfig {
    #[cfg(all(feature = "cuda", feature = "tensor", feature = "training"))]
    pub(crate) fn immediate_parameters(self) -> Option<[f32; 3]> {
        (!self.delayed).then_some([self.peak_retention, self.threshold, self.release_fraction])
    }

    /// Threshold is strictly positive, peak retention is in (0, 1], and the
    /// release fraction is in (0, 1). Delayed mode postpones release by one
    /// sample for a timing control.
    pub fn new(
        peak_retention: f32,
        threshold: f32,
        release_fraction: f32,
        delayed: bool,
    ) -> Result<Self, InvalidActivityRelease> {
        if !(peak_retention > 0.0 && peak_retention <= 1.0)
            || !threshold.is_finite()
            || threshold <= 0.0
            || !(release_fraction > 0.0 && release_fraction < 1.0)
        {
            return Err(InvalidActivityRelease);
        }
        Ok(Self {
            peak_retention,
            threshold,
            release_fraction,
            delayed,
        })
    }
}

/// Two observations from one update of the local clock.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActivityReleaseSample {
    pub released: bool,
    pub at_peak: bool,
}

/// One detector per source. A quiet source releases only after an earlier
/// qualifying change. The detector owns no weights or network state.
#[derive(Clone, Copy, Debug, Default)]
pub struct ActivityReleaseDetector {
    peak: f32,
    armed: bool,
    pending: bool,
}

impl ActivityReleaseDetector {
    /// Advance with the absolute change from the previous sample. The runtime
    /// supplies a finite, nonnegative magnitude and owns the sample cadence.
    pub fn sample(
        &mut self,
        magnitude: f32,
        config: ActivityReleaseConfig,
    ) -> ActivityReleaseSample {
        self.peak = magnitude.max(self.peak * config.peak_retention);
        let release = self.armed && magnitude <= config.release_fraction * self.peak;
        let at_peak = !release && magnitude > config.threshold && magnitude == self.peak;
        if release {
            self.armed = false;
        } else if at_peak {
            self.armed = true;
        }
        let released = if config.delayed {
            std::mem::replace(&mut self.pending, release)
        } else {
            release
        };
        ActivityReleaseSample { released, at_peak }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config(delayed: bool) -> ActivityReleaseConfig {
        ActivityReleaseConfig::new(0.875, 0.001, 0.5, delayed).unwrap()
    }

    #[test]
    fn quiet_is_not_a_clock_and_sustained_movement_does_not_repeat_writes() {
        for delayed in [false, true] {
            let rule = config(delayed);
            let mut detector = ActivityReleaseDetector::default();
            for magnitude in [0., 0., 0.001, 0., 0.9, 0.9, 0.8] {
                assert!(!detector.sample(magnitude, rule).released);
            }
            assert_eq!(detector.sample(0., rule).released, !delayed);
            assert_eq!(detector.sample(0., rule).released, delayed);
            for _ in 0..100 {
                assert!(!detector.sample(0., rule).released);
            }
        }
    }

    #[test]
    fn peak_can_prevent_rearming_on_a_small_fluctuation() {
        let mut detector = ActivityReleaseDetector::default();
        let hits = [1., 0.25, 0.05, 0., 1., 0.]
            .map(|magnitude| detector.sample(magnitude, config(false)).released);
        assert_eq!(hits, [false, true, false, false, false, true]);
    }
}
