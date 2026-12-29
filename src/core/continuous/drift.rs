//! Bound a change of the slow path without storing input history.
use super::SlowState;

impl SlowState {
    /// Bound on the change of the slow contribution to the candidate,
    /// per unit bound on the common input currents. Both recurrences
    /// start at zero. Assumes no additional retention offsets. Does not
    /// bound changes of the currents themselves due to feedback.
    ///
    /// Requires finite coefficients and both retentions in [0,1).
    /// Uses f64 on the stored f32 coefficients. The bound is derived
    /// in real arithmetic and is not an interval arithmetic certificate.
    pub fn drift_bound(self, next: Self) -> Option<f64> {
        if !self.is_finite()
            || !next.is_finite()
            || !(0.0..1.0).contains(&self.retention)
            || !(0.0..1.0).contains(&next.retention)
        {
            return None;
        }
        let r = f64::from(self.retention);
        let s = f64::from(next.retention);
        let gain = |x: Self| f64::from(x.input_gain) * f64::from(x.coupling);
        let g = gain(self);
        let v = g.abs() / (1.0 - r);
        Some(((s - r).abs() * v + (gain(next) - g).abs()) / (1.0 - s))
    }

    /// Keep a proposed update if it fits the budget. Otherwise halve
    /// the joint displacement until the rounded coefficients pass the
    /// same test. A proposal at unit retention is allowed as an endpoint,
    /// but the returned coefficients always have retention below one.
    ///
    /// Invalid inputs return None. A zero budget still allows a change
    /// that leaves the effective gain and response exactly unchanged.
    pub fn limit_drift(self, proposed: Self, budget: f64) -> Option<Self> {
        if !budget.is_finite()
            || budget < 0.0
            || !self.is_finite()
            || !(0.0..1.0).contains(&self.retention)
            || !proposed.is_finite()
            || !(0.0..=1.0).contains(&proposed.retention)
        {
            return None;
        }
        let mut candidate = proposed;
        let mut scale = 1.0_f64;
        loop {
            if self.drift_bound(candidate).is_some_and(|d| d <= budget) {
                return Some(candidate);
            }
            // Interpolate from the original pair each time. Repeatedly
            // averaging adjacent f32 numbers can stick at the rejected end.
            // Halving a positive f64 eventually yields the old f32 values.
            scale *= 0.5;
            let between =
                |a: f32, b: f32| (f64::from(a) + scale * (f64::from(b) - f64::from(a))) as f32;
            candidate = Self {
                retention: between(self.retention, proposed.retention),
                input_gain: between(self.input_gain, proposed.input_gain),
                coupling: between(self.coupling, proposed.coupling),
            };
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell(retention: f32, input_gain: f32, coupling: f32) -> SlowState {
        SlowState {
            retention,
            input_gain,
            coupling,
        }
    }

    #[test]
    fn unchanged_gain_and_rejection_boundaries() {
        let a = cell(0.9, 0.5, -0.25);
        let b = cell(0.9, -0.25, 0.5);
        assert_eq!(a.drift_bound(b), Some(0.0));
        assert_eq!(a.limit_drift(b, 0.0), Some(b));
        let high = cell(1.0, 0.5, -0.25);
        assert_eq!(a.drift_bound(high), None);
        assert_eq!(high.limit_drift(a, 0.1), None);
        assert_eq!(a.limit_drift(high, 0.0), Some(a));
        assert_eq!(a.limit_drift(high, 10.0).unwrap().retention, 0.95);
        for bad in [
            cell(-0.1, 1., 1.),
            cell(1.1, 1., 1.),
            cell(0.5, f32::NAN, 0.),
            cell(0.5, 0., f32::INFINITY),
        ] {
            assert!(a.limit_drift(bad, 0.1).is_none());
            assert!(bad.limit_drift(a, 0.1).is_none());
        }
        for d in [f64::NAN, f64::INFINITY, -1.] {
            assert!(a.limit_drift(b, d).is_none());
        }
        let extreme = cell(0.98, f32::MAX, -f32::MAX);
        let small = cell(0.5, f32::from_bits(1), -1.);
        assert_eq!(small.limit_drift(extreme, 0.0), Some(small));
    }

    #[test]
    fn joint_budget_applies_after_rounding() {
        let a = cell(0.9572966, -0.18596603, 0.18944362);
        let b = cell(0.91428757, -0.16702336, 0.17077264);
        let d = a.drift_bound(b).unwrap();
        assert!((d - 0.492219).abs() < 2e-6);
        assert_eq!(a.limit_drift(b, d), Some(b));
        let c = a.limit_drift(b, 0.02).unwrap();
        assert_ne!(a, c);
        assert_ne!(b, c);
        assert!(a.drift_bound(c).unwrap() <= 0.02);
        let adjacent = cell(
            f32::from_bits(a.retention.to_bits() + 1),
            a.input_gain,
            a.coupling,
        );
        assert_eq!(a.limit_drift(adjacent, 0.).unwrap(), a);
    }

    #[test]
    fn bounded_on_fixed_currents_over_long_paths() {
        let advance = |a: SlowState, x: f64, z: f64| {
            f64::from(a.retention) * x + f64::from(a.input_gain) * f64::from(a.coupling) * z
        };
        for r in [0., 0.1, 0.5, 0.9, 0.97, 0.999] {
            for s in [0., 0.3, 0.9, 0.9999, 1.] {
                let a = cell(r, -0.3, 0.2);
                for budget in [0.0, 0.001, 0.1, 1.0, 5.0] {
                    let b = a.limit_drift(cell(s, 0.8, 0.6), budget).unwrap();
                    let d = a.drift_bound(b).unwrap();
                    assert!(d <= budget);
                    let (mut x, mut y) = (0.0, 0.0);
                    for i in 0..2048 {
                        let z = if i < 1000 || i % 7 < 3 { 1.0 } else { -1.0 };
                        x = advance(a, x, z);
                        y = advance(b, y, z);
                        assert!((x - y).abs() <= d + 1e-11);
                    }
                }
            }
        }
    }
}
