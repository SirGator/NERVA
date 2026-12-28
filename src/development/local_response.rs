//! Local mean and pairwise linear predictions for cue-free plasticity.
//!
//! The estimate is used only to modulate changes at a receiver. It does
//! not supply current, choose outputs, or store the stimulus sequence.
//! A small fixed neighborhood is sufficient; a full covariance matrix
//! between all candidates is never constructed.
use super::PairingError;

/// A receiver's response statistics with K nearby comparison signals.
/// Keep one completed window for prediction while collecting the next.
/// Empty windows predict zero. A zero gain gives pure mean regulation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LocalResponse<const K: usize> {
    count: usize,
    mean: f64,
    signals: [f64; K],
    squares: [f64; K],
    products: [f64; K],
}

impl<const K: usize> Default for LocalResponse<K> {
    fn default() -> Self {
        Self {
            count: 0,
            mean: 0.,
            signals: [0.; K],
            squares: [0.; K],
            products: [0.; K],
        }
    }
}

impl<const K: usize> LocalResponse<K> {
    pub const fn samples(&self) -> usize {
        self.count
    }

    /// Online centered sums of squares and co-moments. All comparisons
    /// here share the same receiver response and observation time.
    pub fn observe(&mut self, signals: &[f32; K], response: f32) -> Result<(), PairingError> {
        if !response.is_finite() || signals.iter().any(|u| !u.is_finite()) {
            return Err(PairingError::NonFiniteObservation);
        }
        let count = self
            .count
            .checked_add(1)
            .ok_or(PairingError::SampleCountExhausted)?;
        let n = count as f64;
        let y = f64::from(response);
        self.mean += (y - self.mean) / n;
        for (i, &sample) in signals.iter().enumerate() {
            let u = f64::from(sample);
            let d = u - self.signals[i];
            self.signals[i] += d / n;
            self.squares[i] += d * (u - self.signals[i]);
            self.products[i] += d * (y - self.mean);
        }
        self.count = count;
        Ok(())
    }

    /// Mean plus the scaled average of K centered univariate predictors.
    /// The positive regularizer has units of squared comparison activity.
    /// Can be used as the spontaneous estimate in [`super::PairingEvidence`]
    /// with a single fixed activity set point as the paired value.
    pub fn estimate(
        &self,
        signals: &[f32; K],
        gain: f32,
        regularizer: f32,
    ) -> Result<f32, PairingError> {
        if !gain.is_finite() || gain < 0. || !regularizer.is_finite() || regularizer <= 0. {
            return Err(PairingError::InvalidRule);
        }
        if signals.iter().any(|u| !u.is_finite()) {
            return Err(PairingError::NonFiniteObservation);
        }
        if self.count == 0 || K == 0 || gain == 0. {
            return Ok(self.mean as f32);
        }
        let penalty = f64::from(regularizer) * self.count as f64;
        let mut correction = 0.;
        for (i, &v) in signals.iter().enumerate() {
            let slope = self.products[i] / (self.squares[i].max(0.) + penalty);
            correction += slope * (f64::from(v) - self.signals[i]);
        }
        let predicted = (self.mean + f64::from(gain) * correction / K as f64) as f32;
        predicted
            .is_finite()
            .then_some(predicted)
            .ok_or(PairingError::NonFiniteObservation)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn covariance_changes_departures_from_the_local_mean_only() {
        let mut w = LocalResponse::default();
        assert_eq!(w.estimate(&[2., 3.], 1., 0.25), Ok(0.));
        for (x, y) in [
            ([0., 0.], 0.),
            ([1., 0.], 1.),
            ([0., 1.], 1.),
            ([1., 1.], 2.),
        ] {
            w.observe(&x, y).unwrap();
        }
        assert_eq!(w.samples(), 4);
        assert_eq!(w.estimate(&[1., 1.], 0., 0.25), Ok(1.));
        assert_eq!(w.estimate(&[1., 1.], 2., 0.25), Ok(1.5));
        assert_eq!(w.estimate(&[0., 0.], 2., 0.25), Ok(0.5));
        assert_eq!(w.estimate(&[0., 1.], 2., 0.25), Ok(1.));
    }

    #[test]
    fn constant_neighbors_and_failed_observations_are_harmless() {
        let mut w = LocalResponse::default();
        for y in [0., 1., 2.] {
            w.observe(&[2.], y).unwrap();
        }
        let before = w;
        assert!(w.observe(&[f32::INFINITY], 0.).is_err());
        assert!(w.observe(&[0.], f32::NAN).is_err());
        assert_eq!(w, before);
        assert_eq!(w.estimate(&[30.], 99., 0.01), Ok(1.));
        assert!(w.estimate(&[1.], 2., 0.).is_err());
        let mut empty = LocalResponse::default();
        empty.observe(&[], 1.).unwrap();
        assert_eq!(empty.estimate(&[], 4., 1.), Ok(1.));
    }
}
