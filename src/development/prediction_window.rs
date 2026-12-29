//! Same-window local estimates from sufficient statistics.
use super::{LocalResponse, PairingError};
use crate::development::PairingEvidence;

#[derive(Clone, Debug, PartialEq)]
struct Candidate<const K: usize> {
    mean: f64,
    energy: f64,
    products: [f64; K],
}

impl<const K: usize> Default for Candidate<K> {
    fn default() -> Self {
        Self {
            mean: 0.,
            energy: 0.,
            products: [0.; K],
        }
    }
}

/// Evidence for many potential inputs to a single receiver, using the
/// receiver's local response estimate from the *same* observations.
///
/// Keep source order fixed for a window. Only one mean, one energy and K
/// centered products per source are stored, regardless of duration. There
/// is no matrix of products between sources. This is training state and
/// does not participate in signal propagation or inference.
#[derive(Clone, Debug, PartialEq)]
pub struct PredictionWindow<const K: usize> {
    receiver: LocalResponse<K>,
    sources: Box<[Candidate<K>]>,
}

impl<const K: usize> PredictionWindow<K> {
    /// Allocate once for a fixed neighborhood.
    pub fn new(candidates: usize) -> Self {
        Self {
            receiver: LocalResponse::default(),
            sources: vec![Candidate::default(); candidates].into_boxed_slice(),
        }
    }

    pub const fn samples(&self) -> usize {
        self.receiver.samples()
    }

    /// Keep the storage while starting the next window.
    pub fn clear(&mut self) {
        self.receiver = LocalResponse::default();
        self.sources.fill(Candidate::default());
    }

    /// Size of the statistics, including the slice handle and its payload,
    /// excluding allocator overhead and any downstream evidence array.
    pub fn storage_bytes(&self) -> usize {
        size_of_val(self) + size_of_val(self.sources.as_ref())
    }

    /// Observe the unsigned-by-polarity activity of eligible sources, K
    /// comparison signals and the response they precede. Any error leaves
    /// every accumulator unchanged. Zero sources or comparisons are valid.
    pub fn observe(
        &mut self,
        sources: &[f32],
        signals: &[f32; K],
        response: f32,
    ) -> Result<(), PairingError> {
        if sources.len() != self.sources.len() {
            return Err(PairingError::InvalidRule);
        }
        if sources.iter().any(|x| !x.is_finite()) {
            return Err(PairingError::NonFiniteObservation);
        }
        self.receiver.observe(signals, response)?;
        let n = self.samples() as f64;
        for (c, &x) in self.sources.iter_mut().zip(sources) {
            let x = f64::from(x);
            let d = x - c.mean;
            c.mean += d / n;
            c.energy += x * x;
            // Old source mean, already updated comparison means.
            for (j, &s) in signals.iter().enumerate() {
                c.products[j] += d * (f64::from(s) - self.receiver.signals[j]);
            }
        }
        Ok(())
    }

    /// Supply the regularized prediction as the free observation and a
    /// constant activity set point as the paired value. Replace the whole
    /// output slice on success. A zero gain or K = 0 uses only the mean.
    ///
    /// For source x and receiver y, the unnormalized product is
    /// n mean(x) (target - mean(y)) - (gain/K) sum_j slope_j co(x,s_j).
    /// This agrees with replay in real arithmetic. It avoids rounding
    /// every prediction to f32, so numerical ties can resolve differently.
    pub fn evidence(
        &self,
        target: f32,
        gain: f32,
        regularizer: f32,
        output: &mut [PairingEvidence],
    ) -> Result<(), PairingError> {
        LocalResponse::<K>::check_rule(gain, regularizer)?;
        if output.len() != self.sources.len() || !target.is_finite() {
            return Err(PairingError::InvalidRule);
        }
        let count = self.samples();
        if count == 0 {
            output.fill(PairingEvidence::default());
            return Ok(());
        }
        let level = f64::from(target) - self.receiver.mean;
        let slopes: [f64; K] = std::array::from_fn(|j| self.receiver.slope(j, regularizer));
        let scale = if K == 0 {
            0.
        } else {
            f64::from(gain) / K as f64
        };
        for (c, e) in self.sources.iter().zip(output) {
            let projection = c
                .products
                .iter()
                .zip(&slopes)
                .map(|(p, b)| p * b)
                .sum::<f64>();
            let product = (count as f64 * c.mean) * level - scale * projection;
            *e = PairingEvidence::from_totals(count, product, c.energy);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{core::Polarity, development::PairingRule, primitives::Weight};

    fn rule() -> PairingRule {
        PairingRule::new(1, 0.01, 1e-6, 0.1, Weight::new(4.).unwrap()).unwrap()
    }

    #[test]
    fn streaming_matches_replayed_same_window_at_multiple_lengths() {
        let mut online = PredictionWindow::new(4);
        let mut responses = LocalResponse::default();
        let mut records = vec![];
        let size = online.storage_bytes();
        for i in 0..512 {
            let a = (i % 5) as f32 * 0.3 - 0.4;
            let b = ((7 * i) % 31) as f32 * 0.08 - 0.1;
            let x = [a, b, (a * b).max(0.), 1.];
            let signals = [a + b, b - 2. * a, 4.];
            let y = (0.25 + 0.3 * a + a * b).clamp(0., 1.5);
            online.observe(&x, &signals, y).unwrap();
            responses.observe(&signals, y).unwrap();
            records.push((x, signals));
            if ![1, 2, 32, 127, 512].contains(&online.samples()) {
                continue;
            }
            for gain in [0., 1., 8.] {
                let mut out = [PairingEvidence::default(); 4];
                let mut replay = out;
                online.evidence(0.5, gain, 0.01, &mut out).unwrap();
                for (sources, signals) in &records {
                    let free = responses.estimate(signals, gain, 0.01).unwrap();
                    for (e, &v) in replay.iter_mut().zip(sources) {
                        e.observe(v, free, 0.5).unwrap();
                    }
                }
                for (actual, expected) in out.into_iter().zip(replay) {
                    assert_eq!(actual.samples(), records.len());
                    for sign in [Polarity::Excitatory, Polarity::Inhibitory] {
                        let a = rule().score(sign, actual).unwrap();
                        let b = rule().score(sign, expected).unwrap();
                        assert!((a - b).abs() < 5e-7, "{a} vs {b}");
                        let adjust = |e| rule().updated(sign, e, Weight::new(0.4).unwrap()).get();
                        assert!((adjust(actual) - adjust(expected)).abs() < 5e-7);
                    }
                }
            }
        }
        online.clear();
        assert_eq!(online.storage_bytes(), size);
        assert_eq!(online, PredictionWindow::new(4));
    }

    #[test]
    fn balanced_receiver_can_recruit_opposite_signs_from_covariation() {
        let mut w = PredictionWindow::new(2);
        w.observe(&[1., 0.], &[0.], 0.).unwrap();
        w.observe(&[0., 1.], &[1.], 1.).unwrap();
        let mut buf = [PairingEvidence::default(); 2];
        w.evidence(0.5, 0., 0.01, &mut buf).unwrap();
        for e in buf {
            assert_eq!(rule().score(Polarity::Excitatory, e), Some(0.));
        }
        w.evidence(0.5, 1., 0.01, &mut buf).unwrap();
        for (i, p) in [Polarity::Excitatory, Polarity::Inhibitory]
            .into_iter()
            .enumerate()
        {
            assert!(rule().score(p, buf[i]).unwrap() > 0.);
            assert!(rule().score(p, buf[1 - i]).unwrap() < 0.);
        }
    }

    #[test]
    fn empty_or_constant_comparisons_produce_mean_only_evidence() {
        let mut empty = PredictionWindow::<0>::new(1);
        let mut constant = PredictionWindow::new(1);
        let mut expected = [PairingEvidence::default()];
        for (x, y) in [(0.5, 0.), (2., 1.)] {
            empty.observe(&[x], &[], y).unwrap();
            constant.observe(&[x], &[3., 3.], y).unwrap();
            expected[0].observe(x, 0.5, 0.25).unwrap();
        }
        let mut out = [PairingEvidence::default()];
        empty.evidence(0.25, 8., 0.01, &mut out).unwrap();
        assert_eq!(out, expected);
        constant.evidence(0.25, 8., 0.01, &mut out).unwrap();
        assert_eq!(out, expected);
        empty.clear();
        empty.evidence(0.5, 8., 0.01, &mut out).unwrap();
        assert_eq!(out, [PairingEvidence::default()]);
        let mut no_candidates = PredictionWindow::new(0);
        no_candidates.observe(&[], &[1.], 0.).unwrap();
        no_candidates.evidence(0.5, 1., 0.1, &mut []).unwrap();
    }

    #[test]
    fn bad_sources_parameters_and_counts_are_atomic() {
        let mut w = PredictionWindow::new(2);
        w.observe(&[1., 2.], &[0.], 0.).unwrap();
        let before = w.clone();
        assert!(w.observe(&[2.], &[1.], 0.).is_err());
        assert!(w.observe(&[2., f32::NAN], &[1.], 0.).is_err());
        assert!(w.observe(&[2., 1.], &[f32::INFINITY], 0.).is_err());
        assert!(w.observe(&[2., 1.], &[1.], f32::NAN).is_err());
        assert_eq!(w, before);
        let mut buf = [PairingEvidence::default(); 2];
        w.evidence(0.5, 1., 1., &mut buf).unwrap();
        let stored = buf;
        for (target, gain, reg) in [
            (f32::NAN, 1., 1.),
            (1., -1., 1.),
            (1., f32::INFINITY, 1.),
            (1., 1., 0.),
        ] {
            assert!(w.evidence(target, gain, reg, &mut buf).is_err());
        }
        assert!(w.evidence(1., 1., 1., &mut buf[..1]).is_err());
        assert_eq!(buf, stored);
        w.receiver.count = usize::MAX;
        let before = w.clone();
        assert_eq!(
            w.observe(&[0., 0.], &[0.], 0.),
            Err(PairingError::SampleCountExhausted)
        );
        assert_eq!(w, before);
    }
}
