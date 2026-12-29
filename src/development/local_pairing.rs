//! Local formation and weight adjustment from two receiver observations.
//!
//! A possible contact retains two sums and a count. Its source activity
//! precedes the receiver's free response. A later stimulus can change the
//! response of that **same** receiver. Pairing is provided by the caller,
//! e.g. two ticks of a continuous circuit or two spike-trace samples.
//! There is no global loss, label, clock or persistent context in the rule.
//! A teaching stimulus is supervision even if this rule only sees activity.
//! Existing growth mechanisms and the default execution paths are unchanged.

#[path = "complementary.rs"]
mod complementary;

use crate::{
    core::{NeuronId, Polarity},
    primitives::Weight,
};
use std::{error::Error, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PairingError {
    InvalidRule,
    NonFiniteObservation,
    SampleCountExhausted,
}

impl fmt::Display for PairingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::InvalidRule => "invalid local pairing configuration",
            Self::NonFiniteObservation => "non-finite activity in local pairing",
            Self::SampleCountExhausted => "pairing sample count exhausted",
        })
    }
}
impl Error for PairingError {}

/// Sufficient statistics for one source and one receiver over one window.
/// Start a fresh window after changing the contact, polarity or time scale.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct PairingEvidence {
    samples: usize,
    product: f64,
    energy: f64,
}

impl PairingEvidence {
    /// Used by the same-window predictor, which has already accumulated
    /// activity products without rounding each predicted response to f32.
    pub(super) fn from_totals(samples: usize, product: f64, energy: f64) -> Self {
        debug_assert!(product.is_finite() && energy.is_finite() && energy >= 0.);
        Self {
            samples,
            product,
            energy,
        }
    }

    /// Record the actual source output, without multiplying by polarity.
    /// The two response values must be in the same units. Every presented
    /// case counts, including silence. Rejection leaves the window untouched.
    pub fn observe(&mut self, source: f32, free: f32, paired: f32) -> Result<(), PairingError> {
        if ![source, free, paired].into_iter().all(f32::is_finite) {
            return Err(PairingError::NonFiniteObservation);
        }
        let count = self
            .samples
            .checked_add(1)
            .ok_or(PairingError::SampleCountExhausted)?;
        let x = f64::from(source);
        self.product += x * (f64::from(paired) - f64::from(free));
        self.energy += x * x;
        self.samples = count;
        Ok(())
    }

    pub const fn samples(&self) -> usize {
        self.samples
    }
}

/// Optional removal of tonic source and response levels. Running means
/// and a centered response energy are added to the uncentered cost per contact. For an observation
/// (x, free, paired), this accumulates Cov(x, paired - free) and Var(x)
/// with the same population denominator as [`PairingEvidence`].
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct CenteredPairing {
    evidence: PairingEvidence,
    mean_source: f64,
    mean_difference: f64,
    response_energy: f64,
}

impl CenteredPairing {
    /// Update the covariance using centered online products. No previous
    /// observations need to be replayed, even when the average changes.
    pub fn observe(&mut self, source: f32, free: f32, paired: f32) -> Result<(), PairingError> {
        if ![source, free, paired].into_iter().all(f32::is_finite) {
            return Err(PairingError::NonFiniteObservation);
        }
        let count = self
            .evidence
            .samples
            .checked_add(1)
            .ok_or(PairingError::SampleCountExhausted)?;
        let x = f64::from(source);
        let y = f64::from(paired) - f64::from(free);
        let d = x - self.mean_source;
        self.mean_source += d / count as f64;
        let change = y - self.mean_difference;
        self.mean_difference += change / count as f64;
        self.response_energy += change * (y - self.mean_difference);
        self.evidence.product += d * (y - self.mean_difference);
        self.evidence.energy += d * (x - self.mean_source);
        self.evidence.samples = count;
        Ok(())
    }

    /// Population covariance of source activity and the paired-minus-free
    /// response. This retains the source scale, unlike a correlation. Empty
    /// windows have no estimate. A constant endpoint gives zero.
    pub fn covariance(&self) -> Option<f64> {
        (self.evidence.samples > 0).then(|| self.evidence.product / self.evidence.samples as f64)
    }

    /// Pearson correlation of the source with the change in response.
    /// A constant endpoint has no defined correlation.
    pub fn correlation(&self) -> Option<f64> {
        (self.evidence.energy > 0. && self.response_energy > 0.).then(|| {
            (self.evidence.product / (self.evidence.energy * self.response_energy).sqrt())
                .clamp(-1., 1.)
        })
    }

    /// Pool two disjoint windows for the same contact after centering
    /// the response in each window. No between-window response effect
    /// enters the product. With `center_source`, remove the between-window
    /// component of the source energy as well. Otherwise keep the same
    /// scale as an ordinary joint observation. Empty groups add nothing.
    ///
    /// The partition belongs to the experiment. No samples, timestamps or
    /// group identifiers are retained in the returned evidence.
    pub fn within_groups(
        &self,
        other: &Self,
        center_source: bool,
    ) -> Result<PairingEvidence, PairingError> {
        let a = self.evidence();
        let b = other.evidence();
        let samples = a
            .samples
            .checked_add(b.samples)
            .ok_or(PairingError::SampleCountExhausted)?;
        let between = if center_source || a.samples == 0 || b.samples == 0 {
            0.
        } else {
            let factor = a.samples as f64 * b.samples as f64 / samples as f64;
            factor * (self.mean_source - other.mean_source).powi(2)
        };
        Ok(PairingEvidence {
            samples,
            product: a.product + b.product,
            energy: a.energy + b.energy + between,
        })
    }

    /// Keep a fraction of the constant component in both product and energy.
    /// This uses the same streamed observations. At zero this is exactly
    /// [centered evidence](Self::evidence). At one this recovers the raw
    /// product and second moment up to floating-point rounding.
    ///
    /// For source x and paired-minus-free response r the population product
    /// is Cov(x,r) + level * mean(x) * mean(r). This is the score obtained
    /// when a receiver may fit a constant correction with quadratic penalty
    /// level / (1 - level), with level one fixing that correction to zero.
    pub fn evidence_with_level(&self, level: f32) -> Result<PairingEvidence, PairingError> {
        if !(0.0..=1.0).contains(&level) {
            return Err(PairingError::InvalidRule);
        }
        let mut stats = self.evidence();
        let scale = f64::from(level) * stats.samples as f64 * self.mean_source;
        stats.product += scale * self.mean_difference;
        stats.energy += scale * self.mean_source;
        Ok(stats)
    }

    /// The same rule can score or update using either kind of window.
    pub fn evidence(&self) -> PairingEvidence {
        PairingEvidence {
            energy: self.evidence.energy.max(0.),
            ..self.evidence
        }
    }
}

/// A local test of which *existing* contacts retain support across a pair
/// of windows. Both the delayed association and simultaneous coactivity can
/// contribute. This score alone never changes a weight. Undefined correlations
/// give zero support, so a caller should decide if observations are sufficient
/// before using this to weaken older pathways.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ContactSupport {
    change: CenteredPairing,
    simultaneous: CenteredPairing,
}

impl ContactSupport {
    /// Record the source and receiver during an initial and a later phase.
    pub fn observe(&mut self, source: [f32; 2], receiver: [f32; 2]) -> Result<(), PairingError> {
        let mut next = *self;
        next.change.observe(source[0], receiver[0], receiver[1])?;
        next.simultaneous.observe(source[1], 0., receiver[1])?;
        *self = next;
        Ok(())
    }

    pub const fn samples(&self) -> usize {
        self.change.evidence.samples
    }

    /// Best positive correlation aligned with source polarity, in [0,1].
    pub fn strength(&self, p: Polarity) -> f64 {
        [self.change.correlation(), self.simultaneous.correlation()]
            .into_iter()
            .flatten()
            .map(|r| r * f64::from(p.sign()))
            .fold(0., f64::max)
    }
}

/// One common rule for a sparse set of contacts. Apply the same window and
/// pre-update weights to all proposals before committing a graph edit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PairingRule {
    min_samples: usize,
    regularizer: f32,
    min_score: f32,
    rate: f32,
    cap: Weight,
}

impl PairingRule {
    /// The regularizer has units of squared source output. The minimum
    /// score applies only to initial formation. Existing contacts may lose
    /// strength even when no new contact is proposed.
    pub fn new(
        min_samples: usize,
        regularizer: f32,
        min_score: f32,
        rate: f32,
        cap: Weight,
    ) -> Result<Self, PairingError> {
        if min_samples == 0
            || ![regularizer, min_score, rate]
                .into_iter()
                .all(f32::is_finite)
            || regularizer <= 0.
            || min_score < 0.
            || rate <= 0.
            || cap == Weight::ZERO
        {
            return Err(PairingError::InvalidRule);
        }
        Ok(Self {
            min_samples,
            regularizer,
            min_score,
            rate,
            cap,
        })
    }

    fn moments(self, p: Polarity, window: PairingEvidence) -> Option<(f64, f64)> {
        if window.samples < self.min_samples {
            return None;
        }
        let n = window.samples as f64;
        Some((
            f64::from(p.sign()) * window.product / n,
            window.energy / n + f64::from(self.regularizer),
        ))
    }

    /// Signed correction normalized by a regularized RMS amplitude.
    pub fn score(self, p: Polarity, window: PairingEvidence) -> Option<f64> {
        self.moments(p, window).map(|(g, q)| g / q.sqrt())
    }

    /// One receiver chooses at most one source among its *missing*,
    /// geometrically admissible contacts. Break ties by stable source ID.
    pub fn select(
        self,
        missing: impl IntoIterator<Item = (NeuronId, Polarity, PairingEvidence)>,
    ) -> Option<NeuronId> {
        missing
            .into_iter()
            .filter_map(|(id, p, window)| {
                let score = self.score(p, window)?;
                (score > f64::from(self.min_score)).then_some((id, score))
            })
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
            .map(|(id, _)| id)
    }

    /// Magnitude after one projected local update. Pass zero for a newly
    /// selected source. The emitting cell retains its polarity. A mature
    /// window also projects an old magnitude above the configured cap.
    pub fn updated(self, p: Polarity, window: PairingEvidence, old: Weight) -> Weight {
        let Some((g, q)) = self.moments(p, window) else {
            return old;
        };
        // All observations and parameters are bounded f32 values, promoted
        // before arithmetic. Even the largest possible count fits in f64.
        let w = f64::from(old.get()) + f64::from(self.rate) * g / q;
        Weight::from_valid(w.clamp(0., f64::from(self.cap.get())) as f32)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Polarity::{Excitatory as E, Inhibitory as I};
    fn rule() -> PairingRule {
        PairingRule::new(1, 1., 0., 0.5, Weight::new(1.).unwrap()).unwrap()
    }

    #[test]
    fn partial_centering_matches_the_lean_sign_change_and_the_raw_endpoint() {
        let mut window = CenteredPairing::default();
        let mut raw = PairingEvidence::default();
        assert_eq!(window.evidence_with_level(1.), Ok(raw));
        for (x, r) in [(0., 9.), (1., 7.)] {
            window.observe(x, 2., 2. + r).unwrap();
            raw.observe(x, 2., 2. + r).unwrap();
        }
        let unchanged = window;
        let evidence = |a| window.evidence_with_level(a).unwrap();
        assert_eq!(evidence(0.), window.evidence());
        assert_eq!(evidence(1.), raw);
        for (a, product) in [(1. / 16., -0.25), (1. / 8., 0.), (1. / 4., 0.5)] {
            let w = evidence(a);
            assert_eq!(w.product / 2., product);
            assert_eq!(w.energy / 2., 0.25 + 0.25 * f64::from(a));
            let winner = rule().select([(NeuronId(1), E, w), (NeuronId(2), I, w)]);
            assert_eq!(
                winner,
                if product > 0. {
                    Some(NeuronId(1))
                } else if product < 0. {
                    Some(NeuronId(2))
                } else {
                    None
                }
            );
        }
        for level in [-0.1, 1.01, f32::NAN, f32::INFINITY] {
            assert_eq!(
                window.evidence_with_level(level),
                Err(PairingError::InvalidRule)
            );
        }
        assert_eq!(window, unchanged);
    }

    #[test]
    fn centered_residual_controls_the_change_in_magnitude_before_clipping() {
        // NERVA.Development.UpdateLevel.step_change and positive_mean_example.
        // Identical means of x and r allow both directions of the residual.
        let rule = PairingRule::new(2, 0.01, 0., 0.01, Weight::new(0.25).unwrap()).unwrap();
        let old = Weight::new(0.1).unwrap();
        for (r, covariance) in [([-1., 2.], 0.75), ([2., -1.], -0.75)] {
            let mut observed = CenteredPairing::default();
            for (x, y) in [0., 1.].into_iter().zip(r) {
                observed.observe(x, 1., 1. + y).unwrap();
            }
            let residual = 0.5 - 0.5 * covariance / 0.26;
            for sign in [E, I] {
                let w = |a| {
                    let stats = observed.evidence_with_level(a).unwrap();
                    f64::from(rule.updated(sign, stats, old).get())
                };
                for a in [1. / 32., 0.5, 1.] {
                    let expected = 0.01 * f64::from(sign.sign()) * f64::from(a) * 0.5 * residual
                        / (0.26 + f64::from(a) * 0.25);
                    assert!((w(a) - w(0.) - expected).abs() < 2e-8);
                }
            }
        }
    }

    #[test]
    fn centered_scores_remove_offsets_and_keep_the_same_polarity() {
        let mut centered = CenteredPairing::default();
        for (x, y) in [(0., 1.), (1., 0.), (2., 2.), (1., 1.)] {
            centered.observe(x + 9., 7., y + 4.).unwrap();
        }
        let w = centered.evidence();
        // x and y both have mean one before offsets.
        assert_eq!(w.samples(), 4);
        assert_eq!(CenteredPairing::default().covariance(), None);
        assert!((centered.covariance().unwrap() - 0.25).abs() < 1e-12);
        assert!((centered.correlation().unwrap() - 0.5).abs() < 1e-12);
        assert!((w.product - 1.).abs() < 1e-12 && (w.energy - 2.).abs() < 1e-12);
        assert_eq!(rule().updated(E, w, Weight::ZERO).get(), 1. / 12.);
        assert_eq!(rule().updated(I, w, Weight::ZERO), Weight::ZERO);
        let before = centered;
        assert!(centered.observe(1., f32::NAN, 0.).is_err());
        assert_eq!(before, centered);
        let mut tonic = CenteredPairing::default();
        for v in [0., 1., 2.] {
            tonic.observe(3., v, 2.).unwrap();
        }
        assert_eq!(tonic.covariance(), Some(0.));
        assert_eq!(rule().score(E, tonic.evidence()), Some(0.));
    }

    #[test]
    fn pooling_can_reverse_source_eligibility_even_with_positive_evidence_in_both_groups() {
        // NERVA.Development.Exposure.example_moments in NERVA_Math.
        let samples = [(0., 0.8), (0.2, 1.), (0.8, 0.), (1., 0.2)];
        let evidence = |indices: &[usize]| {
            let mut w = CenteredPairing::default();
            for &i in indices {
                let (x, y) = samples[i];
                w.observe(x, 0., y).unwrap();
            }
            w.evidence()
        };
        let rule = PairingRule::new(2, 0.0001, 0.000001, 0.003, Weight::new(0.5).unwrap()).unwrap();
        let selected = |p, w| rule.select([(NeuronId(10), p, w)]).is_some();
        for group in [[0, 1], [2, 3]] {
            let w = evidence(&group);
            assert!((w.product - 0.02).abs() < 1e-7);
            assert!(selected(E, w) && !selected(I, w));
        }
        // Keep the measured pairs fixed while changing their order.
        for a in 0..4 {
            for b in 0..4 {
                for c in 0..4 {
                    if a == b || a == c || b == c {
                        continue;
                    }
                    let w = evidence(&[a, b, c, 6 - a - b - c]);
                    assert!((w.product / 4. + 0.15).abs() < 1e-7);
                    assert!((w.energy / 4. - 0.17).abs() < 1e-7);
                    assert!(selected(I, w) && !selected(E, w));
                    assert!(rule.updated(I, w, Weight::ZERO) > Weight::ZERO);
                }
            }
        }
    }

    #[test]
    fn disjoint_windows_remove_only_the_requested_between_group_terms() {
        let mut a = CenteredPairing::default();
        let mut b = a;
        let mut pooled = a;
        assert_eq!(a.within_groups(&b, false).unwrap(), a.evidence());
        for (x, y) in [(0., 4.), (1., 5.)] {
            a.observe(x, 0., y).unwrap();
            pooled.observe(x, 0., y).unwrap();
        }
        assert_eq!(a.within_groups(&b, false).unwrap(), a.evidence());
        for (x, y) in [(4., 0.), (5., 1.), (6., 2.)] {
            b.observe(x, 0., y).unwrap();
            pooled.observe(x, 0., y).unwrap();
        }
        let split = a.within_groups(&b, false).unwrap();
        let both = a.within_groups(&b, true).unwrap();
        assert_eq!(a.within_groups(&b, true), b.within_groups(&a, true));
        assert_eq!(split.samples(), 5);
        assert!(pooled.evidence().product < 0.);
        assert_eq!(split.product, 2.5);
        assert_eq!(split.product, both.product);
        assert_eq!(both.energy, 2.5);
        assert!((split.energy - pooled.evidence().energy).abs() < 1e-12);
        assert!(rule().score(I, pooled.evidence()).unwrap() > 0.);
        assert!(rule().score(I, both).unwrap() < 0.);
        a.evidence.samples = usize::MAX;
        assert_eq!(
            a.within_groups(&b, true),
            Err(PairingError::SampleCountExhausted)
        );
    }

    #[test]
    fn contact_support_uses_either_window_and_keeps_polarity() {
        let mut later = ContactSupport::default();
        let mut earlier = later;
        for x in [0., 1., 2., 3.] {
            later.observe([1., x], [1., x + 1.]).unwrap();
            earlier.observe([x, 1.], [x, 1.]).unwrap();
        }
        assert_eq!(later.samples(), 4);
        assert_eq!((later.strength(E), later.strength(I)), (1., 0.));
        assert_eq!((earlier.strength(E), earlier.strength(I)), (0., 1.));
        let before = later;
        assert!(later.observe([0., f32::NAN], [1., 1.]).is_err());
        assert_eq!(before, later);
        assert_eq!(ContactSupport::default().strength(E), 0.);
    }

    #[test]
    fn signs_reverse_when_the_same_receiver_overshoots() {
        let mut weak = PairingEvidence::default();
        let mut strong = weak;
        weak.observe(1., 0., 1.).unwrap();
        strong.observe(1., 1., 0.).unwrap();
        let half = Weight::new(0.5).unwrap();
        for (window, plus, minus) in [(weak, E, I), (strong, I, E)] {
            assert_eq!(rule().updated(plus, window, half).get(), 0.75);
            assert_eq!(rule().updated(minus, window, half).get(), 0.25);
            assert_eq!(rule().updated(minus, window, Weight::ZERO), Weight::ZERO);
            assert_eq!(
                rule().select([
                    (NeuronId(5), minus, window),
                    (NeuronId(4), plus, window),
                    (NeuronId(2), plus, window)
                ]),
                Some(NeuronId(2))
            );
        }
        let mut signed = PairingEvidence::default();
        signed.observe(-1., 0., 1.).unwrap();
        assert_eq!(signed, strong);
    }

    #[test]
    fn silent_equal_and_immature_responses_do_not_form_contacts() {
        let mut w = PairingEvidence::default();
        let two = PairingRule {
            min_samples: 2,
            ..rule()
        };
        assert_eq!(rule().score(E, w), None);
        w.observe(0., 1., 0.).unwrap();
        assert_eq!(two.score(E, w), None);
        w.observe(2., 2., 2.).unwrap();
        assert_eq!(two.score(E, w), Some(0.));
        assert_eq!(two.select([(NeuronId(1), I, w)]), None);
        w.observe(1., 0., 1.).unwrap();
        assert!((two.updated(E, w, Weight::ZERO).get() - 0.0625).abs() < 1e-7);
        let boundary = PairingRule {
            min_score: 0.5,
            ..two
        };
        assert_eq!(boundary.select([(NeuronId(1), E, w)]), None);
    }

    #[test]
    fn finite_extremes_project_and_bad_samples_are_atomic() {
        let mut w = PairingEvidence::default();
        w.observe(1., -f32::MAX, f32::MAX).unwrap();
        assert_eq!(rule().updated(E, w, Weight::ZERO).get(), 1.);
        let before = w;
        for (a, b, c) in [
            (f32::NAN, 0., 0.),
            (1., f32::INFINITY, 0.),
            (0., 0., f32::NEG_INFINITY),
        ] {
            assert_eq!(w.observe(a, b, c), Err(PairingError::NonFiniteObservation));
            assert_eq!(w, before);
        }
        w.samples = usize::MAX;
        assert_eq!(
            w.observe(1., 0., 1.),
            Err(PairingError::SampleCountExhausted)
        );
        for (n, q, s, r, cap) in [
            (0, 1., 0., 1., 1.),
            (1, 0., 0., 1., 1.),
            (1, 1., -1., 1., 1.),
            (1, 1., 0., f32::NAN, 1.),
            (1, 1., 0., 1., 0.),
        ] {
            assert_eq!(
                PairingRule::new(n, q, s, r, Weight::new(cap).unwrap()),
                Err(PairingError::InvalidRule)
            );
        }
    }
}
