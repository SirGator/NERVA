//! Greedy recruitment among competing sources at one receiver.
//!
//! The temporary local window never enters the execution state. An
//! existing response predictor estimates what a candidate explains. The
//! presynaptic sign matters for eligibility, and cancels in the prediction
//! because both the centered activity and the slope carry that sign.
use super::{CenteredPairing, NeuronId, PairingError, PairingRule, Polarity};
use crate::development::LocalResponse;
use std::collections::BTreeSet;

impl PairingRule {
    /// Select up to `slots` distinct, missing sources for the same receiver.
    ///
    /// The caller supplies one (free, paired) sample per episode, and the
    /// preceding local activity at each admissible source in that order.
    /// Source IDs must be unique. At gain zero this is repeated centered
    /// [selection](Self::select) without replacement. At a positive gain
    /// up to one, each choice discounts its regularized linear prediction
    /// of the paired-minus-free response before scoring the next candidate.
    /// Recruitment never changes a weight, inserts an edge or runs the graph.
    ///
    /// At most O(candidates + samples) scratch storage and
    /// O(slots × candidates × samples) scoring work. Use bounded training
    /// windows with local pools. No all-pairs covariance matrix is needed.
    pub fn select_complementary<'a>(
        self,
        pairs: &[(f32, f32)],
        missing: impl IntoIterator<Item = (NeuronId, Polarity, &'a [f32])>,
        slots: usize,
        gain: f32,
    ) -> Result<Vec<NeuronId>, PairingError> {
        self.recruit(pairs, missing, slots, gain, 0., None)
    }

    /// As [select_complementary](Self::select_complementary), retaining
    /// the specified fraction of the constant response during selection
    /// and in the fitted contribution of each source. A positive level
    /// uses the raw source in that contribution, so later rounds see
    /// the resulting change in mean as well as covariance.
    pub fn select_complementary_with_level<'a>(
        self,
        pairs: &[(f32, f32)],
        missing: impl IntoIterator<Item = (NeuronId, Polarity, &'a [f32])>,
        slots: usize,
        gain: f32,
        level: f32,
    ) -> Result<Vec<NeuronId>, PairingError> {
        self.recruit(pairs, missing, slots, gain, level, None)
    }

    /// Diagnostic replay of the polarities of an earlier recruitment.
    ///
    /// The pattern specifies only the sign in each round. Candidates,
    /// activities, ranking, and residuals belong to the receiving experiment.
    /// No source is forced across the evidence threshold. If a round has no
    /// eligible source, the result is the matched prefix. Compare its length
    /// to the input pattern before claiming matched counts. Passing the signs
    /// of an unconstrained run on the same data reproduces all choices.
    pub fn select_complementary_matched<'a>(
        self,
        pairs: &[(f32, f32)],
        missing: impl IntoIterator<Item = (NeuronId, Polarity, &'a [f32])>,
        pattern: &[Polarity],
        gain: f32,
    ) -> Result<Vec<NeuronId>, PairingError> {
        self.recruit(pairs, missing, pattern.len(), gain, 0., Some(pattern))
    }

    fn recruit<'a>(
        self,
        pairs: &[(f32, f32)],
        missing: impl IntoIterator<Item = (NeuronId, Polarity, &'a [f32])>,
        slots: usize,
        gain: f32,
        level: f32,
        pattern: Option<&[Polarity]>,
    ) -> Result<Vec<NeuronId>, PairingError> {
        if !(0.0..=1.0).contains(&gain) || !(0.0..=1.0).contains(&level) {
            return Err(PairingError::InvalidRule);
        }
        let mut sources: Vec<_> = missing.into_iter().collect();
        let mut seen = BTreeSet::new();
        if sources
            .iter()
            .any(|(id, _, x)| x.len() != pairs.len() || !seen.insert(*id))
        {
            return Err(PairingError::InvalidRule);
        }
        if pairs.iter().any(|(f, z)| !f.is_finite() || !z.is_finite())
            || sources
                .iter()
                .any(|(_, _, x)| x.iter().any(|a| !a.is_finite()))
        {
            return Err(PairingError::NonFiniteObservation);
        }
        let count = slots.min(sources.len());
        if count == 0 || pairs.len() < self.min_samples {
            return Ok(vec![]);
        }
        let mut selected = Vec::with_capacity(count);
        let mut remaining = pairs.to_vec();
        let mut scores = Vec::with_capacity(sources.len());
        for index in 0..count {
            scores.clear();
            for &(id, sign, x) in &sources {
                if pattern.is_some_and(|p| p[index] != sign) {
                    continue;
                }
                let mut local = CenteredPairing::default();
                for (&a, &(f, z)) in x.iter().zip(&remaining) {
                    local.observe(a, f, z)?;
                }
                scores.push((id, sign, local.evidence_with_level(level)?));
            }
            let Some(id) = self.select(scores.iter().copied()) else {
                break;
            };
            let which = sources.iter().position(|v| v.0 == id).unwrap();
            let (_, _, x) = sources.swap_remove(which);
            selected.push(id);
            if gain > 0. && index + 1 < count {
                if level == 0. {
                    discount(&mut remaining, x, gain, self.regularizer)?;
                } else {
                    // Both fitted slope and source carry the polarity,
                    // so their product uses the unsigned moments.
                    let evidence = scores.iter().find(|e| e.0 == id).unwrap().2;
                    let (g, q) = self.moments(Polarity::Excitatory, evidence).unwrap();
                    let step = f64::from(gain) * g / q;
                    for (r, &u) in remaining.iter_mut().zip(x) {
                        let next = (f64::from(r.1) - f64::from(r.0) - step * f64::from(u)) as f32;
                        if !next.is_finite() {
                            return Err(PairingError::NonFiniteObservation);
                        }
                        *r = (0., next);
                    }
                }
            }
        }
        Ok(selected)
    }
}

fn discount(
    pairs: &mut [(f32, f32)],
    x: &[f32],
    gain: f32,
    penalty: f32,
) -> Result<(), PairingError> {
    let mut estimate = LocalResponse::<1>::default();
    for (&u, &(f, z)) in x.iter().zip(pairs.iter()) {
        estimate.observe(&[u], z - f)?;
    }
    let mean = estimate.estimate(&[0.], 0., penalty)?;
    for (pair, &u) in pairs.iter_mut().zip(x) {
        let contribution = estimate.estimate(&[u], gain, penalty)? - mean;
        *pair = (0., (pair.1 - pair.0) - contribution);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::primitives::Weight;
    use Polarity::{Excitatory as E, Inhibitory as I};
    fn rule() -> PairingRule {
        PairingRule::new(4, 0.01, 1e-6, 0.01, Weight::new(0.25).unwrap()).unwrap()
    }

    #[test]
    fn residual_favors_the_complementary_inhibitory_contact() -> Result<(), PairingError> {
        let pairs = [(0., 1.), (0., 0.), (0., 3.), (0., 2.)];
        let x = [0., 0., 1., 1.];
        let y = [0., 1., 0., 1.];
        let candidates = [
            (NeuronId(3), I, &y[..]),
            (NeuronId(2), E, &x[..]),
            (NeuronId(1), E, &x[..]),
        ];
        let select = |gain| rule().select_complementary(&pairs, candidates, 2, gain);
        assert_eq!(select(0.)?, [NeuronId(1), NeuronId(2)]);
        assert_eq!(select(1.)?, [NeuronId(1), NeuronId(3)]);
        let mut shuffled = candidates;
        shuffled.reverse();
        assert_eq!(
            rule().select_complementary(&pairs, shuffled, 2, 1.)?,
            select(1.)?
        );
        let negative: Vec<_> = pairs.iter().map(|&(f, z)| (z, f)).collect();
        let opposite = candidates.map(|(i, p, x)| (i, if p == I { E } else { I }, x));
        assert_eq!(
            rule().select_complementary(&negative, opposite, 2, 1.)?,
            select(1.)?
        );
        Ok(())
    }

    #[test]
    fn matching_replays_only_signs_and_stops_before_an_ineligible_source()
    -> Result<(), PairingError> {
        let pairs = [(0., 1.), (0., 0.), (0., 3.), (0., 2.)];
        let x = [0., 0., 1., 1.];
        let y = [0., 1., 0., 1.];
        let sources = [
            (NeuronId(3), I, &y[..]),
            (NeuronId(2), E, &x[..]),
            (NeuronId(1), E, &x[..]),
            (NeuronId(4), I, &x[..]),
        ];
        let natural = rule().select_complementary(&pairs, sources, 2, 1.)?;
        let replay = |p: &[Polarity]| {
            rule().select_complementary_matched(&pairs, sources.into_iter().rev(), p, 1.)
        };
        assert_eq!(replay(&[E, I])?, natural);
        assert_eq!(replay(&[I, E])?, [NeuronId(3), NeuronId(1)]);
        assert_eq!(replay(&[I, I, E])?, [NeuronId(3)]);
        assert!(replay(&[])?.is_empty());
        // After the first E, the remaining E cannot match the threshold
        // of a more selective rule, even when a pattern calls for it.
        let strict = PairingRule::new(4, 0.01, 0.2, 0.01, Weight::new(0.25).unwrap())?;
        assert_eq!(
            strict.select_complementary_matched(&pairs, sources, &[E, E], 1.)?,
            [NeuronId(1)]
        );
        Ok(())
    }

    #[test]
    fn inhibitory_source_crosses_threshold_at_the_proved_gain() -> Result<(), PairingError> {
        // Same four observations and regularization as in the
        // NERVA.Development.Complementary Lean example.
        let responses = [(0., 1.), (0., 0.), (0., 2.01), (0., 1.01)];
        let x = [0., 0., 1., 1.];
        let y = [0., 1., 1., 2.];
        let sources = [(NeuronId(5), E, &x[..]), (NeuronId(6), I, &y[..])];
        let select = |gain| rule().select_complementary(&responses, sources, 2, gain);
        assert_eq!(select(0.)?, [NeuronId(5)]);
        assert_eq!(select(1. / 16.)?, [NeuronId(5), NeuronId(6)]);
        Ok(())
    }

    #[test]
    fn a_tonic_source_only_competes_if_the_level_counts_and_updates_the_residual() {
        let pairs = [(0., 1.); 4];
        let constant = [1.; 4];
        let candidates = [
            (NeuronId(1), E, &constant[..]),
            (NeuronId(2), E, &constant[..]),
        ];
        let r = PairingRule::new(4, 0.01, 0.1, 0.01, Weight::new(0.25).unwrap()).unwrap();
        let select = |a, g| r.select_complementary_with_level(&pairs, candidates, 2, g, a);
        assert_eq!(
            select(0., 1.),
            r.select_complementary(&pairs, candidates, 2, 1.)
        );
        assert!(select(0., 1.).unwrap().is_empty());
        assert_eq!(select(0.5, 0.).unwrap(), [NeuronId(1), NeuronId(2)]);
        assert_eq!(select(0.5, 1.).unwrap(), [NeuronId(1)]);
        assert_eq!(select(f32::NAN, 1.), Err(PairingError::InvalidRule));
    }

    #[test]
    fn complementary_selection_rejects_misaligned_or_ambiguous_evidence() {
        let v = [(0., 0.); 4];
        let src = (NeuronId(1), E, &[0.; 4][..]);
        let bad = Err(PairingError::InvalidRule);
        for gain in [f32::NAN, -1., 1.01] {
            assert_eq!(rule().select_complementary(&v, [src], 1, gain), bad);
        }
        assert_eq!(rule().select_complementary(&v, [src, src], 2, 1.), bad);
        assert_eq!(rule().select_complementary(&v[..3], [src], 1, 1.), bad);
        assert_eq!(
            rule().select_complementary(&v, [(src.0, E, &[f32::NAN; 4][..])], 1, 1.),
            Err(PairingError::NonFiniteObservation)
        );
        assert_eq!(
            rule().select_complementary(&[(f32::INFINITY, 0.); 4], [src], 1, 1.),
            Err(PairingError::NonFiniteObservation)
        );
    }

    #[test]
    fn slots_are_an_upper_bound_and_weak_or_ineligible_sources_stay_absent()
    -> Result<(), PairingError> {
        let x = &[0., 0., 1., 1.][..];
        let r = [(0., 0.), (1., 1.), (0., 1.), (1., 2.)];
        assert_eq!(
            rule().select_complementary(&r, [(NeuronId(9), I, x)], 2, 0.5)?,
            vec![]
        );
        let candidate = [(NeuronId(4), E, x)];
        assert_eq!(
            rule().select_complementary(&r, candidate, usize::MAX, 1.)?,
            [NeuronId(4)]
        );
        assert_eq!(rule().select_complementary(&r, candidate, 0, 0.)?, vec![]);
        assert_eq!(
            rule().select_complementary(&r[..3], [(NeuronId(4), E, &x[..3])], 1, 1.)?,
            vec![]
        );
        Ok(())
    }
}
