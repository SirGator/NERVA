//! Proportional consolidation of a receiver's selected incoming contacts.
//!
//! Collect magnitudes from a single frozen set, then apply one factor to
//! every member of that same set. This preserves relative magnitudes and
//! presynaptic signs up to floating point rounding. This calculation does
//! not edit the graph or alter the runtime's excitatory STDP competition.

use crate::{core::Polarity, primitives::Weight};

/// Reference used for the receiver's target magnitude. The signed difference
/// is a proxy for equally active nonnegative sources, not a measured current.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MassBasis {
    Total,
    Excitation,
    Difference,
}

/// Sufficient statistics for one postsynaptic population of contacts.
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct AfferentMass {
    excitatory: f64,
    inhibitory: f64,
    peak: f64,
}

impl AfferentMass {
    /// Accumulate an unsigned magnitude using the source's polarity.
    pub fn observe(&mut self, sign: Polarity, weight: Weight) {
        let w = f64::from(weight.get());
        match sign {
            Polarity::Excitatory => self.excitatory += w,
            Polarity::Inhibitory => self.inhibitory += w,
        }
        self.peak = self.peak.max(w);
    }

    pub fn magnitude(self, basis: MassBasis) -> f64 {
        match basis {
            MassBasis::Total => self.excitatory + self.inhibitory,
            MassBasis::Excitation => self.excitatory,
            MassBasis::Difference => self.excitatory - self.inhibitory,
        }
    }

    /// Maximum common multiplier allowed by both bounds. A silent population
    /// stays silent under any finite multiplier, so use the identity there.
    pub fn limit(self, total: Weight, per_contact: Weight) -> f64 {
        if self.peak == 0. {
            return 1.;
        }
        (f64::from(total.get()) / self.magnitude(MassBasis::Total))
            .min(f64::from(per_contact.get()) / self.peak)
    }

    /// Target the requested magnitude subject to the two upper bounds.
    /// A nonpositive reference requests no change beyond enforcing caps.
    /// Multiply in f64 before converting each resulting weight back to f32.
    pub fn factor(
        self,
        basis: MassBasis,
        target: Weight,
        total: Weight,
        per_contact: Weight,
    ) -> f64 {
        let value = self.magnitude(basis);
        let desired = if value > 0. {
            f64::from(target.get()) / value
        } else {
            1.
        };
        desired.min(self.limit(total, per_contact))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use MassBasis::*;
    use Polarity::*;

    fn w(x: f32) -> Weight {
        Weight::new(x).unwrap()
    }

    #[test]
    fn one_factor_keeps_polarities_and_honors_both_bounds() {
        let mut m = AfferentMass::default();
        for _ in 0..3 {
            m.observe(Excitatory, w(0.125));
        }
        m.observe(Inhibitory, w(0.125));
        assert_eq!(m.factor(Total, w(0.75), w(2.), w(1.)), 1.5);
        assert_eq!(m.factor(Excitation, w(0.75), w(2.), w(1.)), 2.);
        assert_eq!(m.factor(Difference, w(0.75), w(2.), w(1.)), 3.);
        assert_eq!(m.factor(Difference, w(0.75), w(1.), w(1.)), 2.);
        assert_eq!(m.factor(Difference, w(0.75), w(2.), w(0.125)), 1.);
        assert_eq!(m.factor(Difference, Weight::ZERO, w(2.), w(1.)), 0.);
    }

    #[test]
    fn no_recruitment_from_silence_or_negative_reference() {
        let mut m = AfferentMass::default();
        m.observe(Excitatory, Weight::ZERO);
        assert_eq!(m.limit(Weight::ZERO, Weight::ZERO), 1.);
        m.observe(Inhibitory, w(1.));
        assert_eq!(m.factor(Excitation, w(1.), w(1.), w(1.)), 1.);
        assert_eq!(m.factor(Difference, w(1.), w(0.5), w(1.)), 0.5);
        m.observe(Excitatory, w(1.));
        assert_eq!(m.factor(Difference, w(1.), w(3.), w(2.)), 1.);
    }

    #[test]
    fn bounded_factors_are_finite_even_for_tiny_sources() {
        for x in [f32::from_bits(1), f32::MIN_POSITIVE, 0.001, 1., f32::MAX] {
            let mut m = AfferentMass::default();
            m.observe(Excitatory, w(x));
            let gain = m.factor(Total, Weight::MAX, Weight::MAX, w(0.25));
            assert!(gain.is_finite());
            assert_eq!((f64::from(x) * gain) as f32, 0.25);
        }
    }
}
