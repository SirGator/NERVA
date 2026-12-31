//! A sampled, centered input–voltage model. The caller supplies local,
//! normalized observations, never a target or a desired firing decision.
//! Advance the postsynaptic mean once, then reuse the innovation on all
//! incoming contacts. Skipping both operations freezes the entire state.
//!
//! The mean and evidence filters use exponential steps with held samples.
//! This is a split discrete system, not an exact solution of the coupled ODE.
//! Opposite polarities interpret the same correlation with opposite signs.
//! A correlation is not evidence that a contact is functionally useful.

use crate::{core::Polarity, primitives::Weight};

#[derive(Clone, Copy, Debug)]
pub struct CenteredDynamics {
    mean_gain: f32,
    evidence_gain: f32,
    step: f32,
    ceiling: Weight,
}

/// One shared baseline per target. Initialize with its first sample.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct VoltageMean(f32);

/// Two floats per contact. The published magnitude stays in the synapse.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct Contact {
    input_mean: f32,
    evidence: f32,
}

fn unit(x: f32) -> bool {
    (0.0..=1.0).contains(&x)
}
fn blend(old: f32, sample: f32, gain: f32) -> f32 {
    // Use the exact endpoint for the instantaneous (no evidence memory) arm.
    if gain == 1.0 {
        return sample;
    }
    (old + gain * (sample - old)).clamp(old.min(sample), old.max(sample))
}

impl VoltageMean {
    pub fn new(voltage: f32) -> Result<Self, &'static str> {
        if !unit(voltage) {
            return Err("expected normalized voltage");
        }
        Ok(Self(voltage))
    }

    /// Return the deviation from the *previous* mean.
    pub fn observe(&mut self, rule: &CenteredDynamics, voltage: f32) -> Result<f32, &'static str> {
        if !unit(voltage) || !unit(self.0) {
            return Err("invalid normalized voltage or mean");
        }
        let residual = voltage - self.0;
        self.0 = blend(self.0, voltage, rule.mean_gain);
        Ok(residual)
    }
}

impl Contact {
    pub fn new(input: f32) -> Result<Self, &'static str> {
        if !unit(input) {
            return Err("expected normalized input");
        }
        Ok(Self {
            input_mean: input,
            evidence: 0.,
        })
    }
    pub fn evidence(self) -> f32 {
        self.evidence
    }
}

impl CenteredDynamics {
    /// `step` is a fraction per sample. `None` uses the instantaneous
    /// centered product. Times are positive and in the same units.
    pub fn new(
        interval: f32,
        mean_tau: f32,
        evidence_tau: Option<f32>,
        step: f32,
        ceiling: Weight,
    ) -> Result<Self, &'static str> {
        let valid = |x: f32| x.is_finite() && x > 0.;
        if !valid(interval)
            || !valid(mean_tau)
            || evidence_tau.is_some_and(|x| !valid(x))
            || !unit(step)
            || !valid(ceiling.get())
        {
            return Err("invalid centered dynamics parameters");
        }
        let gain = |tau: f32| -(-interval / tau).exp_m1();
        let mean_gain = gain(mean_tau);
        let evidence_gain = evidence_tau.map_or(1., gain);
        if mean_gain == 0. || evidence_gain == 0. {
            return Err("unrepresentable filter gain");
        }
        Ok(Self {
            mean_gain,
            evidence_gain,
            step,
            ceiling,
        })
    }

    /// One local transition. `gate=0` prevents weight changes but still
    /// observes the input. Invalid samples leave the contact unchanged.
    pub fn advance(
        &self,
        state: &mut Contact,
        input: f32,
        voltage_residual: f32,
        polarity: Polarity,
        gate: f32,
        weight: Weight,
    ) -> Result<Weight, &'static str> {
        if !unit(input)
            || !unit(voltage_residual.abs())
            || !unit(gate)
            || !unit(state.input_mean)
            || !unit(state.evidence.abs())
            || !weight.is_finite()
            || weight > self.ceiling
        {
            return Err("invalid centered contact, sample or weight");
        }
        let product = (input - state.input_mean) * voltage_residual;
        let evidence = blend(state.evidence, product, self.evidence_gain);
        let signed = polarity.sign() * evidence;
        let target = if signed > 0. { self.ceiling.get() } else { 0. };
        let next = blend(weight.get(), target, self.step * gate * signed.abs());
        state.input_mean = blend(state.input_mean, input, self.mean_gain);
        state.evidence = evidence;
        Ok(Weight::new(next).expect("convex combination of finite magnitudes"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Polarity::*;
    fn weight(x: f32) -> Weight {
        Weight::new(x).unwrap()
    }
    fn rule(tau: Option<f32>) -> CenteredDynamics {
        CenteredDynamics::new(1., 2., tau, 0.5, weight(2.)).unwrap()
    }
    #[test]
    fn signs_are_mirrored_and_zero_evidence_retains_memory() {
        for (p, s) in [(Excitatory, 1.), (Inhibitory, -1.)] {
            let mut c = Contact::new(0.).unwrap();
            let d = rule(None);
            let mut mean = VoltageMean::new(0.).unwrap();
            let b = mean.observe(&d, 1.).unwrap();
            let w = d.advance(&mut c, 1., b, p, 1., weight(1.)).unwrap();
            assert_eq!(w.get(), 1. + 0.5 * s);
            assert_eq!(d.advance(&mut c, 0., 0., p, 1., w).unwrap(), w);
        }
    }
    #[test]
    fn gate_and_freeze_are_distinct_and_invalid_observations_are_atomic() {
        let mut c = Contact::new(0.).unwrap();
        let d = rule(Some(2.));
        let w = weight(1.);
        assert_eq!(d.advance(&mut c, 1., 1., Excitatory, 0., w).unwrap(), w);
        let saved = c;
        assert!(c.evidence() > 0.);
        for bad in [-0.1, 1.1, f32::NAN, f32::INFINITY] {
            assert!(d.advance(&mut c, bad, 0., Excitatory, 1., w).is_err());
            assert!(d.advance(&mut c, 1., 0., Excitatory, bad, w).is_err());
            assert_eq!(saved, c);
        }
        assert!(d.advance(&mut c, 0., 0., Excitatory, 1., w).unwrap() > w);
        assert!(c.evidence() < saved.evidence());
    }
    #[test]
    fn repeated_samples_stay_bounded() {
        for p in [Excitatory, Inhibitory] {
            let d = rule(Some(3.));
            let mut c = Contact::new(0.).unwrap();
            let mut w = weight(0.);
            let mut v = VoltageMean::new(0.).unwrap();
            for i in 0..100_000 {
                let b = v.observe(&d, (i % 7) as f32 / 6.).unwrap();
                w = d
                    .advance(&mut c, (i % 11) as f32 / 10., b, p, 1., w)
                    .unwrap();
                assert!(w.get() <= 2. && c.evidence().abs() <= 1.);
            }
        }
        assert!(CenteredDynamics::new(0., 2., None, 0.5, weight(1.)).is_err());
        assert!(CenteredDynamics::new(1., 2., Some(f32::NAN), 0.5, weight(1.)).is_err());
    }
}
