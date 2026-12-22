//! Weight publication policy, independent of pair timing and neuronal dynamics.
use super::WeightBounds;
use super::metaplasticity::LocalMetaplasticity;
use crate::{core::NeuronRole, primitives::Weight};

/// Independent fractions of proposed potentiation and depression.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    feature = "checkpoint",
    serde(try_from = "[f32; 2]", into = "[f32; 2]")
)]
pub struct PlasticityScale {
    potentiation: f32,
    depression: f32,
}

// Construction and deserialization reject NaN.
impl Eq for PlasticityScale {}

impl PlasticityScale {
    pub fn new(potentiation: f32, depression: f32) -> Result<Self, &'static str> {
        if !(0. ..=1.).contains(&potentiation) || !(0. ..=1.).contains(&depression) {
            return Err("plasticity scales must lie in 0..=1");
        }
        Ok(Self {
            potentiation: potentiation.max(0.),
            depression: depression.max(0.),
        })
    }

    /// Combine independent synaptic and cellular or regional scales by sign.
    pub fn compose(self, other: Self) -> Self {
        Self {
            potentiation: self.potentiation * other.potentiation,
            depression: self.depression * other.depression,
        }
    }

    /// Scale the requested signed weight change before numerical publication.
    pub fn scale(self, delta: f64) -> f64 {
        let fraction = if delta < 0. {
            self.depression
        } else {
            self.potentiation
        };
        f64::from(fraction) * delta
    }
}

impl TryFrom<[f32; 2]> for PlasticityScale {
    type Error = &'static str;

    fn try_from([potentiation, depression]: [f32; 2]) -> Result<Self, Self::Error> {
        Self::new(potentiation, depression)
    }
}

impl From<PlasticityScale> for [f32; 2] {
    fn from(scale: PlasticityScale) -> Self {
        [scale.potentiation, scale.depression]
    }
}

/// How a local rule publishes its requested delta to a transmitted f32 weight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum WeightUpdateMode {
    /// Historical rounded delta and f32 addition, without compensation.
    #[default]
    DirectF32,
    /// Preserve unpublished signed mass locally until f32 publication can change.
    Accumulated,
}

/// Selection or scaling of requested contributions before carry and bounds.
/// Eligibility, chemistry, pair timing and neural dynamics remain unchanged.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum WeightContribution {
    #[default]
    All,
    PotentiatingOnly,
    DepressingOnly,
    /// Apply sign-dependent scaling to incoming weight updates for this role.
    /// Keep this variant after the original checkpoint discriminants.
    PostsynapticRole {
        role: NeuronRole,
        scale: PlasticityScale,
    },
}
impl WeightContribution {
    pub fn retain(self, delta: f64) -> f64 {
        match self {
            Self::All | Self::PostsynapticRole { .. } => delta,
            Self::PotentiatingOnly => delta.max(0.),
            Self::DepressingOnly => delta.min(0.),
        }
    }

    pub(crate) fn retain_for(self, delta: f64, target: Option<NeuronRole>) -> f64 {
        match self {
            Self::PostsynapticRole { role, scale } if target == Some(role) => scale.scale(delta),
            _ => self.retain(delta),
        }
    }
}

// The first four tags and payloads are the previous WeightContribution wire format.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum ContributionPolicy {
    #[default]
    All,
    PotentiatingOnly,
    DepressingOnly,
    PostsynapticRole {
        role: NeuronRole,
        scale: PlasticityScale,
    },
    Adaptive(LocalMetaplasticity),
}

impl From<WeightContribution> for ContributionPolicy {
    fn from(filter: WeightContribution) -> Self {
        match filter {
            WeightContribution::All => Self::All,
            WeightContribution::PotentiatingOnly => Self::PotentiatingOnly,
            WeightContribution::DepressingOnly => Self::DepressingOnly,
            WeightContribution::PostsynapticRole { role, scale } => {
                Self::PostsynapticRole { role, scale }
            }
        }
    }
}

impl ContributionPolicy {
    pub(crate) const fn fixed(&self) -> WeightContribution {
        match self {
            Self::All | Self::Adaptive(_) => WeightContribution::All,
            Self::PotentiatingOnly => WeightContribution::PotentiatingOnly,
            Self::DepressingOnly => WeightContribution::DepressingOnly,
            Self::PostsynapticRole { role, scale } => WeightContribution::PostsynapticRole {
                role: *role,
                scale: *scale,
            },
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Publication {
    pub weight: Weight,
    pub residual: f64,
    pub clipped_delta: f64,
    pub rounding_error: f64,
}

pub(crate) fn publish(
    weight: Weight,
    residual: f64,
    delta: f64,
    bounds: WeightBounds,
    mode: WeightUpdateMode,
) -> Publication {
    let old = f64::from(weight.get());
    let low = f64::from(bounds.min().get()) - old;
    let high = f64::from(bounds.max().get()) - old;
    match mode {
        WeightUpdateMode::DirectF32 => {
            let cast = delta.clamp(-f64::from(f32::MAX), f64::from(f32::MAX)) as f32;
            let next = bounds.apply_delta(weight, cast);
            let actual = f64::from(next.get()) - old;
            // The part of the step that the bounds reject.
            let clipped = delta - delta.clamp(low, high);
            // Everything else that did not reach the weight: the rounding of the
            // f32 publication and the damping of the soft landing. It is
            // rejected and never retained as hidden debt.
            let rounding = delta - actual - clipped;
            Publication {
                weight: next,
                residual,
                clipped_delta: clipped,
                rounding_error: rounding,
            }
        }
        WeightUpdateMode::Accumulated => {
            // Sum near zero first. Contributions below even an f64 ULP of
            // the visible weight still survive in the independent carry.
            let pending = residual + delta;
            let allowed = pending.clamp(low, high);
            // Publish with the soft landing: the weight approaches the bound
            // continuously instead of jumping onto it.
            let next = bounds.soft_update(weight, allowed as f32);
            let actual = f64::from(next.get()) - old;
            // The part of the allowed step that the soft landing damped stays
            // in the carry and is offered again with the next publication.
            let carry = allowed - actual;
            Publication {
                weight: next,
                residual: carry,
                clipped_delta: pending - allowed,
                rounding_error: delta - actual - (carry - residual) - (pending - allowed),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn independent_plasticity_scales_compose_and_reject_invalid_values() {
        let synapse = PlasticityScale::new(0.5, 0.25).unwrap();
        let neuron = PlasticityScale::new(0.25, 0.0).unwrap();
        let region = PlasticityScale::new(0.25, 1.0).unwrap();
        let combined = synapse.compose(neuron).compose(region);
        assert_eq!(combined.scale(2.0), 0.0625);
        assert_eq!(combined.scale(-2.0), 0.0);
        assert!(PlasticityScale::new(f32::NAN, 1.0).is_err());
        assert!(PlasticityScale::new(1.0, 1.01).is_err());
        #[cfg(feature = "checkpoint")]
        {
            assert!(serde_json::from_str::<PlasticityScale>("[1.0,-0.5]").is_err());
            let encoded = serde_json::to_string(&combined).unwrap();
            assert_eq!(
                serde_json::from_str::<PlasticityScale>(&encoded).unwrap(),
                combined
            );
        }
    }
    #[test]
    fn wide_dynamic_ranges_stay_inside_the_f32_bounds() {
        let bounds = WeightBounds::new(0.2, f32::MAX).unwrap();
        let result = publish(
            Weight::new(f32::MAX).unwrap(),
            0.,
            -f64::from(f32::MAX),
            bounds,
            WeightUpdateMode::Accumulated,
        );
        // The soft landing approaches the lower bound; it never leaves it.
        assert!(result.weight.get() >= bounds.min().get());
        assert!(result.weight.get().is_finite());
        assert!(result.residual.is_finite());
    }
    #[test]
    fn signed_carry_cancels_and_clipped_mass_never_becomes_future_debt() {
        let bounds = WeightBounds::new(0., 2.).unwrap();
        let start = Weight::new(0.5).unwrap();
        let up = publish(start, 0., 1e-12, bounds, WeightUpdateMode::Accumulated);
        let down = publish(
            up.weight,
            up.residual,
            -1e-12,
            bounds,
            WeightUpdateMode::Accumulated,
        );
        assert_eq!(down.weight, start);
        assert_eq!(down.residual, 0.);
        let top = publish(
            Weight::new(2.).unwrap(),
            0.,
            1e-12,
            bounds,
            WeightUpdateMode::Accumulated,
        );
        assert_eq!(top.residual, 0.);
        assert_eq!(top.clipped_delta, 1e-12);
        let reverse = publish(
            top.weight,
            top.residual,
            -1e-12,
            bounds,
            WeightUpdateMode::Accumulated,
        );
        assert!(reverse.residual < 0.);
        assert_eq!(reverse.clipped_delta, 0.);
    }
}
