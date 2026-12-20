//! Additive, reparameterized noise for continuous neurons.

/// Standardized noise distributions supported by iterative execution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum NoiseDistribution {
    /// Centered uniform noise with unit variance.
    Uniform,
    /// Standard normal noise generated with the Box–Muller transform.
    Gaussian,
}

/// An enabled noise source. A zero deviation keeps sampling active so it can
/// still receive a gradient. Use `None` on the neuron to disable noise.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct AdditiveNoise {
    pub distribution: NoiseDistribution,
    pub deviation: f32,
}

impl AdditiveNoise {
    pub(crate) fn is_valid(self) -> bool {
        self.deviation.is_finite() && self.deviation >= 0.0
    }

    pub(crate) fn sample(self, mut unit: impl FnMut() -> f64) -> f32 {
        match self.distribution {
            NoiseDistribution::Uniform => ((2.0 * unit() - 1.0) * 3.0_f64.sqrt()) as f32,
            NoiseDistribution::Gaussian => {
                let radius = (-2.0 * unit().ln()).sqrt();
                let angle = std::f64::consts::TAU * unit();
                (radius * angle.cos()) as f32
            }
        }
    }
}
