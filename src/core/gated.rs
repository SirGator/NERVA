//! Input- and state-dependent update gate for continuous neurons.

/// Coefficients of the logistic gate's affine score.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct UpdateGate {
    /// Coefficient of the previous neuron activity.
    pub recurrent: f32,
    /// Coefficient of the aggregated input.
    pub input: f32,
    /// Gate score at zero input and zero activity.
    pub bias: f32,
}

impl UpdateGate {
    pub fn is_finite(self) -> bool {
        self.recurrent.is_finite() && self.input.is_finite() && self.bias.is_finite()
    }

    pub(super) fn score(self, previous: f32, input: f32) -> f32 {
        self.recurrent * previous + self.input * input + self.bias
    }
}
