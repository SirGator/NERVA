//! Continuous differentiable neuron dynamics.
//!
//! Independent of biological time, spikes and refractory periods.

use super::{gated::UpdateGate, stochastic::AdditiveNoise};

mod drift;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum Activation {
    Identity,
    Tanh,
    Relu,
    Silu,
}

impl Activation {
    pub fn forward(self, x: f32) -> f32 {
        match self {
            Self::Identity => x,
            Self::Tanh => x.tanh(),
            Self::Relu => x.max(0.0),
            Self::Silu => x * sigmoid(x),
        }
    }

    pub fn derivative(self, x: f32) -> f32 {
        match self {
            Self::Identity => 1.0,
            Self::Tanh => {
                let y = x.tanh();
                1.0 - y * y
            }
            Self::Relu => {
                if x > 0.0 {
                    1.0
                } else {
                    0.0
                }
            }
            Self::Silu => {
                let s = sigmoid(x);
                s + x * s * (1.0 - s)
            }
        }
    }
}

fn sigmoid(x: f32) -> f32 {
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// An optional second state driven by the neuron's aggregated input.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct SlowState {
    /// Carry coefficient of the previous slow state.
    pub retention: f32,
    /// Coefficient of the input driving the slow state.
    pub input_gain: f32,
    /// Contribution of the new slow state to the activation candidate.
    pub coupling: f32,
}

impl SlowState {
    fn is_finite(self) -> bool {
        self.retention.is_finite() && self.input_gain.is_finite() && self.coupling.is_finite()
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousParams {
    pub memory: f32,
    pub bias: f32,
    pub activation: Activation,
    /// Interpolates between the previous activity and the activated candidate.
    #[cfg_attr(feature = "checkpoint", serde(default))]
    pub gate: Option<UpdateGate>,
    /// Enables an independent state in addition to the observable activity.
    #[cfg_attr(feature = "checkpoint", serde(default))]
    pub slow: Option<SlowState>,
    /// Adds sampled noise to the activation candidate's pre-activation.
    #[cfg_attr(feature = "checkpoint", serde(default))]
    pub noise: Option<AdditiveNoise>,
}

impl Default for ContinuousParams {
    fn default() -> Self {
        Self {
            memory: 0.0,
            bias: 0.0,
            activation: Activation::Tanh,
            gate: None,
            slow: None,
            noise: None,
        }
    }
}

/// Numerical input of one continuous cell transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousInput {
    pub previous: f32,
    pub previous_slow: f32,
    pub input: f32,
    pub noise_sample: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousStep {
    pub previous: f32,
    pub pre_activation: f32,
    pub output: f32,
    pub slow: f32,
    previous_slow: f32,
    slow_retention: f32,
    memory: f32,
    input: f32,
    gate_score: Option<f32>,
    noise_sample: f32,
}

impl ContinuousStep {
    #[cfg(feature = "cuda")]
    pub(crate) fn from_device(
        row: ContinuousInput,
        result: [f32; 4],
        params: ContinuousParams,
    ) -> Self {
        Self {
            previous: row.previous,
            previous_slow: row.previous_slow,
            slow_retention: params.slow.map_or(0.0, |slow| slow.retention),
            memory: params.memory,
            input: row.input,
            noise_sample: params.noise.map_or(0.0, |_| row.noise_sample),
            pre_activation: result[0],
            output: result[1],
            slow: result[2],
            gate_score: params.gate.map(|_| result[3]),
        }
    }

    pub fn is_finite(self) -> bool {
        self.previous.is_finite()
            && self.memory.is_finite()
            && self.input.is_finite()
            && self.pre_activation.is_finite()
            && self.output.is_finite()
            && self.previous_slow.is_finite()
            && self.slow_retention.is_finite()
            && self.slow.is_finite()
            && self.noise_sample.is_finite()
            && self.gate_score.is_none_or(f32::is_finite)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousGradient {
    pub previous: f32,
    pub input: f32,
    pub memory: f32,
    pub bias: f32,
    /// Gradients of the gate's recurrent coefficient, input coefficient and bias.
    pub gate: [f32; 3],
    pub previous_slow: f32,
    /// Gradients of slow retention, input gain and coupling.
    pub slow: [f32; 3],
    /// Derivative with respect to the noise standard deviation.
    pub noise: f32,
}

impl ContinuousParams {
    pub fn is_finite(self) -> bool {
        self.memory.is_finite()
            && self.bias.is_finite()
            && self.gate.is_none_or(UpdateGate::is_finite)
            && self.slow.is_none_or(SlowState::is_finite)
            && self.noise.is_none_or(|noise| noise.deviation.is_finite())
    }

    /// Checks numerical values and the nonnegative noise domain.
    pub fn is_valid(self) -> bool {
        self.is_finite() && self.noise.is_none_or(AdditiveNoise::is_valid)
    }

    pub fn forward(self, previous: f32, input: f32) -> ContinuousStep {
        self.forward_state(previous, 0.0, input)
    }

    /// Advances both the activity and the optional slow state.
    pub fn forward_state(self, previous: f32, previous_slow: f32, input: f32) -> ContinuousStep {
        self.forward_sample(previous, previous_slow, input, 0.0)
    }

    /// Advances the cell using an explicit standardized noise sample.
    pub fn forward_sample(
        self,
        previous: f32,
        previous_slow: f32,
        input: f32,
        noise_sample: f32,
    ) -> ContinuousStep {
        let mut z = self.memory * previous + input + self.bias;
        let noise_sample = self.noise.map_or(0.0, |noise| {
            z += noise.deviation * noise_sample;
            noise_sample
        });
        let mut slow = 0.0;
        let mut slow_retention = 0.0;
        if let Some(params) = self.slow {
            slow_retention = params.retention;
            slow = params.retention * previous_slow + params.input_gain * input;
            z += params.coupling * slow;
        }
        let candidate = self.activation.forward(z);
        let gate_score = self.gate.map(|gate| gate.score(previous, input));
        let output = gate_score.map_or(candidate, |score| {
            let update = sigmoid(score);
            (1.0 - update) * previous + update * candidate
        });

        ContinuousStep {
            previous,
            pre_activation: z,
            memory: self.memory,
            output,
            input,
            gate_score,
            noise_sample,
            slow,
            previous_slow,
            slow_retention,
        }
    }

    pub fn backward(self, step: ContinuousStep, output_gradient: f32) -> ContinuousGradient {
        self.backward_state(step, output_gradient, 0.0)
    }

    /// Transports both output seeds to the preceding states and the input.
    pub fn backward_state(
        self,
        step: ContinuousStep,
        output_gradient: f32,
        slow_gradient: f32,
    ) -> ContinuousGradient {
        let update = step.gate_score.map_or(1.0, sigmoid);
        let dz = output_gradient * update * self.activation.derivative(step.pre_activation);
        let mut gradient = ContinuousGradient {
            previous: dz * step.memory + output_gradient * (1.0 - update),
            input: dz,
            memory: dz * step.previous,
            bias: dz,
            gate: [0.0; 3],
            previous_slow: 0.0,
            slow: [0.0; 3],
            noise: dz * step.noise_sample,
        };

        if let Some(gate) = self.gate {
            let candidate = self.activation.forward(step.pre_activation);
            let dscore = output_gradient * (candidate - step.previous) * update * (1.0 - update);
            gradient.previous += dscore * gate.recurrent;
            gradient.input += dscore * gate.input;
            gradient.gate = [dscore * step.previous, dscore * step.input, dscore];
        }
        if let Some(params) = self.slow {
            let ds = slow_gradient + dz * params.coupling;
            gradient.previous_slow = ds * step.slow_retention;
            gradient.input += ds * params.input_gain;
            gradient.slow = [ds * step.previous_slow, ds * step.input, dz * step.slow];
        }
        gradient
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identity_transition() {
        let params = ContinuousParams {
            memory: 0.5,
            bias: 0.1,
            activation: Activation::Identity,
            gate: None,
            slow: None,
            noise: None,
        };

        let step = params.forward(2.0, 3.0);

        assert!((step.output - 4.1).abs() < 1e-6);
    }

    #[test]
    fn activation_gradients_match_numerical() {
        let epsilon = 1e-3;

        for activation in [
            Activation::Identity,
            Activation::Tanh,
            Activation::Relu,
            Activation::Silu,
        ] {
            for x in [-2.0, -0.5, 0.5, 2.0] {
                let numerical = (activation.forward(x + epsilon) - activation.forward(x - epsilon))
                    / (2.0 * epsilon);

                let analytical = activation.derivative(x);

                assert!((numerical - analytical).abs() < 1e-3);
            }
        }
    }

    #[test]
    fn backward_matches_numerical_input_gradient() {
        let params = ContinuousParams {
            memory: 0.7,
            bias: 0.1,
            activation: Activation::Tanh,
            gate: None,
            slow: None,
            noise: None,
        };

        let previous = 0.4;
        let input = 0.6;
        let epsilon = 1e-3;

        let step = params.forward(previous, input);
        let gradient = params.backward(step, 1.0);

        let numerical = (params.forward(previous, input + epsilon).output
            - params.forward(previous, input - epsilon).output)
            / (2.0 * epsilon);

        assert!((gradient.input - numerical).abs() < 1e-3);
    }
}
