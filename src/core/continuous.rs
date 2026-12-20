
 //! Continuous differentiable neuron dynamics.
 //!
 //! Independent of biological time, spikes and refractory periods.

#[derive(Clone, Copy, Debug, PartialEq)]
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
                if x > 0.0 { 1.0 } else { 0.0 }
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

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousParams {
    pub memory: f32,
    pub bias: f32,
    pub activation: Activation,
}

impl Default for ContinuousParams {
    fn default() -> Self {
        Self {
            memory: 0.0,
            bias: 0.0,
            activation: Activation::Tanh,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousStep {
    pub previous: f32,
    pub pre_activation: f32,
    pub output: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContinuousGradient {
    pub previous: f32,
    pub input: f32,
    pub memory: f32,
    pub bias: f32,
}

impl ContinuousParams {
    pub fn forward(
        self,
        previous: f32,
        input: f32,
    ) -> ContinuousStep {
        let z = self.memory * previous
            + input
            + self.bias;

        ContinuousStep {
            previous,
            pre_activation: z,
            output: self.activation.forward(z),
        }
    }

    pub fn backward(
        self,
        step: ContinuousStep,
        output_gradient: f32,
    ) -> ContinuousGradient {
        let dz = output_gradient
            * self.activation.derivative(
                step.pre_activation
            );

        ContinuousGradient {
            previous: dz * self.memory,
            input: dz,
            memory: dz * step.previous,
            bias: dz,
        }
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
                let numerical = (
                    activation.forward(x + epsilon)
                    - activation.forward(x - epsilon)
                ) / (2.0 * epsilon);

                let analytical =
                    activation.derivative(x);

                assert!(
                    (numerical - analytical).abs() < 1e-3
                );
            }
        }
    }

    #[test]
    fn backward_matches_numerical_input_gradient() {
        let params = ContinuousParams {
            memory: 0.7,
            bias: 0.1,
            activation: Activation::Tanh,
        };

        let previous = 0.4;
        let input = 0.6;
        let epsilon = 1e-3;

        let step = params.forward(previous, input);
        let gradient = params.backward(step, 1.0);

        let numerical = (
            params.forward(previous, input + epsilon).output
            - params.forward(previous, input - epsilon).output
        ) / (2.0 * epsilon);

        assert!((gradient.input - numerical).abs() < 1e-3);
    }
}
