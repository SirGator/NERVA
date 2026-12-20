//! CPU row normalization for flat tensors with a contiguous feature axis.

use std::{error::Error, fmt};

/// Statistics used to normalize each row independently.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Normalization {
    /// Divide by the root mean square, preserving the row mean.
    RmsNorm,
    /// Subtract the row mean and divide by the standard deviation.
    LayerNorm,
}

/// Gradients of the inputs and the shared affine parameters.
#[derive(Clone, Debug, PartialEq)]
pub struct NormalizationGradients {
    pub input: Vec<f32>,
    pub scale: Vec<f32>,
    pub bias: Option<Vec<f32>>,
}

/// Invalid normalization dimensions or numerical values.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NormalizationError {
    Shape,
    Epsilon,
    NonFinite,
}

impl fmt::Display for NormalizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "normalization requires complete rows and matching feature vectors",
            Self::Epsilon => "normalization epsilon must be finite and positive",
            Self::NonFinite => "normalization requires finite values and results",
        })
    }
}

impl Error for NormalizationError {}

impl Normalization {
    /// Normalizes consecutive rows and applies shared per-feature scale and bias.
    /// The nonempty scale vector defines the row width.
    pub fn forward(
        self,
        input: &[f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
    ) -> Result<Vec<f32>, NormalizationError> {
        validate(input, scale, bias, epsilon)?;
        let mut output = Vec::with_capacity(input.len());
        for row in input.chunks_exact(scale.len()) {
            let (mean, inverse) = self.statistics(row, epsilon);
            for (index, (&value, &gain)) in row.iter().zip(scale).enumerate() {
                let shift = bias.map_or(0.0, |bias| bias[index]);
                let normalized = (f64::from(value) - mean) * inverse;
                output.push((normalized * f64::from(gain) + f64::from(shift)) as f32);
            }
        }
        check_finite(&output)?;
        Ok(output)
    }

    /// Differentiates normalization and the affine transform for the supplied seed.
    pub fn backward(
        self,
        input: &[f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
        seed: &[f32],
    ) -> Result<NormalizationGradients, NormalizationError> {
        validate(input, scale, bias, epsilon)?;
        if seed.len() != input.len() {
            return Err(NormalizationError::Shape);
        }
        check_finite(seed)?;
        let width = scale.len();
        let mut input_gradient = Vec::with_capacity(input.len());
        let mut scale_gradient = vec![0.0_f64; width];
        let mut bias_gradient = vec![0.0_f64; width];
        for (row, row_seed) in input.chunks_exact(width).zip(seed.chunks_exact(width)) {
            let (mean, inverse) = self.statistics(row, epsilon);
            let mut scaled_sum = 0.0;
            let mut projected_sum = 0.0;
            for (index, ((&value, &gain), &derivative)) in
                row.iter().zip(scale).zip(row_seed).enumerate()
            {
                let normalized = (f64::from(value) - mean) * inverse;
                let derivative = f64::from(derivative);
                let scaled = derivative * f64::from(gain);
                scaled_sum += scaled;
                projected_sum += scaled * normalized;
                scale_gradient[index] += derivative * normalized;
                bias_gradient[index] += derivative;
            }
            let center = match self {
                Self::RmsNorm => 0.0,
                Self::LayerNorm => scaled_sum / width as f64,
            };
            let projection = projected_sum / width as f64;
            for ((&value, &gain), &derivative) in row.iter().zip(scale).zip(row_seed) {
                let normalized = (f64::from(value) - mean) * inverse;
                let scaled = f64::from(derivative) * f64::from(gain);
                input_gradient.push((inverse * (scaled - center - normalized * projection)) as f32);
            }
        }

        let scale = scale_gradient
            .into_iter()
            .map(|value| value as f32)
            .collect::<Vec<_>>();
        let bias = bias.map(|_| {
            bias_gradient
                .into_iter()
                .map(|value| value as f32)
                .collect::<Vec<_>>()
        });
        check_finite(&input_gradient)?;
        check_finite(&scale)?;
        if let Some(bias) = &bias {
            check_finite(bias)?;
        }
        Ok(NormalizationGradients {
            input: input_gradient,
            scale,
            bias,
        })
    }

    fn statistics(self, row: &[f32], epsilon: f32) -> (f64, f64) {
        let width = row.len() as f64;
        let mean = match self {
            Self::RmsNorm => 0.0,
            Self::LayerNorm => row.iter().copied().map(f64::from).sum::<f64>() / width,
        };
        let squares = row
            .iter()
            .map(|&value| {
                let centered = f64::from(value) - mean;
                centered * centered
            })
            .sum::<f64>();
        (mean, (squares / width + f64::from(epsilon)).sqrt().recip())
    }
}

pub(in crate::compute) fn validate(
    input: &[f32],
    scale: &[f32],
    bias: Option<&[f32]>,
    epsilon: f32,
) -> Result<(), NormalizationError> {
    if scale.is_empty()
        || input.len() % scale.len() != 0
        || bias.is_some_and(|bias| bias.len() != scale.len())
    {
        return Err(NormalizationError::Shape);
    }
    if !epsilon.is_finite() || epsilon <= 0.0 {
        return Err(NormalizationError::Epsilon);
    }
    check_finite(input)?;
    check_finite(scale)?;
    check_finite(bias.unwrap_or(&[]))
}

pub(in crate::compute) fn check_finite(values: &[f32]) -> Result<(), NormalizationError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(NormalizationError::NonFinite)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn affine_and_input_gradients_match_finite_differences() {
        let input = [0.7, -1.3, 0.2, 1.5, 0.1, 0.8];
        let scale = [0.9, 1.2, 1.3];
        let bias = [0.1, -0.5, 0.2];
        let seed = [0.3, 0.2, -0.9, 0.1, -0.2, 0.7];
        for kind in [Normalization::LayerNorm, Normalization::RmsNorm] {
            let loss = |input: &[f32], scale: &[f32], bias: &[f32]| {
                kind.forward(input, scale, Some(bias), 1e-4)
                    .unwrap()
                    .iter()
                    .zip(seed)
                    .map(|(value, seed)| value * seed)
                    .sum::<f32>()
            };
            let gradients = kind
                .backward(&input, &scale, Some(&bias), 1e-4, &seed)
                .unwrap();
            let epsilon = 1e-3;
            let parameters = [input.to_vec(), scale.to_vec(), bias.to_vec()];
            let analytical = [gradients.input, gradients.scale, gradients.bias.unwrap()];
            for (group, derivatives) in analytical.iter().enumerate() {
                for (index, &expected) in derivatives.iter().enumerate() {
                    let evaluate = |delta| {
                        let mut perturbed = parameters.clone();
                        perturbed[group][index] += delta;
                        loss(&perturbed[0], &perturbed[1], &perturbed[2])
                    };
                    let numeric = (evaluate(epsilon) - evaluate(-epsilon)) / (2.0 * epsilon);
                    assert!(
                        (numeric - expected).abs() < 3e-4,
                        "{kind:?}: {numeric} vs {expected}"
                    );
                }
            }
        }
    }

    #[test]
    fn zero_variance_and_invalid_shapes() {
        assert_eq!(
            Normalization::LayerNorm.forward(&[2.0, 2.0], &[1.0, 1.0], None, 1e-5),
            Ok(vec![0.0, 0.0]),
        );
        assert_eq!(
            Normalization::RmsNorm.forward(&[0.0], &[1.0], Some(&[]), 1e-5),
            Err(NormalizationError::Shape),
        );
        assert_eq!(
            Normalization::RmsNorm.forward(&[0.0], &[1.0], None, 0.0),
            Err(NormalizationError::Epsilon),
        );
    }
}
