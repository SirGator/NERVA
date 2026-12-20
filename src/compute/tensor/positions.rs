//! Rotary position operations for contiguous feature rows.

use std::{error::Error, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PositionError {
    Shape,
    Base,
    Overflow,
    NonFinite,
}

impl fmt::Display for PositionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "rotary positions require complete rows of positive even width",
            Self::Base => "rotary position base must be finite and greater than one",
            Self::Overflow => "rotary position index overflows",
            Self::NonFinite => "rotary positions require finite inputs and results",
        })
    }
}

impl Error for PositionError {}

/// Reusable rotary frequencies for one feature width and base.
#[derive(Clone, Debug)]
pub struct Rotary {
    width: usize,
    frequencies: Vec<f64>,
}

impl Rotary {
    pub fn new(width: usize, base: f64) -> Result<Self, PositionError> {
        validate_shape(width, 0)?;
        if !base.is_finite() || base <= 1.0 {
            return Err(PositionError::Base);
        }
        let frequencies = (0..width / 2)
            .map(|pair| base.powf(-((2 * pair) as f64) / width as f64))
            .collect();
        Ok(Self { width, frequencies })
    }

    /// Applies RoPE to adjacent feature pairs starting at `offset`.
    pub fn forward(&self, input: &[f32], offset: usize) -> Result<Vec<f32>, PositionError> {
        self.rotate(input, offset, 1.0)
    }

    /// Transports gradients through the transpose of the forward rotation.
    pub fn backward(&self, seed: &[f32], offset: usize) -> Result<Vec<f32>, PositionError> {
        self.rotate(seed, offset, -1.0)
    }

    fn rotate(
        &self,
        input: &[f32],
        offset: usize,
        direction: f64,
    ) -> Result<Vec<f32>, PositionError> {
        validate_shape(self.width, input.len())?;
        let rows = input.len() / self.width;
        if rows > 0 && offset.checked_add(rows - 1).is_none() {
            return Err(PositionError::Overflow);
        }
        if !input.iter().all(|value| value.is_finite()) {
            return Err(PositionError::NonFinite);
        }
        let mut output = Vec::with_capacity(input.len());
        for (row, features) in input.chunks_exact(self.width).enumerate() {
            let position = (offset + row) as f64 * direction;
            for (pair, &frequency) in features.chunks_exact(2).zip(&self.frequencies) {
                let (sin, cos) = (position * frequency).sin_cos();
                let even = f64::from(pair[0]);
                let odd = f64::from(pair[1]);
                output.push((even * cos - odd * sin) as f32);
                output.push((even * sin + odd * cos) as f32);
            }
        }
        if !output.iter().all(|value| value.is_finite()) {
            return Err(PositionError::NonFinite);
        }
        Ok(output)
    }
}

/// Applies RoPE to adjacent feature pairs starting at `offset`.
pub fn rotary(
    input: &[f32],
    width: usize,
    offset: usize,
    base: f64,
) -> Result<Vec<f32>, PositionError> {
    validate_shape(width, input.len())?;
    Rotary::new(width, base)?.forward(input, offset)
}

/// Transports an output gradient back through RoPE using the inverse rotation.
pub fn rotary_backward(
    seed: &[f32],
    width: usize,
    offset: usize,
    base: f64,
) -> Result<Vec<f32>, PositionError> {
    validate_shape(width, seed.len())?;
    Rotary::new(width, base)?.backward(seed, offset)
}

fn validate_shape(width: usize, len: usize) -> Result<(), PositionError> {
    if width == 0 || !width.is_multiple_of(2) || !len.is_multiple_of(width) {
        return Err(PositionError::Shape);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rotary_uses_absolute_positions_and_transposes_gradients() {
        let input = [1.0, 0.0, -0.4, 0.2, 1.0, 0.0, 0.1, 0.8];
        let seed = [0.8, 0.3, -0.6, 0.1, 0.4, -0.7, 0.1, 0.2];
        let base = 10000.0;
        let plan = Rotary::new(4, base).unwrap();
        let output = plan.forward(&input, 0).unwrap();
        assert_eq!(output, rotary(&input, 4, 0, base).unwrap());
        assert_eq!(&output[4..], plan.forward(&input[4..], 1).unwrap());
        assert_eq!(&output[..4], &input[..4]);
        assert!((output[4] - 1.0_f32.cos()).abs() < 1e-6);
        assert!((output[5] - 1.0_f32.sin()).abs() < 1e-6);
        assert_eq!(&output[4..], rotary(&input[4..], 4, 1, base).unwrap());
        let gradient = plan.backward(&seed, 0).unwrap();
        assert_eq!(gradient, rotary_backward(&seed, 4, 0, base).unwrap());
        let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(a, b)| a * b).sum::<f32>();
        assert!((dot(&output, &seed) - dot(&input, &gradient)).abs() < 1e-6);
        assert_eq!(
            rotary(&input, 4, usize::MAX, base),
            Err(PositionError::Overflow)
        );
    }
}
