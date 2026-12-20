//! Gradient buffers over the parameters an iterative run can train.

use std::{error::Error, fmt};

/// Gradients of one loss with respect to the trainable parameters.
///
/// Edge gradients are indexed like [`EdgeTable`](crate::runtime::iterative::EdgeTable);
/// the three routing scalars follow the order of
/// [`RoutingConfig`](crate::runtime::iterative::RoutingConfig) fields
/// `gate_bias`, `gate_gain`, `adaptive_gain`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Gradients {
    edge_weights: Vec<f32>,
    scalars: [f32; 3],
}

impl Gradients {
    /// Zero gradients for `edges` connections.
    pub fn zeros(edges: usize) -> Self {
        Self {
            edge_weights: vec![0.0; edges],
            scalars: [0.0; 3],
        }
    }

    /// Number of edge gradients.
    pub fn edges(&self) -> usize {
        self.edge_weights.len()
    }

    /// Edge weight gradients in edge order.
    pub fn edge_weights(&self) -> &[f32] {
        &self.edge_weights
    }

    /// Mutable edge weight gradients in edge order.
    pub fn edge_weights_mut(&mut self) -> &mut [f32] {
        &mut self.edge_weights
    }

    /// Routing scalar gradients: bias, gain, adaptive gain.
    pub fn scalars(&self) -> [f32; 3] {
        self.scalars
    }

    /// Mutable routing scalar gradients.
    pub fn scalars_mut(&mut self) -> &mut [f32; 3] {
        &mut self.scalars
    }

    /// Resets every entry to zero without changing the shape.
    pub fn zero(&mut self) {
        self.edge_weights.fill(0.0);
        self.scalars = [0.0; 3];
    }

    /// Adds another gradient of the same shape.
    pub fn accumulate(&mut self, other: &Gradients) -> Result<(), GradientError> {
        if other.edges() != self.edges() {
            return Err(GradientError::LengthMismatch {
                expected: self.edges(),
                found: other.edges(),
            });
        }
        for (target, source) in self.edge_weights.iter_mut().zip(&other.edge_weights) {
            *target += source;
        }
        for (target, source) in self.scalars.iter_mut().zip(other.scalars) {
            *target += source;
        }
        Ok(())
    }

    /// Multiplies every entry by `factor`.
    pub fn scale(&mut self, factor: f32) {
        for value in &mut self.edge_weights {
            *value *= factor;
        }
        for value in &mut self.scalars {
            *value *= factor;
        }
    }

    /// Euclidean norm over all entries.
    pub fn global_norm(&self) -> f32 {
        let squares = self
            .edge_weights
            .iter()
            .chain(&self.scalars)
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>();
        squares.sqrt() as f32
    }

    /// Scales the gradients so their norm does not exceed `max_norm`.
    ///
    /// Returns the norm before clipping. A non-finite or non-positive bound
    /// leaves the gradients unchanged.
    pub fn clip_global_norm(&mut self, max_norm: f32) -> f32 {
        let norm = self.global_norm();
        if !max_norm.is_finite() || max_norm <= 0.0 || norm <= max_norm || norm == 0.0 {
            return norm;
        }
        self.scale(max_norm / norm);
        norm
    }

    /// Whether every entry is finite.
    pub fn is_finite(&self) -> bool {
        self.edge_weights.iter().all(|value| value.is_finite())
            && self.scalars.iter().all(|value| value.is_finite())
    }
}

/// Why a gradient operation failed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GradientError {
    /// Two gradients describe different numbers of edges.
    LengthMismatch {
        /// Expected number of edges.
        expected: usize,
        /// Provided number of edges.
        found: usize,
    },
    /// A tape or seed describes a different number of neuron rows.
    RowMismatch {
        /// Expected number of rows.
        expected: usize,
        /// Provided number of rows.
        found: usize,
    },
    /// A step lacks continuous transition records.
    MissingContinuousStep,
    /// A gradient entry is NaN or infinite.
    NonFinite,
}

impl fmt::Display for GradientError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::LengthMismatch { expected, found } => write!(
                formatter,
                "gradient shape mismatch: expected {expected} edges, found {found}"
            ),
            Self::RowMismatch { expected, found } => write!(
                formatter,
                "gradient shape mismatch: expected {expected} rows, found {found}"
            ),
            Self::MissingContinuousStep => {
                write!(formatter, "tape step has no continuous transition")
            }
            Self::NonFinite => write!(formatter, "gradient contains a non-finite entry"),
        }
    }
}

impl Error for GradientError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn accumulation_adds_matching_shapes() {
        let mut total = Gradients::zeros(2);
        let mut part = Gradients::zeros(2);
        part.edge_weights_mut()[0] = 1.5;
        part.scalars_mut()[1] = -2.0;

        total.accumulate(&part).expect("matching shapes");
        total.accumulate(&part).expect("matching shapes");

        assert_eq!(total.edge_weights(), [3.0, 0.0]);
        assert_eq!(total.scalars(), [0.0, -4.0, 0.0]);
    }

    #[test]
    fn mismatched_shapes_are_rejected() {
        let mut total = Gradients::zeros(2);

        assert_eq!(
            total.accumulate(&Gradients::zeros(3)),
            Err(GradientError::LengthMismatch {
                expected: 2,
                found: 3
            })
        );
    }

    #[test]
    fn clipping_bounds_the_global_norm() {
        let mut gradients = Gradients::zeros(2);
        gradients.edge_weights_mut().copy_from_slice(&[3.0, 4.0]);

        let norm = gradients.clip_global_norm(1.0);

        assert!((norm - 5.0).abs() < 1e-6);
        assert!((gradients.global_norm() - 1.0).abs() < 1e-6);
        assert!(gradients.is_finite());
    }

    #[test]
    fn zero_and_scale_keep_the_shape() {
        let mut gradients = Gradients::zeros(3);
        gradients.edge_weights_mut()[2] = 2.0;
        gradients.scale(0.5);
        assert_eq!(gradients.edge_weights(), [0.0, 0.0, 1.0]);

        gradients.zero();
        assert_eq!(gradients.edges(), 3);
        assert_eq!(gradients.global_norm(), 0.0);
    }
}
