use super::{
    PortCotangent, PortRegistry, PortRunError, RegisteredBackwardError, RegistrationError,
};
use std::{error::Error, fmt};

/// Pairwise signal fusion over two equally shaped rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ElementwiseFusion {
    /// Preserve the main signal and add a scaled residual.
    Residual { scale: f32 },
    /// Multiply each signal coordinate by its corresponding gate.
    Product,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FusionError {
    Shape,
    NonFinite,
    InvalidGate,
}

impl fmt::Display for FusionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "fusion requires equally sized rows",
            Self::InvalidGate => "gate center must be non-negative and width must be positive",
            Self::NonFinite => "fusion requires finite inputs, parameters and results",
        })
    }
}

impl Error for FusionError {}

impl ElementwiseFusion {
    pub fn forward(self, left: &[f32], right: &[f32]) -> Result<Vec<f32>, FusionError> {
        self.validate(left, right)?;
        left.iter()
            .zip(right)
            .map(|(&left, &right)| {
                finite(match self {
                    Self::Residual { scale } => scale.mul_add(right, left),
                    Self::Product => left * right,
                })
            })
            .collect()
    }

    /// Return the left and right input cotangents in declaration order.
    pub fn backward(
        self,
        left: &[f32],
        right: &[f32],
        output_cotangent: &[f32],
    ) -> Result<[Vec<f32>; 2], FusionError> {
        self.validate(left, right)?;
        if output_cotangent.len() != left.len() {
            return Err(FusionError::Shape);
        }
        let mut left_seed = Vec::with_capacity(left.len());
        let mut right_seed = Vec::with_capacity(right.len());
        for ((&left, &right), &seed) in left.iter().zip(right).zip(output_cotangent) {
            let (left, right) = match self {
                Self::Residual { scale } => (seed, scale * seed),
                Self::Product => (right * seed, left * seed),
            };
            left_seed.push(finite(left)?);
            right_seed.push(finite(right)?);
        }
        Ok([left_seed, right_seed])
    }

    /// Install this fusion and its pullback as one typed fork/join reduction.
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, FusionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_join_with_pullback(
            name,
            move |left: &Vec<f32>, right: &Vec<f32>| self.forward(left, right),
            move |left, right, _, output| {
                let seeds = self
                    .backward(left, right, output.get::<Vec<f32>>()?)
                    .map_err(|error| {
                        RegisteredBackwardError::ForwardValue(PortRunError::Operation(error))
                    })?;
                Ok(seeds.map(|seed| Some(PortCotangent::new(seed))))
            },
        )
    }

    fn validate(self, left: &[f32], right: &[f32]) -> Result<(), FusionError> {
        if left.len() != right.len() {
            return Err(FusionError::Shape);
        }
        if matches!(self, Self::Residual { scale } if !scale.is_finite())
            || !left.iter().chain(right).all(|value| value.is_finite())
        {
            return Err(FusionError::NonFinite);
        }
        Ok(())
    }
}

fn finite(value: f32) -> Result<f32, FusionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FusionError::NonFinite)
    }
}
