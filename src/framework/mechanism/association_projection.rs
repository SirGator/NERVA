use super::{
    AssociationEvent, Effects, Mechanism, MemoryError,
    memory::{finite_f32, validate_row},
};
use std::{alloc::Layout, num::NonZeroUsize};

/// Input and output widths of a row-major linear projection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AssociationProjectionShape {
    pub input: NonZeroUsize,
    pub output: NonZeroUsize,
}

impl AssociationProjectionShape {
    pub fn coefficient_count(self) -> Result<usize, MemoryError> {
        self.input
            .get()
            .checked_mul(self.output.get())
            .filter(|&count| Layout::array::<f32>(count).is_ok())
            .ok_or(MemoryError::CapacityOverflow)
    }
}

/// A checked row-major linear map used by associative readers and writers.
#[derive(Clone, Debug, PartialEq)]
pub struct LinearAssociationProjection {
    shape: AssociationProjectionShape,
    weights: Vec<f32>,
}

impl LinearAssociationProjection {
    pub fn new(shape: AssociationProjectionShape, weights: Vec<f32>) -> Result<Self, MemoryError> {
        validate_row(&weights, shape.coefficient_count()?)?;
        Ok(Self { shape, weights })
    }

    pub fn shape(&self) -> AssociationProjectionShape {
        self.shape
    }

    pub fn coefficients(&self) -> &[f32] {
        &self.weights
    }

    pub fn forward(&self, input: &[f32]) -> Result<Vec<f32>, MemoryError> {
        validate_row(input, self.shape.input.get())?;
        self.weights
            .chunks_exact(self.shape.input.get())
            .map(|row| {
                finite_f32(
                    row.iter()
                        .zip(input)
                        .map(|(&weight, &feature)| f64::from(weight) * f64::from(feature))
                        .sum(),
                )
            })
            .collect()
    }

    /// Add this call's input and optional parameter cotangents to caller-owned buffers.
    #[cfg(feature = "training")]
    pub fn accumulate_pullback(
        &self,
        input: &[f32],
        seed: &[f64],
        input_gradient: &mut [f64],
        mut coefficient_gradient: Option<&mut [f64]>,
    ) -> Result<(), MemoryError> {
        let inputs = self.shape.input.get();
        validate_row(input, inputs)?;
        let validate_width = |actual, expected| {
            if actual == expected {
                Ok(())
            } else {
                Err(MemoryError::InputWidth { expected, actual })
            }
        };
        validate_width(seed.len(), self.shape.output.get())?;
        validate_width(input_gradient.len(), inputs)?;
        if let Some(gradient) = &coefficient_gradient {
            validate_width(gradient.len(), self.weights.len())?;
        }
        if let Some(index) = seed.iter().position(|value| !value.is_finite()) {
            return Err(MemoryError::NonFiniteInput { index });
        }
        for (row, (&gradient, weights)) in seed
            .iter()
            .zip(self.weights.chunks_exact(inputs))
            .enumerate()
        {
            for (upstream, &weight) in input_gradient.iter_mut().zip(weights) {
                *upstream += f64::from(weight) * gradient;
            }
            if let Some(values) = &mut coefficient_gradient {
                for (derivative, &feature) in values[row * inputs..][..inputs].iter_mut().zip(input)
                {
                    *derivative += f64::from(feature) * gradient;
                }
            }
        }
        Ok(())
    }
}

/// Project association payloads while retaining their discrete event roles.
/// Keys and queries share one matrix. Values use a separate matrix.
pub struct AssociationProjection {
    key: LinearAssociationProjection,
    value: LinearAssociationProjection,
}

impl AssociationProjection {
    pub fn new(
        key_shape: AssociationProjectionShape,
        key_weights: Vec<f32>,
        value_shape: AssociationProjectionShape,
        value_weights: Vec<f32>,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            key: LinearAssociationProjection::new(key_shape, key_weights)?,
            value: LinearAssociationProjection::new(value_shape, value_weights)?,
        })
    }
}

#[cfg(all(test, feature = "training"))]
mod tests {
    use super::*;

    #[test]
    fn linear_pullback_accumulates_and_checks_dimensions_before_mutating() -> Result<(), MemoryError>
    {
        let shape = AssociationProjectionShape {
            input: NonZeroUsize::new(2).unwrap(),
            output: NonZeroUsize::MIN,
        };
        let map = LinearAssociationProjection::new(shape, vec![2.0, -3.0])?;
        let mut input = [2.0, 3.0];
        let mut coefficients = [1.0, -1.0];
        map.accumulate_pullback(&[1.0, 2.0], &[2.0], &mut input, Some(&mut coefficients))?;
        assert_eq!(input, [6.0, -3.0]);
        assert_eq!(coefficients, [3.0, 3.0]);
        assert!(
            map.accumulate_pullback(
                &[1.0, 2.0],
                &[1.0],
                &mut input,
                Some(&mut coefficients[..1])
            )
            .is_err()
        );
        assert_eq!(input, [6.0, -3.0]);
        assert_eq!(coefficients, [3.0, 3.0]);
        Ok(())
    }
}

impl Mechanism for AssociationProjection {
    type Input = AssociationEvent;
    type Output = AssociationEvent;
    type State = ();
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(())
    }

    fn transition(
        &self,
        event: &AssociationEvent,
        _: &(),
    ) -> Result<(AssociationEvent, ()), MemoryError> {
        use AssociationEvent::{Key, Query, Value};
        let projected = match event {
            Key(row) => Key(self.key.forward(row)?),
            Query(row) => Query(self.key.forward(row)?),
            Value(row) => Value(self.value.forward(row)?),
        };
        Ok((projected, ()))
    }
}

#[cfg(feature = "training")]
impl AssociationProjection {
    pub(crate) fn pullback<E: From<MemoryError>>(
        &self,
        call: super::RegisteredCall<'_, AssociationEvent, (), AssociationEvent>,
    ) -> Result<super::RegisteredCallGradients, super::RegisteredBackwardError<E>> {
        use super::{CallCotangents, PortCotangent, PortRunError, RegisteredBackwardError};
        use crate::training::{NamedGradient, NamedGradients};
        let Some(seed) = call.output_cotangent else {
            return Ok(CallCotangents {
                input: None,
                previous_state: None,
                parameters: None,
            });
        };
        let seed = seed.get::<Vec<f32>>()?;
        let (prefix, matrix, input) = match call.input {
            AssociationEvent::Key(row) | AssociationEvent::Query(row) => ("key", &self.key, row),
            AssociationEvent::Value(row) => ("value", &self.value, row),
        };
        let error =
            |error| RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(error)));
        let mut input_gradient = vec![0.0_f64; matrix.shape.input.get()];
        let mut coefficient_gradient = vec![0.0_f64; matrix.weights.len()];
        let seed: Vec<_> = seed.iter().copied().map(f64::from).collect();
        matrix
            .accumulate_pullback(
                input,
                &seed,
                &mut input_gradient,
                Some(&mut coefficient_gradient),
            )
            .map_err(error)?;
        let mut named = NamedGradients::new();
        for (index, (&value, gradient)) in
            matrix.weights.iter().zip(coefficient_gradient).enumerate()
        {
            named.insert(
                format!("{prefix}.{index}"),
                NamedGradient {
                    value,
                    derivative: finite_f32(gradient).map_err(error)?,
                },
            );
        }
        let input_gradient = input_gradient
            .into_iter()
            .map(finite_f32)
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        Ok(CallCotangents {
            input: Some(PortCotangent::new(input_gradient)),
            previous_state: None,
            parameters: Some(Box::new(named)),
        })
    }
}
