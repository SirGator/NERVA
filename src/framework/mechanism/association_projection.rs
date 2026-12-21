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

struct Projection {
    shape: AssociationProjectionShape,
    weights: Vec<f32>,
}

impl Projection {
    fn new(shape: AssociationProjectionShape, weights: Vec<f32>) -> Result<Self, MemoryError> {
        validate_row(&weights, shape.coefficient_count()?)?;
        Ok(Self { shape, weights })
    }

    fn forward(&self, input: &[f32]) -> Result<Vec<f32>, MemoryError> {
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
}

/// Project association payloads while retaining their discrete event roles.
/// Keys and queries share one matrix. Values use a separate matrix.
pub struct AssociationProjection {
    key: Projection,
    value: Projection,
}

impl AssociationProjection {
    pub fn new(
        key_shape: AssociationProjectionShape,
        key_weights: Vec<f32>,
        value_shape: AssociationProjectionShape,
        value_weights: Vec<f32>,
    ) -> Result<Self, MemoryError> {
        Ok(Self {
            key: Projection::new(key_shape, key_weights)?,
            value: Projection::new(value_shape, value_weights)?,
        })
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
        validate_row(seed, matrix.shape.output.get()).map_err(error)?;
        let mut input_gradient = vec![0.0_f64; matrix.shape.input.get()];
        let mut named = NamedGradients::new();
        for (row, (&gradient, weights)) in seed
            .iter()
            .zip(matrix.weights.chunks_exact(matrix.shape.input.get()))
            .enumerate()
        {
            for (column, ((&weight, &feature), upstream)) in weights
                .iter()
                .zip(input)
                .zip(&mut input_gradient)
                .enumerate()
            {
                *upstream += f64::from(weight) * f64::from(gradient);
                let derivative =
                    finite_f32(f64::from(feature) * f64::from(gradient)).map_err(error)?;
                let index = row * matrix.shape.input.get() + column;
                named.insert(
                    format!("{prefix}.{index}"),
                    NamedGradient {
                        value: weight,
                        derivative,
                    },
                );
            }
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
