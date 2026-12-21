use super::{
    DifferentiableMechanism, Effects, KeyValueRow, Mechanism, MemoryError,
    memory::{finite_f32, validate_row},
};
use std::{alloc::Layout, num::NonZeroUsize, rc::Rc};

/// Read by query, optionally after storing a new association.
pub struct AssociativeInput {
    pub query: Vec<f32>,
    pub write: Option<KeyValueRow>,
}

/// A read-only, value-major snapshot of the association matrix.
#[derive(Clone, Debug)]
pub struct AssociativeState(Rc<[f32]>);

impl AsRef<[f32]> for AssociativeState {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}

/// A fixed-size linear associative memory. A write applies
/// A' = retention * A + value * key^T. A read returns A' * query.
/// Without a write the query uses A and leaves it unchanged.
/// Keys and queries are supplied by the caller, including any normalization.
pub struct LinearAssociativeMemory {
    key_width: NonZeroUsize,
    value_width: NonZeroUsize,
    retention: f32,
    state_width: usize,
}

impl LinearAssociativeMemory {
    pub fn new(
        key_width: NonZeroUsize,
        value_width: NonZeroUsize,
        retention: f32,
    ) -> Result<Self, MemoryError> {
        if !(0.0..=1.0).contains(&retention) {
            return Err(MemoryError::InvalidRetention { scale: 0 });
        }
        let state_width = key_width
            .get()
            .checked_mul(value_width.get())
            .filter(|&len| Layout::array::<f32>(len).is_ok())
            .ok_or(MemoryError::CapacityOverflow)?;
        Ok(Self {
            key_width,
            value_width,
            retention,
            state_width,
        })
    }

    pub fn retention(&self) -> f32 {
        self.retention
    }

    pub fn key_width(&self) -> NonZeroUsize {
        self.key_width
    }

    pub fn value_width(&self) -> NonZeroUsize {
        self.value_width
    }

    fn write(
        &self,
        association: &KeyValueRow,
        state: &AssociativeState,
    ) -> Result<AssociativeState, MemoryError> {
        validate_row(&association.key, self.key_width.get())?;
        validate_row(&association.value, self.value_width.get())?;
        let retention = f64::from(self.retention);
        let mut next = Vec::with_capacity(self.state_width);
        for (&value, previous) in association
            .value
            .iter()
            .zip(state.0.chunks_exact(self.key_width.get()))
        {
            for (&key, &coefficient) in association.key.iter().zip(previous) {
                let updated =
                    retention.mul_add(f64::from(coefficient), f64::from(value) * f64::from(key));
                next.push(finite_f32(updated)?);
            }
        }
        Ok(AssociativeState(next.into()))
    }
}

impl Mechanism for LinearAssociativeMemory {
    type Input = AssociativeInput;
    type Output = Vec<f32>;
    type State = AssociativeState;
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(AssociativeState(vec![0.0; self.state_width].into()))
    }

    fn transition(
        &self,
        input: &AssociativeInput,
        state: &AssociativeState,
    ) -> Result<(Vec<f32>, AssociativeState), MemoryError> {
        validate_row(&input.query, self.key_width.get())?;
        if state.0.len() != self.state_width {
            return Err(MemoryError::StateWidth {
                expected: self.state_width,
                actual: state.0.len(),
            });
        }
        let next = match &input.write {
            Some(association) => self.write(association, state)?,
            None => state.clone(),
        };
        let output = next
            .0
            .chunks_exact(self.key_width.get())
            .map(|row| {
                let sum = row
                    .iter()
                    .zip(&input.query)
                    .map(|(&coefficient, &query)| f64::from(coefficient) * f64::from(query))
                    .sum::<f64>();
                finite_f32(sum)
            })
            .collect::<Result<_, _>>()?;
        Ok((output, next))
    }
}

/// Gradients for the projections written at this step.
#[derive(Debug, PartialEq)]
pub struct AssociationWriteGradients {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub retention: f32,
}

/// Gradients of one read and optional write. The state gradient uses the
/// same value-major layout as the forward association matrix.
#[derive(Debug, PartialEq)]
pub struct AssociativeGradients {
    pub query: Vec<f32>,
    pub previous_state: Vec<f32>,
    pub write: Option<AssociationWriteGradients>,
}

impl DifferentiableMechanism for LinearAssociativeMemory {
    type OutputCotangent = [f32];
    type StateCotangent = [f32];
    type Gradients = AssociativeGradients;

    fn previous_state_cotangent(gradients: &Self::Gradients) -> &[f32] {
        &gradients.previous_state
    }

    fn backward(
        &self,
        input: &AssociativeInput,
        previous: &AssociativeState,
        output_cotangent: &[f32],
        next_state_cotangent: &[f32],
    ) -> Result<Self::Gradients, MemoryError> {
        validate_row(output_cotangent, self.value_width.get())?;
        validate_row(next_state_cotangent, self.state_width)?;
        let (_, next) = self.transition(input, previous)?;

        let mut query = vec![0.0; self.key_width.get()];
        let mut state = Vec::with_capacity(self.state_width);
        for (row, &output_seed) in output_cotangent.iter().enumerate() {
            let start = row * self.key_width.get();
            let seed = f64::from(output_seed);
            for (column, accumulation) in query.iter_mut().enumerate() {
                let index = start + column;
                *accumulation += seed * f64::from(next.0[index]);
                state.push(
                    seed * f64::from(input.query[column]) + f64::from(next_state_cotangent[index]),
                );
            }
        }

        let write = if let Some(association) = &input.write {
            let mut key = vec![0.0; self.key_width.get()];
            let mut value = vec![0.0; self.value_width.get()];
            let mut retention = 0.0;
            for (row, (gradient, &written_value)) in
                value.iter_mut().zip(&association.value).enumerate()
            {
                let start = row * self.key_width.get();
                for (column, accumulation) in key.iter_mut().enumerate() {
                    let index = start + column;
                    let coefficient = state[index];
                    *accumulation += coefficient * f64::from(written_value);
                    *gradient += coefficient * f64::from(association.key[column]);
                    retention += coefficient * f64::from(previous.0[index]);
                }
            }
            // Convert only after all terms have been accumulated.
            for coefficient in &mut state {
                *coefficient *= f64::from(self.retention);
            }
            Some(AssociationWriteGradients {
                key: key.into_iter().map(finite_f32).collect::<Result<_, _>>()?,
                value: value
                    .into_iter()
                    .map(finite_f32)
                    .collect::<Result<_, _>>()?,
                retention: finite_f32(retention)?,
            })
        } else {
            None
        };

        Ok(AssociativeGradients {
            query: query
                .into_iter()
                .map(finite_f32)
                .collect::<Result<_, _>>()?,
            previous_state: state
                .into_iter()
                .map(finite_f32)
                .collect::<Result<_, _>>()?,
            write,
        })
    }
}
