use super::{Effects, KeyValueRow, Mechanism, MemoryError, memory::validate_row};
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
    key_width: usize,
    value_width: usize,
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
            key_width: key_width.get(),
            value_width: value_width.get(),
            retention,
            state_width,
        })
    }

    fn write(
        &self,
        association: &KeyValueRow,
        state: &AssociativeState,
    ) -> Result<AssociativeState, MemoryError> {
        validate_row(&association.key, self.key_width)?;
        validate_row(&association.value, self.value_width)?;
        let retention = f64::from(self.retention);
        let mut next = Vec::with_capacity(self.state_width);
        for (&value, previous) in association
            .value
            .iter()
            .zip(state.0.chunks_exact(self.key_width))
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
        validate_row(&input.query, self.key_width)?;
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
            .chunks_exact(self.key_width)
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

fn finite_f32(value: f64) -> Result<f32, MemoryError> {
    let value = value as f32;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MemoryError::NumericalOverflow)
    }
}
