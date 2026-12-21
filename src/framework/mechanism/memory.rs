use super::{Effects, Mechanism};
use std::{alloc::Layout, borrow::Borrow, error::Error, fmt, num::NonZeroUsize, rc::Rc};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryError {
    NoScales,
    InvalidRetention { scale: usize },
    CapacityOverflow,
    InputWidth { expected: usize, actual: usize },
    StateWidth { expected: usize, actual: usize },
    NonFiniteInput { index: usize },
    NumericalOverflow,
}

impl fmt::Display for MemoryError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::NoScales => formatter.write_str("memory requires at least one scale"),
            Self::InvalidRetention { scale } => {
                write!(formatter, "retention at scale {scale} must be in [0, 1]")
            }
            Self::CapacityOverflow => {
                formatter.write_str("memory capacity exceeds addressable size")
            }
            Self::InputWidth { expected, actual } => {
                write!(
                    formatter,
                    "memory input width is {actual}, expected {expected}"
                )
            }
            Self::StateWidth { expected, actual } => {
                write!(
                    formatter,
                    "memory state width is {actual}, expected {expected}"
                )
            }
            Self::NumericalOverflow => {
                formatter.write_str("memory update or readout exceeds the finite f32 range")
            }
            Self::NonFiniteInput { index } => {
                write!(formatter, "memory input at index {index} must be finite")
            }
        }
    }
}

impl Error for MemoryError {}

/// A bank of independent diagonal state-space filters over one input row.
///
/// For each scale with retention r, one step applies s' = r*s + (1-r)*x.
/// The output is the updated bank in scale-major order. State starts at
/// zero. A retention of zero exposes the current input and a retention
/// of one freezes that scale. The filters hold a fixed-size summary.
pub struct MultiScaleMemory {
    width: NonZeroUsize,
    retentions: Box<[f32]>,
    state_width: usize,
}

/// Read-only snapshot of a memory bank in scale-major order.
#[derive(Clone, Debug)]
pub struct MemoryState(Rc<[f32]>);

impl AsRef<[f32]> for MemoryState {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}

impl Borrow<[f32]> for MemoryState {
    fn borrow(&self) -> &[f32] {
        self.as_ref()
    }
}

impl MultiScaleMemory {
    pub fn new(width: NonZeroUsize, retentions: Vec<f32>) -> Result<Self, MemoryError> {
        if retentions.is_empty() {
            return Err(MemoryError::NoScales);
        }
        for (scale, retention) in retentions.iter().enumerate() {
            if !(0.0..=1.0).contains(retention) {
                return Err(MemoryError::InvalidRetention { scale });
            }
        }
        let state_width = width
            .get()
            .checked_mul(retentions.len())
            .filter(|&len| Layout::array::<f32>(len).is_ok())
            .ok_or(MemoryError::CapacityOverflow)?;
        Ok(Self {
            width,
            retentions: retentions.into_boxed_slice(),
            state_width,
        })
    }

    pub fn retentions(&self) -> &[f32] {
        &self.retentions
    }
}

impl Mechanism for MultiScaleMemory {
    type Input = [f32];
    type Output = MemoryState;
    type State = MemoryState;
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(MemoryState(vec![0.0; self.state_width].into()))
    }

    fn transition(
        &self,
        input: &[f32],
        state: &MemoryState,
    ) -> Result<(MemoryState, MemoryState), MemoryError> {
        validate_row(input, self.width.get())?;
        if state.0.len() != self.state_width {
            return Err(MemoryError::StateWidth {
                expected: self.state_width,
                actual: state.0.len(),
            });
        }
        let mut next = Vec::with_capacity(self.state_width);
        for (&retention, row) in self
            .retentions
            .iter()
            .zip(state.0.chunks_exact(self.width.get()))
        {
            // Accumulate in f64 so rounding of the convex weights cannot
            // overflow when both finite f32 operands are near f32::MAX.
            let retention = f64::from(retention);
            next.extend(row.iter().zip(input).map(|(&previous, &value)| {
                retention.mul_add(f64::from(previous), (1.0 - retention) * f64::from(value)) as f32
            }));
        }
        let next = MemoryState(next.into());
        Ok((next.clone(), next))
    }
}

/// Owned key and value projections to write to a memory.
pub struct KeyValueRow {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

pub(super) fn validate_row(input: &[f32], expected: usize) -> Result<(), MemoryError> {
    if input.len() != expected {
        return Err(MemoryError::InputWidth {
            expected,
            actual: input.len(),
        });
    }
    if let Some(index) = input.iter().position(|value| !value.is_finite()) {
        return Err(MemoryError::NonFiniteInput { index });
    }
    Ok(())
}
