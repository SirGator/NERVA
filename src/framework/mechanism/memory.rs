use super::{DifferentiableMechanism, Effects, Mechanism};
use std::{alloc::Layout, borrow::Borrow, error::Error, fmt, num::NonZeroUsize, rc::Rc};

#[cfg(feature = "training")]
use super::{
    CallCotangents, MapMechanismError, PortCotangent, PortRegistry, PortRunError,
    RegisteredBackwardError, RegisteredCall, RegistrationError,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MemoryError {
    NoScales,
    InvalidRetention { scale: usize },
    InvalidWriteStrength,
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
            Self::InvalidWriteStrength => formatter.write_str("write strength must be in [0, 1]"),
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

    /// Width of one input row.
    pub fn width(&self) -> NonZeroUsize {
        self.width
    }

    pub fn retentions(&self) -> &[f32] {
        &self.retentions
    }

    /// Register the input and state pullback using an owned input row.
    /// Memory retentions are fixed in this registration.
    #[cfg(feature = "training")]
    pub fn register<'a, E: From<MemoryError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<Vec<f32>, _>(
            name,
            MapMechanismError::new(self, E::from),
            |mapped, call| {
                let gradients = mapped.inner().backward_recorded(call)?;
                Ok(CallCotangents {
                    input: Some(PortCotangent::new(gradients.input)),
                    previous_state: Some(PortCotangent::new(gradients.previous_state)),
                    parameters: None,
                })
            },
        )
    }

    #[cfg(feature = "training")]
    pub(crate) fn backward_recorded<E: From<MemoryError>>(
        &self,
        call: RegisteredCall<'_, [f32], MemoryState, MemoryState>,
    ) -> Result<MultiScaleGradients, RegisteredBackwardError<E>> {
        let zeros = vec![0.0; call.output.as_ref().len()];
        let [output, state] = [call.output_cotangent, call.next_state_cotangent]
            .map(|cotangent| cotangent.map(PortCotangent::get::<Vec<f32>>).transpose());
        self.backward(
            call.input,
            call.previous_state,
            output?.unwrap_or(&zeros),
            state?.unwrap_or(&zeros),
        )
        .map_err(|error| {
            RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(error)))
        })
    }

    fn validate_transition(&self, input: &[f32], state: &MemoryState) -> Result<(), MemoryError> {
        validate_row(input, self.width.get())?;
        if state.0.len() != self.state_width {
            return Err(MemoryError::StateWidth {
                expected: self.state_width,
                actual: state.0.len(),
            });
        }
        Ok(())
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
        self.validate_transition(input, state)?;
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

/// Gradients for the input, previous bank and per-scale retention.
#[derive(Debug, PartialEq)]
pub struct MultiScaleGradients {
    pub input: Vec<f32>,
    pub previous_state: Vec<f32>,
    pub retentions: Vec<f32>,
}

impl DifferentiableMechanism for MultiScaleMemory {
    type OutputCotangent = [f32];
    type StateCotangent = [f32];
    type Gradients = MultiScaleGradients;

    fn previous_state_cotangent(gradients: &Self::Gradients) -> &[f32] {
        &gradients.previous_state
    }

    fn backward(
        &self,
        input: &[f32],
        previous: &MemoryState,
        output_cotangent: &[f32],
        next_state_cotangent: &[f32],
    ) -> Result<Self::Gradients, MemoryError> {
        self.validate_transition(input, previous)?;
        validate_row(output_cotangent, self.state_width)?;
        validate_row(next_state_cotangent, self.state_width)?;
        let mut input_gradient = vec![0.0; self.width.get()];
        let mut previous_state = Vec::with_capacity(self.state_width);
        let mut retentions = Vec::with_capacity(self.retentions.len());
        for (scale, &retention) in self.retentions.iter().enumerate() {
            let retention = f64::from(retention);
            let mut retention_gradient = 0.0;
            let start = scale * self.width.get();
            for (column, accumulation) in input_gradient.iter_mut().enumerate() {
                let index = start + column;
                let gradient =
                    f64::from(output_cotangent[index]) + f64::from(next_state_cotangent[index]);
                *accumulation += (1.0 - retention) * gradient;
                previous_state.push(finite_f32(retention * gradient)?);
                retention_gradient +=
                    (f64::from(previous.0[index]) - f64::from(input[column])) * gradient;
            }
            retentions.push(finite_f32(retention_gradient)?);
        }
        Ok(MultiScaleGradients {
            input: input_gradient
                .into_iter()
                .map(finite_f32)
                .collect::<Result<_, _>>()?,
            previous_state,
            retentions,
        })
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

pub(super) fn finite_f32(value: f64) -> Result<f32, MemoryError> {
    let value = value as f32;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(MemoryError::NumericalOverflow)
    }
}
