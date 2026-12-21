use super::{ExecutionMode, InstanceError, Mechanism, check_effects};
use std::{borrow::Borrow, error::Error, fmt};

/// Reverse-mode derivative of one mechanism transition with the discrete
/// execution decisions held fixed. The output cotangent is supplied by the
/// current consumer and the next-state cotangent by later transitions.
pub trait DifferentiableMechanism: Mechanism {
    type OutputCotangent: ?Sized;
    type StateCotangent: ?Sized;
    type Gradients;

    /// Extract the state cotangent to pass to the preceding transition.
    fn previous_state_cotangent(gradients: &Self::Gradients) -> &Self::StateCotangent;

    fn backward(
        &self,
        input: &Self::Input,
        previous: &Self::State,
        output_cotangent: &Self::OutputCotangent,
        next_state_cotangent: &Self::StateCotangent,
    ) -> Result<Self::Gradients, Self::Error>;
}

#[derive(Debug, PartialEq, Eq)]
pub enum TapeError<E> {
    StepBudget {
        requested: usize,
        limit: usize,
    },
    OutputCotangentCount {
        expected: usize,
        actual: usize,
    },
    Transition {
        step: usize,
        error: InstanceError<E>,
    },
}

impl<E: fmt::Display> fmt::Display for TapeError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StepBudget { requested, limit } => {
                write!(
                    formatter,
                    "{requested} tape steps exceed the limit of {limit}"
                )
            }
            Self::OutputCotangentCount { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} output cotangents, received {actual}"
                )
            }
            Self::Transition { step, error } => write!(formatter, "tape step {step}: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for TapeError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Transition { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// A bounded recording of consecutive transitions of one mechanism. Inputs
/// and the mechanism are borrowed across the recording and backward pass.
/// The initial state can start a sequence or a truncated training segment.
pub struct RecurrentTape<'a, M: DifferentiableMechanism, I> {
    mechanism: &'a M,
    inputs: &'a [I],
    previous: Vec<M::State>,
    outputs: Vec<M::Output>,
    final_state: M::State,
    mode: ExecutionMode,
}

impl<'a, M, I> RecurrentTape<'a, M, I>
where
    M: DifferentiableMechanism,
    I: Borrow<M::Input>,
{
    pub fn record(
        mechanism: &'a M,
        inputs: &'a [I],
        initial_state: M::State,
        mode: ExecutionMode,
        step_limit: usize,
    ) -> Result<Self, TapeError<M::Error>> {
        if inputs.len() > step_limit {
            return Err(TapeError::StepBudget {
                requested: inputs.len(),
                limit: step_limit,
            });
        }
        let mut previous = Vec::with_capacity(inputs.len());
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut state = initial_state;
        for (step, input) in inputs.iter().enumerate() {
            check_effects(mechanism, mode)
                .map_err(|error| TapeError::Transition { step, error })?;
            let (output, next) = mechanism
                .transition(input.borrow(), &state)
                .map_err(|error| TapeError::Transition {
                    step,
                    error: InstanceError::Mechanism(error),
                })?;
            previous.push(state);
            outputs.push(output);
            state = next;
        }
        Ok(Self {
            mechanism,
            inputs,
            previous,
            outputs,
            final_state: state,
            mode,
        })
    }

    pub fn outputs(&self) -> &[M::Output] {
        &self.outputs
    }

    pub fn final_state(&self) -> &M::State {
        &self.final_state
    }

    /// Propagate from the last step to the first, returning one gradient
    /// record per step in original execution order. With an empty tape the
    /// terminal state cotangent already describes the initial state.
    pub fn backward<G: Borrow<M::OutputCotangent>>(
        &self,
        output_cotangents: &[G],
        terminal_state_cotangent: &M::StateCotangent,
    ) -> Result<Vec<M::Gradients>, TapeError<M::Error>> {
        if output_cotangents.len() != self.inputs.len() {
            return Err(TapeError::OutputCotangentCount {
                expected: self.inputs.len(),
                actual: output_cotangents.len(),
            });
        }
        let mut reversed = Vec::with_capacity(self.inputs.len());
        for (step, ((input, previous), output)) in self
            .inputs
            .iter()
            .zip(&self.previous)
            .zip(output_cotangents)
            .enumerate()
            .rev()
        {
            check_effects(self.mechanism, self.mode)
                .map_err(|error| TapeError::Transition { step, error })?;
            let next_state = reversed
                .last()
                .map_or(terminal_state_cotangent, M::previous_state_cotangent);
            let gradient = self
                .mechanism
                .backward(input.borrow(), previous, output.borrow(), next_state)
                .map_err(|error| TapeError::Transition {
                    step,
                    error: InstanceError::Mechanism(error),
                })?;
            reversed.push(gradient);
        }
        reversed.reverse();
        Ok(reversed)
    }
}
