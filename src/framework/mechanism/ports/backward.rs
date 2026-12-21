use super::{PortRunError, State, TypedPlanTrace, Value, read};
use crate::framework::mechanism::{
    CallCotangents, CallPullback, PlanBackwardError, PlanGradients, PlanPullback, Registry,
};
use std::{any::Any, collections::BTreeMap, error::Error, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CotangentError {
    Type,
    Shape,
    NonFinite,
}

impl fmt::Display for CotangentError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Type => "incompatible cotangent types",
            Self::Shape => "incompatible cotangent shapes",
            Self::NonFinite => "cotangent contains a nonfinite value",
        })
    }
}

impl Error for CotangentError {}

/// Addition for a concrete port cotangent at shared data dependencies.
pub trait PortGradient: Any {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError>;
}

impl PortGradient for Vec<f32> {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        if self.len() != contribution.len() {
            return Err(CotangentError::Shape);
        }
        if !self
            .iter()
            .zip(contribution)
            .all(|(&left, &right)| (left + right).is_finite())
        {
            return Err(CotangentError::NonFinite);
        }
        for (left, &right) in self.iter_mut().zip(contribution) {
            *left += right;
        }
        Ok(())
    }
}

type Accumulate = fn(&mut dyn Any, &dyn Any) -> Result<(), CotangentError>;

/// Type-erased cotangent with checked addition and access to its concrete type.
pub struct PortCotangent {
    value: Box<dyn Any>,
    add: Accumulate,
}

impl PortCotangent {
    pub fn new<G: PortGradient>(gradient: G) -> Self {
        Self {
            value: Box::new(gradient),
            add: |accumulated, contribution| {
                let left = accumulated
                    .downcast_mut::<G>()
                    .ok_or(CotangentError::Type)?;
                let right = contribution
                    .downcast_ref::<G>()
                    .ok_or(CotangentError::Type)?;
                left.accumulate(right)
            },
        }
    }

    pub fn get<G: PortGradient>(&self) -> Result<&G, CotangentError> {
        self.value.downcast_ref().ok_or(CotangentError::Type)
    }
}

/// Recorded call context with concrete forward values.
pub struct RegisteredCall<'a, I: ?Sized, S, O> {
    pub input: &'a I,
    pub previous_state: &'a S,
    pub output: &'a O,
    pub output_cotangent: Option<&'a PortCotangent>,
    pub next_state_cotangent: Option<&'a PortCotangent>,
}

pub type RegisteredCallGradients = CallCotangents<PortCotangent, PortCotangent, Box<dyn Any>>;
pub type RegisteredPlanGradients = PlanGradients<PortCotangent, PortCotangent, Box<dyn Any>>;

#[derive(Debug)]
pub enum RegisteredBackwardError<E> {
    ForwardValue(PortRunError<E>),
    Cotangent(CotangentError),
    MissingCall(String),
    MissingJoin(String),
}

impl<E: fmt::Display> fmt::Display for RegisteredBackwardError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForwardValue(error) => error.fmt(formatter),
            Self::Cotangent(error) => error.fmt(formatter),
            Self::MissingCall(name) => {
                write!(formatter, "no pullback registered for mechanism {name}")
            }
            Self::MissingJoin(name) => write!(formatter, "no pullback registered for join {name}"),
        }
    }
}

impl<E: Error + 'static> Error for RegisteredBackwardError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::ForwardValue(error) => Some(error),
            Self::Cotangent(error) => Some(error),
            _ => None,
        }
    }
}

impl<E> From<CotangentError> for RegisteredBackwardError<E> {
    fn from(error: CotangentError) -> Self {
        Self::Cotangent(error)
    }
}

pub(super) fn recorded<T: 'static, E>(value: &Value) -> Result<&T, RegisteredBackwardError<E>> {
    read(value).map_err(RegisteredBackwardError::ForwardValue)
}

type DynamicCall<'s> = CallPullback<'s, Value, State, PortCotangent, PortCotangent>;
type DynamicCallPullback<'a, E> =
    dyn Fn(DynamicCall<'_>) -> Result<RegisteredCallGradients, RegisteredBackwardError<E>> + 'a;
type DynamicJoinPullback<'a, E> = dyn Fn(
        &[&Value],
        &Value,
        &PortCotangent,
    ) -> Result<[Option<PortCotangent>; 2], RegisteredBackwardError<E>>
    + 'a;

pub(super) struct Pullbacks<'a, E> {
    pub(super) calls: Registry<Box<DynamicCallPullback<'a, E>>>,
    pub(super) joins: Registry<Box<DynamicJoinPullback<'a, E>>>,
}

impl<E> Default for Pullbacks<'_, E> {
    fn default() -> Self {
        Self {
            calls: Registry::default(),
            joins: Registry::default(),
        }
    }
}

/// Trace bound to exactly the registry that produced it.
pub struct RegisteredRecording<'r, 'a, E> {
    pub(super) trace: TypedPlanTrace,
    pub(super) pullbacks: &'r Pullbacks<'a, E>,
}

impl<E> RegisteredRecording<'_, '_, E> {
    pub fn trace(&self) -> &TypedPlanTrace {
        &self.trace
    }

    pub fn backward(
        &self,
        output: Option<PortCotangent>,
        final_states: BTreeMap<String, PortCotangent>,
    ) -> Result<RegisteredPlanGradients, PlanBackwardError<RegisteredBackwardError<E>>> {
        self.trace
            .backward(output, final_states, &mut Dispatch(self.pullbacks))
    }
}

/// Failure at a sequence boundary or at an indexed recorded step.
#[derive(Debug)]
pub enum PlanSequenceError<E> {
    Limit { requested: usize, limit: usize },
    SeedCount { expected: usize, actual: usize },
    Step { index: usize, error: E },
}

impl<E: fmt::Display> fmt::Display for PlanSequenceError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Limit { requested, limit } => {
                write!(
                    formatter,
                    "plan sequence of {requested} steps exceeds limit {limit}"
                )
            }
            Self::SeedCount { expected, actual } => {
                write!(
                    formatter,
                    "expected {expected} sequence seeds, received {actual}"
                )
            }
            Self::Step { index, error } => write!(formatter, "plan sequence step {index}: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for PlanSequenceError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Step { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Consecutive runs of one typed plan, sharing a state boundary.
pub struct RegisteredSequence<'r, 'a, E> {
    pub(super) recordings: Vec<RegisteredRecording<'r, 'a, E>>,
}

pub struct RegisteredSequenceGradients {
    /// Input gradients and named parameter contributions in forward order.
    /// The per-step initial state maps are empty because those signals were
    /// already propagated to the preceding step.
    pub steps: Vec<RegisteredPlanGradients>,
    pub initial_states: BTreeMap<String, PortCotangent>,
}

impl<E> RegisteredSequence<'_, '_, E> {
    /// Backpropagate from the last recorded step through the entire sequence.
    pub fn backward(
        &self,
        output_seeds: Vec<Option<PortCotangent>>,
        mut final_states: BTreeMap<String, PortCotangent>,
    ) -> Result<
        RegisteredSequenceGradients,
        PlanSequenceError<PlanBackwardError<RegisteredBackwardError<E>>>,
    > {
        if output_seeds.len() != self.recordings.len() {
            return Err(PlanSequenceError::SeedCount {
                expected: self.recordings.len(),
                actual: output_seeds.len(),
            });
        }
        let mut steps = Vec::with_capacity(self.recordings.len());
        for (index, (recording, seed)) in self.recordings.iter().zip(output_seeds).enumerate().rev()
        {
            let mut gradients = recording
                .backward(seed, final_states)
                .map_err(|error| PlanSequenceError::Step { index, error })?;
            final_states = std::mem::take(&mut gradients.initial_states);
            steps.push(gradients);
        }
        steps.reverse();
        Ok(RegisteredSequenceGradients {
            steps,
            initial_states: final_states,
        })
    }
}

struct Dispatch<'r, 'a, E>(&'r Pullbacks<'a, E>);

impl<E> PlanPullback<Value, State> for Dispatch<'_, '_, E> {
    type ValueCotangent = PortCotangent;
    type StateCotangent = PortCotangent;
    type Parameters = Box<dyn Any>;
    type Error = RegisteredBackwardError<E>;

    fn call(&mut self, event: DynamicCall<'_>) -> Result<RegisteredCallGradients, Self::Error> {
        let backward = self
            .0
            .calls
            .get(event.name)
            .ok_or_else(|| RegisteredBackwardError::MissingCall(event.name.to_owned()))?;
        backward(event)
    }

    fn join(
        &mut self,
        name: &str,
        inputs: &[&Value],
        output: &Value,
        cotangent: &PortCotangent,
    ) -> Result<Vec<Option<PortCotangent>>, Self::Error> {
        let backward = self
            .0
            .joins
            .get(name)
            .ok_or_else(|| RegisteredBackwardError::MissingJoin(name.to_owned()))?;
        Ok(Vec::from(backward(inputs, output, cotangent)?))
    }

    fn add_values(
        &mut self,
        accumulated: &mut PortCotangent,
        contribution: PortCotangent,
    ) -> Result<(), Self::Error> {
        (accumulated.add)(accumulated.value.as_mut(), contribution.value.as_ref())
            .map_err(RegisteredBackwardError::Cotangent)
    }
}
