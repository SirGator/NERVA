use super::{PlanTrace, TraceEvent, ValueSource};
use std::{collections::BTreeMap, error::Error, fmt};

/// Inputs to the pullback of a recorded call. Absent cotangents are zero.
pub struct CallPullback<'a, V, S, G, H> {
    pub name: &'a str,
    pub input: &'a V,
    pub previous_state: &'a S,
    pub output: &'a V,
    pub output_cotangent: Option<&'a G>,
    pub next_state_cotangent: Option<&'a H>,
}

/// Contributions to a call's predecessor values, state and shared parameters.
pub struct CallCotangents<G, H, P> {
    pub input: Option<G>,
    pub previous_state: Option<H>,
    pub parameters: Option<P>,
}

type CallResult<K, V, S> = Result<
    CallCotangents<
        <K as PlanPullback<V, S>>::ValueCotangent,
        <K as PlanPullback<V, S>>::StateCotangent,
        <K as PlanPullback<V, S>>::Parameters,
    >,
    <K as PlanPullback<V, S>>::Error,
>;

/// Differentiable operations over the concrete values in a trace. Implementors
/// define typed cotangents and their addition, including shape validation.
pub trait PlanPullback<V, S> {
    type ValueCotangent;
    type StateCotangent;
    type Parameters;
    type Error;

    fn call(
        &mut self,
        call: CallPullback<'_, V, S, Self::ValueCotangent, Self::StateCotangent>,
    ) -> CallResult<Self, V, S>;

    /// Return one contribution per input in the recorded declaration order.
    fn join(
        &mut self,
        name: &str,
        inputs: &[&V],
        output: &V,
        output_cotangent: &Self::ValueCotangent,
    ) -> Result<Vec<Option<Self::ValueCotangent>>, Self::Error>;

    fn add_values(
        &mut self,
        accumulated: &mut Self::ValueCotangent,
        contribution: Self::ValueCotangent,
    ) -> Result<(), Self::Error>;
}

#[derive(Debug, PartialEq)]
pub struct CallParameterGradient<P> {
    pub event: usize,
    pub name: String,
    pub gradient: P,
}

/// Gradients at the plan boundary and per-call parameter contributions.
#[derive(Debug, PartialEq)]
pub struct PlanGradients<G, H, P> {
    pub input: Option<G>,
    pub initial_states: BTreeMap<String, H>,
    pub parameters: Vec<CallParameterGradient<P>>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PlanBackwardError<E> {
    Pullback {
        event: usize,
        error: E,
    },
    JoinArity {
        event: usize,
        expected: usize,
        actual: usize,
    },
}

impl<E: fmt::Display> fmt::Display for PlanBackwardError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pullback { event, error } => {
                write!(formatter, "pullback at event {event}: {error}")
            }
            Self::JoinArity {
                event,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "join pullback at event {event} returned {actual} cotangents, expected {expected}"
                )
            }
        }
    }
}

impl<E: Error + 'static> Error for PlanBackwardError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Pullback { error, .. } => Some(error),
            Self::JoinArity { .. } => None,
        }
    }
}

type BackwardResult<K, V, S> = Result<
    PlanGradients<
        <K as PlanPullback<V, S>>::ValueCotangent,
        <K as PlanPullback<V, S>>::StateCotangent,
        <K as PlanPullback<V, S>>::Parameters,
    >,
    PlanBackwardError<<K as PlanPullback<V, S>>::Error>,
>;

impl<V, S> PlanTrace<V, S> {
    /// Traverse the recorded dependencies with branch decisions held fixed.
    /// Final state cotangents are keyed by registered slot name. A slot never
    /// visited by this run passes its state cotangent to the boundary unchanged.
    pub fn backward<K: PlanPullback<V, S>>(
        &self,
        output: Option<K::ValueCotangent>,
        mut states: BTreeMap<String, K::StateCotangent>,
        kernel: &mut K,
    ) -> BackwardResult<K, V, S> {
        let mut values = Vec::new();
        values.resize_with(self.events.len() + 1, || None);
        values[source_index(self.output)] = output;
        let mut parameters = Vec::new();
        for (event, record) in self.events.iter().enumerate().rev() {
            let from_kernel = |error| PlanBackwardError::Pullback { event, error };
            let output_cotangent = values[event + 1].take();
            match record {
                TraceEvent::Call {
                    name,
                    input,
                    previous_state,
                    output,
                    ..
                } => {
                    let next_state_cotangent = states.remove(name);
                    if output_cotangent.is_none() && next_state_cotangent.is_none() {
                        continue;
                    }
                    let gradients = kernel
                        .call(CallPullback {
                            name,
                            input: self.recorded_value(*input),
                            previous_state,
                            output,
                            output_cotangent: output_cotangent.as_ref(),
                            next_state_cotangent: next_state_cotangent.as_ref(),
                        })
                        .map_err(from_kernel)?;
                    add_at(kernel, &mut values, *input, gradients.input).map_err(from_kernel)?;
                    if let Some(state) = gradients.previous_state {
                        states.insert(name.clone(), state);
                    }
                    if let Some(gradient) = gradients.parameters {
                        parameters.push(CallParameterGradient {
                            event,
                            name: name.clone(),
                            gradient,
                        });
                    }
                }
                TraceEvent::Join {
                    name,
                    inputs,
                    output,
                } => {
                    let Some(output_cotangent) = output_cotangent else {
                        continue;
                    };
                    let values_in: Vec<_> = inputs
                        .iter()
                        .map(|&source| self.recorded_value(source))
                        .collect();
                    let gradients = kernel
                        .join(name, &values_in, output, &output_cotangent)
                        .map_err(from_kernel)?;
                    if gradients.len() != inputs.len() {
                        return Err(PlanBackwardError::JoinArity {
                            event,
                            expected: inputs.len(),
                            actual: gradients.len(),
                        });
                    }
                    for (&source, gradient) in inputs.iter().zip(gradients) {
                        add_at(kernel, &mut values, source, gradient).map_err(from_kernel)?;
                    }
                }
                TraceEvent::Decision { .. } => {}
            }
        }
        parameters.reverse();
        Ok(PlanGradients {
            input: values[0].take(),
            initial_states: states,
            parameters,
        })
    }

    fn recorded_value(&self, source: ValueSource) -> &V {
        self.value(source)
            .expect("recorded sources refer to produced values")
    }
}

fn source_index(source: ValueSource) -> usize {
    match source {
        ValueSource::Input => 0,
        ValueSource::Event(index) => index + 1,
    }
}

fn add_at<V, S, K: PlanPullback<V, S>>(
    kernel: &mut K,
    values: &mut [Option<K::ValueCotangent>],
    source: ValueSource,
    gradient: Option<K::ValueCotangent>,
) -> Result<(), K::Error> {
    if let Some(gradient) = gradient {
        let destination = &mut values[source_index(source)];
        match destination {
            Some(accumulated) => kernel.add_values(accumulated, gradient)?,
            None => *destination = Some(gradient),
        }
    }
    Ok(())
}
