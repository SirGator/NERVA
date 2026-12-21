/// Origin of a value consumed by a call, predicate or join.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueSource {
    Input,
    Event(usize),
}

/// A successful evaluation event, in execution order.
#[derive(Debug, PartialEq)]
pub enum TraceEvent<V, S> {
    Call {
        name: String,
        input: ValueSource,
        /// Earlier call to the same slot in this run, or the session state
        /// at the start of the run if this is the slot's first call.
        previous_call: Option<usize>,
        previous_state: S,
        output: V,
    },
    Decision {
        predicate: String,
        input: ValueSource,
        selected: bool,
    },
    Join {
        name: String,
        inputs: Vec<ValueSource>,
        output: V,
    },
}

/// Values and dependencies for one successful plan run. State dependencies
/// from before this run terminate at each slot's first recorded state.
#[derive(Debug, PartialEq)]
pub struct PlanTrace<V, S> {
    pub(super) input: V,
    pub(super) events: Vec<TraceEvent<V, S>>,
    pub(super) output: ValueSource,
}

impl<V, S> PlanTrace<V, S> {
    pub fn events(&self) -> &[TraceEvent<V, S>] {
        &self.events
    }

    pub fn output_source(&self) -> ValueSource {
        self.output
    }

    pub fn value(&self, source: ValueSource) -> Option<&V> {
        match source {
            ValueSource::Input => Some(&self.input),
            ValueSource::Event(index) => match self.events.get(index)? {
                TraceEvent::Call { output, .. } | TraceEvent::Join { output, .. } => Some(output),
                TraceEvent::Decision { .. } => None,
            },
        }
    }
}

pub(super) struct Recorder<V, S> {
    pub(super) trace: PlanTrace<V, S>,
    pub(super) previous_calls: Vec<Option<usize>>,
    pub(super) copy_value: fn(&V) -> V,
    pub(super) copy_state: fn(&S) -> S,
}

impl<V, S> Recorder<V, S> {
    pub(super) fn push(&mut self, event: TraceEvent<V, S>) -> ValueSource {
        let index = self.trace.events.len();
        self.trace.events.push(event);
        ValueSource::Event(index)
    }
}
