//! Type-checked declarative composition over owned Rust port values.

use super::{
    Effects, ExecutionMode, InstanceError, Join, Mechanism, Plan, PlanBudget, PlanError, PlanRunStats, PlanSession, PlanSpec,
    PlanTrace, Predicate, RegistrationError, Registry,
};
use std::{
    any::{Any, TypeId, type_name},
    borrow::Borrow,
    collections::BTreeMap,
    error::Error,
    fmt,
    marker::PhantomData,
    rc::Rc,
};

mod backward;
pub use backward::{
    CotangentError, PortCotangent, PortGradient, RegisteredBackwardError, RegisteredCall,
    RegisteredCallGradients, RegisteredPlanGradients, RegisteredRecording, PlanSequenceError,
    RegisteredSequence, RegisteredSequenceGradients,
};
use backward::{Pullbacks, recorded};

type Value = Rc<dyn Any>;
type State = Rc<dyn Any>;

/// Heterogeneous snapshots retain concrete Rust types for checked downcasts.
pub type TypedPlanTrace = PlanTrace<Rc<dyn Any>, Rc<dyn Any>>;

/// Execution errors from mechanisms, predicates and joins in a typed plan.
#[derive(Debug, PartialEq, Eq)]
pub enum PortRunError<E> {
    Operation(E),
    InvalidType,
}

impl<E: fmt::Display> fmt::Display for PortRunError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Operation(error) => error.fmt(formatter),
            Self::InvalidType => {
                formatter.write_str("compiled plan encountered an unexpected port or state type")
            }
        }
    }
}

impl<E: Error + 'static> Error for PortRunError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Operation(error) => Some(error),
            Self::InvalidType => None,
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Port {
    id: TypeId,
    name: &'static str,
}

impl Port {
    fn of<T: 'static>() -> Self {
        Self {
            id: TypeId::of::<T>(),
            name: type_name::<T>(),
        }
    }

    fn require(self, actual: Self, location: &str) -> Result<(), PlanError> {
        if self.id == actual.id {
            Ok(())
        } else {
            Err(PlanError::PortMismatch {
                location: location.to_owned(),
                expected: self.name,
                actual: actual.name,
            })
        }
    }
}

type Erased<'a, E> =
    Box<dyn Mechanism<Input = Value, Output = Value, State = State, Error = PortRunError<E>> + 'a>;

struct Adapter<M, I>(Rc<M>, PhantomData<fn(I)>);

impl<M: Mechanism, I> Mechanism for Adapter<M, I>
where
    I: Borrow<M::Input> + 'static,
    M::Output: 'static,
    M::State: 'static,
{
    type Input = Value;
    type Output = Value;
    type State = State;
    type Error = PortRunError<M::Error>;

    fn effects(&self) -> Effects {
        self.0.effects()
    }

    fn initial_state(&self) -> Result<State, Self::Error> {
        let state = self.0.initial_state().map_err(PortRunError::Operation)?;
        Ok(Rc::new(state))
    }

    fn transition(&self, input: &Value, state: &State) -> Result<(Value, State), Self::Error> {
        let input: &I = read(input)?;
        let state = state.downcast_ref().ok_or(PortRunError::InvalidType)?;
        let (output, next) = self
            .0
            .transition(input.borrow(), state)
            .map_err(PortRunError::Operation)?;
        Ok((Rc::new(output), Rc::new(next)))
    }
}

fn read<T: 'static, E>(value: &Value) -> Result<&T, PortRunError<E>> {
    value.downcast_ref().ok_or(PortRunError::InvalidType)
}

type Predicates<'a, E> = Registry<Box<Predicate<'a, Erased<'a, E>>>>;
type Joins<'a, E> = Registry<Box<Join<'a, Erased<'a, E>>>>;

/// Registry for mechanisms with different port and state types and a common
/// operation error type. Signatures are inferred from the Rust implementations.
pub struct PortRegistry<'a, E> {
    mechanisms: Registry<Erased<'a, E>>,
    predicates: Predicates<'a, E>,
    joins: Joins<'a, E>,
    pullbacks: Pullbacks<'a, E>,
    mechanism_ports: BTreeMap<String, (Port, Port)>,
    predicate_ports: BTreeMap<String, Port>,
    join_ports: BTreeMap<String, ([Port; 2], Port)>,
}

impl<E> Default for PortRegistry<'_, E> {
    fn default() -> Self {
        Self {
            mechanisms: Registry::default(),
            predicates: Registry::default(),
            joins: Registry::default(),
            pullbacks: Pullbacks::default(),
            mechanism_ports: BTreeMap::new(),
            predicate_ports: BTreeMap::new(),
            join_ports: BTreeMap::new(),
        }
    }
}

impl<'a, E: 'a> PortRegistry<'a, E> {
    pub fn register<M>(&mut self, name: String, mechanism: M) -> Result<(), RegistrationError>
    where
        M: Mechanism<Error = E> + 'a,
        M::Input: Sized + 'static,
        M::Output: 'static,
        M::State: 'static,
    {
        self.register_borrowed::<M::Input, M>(name, mechanism)
    }

    /// Register the owned input carrier for a mechanism that borrows its input.
    /// For example, a Vec<f32> port can feed a mechanism accepting [f32].
    pub fn register_borrowed<I, M>(
        &mut self,
        name: String,
        mechanism: M,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        self.register_shared::<I, M>(name, Rc::new(mechanism))
    }

    /// Register a mechanism and its local derivative against the same immutable
    /// configuration. The input carrier may lend a slice or another view.
    /// A pullback must not change the mechanism configuration or session state.
    pub fn register_with_pullback<I, M>(
        &mut self,
        name: String,
        mechanism: M,
        backward: impl Fn(
            &M,
            RegisteredCall<'_, M::Input, M::State, M::Output>,
        ) -> Result<RegisteredCallGradients, RegisteredBackwardError<E>>
        + 'a,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        let mechanism = Rc::new(mechanism);
        self.register_shared::<I, M>(name.clone(), Rc::clone(&mechanism))?;
        self.pullbacks.calls.register(
            name,
            Box::new(move |event| {
                let input: &I = recorded(event.input)?;
                backward(
                    &mechanism,
                    RegisteredCall {
                        input: input.borrow(),
                        previous_state: recorded(event.previous_state)?,
                        output: recorded(event.output)?,
                        output_cotangent: event.output_cotangent,
                        next_state_cotangent: event.next_state_cotangent,
                    },
                )
            }),
        )
    }

    fn register_shared<I, M>(
        &mut self,
        name: String,
        mechanism: Rc<M>,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        self.mechanisms.register(
            name.clone(),
            Box::new(Adapter::<M, I>(mechanism, PhantomData)),
        )?;
        self.mechanism_ports
            .insert(name, (Port::of::<I>(), Port::of::<M::Output>()));
        Ok(())
    }

    pub fn register_predicate<I: 'static>(
        &mut self,
        name: String,
        predicate: impl Fn(&I) -> Result<bool, E> + 'a,
    ) -> Result<(), RegistrationError> {
        self.predicates.register(
            name.clone(),
            Box::new(move |value| predicate(read(value)?).map_err(PortRunError::Operation)),
        )?;
        self.predicate_ports.insert(name, Port::of::<I>());
        Ok(())
    }

    /// Register a binary join over the two ordered branch outputs.
    pub fn register_join<L: 'static, R: 'static, O: 'static>(
        &mut self,
        name: String,
        join: impl Fn(&L, &R) -> Result<O, E> + 'a,
    ) -> Result<(), RegistrationError> {
        self.joins.register(
            name.clone(),
            Box::new(move |values| {
                let [left, right] = values.as_slice() else {
                    return Err(PortRunError::InvalidType);
                };
                let output = join(read(left)?, read(right)?).map_err(PortRunError::Operation)?;
                Ok(Rc::new(output))
            }),
        )?;
        self.join_ports
            .insert(name, ([Port::of::<L>(), Port::of::<R>()], Port::of::<O>()));
        Ok(())
    }

    /// Register the derivative together with the ordered binary join.
    pub fn register_join_with_pullback<L: 'static, R: 'static, O: 'static>(
        &mut self,
        name: String,
        join: impl Fn(&L, &R) -> Result<O, E> + 'a,
        backward: impl Fn(
            &L,
            &R,
            &O,
            &PortCotangent,
        ) -> Result<[Option<PortCotangent>; 2], RegisteredBackwardError<E>>
        + 'a,
    ) -> Result<(), RegistrationError> {
        self.register_join(name.clone(), join)?;
        self.pullbacks.joins.register(
            name,
            Box::new(move |inputs, output, cotangent| {
                let [left, right] = inputs else {
                    return Err(RegisteredBackwardError::ForwardValue(
                        PortRunError::InvalidType,
                    ));
                };
                backward(
                    recorded(left)?,
                    recorded(right)?,
                    recorded(output)?,
                    cotangent,
                )
            }),
        )
    }

    pub fn compile<'r, I: 'static, O: 'static>(
        &'r self,
        spec: &PlanSpec,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<TypedPlan<'r, 'a, I, O, E>, PlanError> {
        let plan = Plan::compile_with_joins(
            spec,
            &self.mechanisms,
            Some(&self.predicates),
            &self.joins,
            mode,
            call_budget,
        )?;
        let output = self.output_port(spec, Port::of::<I>())?;
        Port::of::<O>().require(output, "plan output")?;
        Ok(TypedPlan {
            plan,
            pullbacks: &self.pullbacks,
            ports: PhantomData,
        })
    }

    /// Compile and validate both execution budgets before returning a plan.
    pub fn compile_bounded<'r, I: 'static, O: 'static>(
        &'r self,
        spec: &PlanSpec,
        mode: ExecutionMode,
        budget: PlanBudget,
    ) -> Result<TypedPlan<'r, 'a, I, O, E>, PlanError> {
        let plan = self.compile(spec, mode, budget.calls)?;
        plan.validate_node_budget(budget.node_visits)?;
        Ok(plan)
    }

    // The shared compiler has already resolved names and bounded nesting.
    fn output_port(&self, spec: &PlanSpec, input: Port) -> Result<Port, PlanError> {
        match spec {
            PlanSpec::Call(name) => {
                let (expected, output) = self.mechanism_ports[name];
                expected.require(input, name)?;
                Ok(output)
            }
            PlanSpec::Sequence(items) => items
                .iter()
                .try_fold(input, |input, item| self.output_port(item, input)),
            PlanSpec::Repeat { count, body } => {
                let output = self.output_port(body, input)?;
                if count.get() > 1 {
                    input.require(output, "repeat feedback")?;
                }
                Ok(output)
            }
            PlanSpec::Branch {
                predicate,
                when_true,
                when_false,
            } => {
                self.predicate_ports[predicate].require(input, predicate)?;
                let yes = self.output_port(when_true, input)?;
                let no = self.output_port(when_false, input)?;
                yes.require(no, "conditional output")?;
                Ok(yes)
            }
            PlanSpec::Parallel { branches, join } => {
                let (inputs, output) = self.join_ports[join];
                if branches.len() != inputs.len() {
                    return Err(PlanError::JoinArity {
                        name: join.clone(),
                        expected: inputs.len(),
                        actual: branches.len(),
                    });
                }
                for (branch, expected) in branches.iter().zip(inputs) {
                    expected.require(self.output_port(branch, input)?, join)?;
                }
                Ok(output)
            }
        }
    }
}

pub struct TypedPlan<'r, 'a, I, O, E> {
    plan: Plan<'r, Erased<'a, E>>,
    pullbacks: &'r Pullbacks<'a, E>,
    ports: PhantomData<fn(I) -> O>,
}

impl<'r, 'a, I: 'static, O: 'static, E> TypedPlan<'r, 'a, I, O, E> {
    pub fn calls_per_run(&self) -> usize {
        self.plan.calls_per_run()
    }

    /// Upper bound on interpreter node visits, or `None` on overflow.
    pub fn node_visits_per_run(&self) -> Option<usize> {
        self.plan.node_visits_per_run()
    }

    /// Check the structural execution budget for one run.
    pub fn validate_node_budget(&self, budget: usize) -> Result<(), PlanError> {
        self.plan.validate_node_budget(budget)
    }

    pub fn session(
        &self,
    ) -> Result<TypedSession<'_, 'r, 'a, I, O, E>, InstanceError<PortRunError<E>>> {
        Ok(TypedSession {
            session: self.plan.session()?,
            pullbacks: self.pullbacks,
            ports: PhantomData,
        })
    }
}

type RegisteredRun<'r, 'a, O, E> =
    Result<(Rc<O>, RegisteredRecording<'r, 'a, E>), InstanceError<PortRunError<E>>>;

type RegisteredSequenceRun<'r, 'a, O, E> = Result<
    (Vec<Rc<O>>, RegisteredSequence<'r, 'a, E>),
    PlanSequenceError<InstanceError<PortRunError<E>>>,
>;

pub struct TypedSession<'p, 'r, 'a, I, O, E> {
    session: PlanSession<'p, 'r, Erased<'a, E>>,
    pullbacks: &'r Pullbacks<'a, E>,
    ports: PhantomData<fn(I) -> O>,
}

impl<'p, 'r, 'a, I: 'static, O: 'static, E> TypedSession<'p, 'r, 'a, I, O, E> {
    /// Start a new session at the current mechanism state of this session.
    ///
    /// Both sessions share the validated plan and its registered parameters.
    /// Their state slots advance and reset independently. As with ordinary
    /// sessions, mechanisms must follow the contract for shared resources.
    pub fn fork(&self) -> Self {
        Self {
            session: self.session.fork(),
            pullbacks: self.pullbacks,
            ports: PhantomData,
        }
    }

    pub fn run(&mut self, input: I) -> Result<Rc<O>, InstanceError<PortRunError<E>>> {
        self.session
            .run(Rc::new(input))?
            .downcast()
            .map_err(|_| InstanceError::Mechanism(PortRunError::InvalidType))
    }

    /// Execute and return callback and branch counters without recording a tape.
    pub fn run_profiled(
        &mut self,
        input: I,
    ) -> Result<(Rc<O>, PlanRunStats), InstanceError<PortRunError<E>>> {
        let (output, stats) = self.session.run_profiled(Rc::new(input))?;
        let output = output
            .downcast()
            .map_err(|_| InstanceError::Mechanism(PortRunError::InvalidType))?;
        Ok((output, stats))
    }

    pub fn run_recorded(
        &mut self,
        input: I,
    ) -> Result<(Rc<O>, TypedPlanTrace), InstanceError<PortRunError<E>>> {
        let (output, trace) = self.session.run_recorded(Rc::new(input))?;
        let output = output
            .downcast()
            .map_err(|_| InstanceError::Mechanism(PortRunError::InvalidType))?;
        Ok((output, trace))
    }

    pub fn run_for_backward(&mut self, input: I) -> RegisteredRun<'r, 'a, O, E> {
        let (output, trace) = self.run_recorded(input)?;
        Ok((
            output,
            RegisteredRecording {
                trace,
                pullbacks: self.pullbacks,
            },
        ))
    }

    /// Record consecutive inputs atomically with respect to session state.
    /// Forward failure discards every state transition in the sequence.
    pub fn record_sequence(
        &mut self,
        inputs: Vec<I>,
        step_limit: usize,
    ) -> RegisteredSequenceRun<'r, 'a, O, E> {
        if inputs.len() > step_limit {
            return Err(PlanSequenceError::Limit {
                requested: inputs.len(),
                limit: step_limit,
            });
        }
        let mut pending = self.fork();
        let mut outputs = Vec::with_capacity(inputs.len());
        let mut recordings = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.into_iter().enumerate() {
            let (output, recording) = pending
                .run_for_backward(input)
                .map_err(|error| PlanSequenceError::Step { index, error })?;
            outputs.push(output);
            recordings.push(recording);
        }
        self.session = pending.session;
        Ok((outputs, RegisteredSequence { recordings }))
    }

    /// Record inputs and segment boundaries for deterministic replay.
    /// Each segment retains its starting state. Intermediate values
    /// are reconstructed during backward, one segment at a time.
    /// Mechanisms must replay deterministically from the supplied
    /// input and state, including any random generator state.
    pub fn record_checkpointed_sequence(
        &mut self,
        inputs: Vec<I>,
        step_limit: usize,
        segment_size: std::num::NonZeroUsize,
    ) -> CheckpointedSequenceRun<'p, 'r, 'a, O, E> {
        if inputs.len() > step_limit {
            return Err(PlanSequenceError::Limit {
                requested: inputs.len(),
                limit: step_limit,
            });
        }
        let inputs: Vec<Value> = inputs
            .into_iter()
            .map(|input| Rc::new(input) as Value)
            .collect();
        let mut pending = self.session.fork();
        let mut boundaries = Vec::new();
        let mut outputs = Vec::with_capacity(inputs.len());
        for (index, input) in inputs.iter().enumerate() {
            if index.is_multiple_of(segment_size.get()) {
                boundaries.push(pending.fork());
            }
            let output = pending
                .run(Rc::clone(input))
                .and_then(|output| {
                    output
                        .downcast()
                        .map_err(|_| InstanceError::Mechanism(PortRunError::InvalidType))
                })
                .map_err(|error| PlanSequenceError::Step { index, error })?;
            outputs.push(output);
        }
        self.session = pending;
        Ok((
            outputs,
            CheckpointedSequence {
                inputs,
                boundaries,
                segment_size,
                pullbacks: self.pullbacks,
            },
        ))
    }

    pub fn reset(&mut self) -> Result<(), InstanceError<PortRunError<E>>> {
        self.session.reset()
    }
}

type CheckpointedSequenceRun<'p, 'r, 'a, O, E> = Result<
    (Vec<Rc<O>>, CheckpointedSequence<'p, 'r, 'a, E>),
    PlanSequenceError<InstanceError<PortRunError<E>>>,
>;

/// An input sequence plus snapshots of the state at segment boundaries.
pub struct CheckpointedSequence<'p, 'r, 'a, E> {
    inputs: Vec<Value>,
    boundaries: Vec<PlanSession<'p, 'r, Erased<'a, E>>>,
    segment_size: std::num::NonZeroUsize,
    pullbacks: &'r Pullbacks<'a, E>,
}

#[derive(Debug)]
pub enum PlanReplayError<E> {
    Forward(InstanceError<PortRunError<E>>),
    Backward(super::PlanBackwardError<RegisteredBackwardError<E>>),
}

impl<E: fmt::Display> fmt::Display for PlanReplayError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Forward(error) => write!(formatter, "replay transition failed: {error}"),
            Self::Backward(error) => write!(formatter, "replayed pullback failed: {error}"),
        }
    }
}

impl<E: Error + 'static> Error for PlanReplayError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Forward(error) => Some(error),
            Self::Backward(error) => Some(error),
        }
    }
}

impl<E> CheckpointedSequence<'_, '_, '_, E> {
    /// Number of saved starting states, excluding the live session state.
    pub fn checkpoint_count(&self) -> usize {
        self.boundaries.len()
    }

    /// Replay and differentiate segments from last to first. This does
    /// not advance or reset the live session.
    pub fn backward(
        &self,
        mut output_seeds: Vec<Option<PortCotangent>>,
        mut final_states: BTreeMap<String, PortCotangent>,
    ) -> Result<RegisteredSequenceGradients, PlanSequenceError<PlanReplayError<E>>> {
        if output_seeds.len() != self.inputs.len() {
            return Err(PlanSequenceError::SeedCount {
                expected: self.inputs.len(),
                actual: output_seeds.len(),
            });
        }
        let mut steps = Vec::with_capacity(self.inputs.len());
        let size = self.segment_size.get();
        for (segment, (boundary, inputs)) in self
            .boundaries
            .iter()
            .zip(self.inputs.chunks(size))
            .enumerate()
            .rev()
        {
            let start = segment * size;
            let mut session = boundary.fork();
            let mut recordings = Vec::with_capacity(inputs.len());
            for (offset, input) in inputs.iter().enumerate() {
                let (_, trace) = session.run_recorded(Rc::clone(input)).map_err(|error| {
                    PlanSequenceError::Step {
                        index: start + offset,
                        error: PlanReplayError::Forward(error),
                    }
                })?;
                recordings.push(RegisteredRecording {
                    trace,
                    pullbacks: self.pullbacks,
                });
            }
            let gradients = RegisteredSequence { recordings }
                .backward(output_seeds.split_off(start), final_states)
                .map_err(|error| match error {
                    PlanSequenceError::Step { index, error } => PlanSequenceError::Step {
                        index: start + index,
                        error: PlanReplayError::Backward(error),
                    },
                    PlanSequenceError::SeedCount { expected, actual } => {
                        PlanSequenceError::SeedCount { expected, actual }
                    }
                    PlanSequenceError::Limit { requested, limit } => {
                        PlanSequenceError::Limit { requested, limit }
                    }
                })?;
            final_states = gradients.initial_states;
            steps.extend(gradients.steps.into_iter().rev());
        }
        steps.reverse();
        Ok(RegisteredSequenceGradients {
            steps,
            initial_states: final_states,
        })
    }
}
