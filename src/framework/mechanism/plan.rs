//! Declarative sequential composition, bounded recurrence, branching and fork/join.

use super::{Effects, ExecutionMode, InstanceError, Mechanism, Registry, check_effects};
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    num::NonZeroUsize,
};

mod backward;
pub use backward::{
    CallCotangents, CallParameterGradient, CallPullback, PlanBackwardError, PlanGradients,
    PlanPullback,
};

mod trace;
use trace::Recorder;
pub use trace::{PlanTrace, TraceEvent, ValueSource};

type TraceRecorder<M> = Option<Recorder<<M as Mechanism>::Output, <M as Mechanism>::State>>;
type Recording<M> = (
    <M as Mechanism>::Output,
    PlanTrace<<M as Mechanism>::Output, <M as Mechanism>::State>,
);
type Signal<M> = (<M as Mechanism>::Output, ValueSource);

/// A call name also names its state slot. Repeated calls to the same name
/// share that slot. Register different names for independent slots.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(
        tag = "op",
        content = "args",
        rename_all = "snake_case",
        deny_unknown_fields
    )
)]
pub enum PlanSpec {
    Call(String),
    Sequence(Vec<Self>),
    Branch {
        predicate: String,
        when_true: Box<Self>,
        when_false: Box<Self>,
    },
    Parallel {
        branches: Vec<Self>,
        join: String,
    },
    Repeat {
        count: NonZeroUsize,
        body: Box<Self>,
    },
}

const MAX_PLAN_DEPTH: usize = 64;

impl PlanSpec {
    pub(crate) fn referenced_calls(&self) -> Result<BTreeSet<&str>, PlanError> {
        let mut names = BTreeSet::new();
        self.collect_calls(1, &mut names)?;
        Ok(names)
    }

    fn collect_calls<'s>(
        &'s self,
        depth: usize,
        names: &mut BTreeSet<&'s str>,
    ) -> Result<(), PlanError> {
        if depth > MAX_PLAN_DEPTH {
            return Err(PlanError::NestingTooDeep);
        }
        match self {
            Self::Call(name) => {
                names.insert(name);
            }
            Self::Sequence(items)
            | Self::Parallel {
                branches: items, ..
            } => {
                for item in items {
                    item.collect_calls(depth + 1, names)?;
                }
            }
            Self::Repeat { body, .. } => body.collect_calls(depth + 1, names)?,
            Self::Branch {
                when_true,
                when_false,
                ..
            } => {
                when_true.collect_calls(depth + 1, names)?;
                when_false.collect_calls(depth + 1, names)?;
            }
        }
        Ok(())
    }
}

/// Versioned, declarative exchange format. Compile the extracted specification
/// against local registries, execution mode and budget before executing it.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(tag = "version", content = "plan", deny_unknown_fields)
)]
pub enum PlanDocument {
    #[cfg_attr(feature = "checkpoint", serde(rename = "1"))]
    V1(PlanSpec),
}

impl PlanDocument {
    pub fn specification(&self) -> &PlanSpec {
        match self {
            Self::V1(spec) => spec,
        }
    }
}

/// A read-only decision over the current typed value. Implementations must
/// not mutate external state. One invocation consumes one call-budget unit.
pub type Predicate<'a, M> =
    dyn Fn(&<M as Mechanism>::Input) -> Result<bool, <M as Mechanism>::Error> + 'a;

/// A read-only reduction over branch outputs in declaration order. The
/// reduction consumes one call-budget unit and must not mutate external state.
pub type Join<'a, M> = dyn Fn(Vec<<M as Mechanism>::Output>) -> Result<<M as Mechanism>::Output, <M as Mechanism>::Error>
    + 'a;

type JoinRegistry<'a, M> = Registry<Box<Join<'a, M>>>;

struct ParallelSupport<'a, M: Mechanism> {
    joins: &'a JoinRegistry<'a, M>,
    duplicate: fn(&M::Output) -> M::Output,
}

#[derive(Debug, PartialEq, Eq)]
pub enum PlanError {
    UnknownMechanism(String),
    UnknownPredicate(String),
    UnknownJoin(String),
    EmptyParallel,
    PortMismatch {
        location: String,
        expected: &'static str,
        actual: &'static str,
    },
    JoinArity {
        name: String,
        expected: usize,
        actual: usize,
    },
    SharedParallelSlot(String),
    ForbiddenEffects {
        name: String,
        effects: Effects,
    },
    CallBudgetExceeded,
    NodeBudgetExceeded,
    NestingTooDeep,
}

impl fmt::Display for PlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownMechanism(name) => write!(formatter, "unknown mechanism {name}"),
            Self::UnknownPredicate(name) => write!(formatter, "unknown predicate {name}"),
            Self::UnknownJoin(name) => write!(formatter, "unknown join {name}"),
            Self::EmptyParallel => formatter.write_str("parallel composition needs a branch"),
            Self::PortMismatch {
                location,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "{location} expects {expected}, received {actual}"
                )
            }
            Self::JoinArity {
                name,
                expected,
                actual,
            } => {
                write!(
                    formatter,
                    "{name} expects {expected} branches, received {actual}"
                )
            }
            Self::SharedParallelSlot(name) => {
                write!(formatter, "parallel branches share the state slot {name}")
            }
            Self::ForbiddenEffects { name, effects } => {
                write!(formatter, "forbidden effects for {name}: {effects:?}")
            }
            Self::CallBudgetExceeded => formatter.write_str("mechanism call budget exceeded"),
            Self::NodeBudgetExceeded => formatter.write_str("plan node visit budget exceeded"),
            Self::NestingTooDeep => formatter.write_str("mechanism plan nesting exceeds 64 levels"),
        }
    }
}

impl Error for PlanError {}

enum Node {
    Call(usize),
    Sequence(Vec<Self>),
    Repeat(NonZeroUsize, Box<Self>),
    Branch(usize, String, Box<Self>, Box<Self>),
    Parallel(usize, String, Vec<Self>),
}

impl Node {
    fn node_visits(&self) -> Option<usize> {
        match self {
            Self::Call(_) => Some(1),
            Self::Sequence(nodes) | Self::Parallel(_, _, nodes) => nodes
                .iter()
                .try_fold(1usize, |total, node| total.checked_add(node.node_visits()?)),
            Self::Branch(_, _, yes, no) => yes.node_visits()?.max(no.node_visits()?).checked_add(1),
            Self::Repeat(count, body) => body
                .node_visits()?
                .checked_mul(count.get())?
                .checked_add(1),
        }
    }

    fn collect_slots(&self, slots: &mut BTreeSet<usize>) {
        match self {
            Self::Call(slot) => {
                slots.insert(*slot);
            }
            Self::Sequence(nodes) | Self::Parallel(_, _, nodes) => {
                for node in nodes {
                    node.collect_slots(slots);
                }
            }
            Self::Branch(_, _, yes, no) => {
                yes.collect_slots(slots);
                no.collect_slots(slots);
            }
            Self::Repeat(_, body) => body.collect_slots(slots),
        }
    }
}

struct ParallelPlan<'a, M: Mechanism> {
    joins: Vec<&'a Join<'a, M>>,
    duplicate: fn(&M::Output) -> M::Output,
}

/// Independent limits on registered calls and interpreter node visits per run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlanBudget {
    pub calls: usize,
    pub node_visits: usize,
}

/// A validated plan over one compatible port signature. Compilation
/// resolves all names and proves a finite upper bound on mechanism calls.
pub struct Plan<'a, M: Mechanism> {
    root: Node,
    slots: Vec<&'a M>,
    slot_names: Vec<String>,
    predicates: Vec<&'a Predicate<'a, M>>,
    parallel: Option<ParallelPlan<'a, M>>,
    mode: ExecutionMode,
    calls: usize,
}

impl<'a, M: Mechanism> Plan<'a, M>
where
    M::Output: Borrow<M::Input>,
{
    pub fn compile(
        spec: &PlanSpec,
        registry: &'a Registry<M>,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::compile_inner(spec, registry, None, None, mode, call_budget)
    }

    pub fn compile_with_predicates(
        spec: &PlanSpec,
        registry: &'a Registry<M>,
        predicates: &'a Registry<Box<Predicate<'a, M>>>,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<Self, PlanError> {
        Self::compile_inner(spec, registry, Some(predicates), None, mode, call_budget)
    }

    /// Enable fork/join nodes with an owned copy of the input for each arm.
    pub fn compile_with_joins(
        spec: &PlanSpec,
        registry: &'a Registry<M>,
        predicates: Option<&'a Registry<Box<Predicate<'a, M>>>>,
        joins: &'a Registry<Box<Join<'a, M>>>,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<Self, PlanError>
    where
        M::Output: Clone,
    {
        Self::compile_inner(
            spec,
            registry,
            predicates,
            Some(ParallelSupport {
                joins,
                duplicate: M::Output::clone,
            }),
            mode,
            call_budget,
        )
    }

    fn compile_inner(
        spec: &PlanSpec,
        registry: &'a Registry<M>,
        predicates: Option<&'a Registry<Box<Predicate<'a, M>>>>,
        parallel: Option<ParallelSupport<'a, M>>,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<Self, PlanError> {
        let mut compiler = Compiler {
            registry,
            predicates,
            resolved_predicates: Vec::new(),
            joins: parallel.as_ref().map(|support| support.joins),
            resolved_joins: Vec::new(),
            mode,
            call_budget,
            names: BTreeMap::new(),
            slots: Vec::new(),
            slot_names: Vec::new(),
        };
        let (root, calls) = compiler.node(spec, 1)?;
        Ok(Self {
            root,
            slots: compiler.slots,
            slot_names: compiler.slot_names,
            predicates: compiler.resolved_predicates,
            parallel: parallel.map(|support| ParallelPlan {
                joins: compiler.resolved_joins,
                duplicate: support.duplicate,
            }),
            mode,
            calls,
        })
    }

    /// Upper bound including branch decisions and joins.
    pub fn calls_per_run(&self) -> usize {
        self.calls
    }

    /// Upper bound on interpreter node visits per run, including empty
    /// fork arms and composition nodes. Returns `None` if it overflows.
    /// This bound excludes work internal to registered callbacks and clones.
    pub fn node_visits_per_run(&self) -> Option<usize> {
        self.root.node_visits()
    }

    /// Check a structural execution budget in addition to the callback budget.
    pub fn validate_node_budget(&self, budget: usize) -> Result<(), PlanError> {
        self.node_visits_per_run()
            .filter(|&visits| visits <= budget)
            .map(|_| ())
            .ok_or(PlanError::NodeBudgetExceeded)
    }

    pub fn session(&self) -> Result<PlanSession<'_, 'a, M>, InstanceError<M::Error>> {
        Ok(PlanSession {
            plan: self,
            states: self.initial_states()?,
        })
    }

    fn initial_states(&self) -> Result<Vec<M::State>, InstanceError<M::Error>> {
        self.slots
            .iter()
            .map(|mechanism| {
                check_effects(*mechanism, self.mode)?;
                mechanism.initial_state().map_err(InstanceError::Mechanism)
            })
            .collect()
    }
}

struct Compiler<'a, 's, M: Mechanism> {
    registry: &'a Registry<M>,
    predicates: Option<&'a Registry<Box<Predicate<'a, M>>>>,
    resolved_predicates: Vec<&'a Predicate<'a, M>>,
    joins: Option<&'a JoinRegistry<'a, M>>,
    resolved_joins: Vec<&'a Join<'a, M>>,
    mode: ExecutionMode,
    call_budget: usize,
    names: BTreeMap<&'s str, usize>,
    slots: Vec<&'a M>,
    slot_names: Vec<String>,
}

impl<'s, M: Mechanism> Compiler<'_, 's, M> {
    fn node(&mut self, spec: &'s PlanSpec, depth: usize) -> Result<(Node, usize), PlanError> {
        if depth > MAX_PLAN_DEPTH {
            return Err(PlanError::NestingTooDeep);
        }
        let (node, calls) = match spec {
            PlanSpec::Call(name) => {
                let mechanism = self
                    .registry
                    .get(name)
                    .ok_or_else(|| PlanError::UnknownMechanism(name.clone()))?;
                let effects = mechanism.effects();
                if !self.mode.allows(effects) {
                    return Err(PlanError::ForbiddenEffects {
                        name: name.clone(),
                        effects,
                    });
                }
                let slot = *self.names.entry(name).or_insert_with(|| {
                    let slot = self.slots.len();
                    self.slots.push(mechanism);
                    self.slot_names.push(name.clone());
                    slot
                });
                (Node::Call(slot), 1)
            }
            PlanSpec::Sequence(items) => {
                let mut nodes = Vec::new();
                let mut calls = 0usize;
                for item in items {
                    let (node, count) = self.node(item, depth + 1)?;
                    calls = calls
                        .checked_add(count)
                        .filter(|&n| n <= self.call_budget)
                        .ok_or(PlanError::CallBudgetExceeded)?;
                    if count != 0 {
                        nodes.push(node);
                    }
                }
                (Node::Sequence(nodes), calls)
            }
            PlanSpec::Branch {
                predicate,
                when_true,
                when_false,
            } => {
                let decision = self
                    .predicates
                    .and_then(|registry| registry.get(predicate))
                    .ok_or_else(|| PlanError::UnknownPredicate(predicate.clone()))?;
                let index = self.resolved_predicates.len();
                self.resolved_predicates.push(decision.as_ref());
                let (yes, yes_calls) = self.node(when_true, depth + 1)?;
                let (no, no_calls) = self.node(when_false, depth + 1)?;
                let calls = yes_calls
                    .max(no_calls)
                    .checked_add(1)
                    .ok_or(PlanError::CallBudgetExceeded)?;
                (
                    Node::Branch(index, predicate.clone(), Box::new(yes), Box::new(no)),
                    calls,
                )
            }
            PlanSpec::Parallel { branches, join } => {
                if branches.is_empty() {
                    return Err(PlanError::EmptyParallel);
                }
                let reduce = self
                    .joins
                    .and_then(|registry| registry.get(join))
                    .ok_or_else(|| PlanError::UnknownJoin(join.clone()))?;
                let index = self.resolved_joins.len();
                self.resolved_joins.push(reduce.as_ref());
                let mut nodes = Vec::new();
                let mut all_slots = BTreeSet::new();
                let mut calls = 1usize;
                for branch in branches {
                    let (node, count) = self.node(branch, depth + 1)?;
                    calls = calls
                        .checked_add(count)
                        .filter(|&n| n <= self.call_budget)
                        .ok_or(PlanError::CallBudgetExceeded)?;
                    let mut slots = BTreeSet::new();
                    node.collect_slots(&mut slots);
                    if let Some(shared) = slots.intersection(&all_slots).next() {
                        return Err(PlanError::SharedParallelSlot(
                            self.slot_names[*shared].clone(),
                        ));
                    }
                    all_slots.append(&mut slots);
                    nodes.push(node);
                }
                (Node::Parallel(index, join.clone(), nodes), calls)
            }
            PlanSpec::Repeat { count, body } => {
                let (node, calls) = self.node(body, depth + 1)?;
                let calls = calls
                    .checked_mul(count.get())
                    .ok_or(PlanError::CallBudgetExceeded)?;
                if calls == 0 {
                    (node, 0)
                } else {
                    (Node::Repeat(*count, Box::new(node)), calls)
                }
            }
        };
        if calls > self.call_budget {
            return Err(PlanError::CallBudgetExceeded);
        }
        Ok((node, calls))
    }
}

/// Counts from one successful plan run, excluding work inside callbacks.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct PlanRunStats {
    /// Completed mechanism, predicate and join calls.
    pub calls: usize,
    /// Interpreter node visits, saturating at `usize::MAX`.
    pub node_visits: usize,
    /// Branch decisions aggregated by the registered predicate name.
    pub decisions: BTreeMap<String, BranchDecisions>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BranchDecisions {
    pub when_true: usize,
    pub when_false: usize,
}

impl PlanRunStats {
    fn record_decision(&mut self, predicate: &str, selected: bool) {
        let counts = if let Some(counts) = self.decisions.get_mut(predicate) {
            counts
        } else {
            self.decisions.entry(predicate.to_owned()).or_default()
        };
        if selected {
            counts.when_true += 1;
        } else {
            counts.when_false += 1;
        }
    }
}

/// Isolated state for one validated plan. A failed run discards its pending
/// state transitions. External side effects remain the implementation's
/// responsibility, as in the underlying mechanism contract.
pub struct PlanSession<'p, 'a, M: Mechanism> {
    plan: &'p Plan<'a, M>,
    states: Vec<M::State>,
}

impl<M: Mechanism> PlanSession<'_, '_, M>
where
    M::Output: Borrow<M::Input>,
{
    pub(super) fn fork(&self) -> Self
    where
        M::State: Clone,
    {
        Self { plan: self.plan, states: self.states.clone() }
    }

    pub fn run(&mut self, input: M::Output) -> Result<M::Output, InstanceError<M::Error>> {
        self.run_inner(input, &mut None, &mut None)
            .map(|(output, _)| output)
    }

    /// Execute while counting callbacks, node visits and branch decisions.
    /// The report retains no forward values or state snapshots.
    pub fn run_profiled(
        &mut self,
        input: M::Output,
    ) -> Result<(M::Output, PlanRunStats), InstanceError<M::Error>> {
        let mut stats = Some(PlanRunStats::default());
        let (output, _) = self.run_inner(input, &mut None, &mut stats)?;
        Ok((output, stats.expect("profiling enabled")))
    }

    /// Record the path actually executed, with cloned snapshots of input,
    /// produced values and predecessor states. Publication remains atomic
    /// with respect to the session's state.
    pub fn run_recorded(
        &mut self,
        input: M::Output,
    ) -> Result<Recording<M>, InstanceError<M::Error>>
    where
        M::Output: Clone,
        M::State: Clone,
    {
        let mut recorder = Some(Recorder {
            trace: PlanTrace {
                input: input.clone(),
                events: Vec::new(),
                output: ValueSource::Input,
            },
            previous_calls: vec![None; self.states.len()],
            copy_value: M::Output::clone,
            copy_state: M::State::clone,
        });
        let (output, source) = self.run_inner(input, &mut recorder, &mut None)?;
        let mut trace = recorder.expect("recording enabled").trace;
        trace.output = source;
        Ok((output, trace))
    }

    fn run_inner(
        &mut self,
        input: M::Output,
        recorder: &mut TraceRecorder<M>,
        stats: &mut Option<PlanRunStats>,
    ) -> Result<Signal<M>, InstanceError<M::Error>> {
        let mut pending = Vec::with_capacity(self.states.len());
        pending.resize_with(self.states.len(), || None);
        let output = self.evaluate(
            &self.plan.root,
            (input, ValueSource::Input),
            &mut pending,
            recorder,
            stats,
        )?;
        for (state, replacement) in self.states.iter_mut().zip(pending) {
            if let Some(replacement) = replacement {
                *state = replacement;
            }
        }
        Ok(output)
    }

    pub fn reset(&mut self) -> Result<(), InstanceError<M::Error>> {
        self.states = self.plan.initial_states()?;
        Ok(())
    }

    fn evaluate(
        &self,
        node: &Node,
        mut input: Signal<M>,
        pending: &mut [Option<M::State>],
        recorder: &mut TraceRecorder<M>,
        stats: &mut Option<PlanRunStats>,
    ) -> Result<Signal<M>, InstanceError<M::Error>> {
        if let Some(stats) = stats {
            stats.node_visits = stats.node_visits.saturating_add(1);
            if matches!(node, Node::Call(_) | Node::Branch(..) | Node::Parallel(..)) {
                stats.calls += 1;
            }
        }
        match node {
            Node::Call(index) => {
                let mechanism = self.plan.slots[*index];
                check_effects(mechanism, self.plan.mode)?;
                let state = pending[*index].as_ref().unwrap_or(&self.states[*index]);
                let (output, next) = mechanism
                    .transition(input.0.borrow(), state)
                    .map_err(InstanceError::Mechanism)?;
                let source = if let Some(recorder) = recorder {
                    let previous_call =
                        recorder.previous_calls[*index].replace(recorder.trace.events.len());
                    recorder.push(TraceEvent::Call {
                        name: self.plan.slot_names[*index].clone(),
                        input: input.1,
                        previous_call,
                        previous_state: (recorder.copy_state)(state),
                        output: (recorder.copy_value)(&output),
                    })
                } else {
                    ValueSource::Input
                };
                pending[*index] = Some(next);
                Ok((output, source))
            }
            Node::Sequence(nodes) => {
                for node in nodes {
                    input = self.evaluate(node, input, pending, recorder, stats)?;
                }
                Ok(input)
            }
            Node::Branch(predicate, name, yes, no) => {
                let select = self.plan.predicates[*predicate](input.0.borrow())
                    .map_err(InstanceError::Mechanism)?;
                if let Some(stats) = stats {
                    stats.record_decision(name, select);
                }
                if let Some(recorder) = recorder {
                    recorder.push(TraceEvent::Decision {
                        predicate: name.clone(),
                        input: input.1,
                        selected: select,
                    });
                }
                self.evaluate(if select { yes } else { no }, input, pending, recorder, stats)
            }
            Node::Parallel(join, name, nodes) => {
                let parallel = self.plan.parallel.as_ref().expect("compiled with joins");
                let (last, prefix) = nodes.split_last().expect("validated nonempty branches");
                let mut outputs = Vec::with_capacity(nodes.len());
                let mut sources = Vec::new();
                for node in prefix {
                    let (value, source) = self.evaluate(
                        node,
                        ((parallel.duplicate)(&input.0), input.1),
                        pending,
                        recorder,
                        stats,
                    )?;
                    outputs.push(value);
                    if recorder.is_some() {
                        sources.push(source);
                    }
                }
                let (value, source) = self.evaluate(last, input, pending, recorder, stats)?;
                outputs.push(value);
                let output = parallel.joins[*join](outputs).map_err(InstanceError::Mechanism)?;
                let source = if let Some(recorder) = recorder {
                    sources.push(source);
                    recorder.push(TraceEvent::Join {
                        name: name.clone(),
                        inputs: sources,
                        output: (recorder.copy_value)(&output),
                    })
                } else {
                    ValueSource::Input
                };
                Ok((output, source))
            }
            Node::Repeat(count, body) => {
                for _ in 0..count.get() {
                    input = self.evaluate(body, input, pending, recorder, stats)?;
                }
                Ok(input)
            }
        }
    }
}
