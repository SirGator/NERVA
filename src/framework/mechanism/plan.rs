//! Declarative sequential composition, bounded recurrence, branching and fork/join.

use super::{Effects, ExecutionMode, InstanceError, Mechanism, Registry, check_effects};
use std::{
    borrow::Borrow,
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    num::NonZeroUsize,
};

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
            Self::NestingTooDeep => formatter.write_str("mechanism plan nesting exceeds 64 levels"),
        }
    }
}

impl Error for PlanError {}

enum Node {
    Call(usize),
    Sequence(Vec<Self>),
    Repeat(NonZeroUsize, Box<Self>),
    Branch(usize, Box<Self>, Box<Self>),
    Parallel(usize, Vec<Self>),
}

impl Node {
    fn collect_slots(&self, slots: &mut BTreeSet<usize>) {
        match self {
            Self::Call(slot) => {
                slots.insert(*slot);
            }
            Self::Sequence(nodes) | Self::Parallel(_, nodes) => {
                for node in nodes {
                    node.collect_slots(slots);
                }
            }
            Self::Branch(_, yes, no) => {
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

/// A validated plan over one compatible port signature. Compilation
/// resolves all names and proves a finite upper bound on mechanism calls.
pub struct Plan<'a, M: Mechanism> {
    root: Node,
    slots: Vec<&'a M>,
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
        };
        let (root, calls) = compiler.node(spec, 1)?;
        Ok(Self {
            root,
            slots: compiler.slots,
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
}

impl<'s, M: Mechanism> Compiler<'_, 's, M> {
    fn node(&mut self, spec: &'s PlanSpec, depth: usize) -> Result<(Node, usize), PlanError> {
        if depth > 64 {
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
                (Node::Branch(index, Box::new(yes), Box::new(no)), calls)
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
                        let name = self
                            .names
                            .iter()
                            .find_map(|(&name, slot)| (slot == shared).then_some(name))
                            .expect("every slot has a name");
                        return Err(PlanError::SharedParallelSlot(name.to_owned()));
                    }
                    all_slots.append(&mut slots);
                    nodes.push(node);
                }
                (Node::Parallel(index, nodes), calls)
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
    pub fn run(&mut self, input: M::Output) -> Result<M::Output, InstanceError<M::Error>> {
        let mut pending = Vec::with_capacity(self.states.len());
        pending.resize_with(self.states.len(), || None);
        let output = self.evaluate(&self.plan.root, input, &mut pending)?;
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
        mut input: M::Output,
        pending: &mut [Option<M::State>],
    ) -> Result<M::Output, InstanceError<M::Error>> {
        match node {
            Node::Call(index) => {
                let mechanism = self.plan.slots[*index];
                check_effects(mechanism, self.plan.mode)?;
                let state = pending[*index].as_ref().unwrap_or(&self.states[*index]);
                let (output, next) = mechanism
                    .transition(input.borrow(), state)
                    .map_err(InstanceError::Mechanism)?;
                pending[*index] = Some(next);
                Ok(output)
            }
            Node::Sequence(nodes) => {
                for node in nodes {
                    input = self.evaluate(node, input, pending)?;
                }
                Ok(input)
            }
            Node::Branch(predicate, yes, no) => {
                let select = self.plan.predicates[*predicate](input.borrow())
                    .map_err(InstanceError::Mechanism)?;
                self.evaluate(if select { yes } else { no }, input, pending)
            }
            Node::Parallel(join, nodes) => {
                let parallel = self.plan.parallel.as_ref().expect("compiled with joins");
                let (last, prefix) = nodes.split_last().expect("validated nonempty branches");
                let mut outputs = Vec::with_capacity(nodes.len());
                for node in prefix {
                    outputs.push(self.evaluate(node, (parallel.duplicate)(&input), pending)?);
                }
                outputs.push(self.evaluate(last, input, pending)?);
                parallel.joins[*join](outputs).map_err(InstanceError::Mechanism)
            }
            Node::Repeat(count, body) => {
                for _ in 0..count.get() {
                    input = self.evaluate(body, input, pending)?;
                }
                Ok(input)
            }
        }
    }
}
