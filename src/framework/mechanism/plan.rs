//! Declarative sequential composition and bounded recurrence.

use super::{Effects, ExecutionMode, InstanceError, Mechanism, Registry, check_effects};
use std::{borrow::Borrow, collections::BTreeMap, error::Error, fmt, num::NonZeroUsize};

/// A call name also names its state slot. Repeated calls to the same name
/// share that slot. Register different names for independent slots.
pub enum PlanSpec {
    Call(String),
    Sequence(Vec<Self>),
    Repeat {
        count: NonZeroUsize,
        body: Box<Self>,
    },
}

#[derive(Debug, PartialEq, Eq)]
pub enum PlanError {
    UnknownMechanism(String),
    ForbiddenEffects { name: String, effects: Effects },
    CallBudgetExceeded,
    NestingTooDeep,
}

impl fmt::Display for PlanError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownMechanism(name) => write!(formatter, "unknown mechanism {name}"),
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
}

/// A validated plan over one compatible port signature. Compilation
/// resolves all names and proves a finite upper bound on mechanism calls.
pub struct Plan<'a, M> {
    root: Node,
    slots: Vec<&'a M>,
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
        let mut compiler = Compiler {
            registry,
            mode,
            call_budget,
            names: BTreeMap::new(),
            slots: Vec::new(),
        };
        let (root, calls) = compiler.node(spec, 1)?;
        Ok(Self {
            root,
            slots: compiler.slots,
            mode,
            calls,
        })
    }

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

struct Compiler<'a, 's, M> {
    registry: &'a Registry<M>,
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
            Node::Repeat(count, body) => {
                for _ in 0..count.get() {
                    input = self.evaluate(body, input, pending)?;
                }
                Ok(input)
            }
        }
    }
}
