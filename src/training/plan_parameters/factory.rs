use super::PlanParameters;
use crate::framework::mechanism::{
    ExecutionMode, Mechanism, PlanDocument, PlanError, PortRegistry, RegisteredBackwardError,
    RegisteredCall, RegisteredCallGradients, RegistrationError, TypedPlan,
};
use std::{borrow::Borrow, collections::BTreeMap, error::Error, fmt, rc::Rc};

/// Read-only parameter values for the mechanism being constructed.
pub struct SlotParameters<'p> {
    slot: &'p str,
    parameters: &'p PlanParameters,
}

impl SlotParameters<'_> {
    pub fn require<E>(&self, name: &str) -> Result<f32, PlanBuildError<E>> {
        self.parameters
            .value(self.slot, name)
            .ok_or_else(|| PlanBuildError::MissingParameter {
                slot: self.slot.to_owned(),
                name: name.to_owned(),
            })
    }
}

#[derive(Debug)]
pub enum PlanBuildError<E> {
    MissingParameter { slot: String, name: String },
    Mechanism(E),
    Registration(RegistrationError),
    Plan(PlanError),
}

impl<E: fmt::Display> fmt::Display for PlanBuildError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingParameter { slot, name } => {
                write!(formatter, "missing parameter {slot}.{name}")
            }
            Self::Mechanism(error) => error.fmt(formatter),
            Self::Registration(error) => error.fmt(formatter),
            Self::Plan(error) => error.fmt(formatter),
        }
    }
}

impl<E: Error + 'static> Error for PlanBuildError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::MissingParameter { .. } => None,
            Self::Mechanism(error) => Some(error),
            Self::Registration(error) => Some(error),
            Self::Plan(error) => Some(error),
        }
    }
}

type Factory<'a, E> =
    dyn Fn(&mut PortRegistry<'a, E>, SlotParameters<'_>) -> Result<(), PlanBuildError<E>> + 'a;
type Setup<'a, E> = dyn Fn(&mut PortRegistry<'a, E>) -> Result<(), RegistrationError> + 'a;

/// Reusable factories for producing independent generations of a plan.
pub struct PlanFactories<'a, E> {
    mechanisms: BTreeMap<String, Box<Factory<'a, E>>>,
    setup: Vec<Box<Setup<'a, E>>>,
}

impl<E> Default for PlanFactories<'_, E> {
    fn default() -> Self {
        Self {
            mechanisms: BTreeMap::new(),
            setup: Vec::new(),
        }
    }
}

impl<'a, E: 'a> PlanFactories<'a, E> {
    pub fn register<I, M>(
        &mut self,
        slot: impl Into<String>,
        build: impl Fn(SlotParameters<'_>) -> Result<M, PlanBuildError<E>> + 'a,
    ) -> Result<(), RegistrationError>
    where
        I: Borrow<M::Input> + 'static,
        M: Mechanism<Error = E> + 'a,
        M::Output: 'static,
        M::State: 'static,
    {
        self.insert(
            slot.into(),
            Box::new(move |registry, values| {
                let slot = values.slot.to_owned();
                let mechanism = build(values)?;
                registry
                    .register_borrowed::<I, M>(slot, mechanism)
                    .map_err(PlanBuildError::Registration)
            }),
        )
    }

    pub fn register_with_pullback<I, M>(
        &mut self,
        slot: impl Into<String>,
        build: impl Fn(SlotParameters<'_>) -> Result<M, PlanBuildError<E>> + 'a,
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
        let backward = Rc::new(backward);
        self.insert(
            slot.into(),
            Box::new(move |registry, values| {
                let slot = values.slot.to_owned();
                let mechanism = build(values)?;
                let backward = Rc::clone(&backward);
                registry
                    .register_with_pullback::<I, M>(slot, mechanism, move |mechanism, call| {
                        backward(mechanism, call)
                    })
                    .map_err(PlanBuildError::Registration)
            }),
        )
    }

    /// Register immutable predicates, joins or fixed mechanisms on each build.
    pub fn add_setup(
        &mut self,
        setup: impl Fn(&mut PortRegistry<'a, E>) -> Result<(), RegistrationError> + 'a,
    ) {
        self.setup.push(Box::new(setup));
    }

    fn insert(
        &mut self,
        slot: String,
        factory: Box<Factory<'a, E>>,
    ) -> Result<(), RegistrationError> {
        if slot.trim().is_empty() {
            return Err(RegistrationError::EmptyName);
        }
        match self.mechanisms.entry(slot) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(factory);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(RegistrationError::DuplicateName)
            }
        }
    }

    /// Construct referenced mechanisms once per slot, including potential
    /// branches. The resulting registry owns its configuration snapshots.
    pub fn materialize(
        &self,
        plan: &PlanDocument,
        parameters: &PlanParameters,
    ) -> Result<MaterializedPlan<'a, E>, PlanBuildError<E>> {
        let slots = plan
            .specification()
            .referenced_calls()
            .map_err(PlanBuildError::Plan)?;
        let mut registry = PortRegistry::default();
        for setup in &self.setup {
            setup(&mut registry).map_err(PlanBuildError::Registration)?;
        }
        for slot in slots {
            if let Some(factory) = self.mechanisms.get(slot) {
                factory(&mut registry, SlotParameters { slot, parameters })?;
            }
        }
        Ok(MaterializedPlan {
            plan: plan.clone(),
            registry,
        })
    }
}

/// One constructed registry and architecture document. Compilation still
/// validates connection types, effects and work limits for its execution mode.
pub struct MaterializedPlan<'a, E> {
    plan: PlanDocument,
    registry: PortRegistry<'a, E>,
}

impl<'a, E: 'a> MaterializedPlan<'a, E> {
    pub fn compile<I: 'static, O: 'static>(
        &self,
        mode: ExecutionMode,
        call_budget: usize,
    ) -> Result<TypedPlan<'_, 'a, I, O, E>, PlanError> {
        self.registry
            .compile(self.plan.specification(), mode, call_budget)
    }
}
