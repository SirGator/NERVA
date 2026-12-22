//! Typed mechanisms and isolated execution state.

use std::{collections::BTreeMap, error::Error, fmt};

/// Capabilities declared by an implementation for one transition.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Effects {
    pub writes_parameters: bool,
    pub writes_topology: bool,
    pub autonomous: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExecutionMode {
    Research,
    TokenInference,
}

impl ExecutionMode {
    pub fn allows(self, effects: Effects) -> bool {
        self == Self::Research
            || !(effects.writes_parameters || effects.writes_topology || effects.autonomous)
    }
}

/// A typed transition. The implementation borrows the previous state and
/// returns a replacement. Keep transition state in `State` and avoid
/// mutating shared resources through interior mutability. State publication
/// on success applies to this state value only.
pub trait Mechanism {
    type Input: ?Sized;
    type Output;
    type State;
    type Error;

    fn effects(&self) -> Effects;
    fn initial_state(&self) -> Result<Self::State, Self::Error>;
    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error>;
}

impl<M: Mechanism + ?Sized> Mechanism for Box<M> {
    type Input = M::Input;
    type Output = M::Output;
    type State = M::State;
    type Error = M::Error;

    fn effects(&self) -> Effects {
        (**self).effects()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        (**self).initial_state()
    }

    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        (**self).transition(input, state)
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum InstanceError<E> {
    ForbiddenEffects(Effects),
    Mechanism(E),
}

impl<E: fmt::Display> fmt::Display for InstanceError<E> {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForbiddenEffects(effects) => {
                write!(formatter, "mechanism effects forbidden: {effects:?}")
            }
            Self::Mechanism(error) => error.fmt(formatter),
        }
    }
}

impl<E: Error + 'static> Error for InstanceError<E> {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Mechanism(error) => Some(error),
            Self::ForbiddenEffects(_) => None,
        }
    }
}

/// One resettable execution instance. Multiple instances can borrow the
/// same mechanism configuration while owning independent state values.
pub struct Instance<'a, M: Mechanism + ?Sized> {
    mechanism: &'a M,
    mode: ExecutionMode,
    state: M::State,
}

impl<'a, M: Mechanism + ?Sized> Instance<'a, M> {
    pub fn new(mechanism: &'a M, mode: ExecutionMode) -> Result<Self, InstanceError<M::Error>> {
        check_effects(mechanism, mode)?;
        let state = mechanism
            .initial_state()
            .map_err(InstanceError::Mechanism)?;
        Ok(Self {
            mechanism,
            mode,
            state,
        })
    }

    pub fn step(&mut self, input: &M::Input) -> Result<M::Output, InstanceError<M::Error>> {
        check_effects(self.mechanism, self.mode)?;
        let (output, state) = self
            .mechanism
            .transition(input, &self.state)
            .map_err(InstanceError::Mechanism)?;
        self.state = state;
        Ok(output)
    }

    pub fn reset(&mut self) -> Result<(), InstanceError<M::Error>> {
        check_effects(self.mechanism, self.mode)?;
        self.state = self
            .mechanism
            .initial_state()
            .map_err(InstanceError::Mechanism)?;
        Ok(())
    }

    pub fn state(&self) -> &M::State {
        &self.state
    }
}

fn check_effects<M: Mechanism + ?Sized>(
    mechanism: &M,
    mode: ExecutionMode,
) -> Result<(), InstanceError<M::Error>> {
    let effects = mechanism.effects();
    if mode.allows(effects) {
        Ok(())
    } else {
        Err(InstanceError::ForbiddenEffects(effects))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegistrationError {
    EmptyName,
    DuplicateName,
}

impl fmt::Display for RegistrationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::EmptyName => "mechanism name is empty",
            Self::DuplicateName => "mechanism name is already registered",
        })
    }
}

impl Error for RegistrationError {}

/// Deterministically ordered registration for one implementation type or
/// a trait object sharing one typed signature.
pub struct Registry<M> {
    entries: BTreeMap<String, M>,
}

impl<M> Default for Registry<M> {
    fn default() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }
}

impl<M> Registry<M> {
    pub fn register(&mut self, name: String, mechanism: M) -> Result<(), RegistrationError> {
        if name.trim().is_empty() {
            return Err(RegistrationError::EmptyName);
        }
        match self.entries.entry(name) {
            std::collections::btree_map::Entry::Vacant(entry) => {
                entry.insert(mechanism);
                Ok(())
            }
            std::collections::btree_map::Entry::Occupied(_) => {
                Err(RegistrationError::DuplicateName)
            }
        }
    }

    pub fn get(&self, name: &str) -> Option<&M> {
        self.entries.get(name)
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.entries.keys().map(String::as_str)
    }
}

#[cfg(feature = "tensor")]
mod normalization;
#[cfg(feature = "tensor")]
pub use normalization::AffineNormalization;

mod plan;
pub use plan::{
    BranchDecisions, CallCotangents, CallParameterGradient, CallPullback, Join, Plan, PlanBackwardError,
    PlanBudget, PlanDocument, PlanError, PlanGradients, PlanPullback, PlanRunStats, PlanSession, PlanSpec, PlanTrace,
    Predicate, TraceEvent, ValueSource,
};

mod ports;
pub use ports::{
    CheckpointedSequence, CotangentError, PlanReplayError, PortCotangent, PortGradient, PortRegistry, PortRunError,
    PlanSequenceError, RegisteredBackwardError, RegisteredCall, RegisteredCallGradients, RegisteredPlanGradients,
    RegisteredRecording, RegisteredSequence, RegisteredSequenceGradients, TypedPlan, TypedPlanTrace, TypedSession,
};

mod memory;
pub use memory::{KeyValueRow, MemoryError, MemoryState, MultiScaleGradients, MultiScaleMemory};

#[cfg(feature = "tensor")]
mod window_attention;
#[cfg(feature = "tensor")]
pub use window_attention::{WindowAttention, WindowAttentionGradient, WindowAttentionInput, WindowAttentionSelection};

#[cfg(feature = "tensor")]
mod window_memory;
#[cfg(feature = "tensor")]
pub use window_memory::{WindowMemory, WindowMemoryGradient};

mod association_projection;
mod ordered_addresses;
pub use association_projection::{
    AssociationProjection, AssociationProjectionShape, LinearAssociationProjection,
};
pub use ordered_addresses::{
    OrderedAddress, OrderedAddressEvent, OrderedAddressState, OrderedAddresses, OrderedReadOrder,
};
mod association_events;
pub use association_events::{AssociationEvent, AssociationEventError, AssociationEvents};
#[cfg(feature = "training")]
mod association_events_backward;
#[cfg(feature = "training")]
pub use association_events_backward::AssociativeInputGradient;
mod associative_memory;
pub use associative_memory::{
    AssociationWriteGradients, AssociativeGradients, AssociativeInput, AssociativeState,
    AssociativeReadOrder, AssociativeWriteRule, GatedAssociativeGradients, GatedAssociativeInput, GatedAssociativeMemory,
    LinearAssociativeMemory,
};

mod differentiation;
pub use differentiation::{DifferentiableMechanism, RecurrentTape, TapeError};

mod fusion;
pub use fusion::{ElementwiseFusion, FusionError};

mod rms_gate;
pub use rms_gate::{GateBranches, RmsGate, RmsGateGradients, RmsGateInput};

mod compression;
pub use compression::{BlockMean, BlockReconstruct, CompressedRow, CompressionError};

mod affine_compression;
pub use affine_compression::{AffineBlockRow, BlockAffine, BlockAffineReconstruct};

mod selection;
pub use selection::{ScatterSelected, SparseRow, TopK};

mod iterative_graph;
pub use iterative_graph::ContinuousGraph;
#[cfg(feature = "training")]
pub use iterative_graph::ContinuousGraphCotangent;
#[cfg(feature = "training")]
pub(crate) use iterative_graph::{ContinuousGraphParameters, bias_parameter_name, weight_parameter_name};

mod map_error;
pub use map_error::MapMechanismError;
