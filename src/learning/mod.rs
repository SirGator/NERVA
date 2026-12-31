//! Local synaptic and cellular plasticity.
//!
//! Learning observes only affected neurons, synapses, their local traces, and
//! event timestamps. It has no dependency on environments, roots, metrics, or
//! a global objective.

/// Activity-dependent local release timing without a particular backend.
pub mod activity_release;
/// Shared coincidence gates for neighboring activity.
pub mod adjacent;
/// Optional local confirmation of delayed afferent arrivals.
pub mod arrival_confirmation;
/// Hard bounds for non-negative synaptic weight magnitudes.
pub mod bounds;
/// Centered release and membrane evidence with bounded weight publication.
pub mod centered;
/// Optional fixed-budget competition among excitatory incoming synapses.
pub mod competition;
/// Reversible local confirmation with history-dependent protection.
pub mod context_contact;
/// Bounded support for an afferent shared by several contexts.
pub mod context_support;
/// Excitatory causal utility rule.
pub mod excitatory_utility;
/// Per-neuron cellular and structural homeostasis.
pub mod homeostasis;
/// Local adaptation of learning gains.
pub mod metaplasticity;
/// Pair-based spike-timing-dependent plasticity.
pub mod pair_stdp;
/// Runtime-facing local plasticity trait.
pub mod rule;
/// Transient confirmation of local sensory effects.
pub mod sensory_trace;
/// Pair learning with spatially sampled parameters.
pub mod spatial;
/// Saturating evidence for a directed pair of local events.
pub mod successor_contact;
/// Analytically decaying local traces.
pub mod traces;
/// Synapse-local structural utility evidence and memory boundary.
pub mod utility;
/// Opt-in compensated publication of synaptic learning mass.
pub mod weight_update;

pub use activity_release::{ActivityReleaseConfig, ActivityReleaseDetector, ActivityReleaseSample};
pub use adjacent::AdjacentContacts;
pub use arrival_confirmation::{ArrivalConfirmationConfig, ArrivalConfirmationSite};
pub use bounds::{WeightBounds, WeightBoundsError};
pub use competition::{CompetitionError, CompetitionEvent, CompetitionPool, IncomingCompetition};
pub use context_contact::ContextContact;
pub use context_support::ContextSupport;
pub use excitatory_utility::{ExcitatoryCausalUtility, ExcitatoryRecruitmentUtility};
pub use homeostasis::{HomeostasisError, HomeostaticChange, LocalHomeostasis};
pub use metaplasticity::{MetaplasticityConfig, MetaplasticityFactors};
pub use pair_stdp::{PairStdp, PairStdpError, SubthresholdPlasticity, ThreeFactorConfig};
pub use rule::{DelayedLearningUpdate, NoPlasticity, PlasticityRule};
pub use sensory_trace::{SensoryTrace, SensoryTransition};
pub use spatial::SpatialPlasticity;
pub use successor_contact::SuccessorContact;
pub use traces::{DecayingTrace, TraceError};
pub use utility::{
    NoUtility, UtilityConsolidationConfig, UtilityContext, UtilityDynamicsConfig, UtilityRule,
    UtilityTrigger,
};
pub use weight_update::{PlasticityScale, WeightContribution, WeightUpdateMode};
