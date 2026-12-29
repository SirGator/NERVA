//! Local structural-plasticity mechanisms.
//!
//! M1.1 starts deliberately small: a neuron's local structural drive is an
//! **incoming growth demand** signal, and M1.2/M1.3 may form at most one
//! incoming synapse per target cell and explicit development step. There is
//! no global objective, population statistic, field, or topology command in
//! that mechanism. The separate optional [`regionalization`](crate::development::regionalization) experiment uses
//! a scalar field transported along the incoming contacts of a sparse graph.
//!
//! ## Direction
//!
//! A positive structural drive `D_i^{in,+}` means neuron *i* needs more
//! **incoming** input. Formation therefore creates `source → i` (incoming),
//! not `i → source` (outgoing). A separate outgoing-growth drive may be
//! introduced later for axonal growth. Negative structural drive values
//! carry no pruning semantics; they are clamped to zero by
//! [`structural_drive::IncomingGrowthDrive`](crate::development::IncomingGrowthDrive).
//!
//! ## Atomicity
//!
//! [`plan::DevelopmentPlan`](crate::development::DevelopmentPlan) builds all topology changes against an unmodified
//! network, validates them, and commits them atomically. This prevents a
//! partial failure from leaving half-applied mutations and stops earlier
//! formations from contaminating the candidate search of later neurons in the
//! same step.
//!
//! ## Pruning
//!
//! Pruning is synapse-local: each synapse carries a smoothed utility estimate
//! that decays toward zero between evidence events with time constant `τ_U`.
//! A synapse whose utility stays below a threshold for long enough is pruned.
//! (Exponential decay of utility between evidence events lands in M1.6.)
//! This is not derived from the postsynaptic neuron feeling "over-supplied";
//! the connection itself is evaluated.

/// Sparse, local formation based on successive continuous or spike-trace samples.
pub mod activity_formation;
/// Causal level comparisons between local observation windows.
pub mod activity_levels;
/// Proportional scaling of excitatory and inhibitory contacts at a receiver.
pub mod afferent_mass;
/// Finds and scores nearby, not-yet-connected local formation candidates.
pub mod candidate_search;
/// Competitive local recruitment and one-window eligibility.
pub mod coincidence_pool;
/// Formation of locally coincident afferents after native spike batches.
pub mod coincident;
/// Sparse growth of delay-aligned prediction afferents.
pub mod confirmed;
/// Forms one selected local connection through the live runtime boundary.
pub mod formation;
/// Local formation and magnitude changes from paired receiver activity.
pub mod local_pairing;
/// Streaming local predictions for activity regulation.
pub mod local_response;
/// Atomic plan-then-commit topology changes for development steps.
pub mod plan;
/// Synapse-local pruning based on a smoothed utility criterion.
pub mod pruning;
/// Activity-dependent local replacement at a fixed incoming contact budget.
pub mod regionalization;
/// Optional graded, activity-dependent modulation of incoming excitation.
pub mod relay;
/// Graded RGB receptors and plastic, overlapping retinal afferents.
pub mod retina;
/// Adaptive sensory projection and recurrent contacts in independent spike episodes.
pub mod sensory;
/// Splits a signed local structural signal into growth and pruning requests.
pub mod structural_drive;

pub use activity_formation::{
    ActivityFormation, ActivityFormationConfig, ActivityFormationError, FormationEvidence,
    FormationSelection, SpikeFormation,
};
pub use activity_levels::{ActivityLevels, LevelStatistic};
pub use candidate_search::{
    Candidate, CandidateSearchConfig, CandidateSearchError, local_candidates, local_candidates_in,
};
pub use coincidence_pool::{Burst, CoincidencePool};
pub use coincident::{
    CoincidentDevelopmentConfig, CoincidentDevelopmentError, CoincidentGrowthPool,
    DevelopmentChange, DevelopmentEdge, DevelopmentPruning,
};
pub use confirmed::{ConfirmedGrowthConfig, ConfirmedGrowthDomain};
pub use formation::{CreatedSynapse, FormationConfig, FormationError};
pub use afferent_mass::{AfferentMass, MassBasis};
pub use local_pairing::{
    CenteredPairing, ContactSupport, PairingError, PairingEvidence, PairingRule,
};
pub use local_response::{LocalResponse, PredictionWindow};
pub use plan::{DevelopmentPlan, DevelopmentPlanError, PlannedFormation, PlannedPruning};
pub use pruning::{PruningConfig, PruningContext, PruningController, PruningError};
pub use sensory::{
    AdaptiveSensoryTissue, SensoryChanges, SensoryContact, SensoryError, SensoryEvidence,
    SensoryPool, SensoryRules, SensorySource,
};
pub use structural_drive::{IncomingGrowthDrive, StructuralDriveError};
