//! Phase scheduling for a developing model.
//!
//! A model that grows its own structure needs to know when growth has paid off
//! and when the topology must freeze. This module answers exactly that
//! question and nothing else: it reports the settings of the current phase,
//! scales the learning rate, and decides a phase transition from evidence the
//! host supplies. It contains no growth signal, no loss term and no neuron
//! physics, and it never touches the step count or the cyclic processing of an
//! execution — those stay active in every phase.
//!
//! The default [`PhasePolicy`] follows the phase table of the NERVA Token
//! development plan. Its values are placeholders, not experimentally
//! determined settings; a host that has measured better values passes its own
//! policy through [`PhaseScheduler::with_policy`].

use std::{error::Error, fmt};

/// The three training phases of a developing model.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum TrainingPhase {
    /// High plasticity: the model may grow, prune and reorganize.
    #[default]
    Development,
    /// No new neurons; the existing structure stabilizes.
    Consolidation,
    /// Fixed topology, targeted optimization of model quality.
    FineTuning,
}

/// How strongly a structural or local mechanism may act in a phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum PlasticityLevel {
    /// The mechanism stays switched off.
    Off,
    /// The mechanism may act, but a host bounds it.
    Reduced,
    /// The mechanism may act freely.
    High,
}

/// What may still change about the topology.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum TopologyMode {
    /// Neurons and connections may appear and disappear.
    Mutable,
    /// The structure may still be trimmed, but it is expected to settle.
    Consolidating,
    /// The structure is frozen.
    Fixed,
}

/// How freely routing may move.
///
/// Routing is never switched off: a model keeps reusing its neurons and taking
/// different paths in every phase, including inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum RoutingDynamics {
    /// Gate parameters may train freely.
    High,
    /// Gates stay active, but a host bounds how far they may move.
    Controlled,
}

/// The settings a phase asks the host to apply.
///
/// The scheduler reports these values; it does not enforce them. A host that
/// reads `neurogenesis == Off` is the one that stops growing.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct PhaseSettings {
    /// Whether new neurons may be created.
    pub neurogenesis: PlasticityLevel,
    /// Whether new connections may be created.
    pub synapse_formation: PlasticityLevel,
    /// Whether connections and neurons may be removed.
    pub pruning: PlasticityLevel,
    /// Whether local plasticity rules may act.
    pub local_plasticity: PlasticityLevel,
    /// How freely routing may move.
    pub routing_dynamics: RoutingDynamics,
    /// What may still change about the topology.
    pub topology: TopologyMode,
    /// Factor applied to the host's base learning rate.
    pub learning_rate_factor: f32,
}

impl PhaseSettings {
    /// The placeholder settings of a training phase.
    ///
    /// These values follow the phase table of the development plan and are not
    /// experimentally determined.
    pub fn for_phase(phase: TrainingPhase) -> Self {
        match phase {
            TrainingPhase::Development => Self {
                neurogenesis: PlasticityLevel::High,
                synapse_formation: PlasticityLevel::High,
                pruning: PlasticityLevel::High,
                local_plasticity: PlasticityLevel::High,
                routing_dynamics: RoutingDynamics::High,
                topology: TopologyMode::Mutable,
                learning_rate_factor: 1.0,
            },
            TrainingPhase::Consolidation => Self {
                neurogenesis: PlasticityLevel::Off,
                synapse_formation: PlasticityLevel::Reduced,
                pruning: PlasticityLevel::Reduced,
                local_plasticity: PlasticityLevel::Reduced,
                routing_dynamics: RoutingDynamics::High,
                topology: TopologyMode::Consolidating,
                learning_rate_factor: 0.5,
            },
            TrainingPhase::FineTuning => Self {
                neurogenesis: PlasticityLevel::Off,
                synapse_formation: PlasticityLevel::Off,
                pruning: PlasticityLevel::Off,
                local_plasticity: PlasticityLevel::Off,
                routing_dynamics: RoutingDynamics::Controlled,
                topology: TopologyMode::Fixed,
                learning_rate_factor: 0.2,
            },
        }
    }

    /// Settings for inference: no training, no structural change, routing and
    /// cyclic processing stay active.
    pub fn inference() -> Self {
        Self {
            neurogenesis: PlasticityLevel::Off,
            synapse_formation: PlasticityLevel::Off,
            pruning: PlasticityLevel::Off,
            local_plasticity: PlasticityLevel::Off,
            routing_dynamics: RoutingDynamics::Controlled,
            topology: TopologyMode::Fixed,
            learning_rate_factor: 0.0,
        }
    }

    /// Whether any structural mechanism may still act.
    pub fn allows_structural_change(&self) -> bool {
        self.neurogenesis != PlasticityLevel::Off
            || self.synapse_formation != PlasticityLevel::Off
            || self.pruning != PlasticityLevel::Off
    }

    /// Rejects a learning-rate factor that cannot scale a rate.
    pub fn validate(&self, phase: TrainingPhase) -> Result<(), PhaseError> {
        let factor = self.learning_rate_factor;
        if !factor.is_finite() || factor < 0.0 {
            return Err(PhaseError::InvalidLearningRateFactor { phase, factor });
        }
        Ok(())
    }
}

/// The settings of all three phases.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct PhasePolicy {
    /// Settings of [`TrainingPhase::Development`].
    pub development: PhaseSettings,
    /// Settings of [`TrainingPhase::Consolidation`].
    pub consolidation: PhaseSettings,
    /// Settings of [`TrainingPhase::FineTuning`].
    pub fine_tuning: PhaseSettings,
}

impl Default for PhasePolicy {
    fn default() -> Self {
        Self {
            development: PhaseSettings::for_phase(TrainingPhase::Development),
            consolidation: PhaseSettings::for_phase(TrainingPhase::Consolidation),
            fine_tuning: PhaseSettings::for_phase(TrainingPhase::FineTuning),
        }
    }
}

impl PhasePolicy {
    /// The settings of one phase.
    pub fn settings(&self, phase: TrainingPhase) -> PhaseSettings {
        match phase {
            TrainingPhase::Development => self.development,
            TrainingPhase::Consolidation => self.consolidation,
            TrainingPhase::FineTuning => self.fine_tuning,
        }
    }

    /// Rejects a policy no phase of which can scale a learning rate.
    pub fn validate(&self) -> Result<(), PhaseError> {
        self.development.validate(TrainingPhase::Development)?;
        self.consolidation.validate(TrainingPhase::Consolidation)?;
        self.fine_tuning.validate(TrainingPhase::FineTuning)
    }
}

/// When a phase may end.
///
/// The window counts are consecutive evaluations, not epochs: a host decides
/// what one evaluation covers.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct TransitionConfig {
    /// Evaluations without any structural change that end development.
    pub stability_windows: u32,
    /// Smallest quality gain per structural change that still counts as
    /// worthwhile, in the host's own quality units.
    pub min_yield: f32,
    /// Consecutive evaluations below `min_yield` that end development.
    pub yield_windows: u32,
    /// Hard cap on development evaluations.
    pub max_development_evaluations: u64,
    /// Hard cap on consolidation evaluations.
    pub max_consolidation_evaluations: u64,
}

impl Default for TransitionConfig {
    /// Placeholder limits; a host replaces them with measured values.
    fn default() -> Self {
        Self {
            stability_windows: 3,
            min_yield: 0.0,
            yield_windows: 3,
            max_development_evaluations: 1_000,
            max_consolidation_evaluations: 10_000,
        }
    }
}

impl TransitionConfig {
    /// Rejects limits that could never decide anything.
    pub fn validate(&self) -> Result<(), PhaseError> {
        if self.stability_windows == 0 {
            return Err(PhaseError::ZeroStabilityWindows);
        }
        if self.yield_windows == 0 {
            return Err(PhaseError::ZeroYieldWindows);
        }
        if !self.min_yield.is_finite() || self.min_yield < 0.0 {
            return Err(PhaseError::InvalidMinYield(self.min_yield));
        }
        if self.max_development_evaluations == 0 {
            return Err(PhaseError::ZeroDevelopmentEvaluations);
        }
        if self.max_consolidation_evaluations == 0 {
            return Err(PhaseError::ZeroConsolidationEvaluations);
        }
        Ok(())
    }
}

/// Resource limits that can end the development phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhaseBudgets {
    pub neurons: u64,
    pub synapses: u64,
    pub updates: u64,
}

impl Default for PhaseBudgets {
    fn default() -> Self {
        Self {
            neurons: u64::MAX,
            synapses: u64::MAX,
            updates: u64::MAX,
        }
    }
}

/// One evaluation window as the host observed it.
///
/// Budgets of `u64::MAX` are unbounded. `quality` is whatever the host
/// measures — a loss, a score, a held-out metric — as long as larger is better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PhaseEvidence {
    /// Model quality of this window; larger is better.
    pub quality: f32,
    /// Structural changes applied since the previous evaluation.
    pub structural_changes: u64,
    /// Neurons currently in the graph.
    pub neurons: u64,
    /// Synapses currently in the graph.
    pub synapses: u64,
    /// Neuron updates spent so far.
    pub updates: u64,
    /// Neuron count that ends development.
    pub neuron_budget: u64,
    /// Synapse count that ends development.
    pub synapse_budget: u64,
    /// Update count that ends development.
    pub update_budget: u64,
}

impl PhaseEvidence {
    /// Evidence without a resource budget.
    pub fn unbounded(quality: f32, structural_changes: u64) -> Self {
        Self {
            quality,
            structural_changes,
            neurons: 0,
            synapses: 0,
            updates: 0,
            neuron_budget: u64::MAX,
            synapse_budget: u64::MAX,
            update_budget: u64::MAX,
        }
    }

    /// Whether a resource budget is exhausted.
    pub fn budget_reached(&self) -> bool {
        self.neurons >= self.neuron_budget
            || self.synapses >= self.synapse_budget
            || self.updates >= self.update_budget
    }
}

/// Why a phase ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TransitionReason {
    /// A resource budget was reached.
    BudgetReached,
    /// The topology stopped changing for the configured windows.
    TopologyStable,
    /// Structural changes stopped paying off.
    LowStructuralYield,
    /// The hard evaluation cap of the phase was reached.
    EvaluationCap,
}

/// A phase change that the scheduler already applied.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transition {
    /// Phase that ended.
    pub from: TrainingPhase,
    /// Phase that starts.
    pub to: TrainingPhase,
    /// Why the phase ended.
    pub reason: TransitionReason,
}

/// Why a scheduler configuration or request was rejected.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PhaseError {
    /// A stability window count of zero could never be reached.
    ZeroStabilityWindows,
    /// A yield window count of zero could never be reached.
    ZeroYieldWindows,
    /// The minimum yield is negative or not finite.
    InvalidMinYield(f32),
    /// A development cap of zero would end development immediately.
    ZeroDevelopmentEvaluations,
    /// A consolidation cap of zero would end consolidation immediately.
    ZeroConsolidationEvaluations,
    /// A phase carries a learning-rate factor that cannot scale a rate.
    InvalidLearningRateFactor {
        /// Phase the factor belongs to.
        phase: TrainingPhase,
        /// The rejected factor.
        factor: f32,
    },
    /// The host asked for a manual advance outside consolidation.
    ManualAdvanceUnavailable(TrainingPhase),
}

impl fmt::Display for PhaseError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroStabilityWindows => {
                write!(formatter, "stability_windows must be at least one")
            }
            Self::ZeroYieldWindows => write!(formatter, "yield_windows must be at least one"),
            Self::InvalidMinYield(value) => {
                write!(
                    formatter,
                    "min_yield must be finite and non-negative, got {value}"
                )
            }
            Self::ZeroDevelopmentEvaluations => {
                write!(
                    formatter,
                    "max_development_evaluations must be at least one"
                )
            }
            Self::ZeroConsolidationEvaluations => {
                write!(
                    formatter,
                    "max_consolidation_evaluations must be at least one"
                )
            }
            Self::InvalidLearningRateFactor { phase, factor } => write!(
                formatter,
                "learning-rate factor of {phase:?} must be finite and non-negative, got {factor}"
            ),
            Self::ManualAdvanceUnavailable(phase) => {
                write!(formatter, "{phase:?} cannot be advanced manually")
            }
        }
    }
}

impl Error for PhaseError {}

/// Tracks the training phase and decides when it ends.
///
/// [`Self::evaluate`] applies a transition before it returns it, so the host
/// reads the new [`Self::settings`] right after a `Some` result.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct PhaseScheduler {
    config: TransitionConfig,
    policy: PhasePolicy,
    phase: TrainingPhase,
    evaluations: u64,
    stable_windows: u32,
    low_yield_windows: u32,
    previous_quality: Option<f32>,
}

impl PhaseScheduler {
    /// Creates a scheduler in development with the placeholder policy.
    pub fn new(config: TransitionConfig) -> Result<Self, PhaseError> {
        Self::with_policy(config, PhasePolicy::default())
    }

    /// Creates a scheduler in development with a host policy.
    pub fn with_policy(config: TransitionConfig, policy: PhasePolicy) -> Result<Self, PhaseError> {
        config.validate()?;
        policy.validate()?;
        Ok(Self {
            config,
            policy,
            phase: TrainingPhase::Development,
            evaluations: 0,
            stable_windows: 0,
            low_yield_windows: 0,
            previous_quality: None,
        })
    }

    /// The validated transition limits.
    pub fn config(&self) -> &TransitionConfig {
        &self.config
    }

    /// The validated phase policy.
    pub fn policy(&self) -> &PhasePolicy {
        &self.policy
    }

    /// The current phase.
    pub fn phase(&self) -> TrainingPhase {
        self.phase
    }

    /// The settings of the current phase.
    pub fn settings(&self) -> PhaseSettings {
        self.policy.settings(self.phase)
    }

    /// The host's base learning rate scaled by the current phase.
    pub fn learning_rate(&self, base: f32) -> f32 {
        base * self.settings().learning_rate_factor
    }

    /// Evaluations observed in the current phase.
    pub fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// Consecutive evaluations without a structural change.
    pub fn stable_windows(&self) -> u32 {
        self.stable_windows
    }

    /// Consecutive evaluations whose structural changes paid off too little.
    pub fn low_yield_windows(&self) -> u32 {
        self.low_yield_windows
    }

    /// Starts in `phase` and clears every window counter.
    ///
    /// A host resuming from a checkpoint enters the phase it saved.
    pub fn start_in(&mut self, phase: TrainingPhase) {
        self.enter(phase);
    }

    /// Feeds one evaluation window and applies a transition if one is due.
    ///
    /// Development ends on a reached budget, on a topology that stopped
    /// changing, on structural changes that stopped paying off, or on the hard
    /// evaluation cap — in that order. Consolidation ends only on its hard cap;
    /// everything else is the host's call through [`Self::advance`].
    pub fn evaluate(&mut self, evidence: &PhaseEvidence) -> Option<Transition> {
        self.evaluations = self.evaluations.saturating_add(1);
        let reason = match self.phase {
            TrainingPhase::Development => self.development_reason(evidence),
            TrainingPhase::Consolidation => self.consolidation_reason(),
            TrainingPhase::FineTuning => None,
        };
        self.previous_quality = Some(evidence.quality);
        let reason = reason?;
        let from = self.phase;
        self.enter(from.successor());
        Some(Transition {
            from,
            to: self.phase,
            reason,
        })
    }

    /// Ends consolidation on the host's decision.
    ///
    /// Only consolidation can be advanced manually: development ends through
    /// its evidence, and nothing follows fine-tuning.
    pub fn advance(&mut self) -> Result<TrainingPhase, PhaseError> {
        if self.phase != TrainingPhase::Consolidation {
            return Err(PhaseError::ManualAdvanceUnavailable(self.phase));
        }
        self.enter(TrainingPhase::FineTuning);
        Ok(self.phase)
    }

    fn development_reason(&mut self, evidence: &PhaseEvidence) -> Option<TransitionReason> {
        if evidence.budget_reached() {
            return Some(TransitionReason::BudgetReached);
        }

        if evidence.structural_changes == 0 {
            self.stable_windows = self.stable_windows.saturating_add(1);
            self.low_yield_windows = 0;
        } else {
            self.stable_windows = 0;
            self.low_yield_windows = match self.previous_quality {
                Some(previous) if evidence.quality.is_finite() && previous.is_finite() => {
                    let gain = evidence.quality - previous;
                    let yield_per_change = gain / evidence.structural_changes as f32;
                    if yield_per_change < self.config.min_yield {
                        self.low_yield_windows.saturating_add(1)
                    } else {
                        0
                    }
                }
                _ => 0,
            };
        }

        if self.stable_windows >= self.config.stability_windows {
            return Some(TransitionReason::TopologyStable);
        }
        if self.low_yield_windows >= self.config.yield_windows {
            return Some(TransitionReason::LowStructuralYield);
        }
        if self.evaluations >= self.config.max_development_evaluations {
            return Some(TransitionReason::EvaluationCap);
        }
        None
    }

    fn consolidation_reason(&self) -> Option<TransitionReason> {
        (self.evaluations >= self.config.max_consolidation_evaluations)
            .then_some(TransitionReason::EvaluationCap)
    }

    fn enter(&mut self, phase: TrainingPhase) {
        self.phase = phase;
        self.evaluations = 0;
        self.stable_windows = 0;
        self.low_yield_windows = 0;
        self.previous_quality = None;
    }
}

impl TrainingPhase {
    /// The phase that follows this one; fine-tuning is the last phase.
    fn successor(self) -> Self {
        match self {
            Self::Development => Self::Consolidation,
            Self::Consolidation => Self::FineTuning,
            Self::FineTuning => Self::FineTuning,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config() -> TransitionConfig {
        TransitionConfig {
            stability_windows: 2,
            min_yield: 0.01,
            yield_windows: 2,
            max_development_evaluations: 10,
            max_consolidation_evaluations: 4,
        }
    }

    fn scheduler() -> PhaseScheduler {
        PhaseScheduler::new(config()).expect("valid configuration")
    }

    #[test]
    fn placeholder_policy_follows_the_phase_table() {
        let policy = PhasePolicy::default();

        let development = policy.settings(TrainingPhase::Development);
        assert_eq!(development.neurogenesis, PlasticityLevel::High);
        assert_eq!(development.synapse_formation, PlasticityLevel::High);
        assert_eq!(development.pruning, PlasticityLevel::High);
        assert_eq!(development.local_plasticity, PlasticityLevel::High);
        assert_eq!(development.topology, TopologyMode::Mutable);
        assert!(development.allows_structural_change());

        let consolidation = policy.settings(TrainingPhase::Consolidation);
        assert_eq!(consolidation.neurogenesis, PlasticityLevel::Off);
        assert_eq!(consolidation.synapse_formation, PlasticityLevel::Reduced);
        assert_eq!(consolidation.pruning, PlasticityLevel::Reduced);
        assert_eq!(consolidation.local_plasticity, PlasticityLevel::Reduced);
        assert_eq!(consolidation.topology, TopologyMode::Consolidating);
        assert!(consolidation.allows_structural_change());

        let fine_tuning = policy.settings(TrainingPhase::FineTuning);
        assert_eq!(fine_tuning.neurogenesis, PlasticityLevel::Off);
        assert_eq!(fine_tuning.synapse_formation, PlasticityLevel::Off);
        assert_eq!(fine_tuning.pruning, PlasticityLevel::Off);
        assert_eq!(fine_tuning.local_plasticity, PlasticityLevel::Off);
        assert_eq!(fine_tuning.topology, TopologyMode::Fixed);
        assert!(!fine_tuning.allows_structural_change());
    }

    #[test]
    fn routing_stays_active_in_every_phase() {
        for phase in [
            TrainingPhase::Development,
            TrainingPhase::Consolidation,
            TrainingPhase::FineTuning,
        ] {
            assert!(matches!(
                PhaseSettings::for_phase(phase).routing_dynamics,
                RoutingDynamics::High | RoutingDynamics::Controlled
            ));
        }
        assert!(matches!(
            PhaseSettings::inference().routing_dynamics,
            RoutingDynamics::High | RoutingDynamics::Controlled
        ));
    }

    #[test]
    fn inference_trains_nothing_but_keeps_routing() {
        let inference = PhaseSettings::inference();
        assert_eq!(inference.learning_rate_factor, 0.0);
        assert_eq!(inference.topology, TopologyMode::Fixed);
        assert!(!inference.allows_structural_change());
        assert_eq!(inference.neurogenesis, PlasticityLevel::Off);
        assert_eq!(inference.synapse_formation, PlasticityLevel::Off);
        assert_eq!(inference.pruning, PlasticityLevel::Off);
        assert_eq!(inference.local_plasticity, PlasticityLevel::Off);
    }

    #[test]
    fn learning_rate_scales_with_the_phase() {
        let mut scheduler = scheduler();
        assert_eq!(scheduler.learning_rate(0.01), 0.01);

        scheduler.start_in(TrainingPhase::Consolidation);
        assert_eq!(scheduler.learning_rate(0.01), 0.005);

        scheduler.start_in(TrainingPhase::FineTuning);
        assert!((scheduler.learning_rate(0.01) - 0.002).abs() < 1e-9);
    }

    #[test]
    fn invalid_limits_are_rejected() {
        assert_eq!(
            PhaseScheduler::new(TransitionConfig {
                stability_windows: 0,
                ..config()
            }),
            Err(PhaseError::ZeroStabilityWindows)
        );
        assert_eq!(
            PhaseScheduler::new(TransitionConfig {
                yield_windows: 0,
                ..config()
            }),
            Err(PhaseError::ZeroYieldWindows)
        );
        assert_eq!(
            PhaseScheduler::new(TransitionConfig {
                min_yield: -0.1,
                ..config()
            }),
            Err(PhaseError::InvalidMinYield(-0.1))
        );
        assert_eq!(
            PhaseScheduler::new(TransitionConfig {
                max_development_evaluations: 0,
                ..config()
            }),
            Err(PhaseError::ZeroDevelopmentEvaluations)
        );
        assert_eq!(
            PhaseScheduler::new(TransitionConfig {
                max_consolidation_evaluations: 0,
                ..config()
            }),
            Err(PhaseError::ZeroConsolidationEvaluations)
        );
    }

    #[test]
    fn invalid_policy_is_rejected() {
        let mut policy = PhasePolicy::default();
        policy.fine_tuning.learning_rate_factor = f32::NAN;
        assert!(matches!(
            PhaseScheduler::with_policy(config(), policy),
            Err(PhaseError::InvalidLearningRateFactor {
                phase: TrainingPhase::FineTuning,
                ..
            })
        ));

        policy.fine_tuning.learning_rate_factor = -1.0;
        assert_eq!(
            PhaseScheduler::with_policy(config(), policy),
            Err(PhaseError::InvalidLearningRateFactor {
                phase: TrainingPhase::FineTuning,
                factor: -1.0,
            })
        );
    }

    #[test]
    fn a_reached_budget_ends_development() {
        let mut scheduler = scheduler();
        let mut evidence = PhaseEvidence::unbounded(0.5, 4);
        evidence.neurons = 12;
        evidence.neuron_budget = 12;

        let transition = scheduler.evaluate(&evidence).expect("budget reached");
        assert_eq!(transition.from, TrainingPhase::Development);
        assert_eq!(transition.to, TrainingPhase::Consolidation);
        assert_eq!(transition.reason, TransitionReason::BudgetReached);
        assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
        assert_eq!(scheduler.evaluations(), 0);
    }

    #[test]
    fn a_stable_topology_ends_development() {
        let mut scheduler = scheduler();
        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(0.5, 2)), None);
        assert_eq!(scheduler.stable_windows(), 0);

        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(0.6, 0)), None);
        assert_eq!(scheduler.stable_windows(), 1);

        let transition = scheduler
            .evaluate(&PhaseEvidence::unbounded(0.7, 0))
            .expect("second quiet window");
        assert_eq!(transition.reason, TransitionReason::TopologyStable);
        assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
    }

    #[test]
    fn structural_change_resets_the_stability_window() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(0.5, 0));
        scheduler.evaluate(&PhaseEvidence::unbounded(0.6, 1));
        assert_eq!(scheduler.stable_windows(), 0);
        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(0.7, 0)), None);
    }

    #[test]
    fn changes_that_stop_paying_off_end_development() {
        let mut scheduler = scheduler();
        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10)), None);

        // Ten changes, no quality gain: 0.0 < 0.01.
        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10)), None);
        assert_eq!(scheduler.low_yield_windows(), 1);

        let transition = scheduler
            .evaluate(&PhaseEvidence::unbounded(1.0, 10))
            .expect("second low-yield window");
        assert_eq!(transition.reason, TransitionReason::LowStructuralYield);
        assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
    }

    #[test]
    fn a_recovered_gain_resets_the_yield_window() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        assert_eq!(scheduler.low_yield_windows(), 1);

        // Ten changes bought 0.5 quality: 0.05 per change.
        scheduler.evaluate(&PhaseEvidence::unbounded(1.5, 10));
        assert_eq!(scheduler.low_yield_windows(), 0);
        assert_eq!(scheduler.phase(), TrainingPhase::Development);
    }

    #[test]
    fn the_first_window_cannot_measure_yield() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        assert_eq!(scheduler.low_yield_windows(), 0);
    }

    #[test]
    fn non_finite_quality_never_counts_as_low_yield() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        scheduler.evaluate(&PhaseEvidence::unbounded(f32::NAN, 10));
        assert_eq!(scheduler.low_yield_windows(), 0);
    }

    #[test]
    fn a_quiet_window_clears_the_yield_window() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        assert_eq!(scheduler.low_yield_windows(), 1);

        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 0));
        assert_eq!(scheduler.low_yield_windows(), 0);
    }

    #[test]
    fn the_evaluation_cap_ends_development() {
        let mut scheduler = PhaseScheduler::new(TransitionConfig {
            stability_windows: 100,
            yield_windows: 100,
            max_development_evaluations: 3,
            ..config()
        })
        .expect("valid configuration");

        let growing = PhaseEvidence::unbounded(1.0, 1);
        assert_eq!(scheduler.evaluate(&growing), None);
        assert_eq!(scheduler.evaluate(&growing), None);

        let transition = scheduler.evaluate(&growing).expect("cap reached");
        assert_eq!(transition.reason, TransitionReason::EvaluationCap);
        assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
    }

    #[test]
    fn consolidation_waits_for_the_host() {
        let mut scheduler = scheduler();
        scheduler.start_in(TrainingPhase::Consolidation);

        for _ in 0..3 {
            assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 0)), None);
        }
        assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
        assert_eq!(scheduler.evaluations(), 3);

        assert_eq!(scheduler.advance(), Ok(TrainingPhase::FineTuning));
        assert_eq!(scheduler.phase(), TrainingPhase::FineTuning);
        assert_eq!(scheduler.evaluations(), 0);
    }

    #[test]
    fn the_consolidation_cap_is_a_hard_limit() {
        let mut scheduler = scheduler();
        scheduler.start_in(TrainingPhase::Consolidation);

        for _ in 0..3 {
            assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 0)), None);
        }
        let transition = scheduler
            .evaluate(&PhaseEvidence::unbounded(1.0, 0))
            .expect("cap reached");
        assert_eq!(transition.from, TrainingPhase::Consolidation);
        assert_eq!(transition.to, TrainingPhase::FineTuning);
        assert_eq!(transition.reason, TransitionReason::EvaluationCap);
    }

    #[test]
    fn fine_tuning_never_transitions() {
        let mut scheduler = scheduler();
        scheduler.start_in(TrainingPhase::FineTuning);
        for _ in 0..20 {
            assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 0)), None);
        }
        assert_eq!(scheduler.phase(), TrainingPhase::FineTuning);
    }

    #[test]
    fn manual_advance_is_limited_to_consolidation() {
        let mut scheduler = scheduler();
        assert_eq!(
            scheduler.advance(),
            Err(PhaseError::ManualAdvanceUnavailable(
                TrainingPhase::Development
            ))
        );

        scheduler.start_in(TrainingPhase::FineTuning);
        assert_eq!(
            scheduler.advance(),
            Err(PhaseError::ManualAdvanceUnavailable(
                TrainingPhase::FineTuning
            ))
        );
    }

    #[test]
    fn start_in_clears_every_window() {
        let mut scheduler = scheduler();
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10));
        assert_eq!(scheduler.low_yield_windows(), 1);
        scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 0));
        assert_eq!(scheduler.stable_windows(), 1);

        scheduler.start_in(TrainingPhase::Development);
        assert_eq!(scheduler.stable_windows(), 0);
        assert_eq!(scheduler.low_yield_windows(), 0);
        assert_eq!(scheduler.evaluations(), 0);
        assert_eq!(scheduler.phase(), TrainingPhase::Development);
        assert_eq!(scheduler.evaluate(&PhaseEvidence::unbounded(1.0, 10)), None);
    }

    #[test]
    fn a_host_policy_replaces_the_placeholders() {
        let mut policy = PhasePolicy::default();
        policy.consolidation.learning_rate_factor = 0.25;
        let mut scheduler =
            PhaseScheduler::with_policy(config(), policy).expect("valid configuration");

        scheduler.start_in(TrainingPhase::Consolidation);
        assert_eq!(scheduler.learning_rate(0.01), 0.0025);
        assert_eq!(scheduler.policy().consolidation.learning_rate_factor, 0.25);
    }
}
