//! Termination control for iterative execution.
//!
//! Every mode keeps a hard step limit, so a run always terminates. The mode
//! only decides whether a run may stop *earlier*.

use std::{error::Error, fmt};

/// Which condition may end a run before the hard step limit.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum HaltingMode {
    /// Always run exactly `max_steps` steps.
    #[default]
    Fixed,
    /// Stop once the outputs no longer change noticeably.
    Convergence,
    /// Stop when a host-supplied scorer requests it.
    Learned,
    /// Stop once the update budget is exhausted.
    Budget,
}

/// Termination parameters of one iterative execution.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct HaltingConfig {
    /// Which condition may end a run early.
    pub mode: HaltingMode,
    /// Steps that always run, regardless of any early condition.
    pub min_steps: u32,
    /// Hard upper bound on executed steps; enforced in every mode.
    pub max_steps: u32,
    /// Largest output change still considered converged.
    pub tolerance: f32,
    /// Largest number of neuron updates a run may spend in [`HaltingMode::Budget`].
    pub max_updates: u64,
}

impl Default for HaltingConfig {
    fn default() -> Self {
        Self {
            mode: HaltingMode::Fixed,
            min_steps: 1,
            max_steps: 8,
            tolerance: 1e-3,
            max_updates: u64::MAX,
        }
    }
}

impl HaltingConfig {
    /// A run of exactly `steps` steps.
    pub fn fixed(steps: u32) -> Self {
        Self {
            mode: HaltingMode::Fixed,
            min_steps: steps,
            max_steps: steps,
            ..Self::default()
        }
    }

    /// A run that stops once outputs change by at most `tolerance`.
    pub fn convergence(min_steps: u32, max_steps: u32, tolerance: f32) -> Self {
        Self {
            mode: HaltingMode::Convergence,
            min_steps,
            max_steps,
            tolerance,
            ..Self::default()
        }
    }

    /// A run that stops once `max_updates` neuron updates were spent.
    pub fn budget(min_steps: u32, max_steps: u32, max_updates: u64) -> Self {
        Self {
            mode: HaltingMode::Budget,
            min_steps,
            max_steps,
            max_updates,
            ..Self::default()
        }
    }

    /// Rejects limits that could never terminate.
    pub fn validate(&self) -> Result<(), HaltingError> {
        if self.max_steps == 0 {
            return Err(HaltingError::ZeroMaxSteps);
        }
        if self.min_steps > self.max_steps {
            return Err(HaltingError::MinStepsAboveMax {
                min_steps: self.min_steps,
                max_steps: self.max_steps,
            });
        }
        if !self.tolerance.is_finite() || self.tolerance < 0.0 {
            return Err(HaltingError::InvalidTolerance(self.tolerance));
        }
        Ok(())
    }
}

/// Why a run stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaltReason {
    /// The configured number of steps was reached.
    FixedStepsReached,
    /// Outputs changed by at most the configured tolerance.
    Converged,
    /// A host-supplied scorer requested the stop.
    LearnedHalt,
    /// The update budget was exhausted.
    BudgetExhausted,
    /// The hard step limit was reached.
    MaxStepsReached,
}

/// Decision after one step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HaltingDecision {
    /// Execute another step.
    Continue,
    /// Stop with the given reason.
    Halt(HaltReason),
}

/// Host-supplied early-stopping decision for [`HaltingMode::Learned`].
///
/// The framework never learns a halting rule on its own; a model may install a
/// scorer that inspects read-only outputs.
pub trait HaltScorer {
    /// Whether the run should stop after `step` steps.
    fn should_halt(&self, step: u32, outputs: &[f32]) -> bool;
}

/// Applies a [`HaltingConfig`] to the observations of one step.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HaltingController {
    config: HaltingConfig,
}

impl HaltingController {
    /// Creates a controller after validating its limits.
    pub fn new(config: HaltingConfig) -> Result<Self, HaltingError> {
        config.validate()?;
        Ok(Self { config })
    }

    /// The validated configuration.
    pub fn config(&self) -> &HaltingConfig {
        &self.config
    }

    /// Decides whether the run continues after `step` executed steps.
    ///
    /// `max_delta` is the largest absolute output change of the last step and
    /// `updates` the number of neuron updates spent so far.
    pub fn decide(
        &self,
        step: u32,
        max_delta: f32,
        updates: u64,
        outputs: &[f32],
        scorer: Option<&dyn HaltScorer>,
    ) -> HaltingDecision {
        if step >= self.config.max_steps {
            return HaltingDecision::Halt(if self.config.mode == HaltingMode::Fixed {
                HaltReason::FixedStepsReached
            } else {
                HaltReason::MaxStepsReached
            });
        }
        if step < self.config.min_steps {
            return HaltingDecision::Continue;
        }
        match self.config.mode {
            HaltingMode::Fixed => HaltingDecision::Continue,
            HaltingMode::Convergence => {
                if max_delta <= self.config.tolerance {
                    HaltingDecision::Halt(HaltReason::Converged)
                } else {
                    HaltingDecision::Continue
                }
            }
            HaltingMode::Learned => match scorer {
                Some(scorer) if scorer.should_halt(step, outputs) => {
                    HaltingDecision::Halt(HaltReason::LearnedHalt)
                }
                _ => HaltingDecision::Continue,
            },
            HaltingMode::Budget => {
                if updates >= self.config.max_updates {
                    HaltingDecision::Halt(HaltReason::BudgetExhausted)
                } else {
                    HaltingDecision::Continue
                }
            }
        }
    }
}

/// Why a halting configuration is invalid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum HaltingError {
    /// A run without any step could never terminate meaningfully.
    ZeroMaxSteps,
    /// The mandatory minimum exceeds the hard limit.
    MinStepsAboveMax {
        /// Configured minimum.
        min_steps: u32,
        /// Configured maximum.
        max_steps: u32,
    },
    /// The convergence tolerance is negative or not finite.
    InvalidTolerance(f32),
}

impl fmt::Display for HaltingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ZeroMaxSteps => write!(formatter, "max_steps must be at least one"),
            Self::MinStepsAboveMax {
                min_steps,
                max_steps,
            } => write!(
                formatter,
                "min_steps {min_steps} exceeds max_steps {max_steps}"
            ),
            Self::InvalidTolerance(value) => {
                write!(
                    formatter,
                    "tolerance must be finite and non-negative, got {value}"
                )
            }
        }
    }
}

impl Error for HaltingError {}

#[cfg(test)]
mod tests {
    use super::*;

    struct AlwaysHalt;

    impl HaltScorer for AlwaysHalt {
        fn should_halt(&self, _step: u32, _outputs: &[f32]) -> bool {
            true
        }
    }

    #[test]
    fn fixed_mode_runs_exactly_the_configured_steps() {
        let controller = HaltingController::new(HaltingConfig::fixed(3)).expect("valid config");

        assert_eq!(
            controller.decide(1, 10.0, 10, &[], None),
            HaltingDecision::Continue
        );
        assert_eq!(
            controller.decide(3, 10.0, 30, &[], None),
            HaltingDecision::Halt(HaltReason::FixedStepsReached)
        );
    }

    #[test]
    fn convergence_stops_after_the_minimum_when_outputs_settle() {
        let controller =
            HaltingController::new(HaltingConfig::convergence(2, 8, 1e-3)).expect("valid config");

        assert_eq!(
            controller.decide(1, 0.0, 10, &[], None),
            HaltingDecision::Continue
        );
        assert_eq!(
            controller.decide(2, 0.0, 20, &[], None),
            HaltingDecision::Halt(HaltReason::Converged)
        );
        assert_eq!(
            controller.decide(2, 5.0, 20, &[], None),
            HaltingDecision::Continue
        );
    }

    #[test]
    fn budget_stops_once_updates_are_spent() {
        let controller =
            HaltingController::new(HaltingConfig::budget(1, 8, 100)).expect("valid config");

        assert_eq!(
            controller.decide(2, 1.0, 64, &[], None),
            HaltingDecision::Continue
        );
        assert_eq!(
            controller.decide(4, 1.0, 128, &[], None),
            HaltingDecision::Halt(HaltReason::BudgetExhausted)
        );
    }

    #[test]
    fn learned_mode_needs_a_scorer_and_respects_the_hard_limit() {
        let config = HaltingConfig {
            mode: HaltingMode::Learned,
            min_steps: 1,
            max_steps: 4,
            ..HaltingConfig::default()
        };
        let controller = HaltingController::new(config).expect("valid config");

        assert_eq!(
            controller.decide(1, 1.0, 10, &[], None),
            HaltingDecision::Continue
        );
        assert_eq!(
            controller.decide(1, 1.0, 10, &[], Some(&AlwaysHalt)),
            HaltingDecision::Halt(HaltReason::LearnedHalt)
        );
        assert_eq!(
            controller.decide(4, 1.0, 40, &[], Some(&AlwaysHalt)),
            HaltingDecision::Halt(HaltReason::MaxStepsReached)
        );
    }

    #[test]
    fn invalid_limits_are_rejected() {
        assert_eq!(
            HaltingController::new(HaltingConfig::fixed(0)),
            Err(HaltingError::ZeroMaxSteps)
        );
        assert_eq!(
            HaltingController::new(HaltingConfig {
                min_steps: 5,
                max_steps: 2,
                ..HaltingConfig::default()
            }),
            Err(HaltingError::MinStepsAboveMax {
                min_steps: 5,
                max_steps: 2
            })
        );
        assert_eq!(
            HaltingController::new(HaltingConfig::convergence(1, 2, -1.0)),
            Err(HaltingError::InvalidTolerance(-1.0))
        );
    }
}
