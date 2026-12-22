//! Local pair-based spike-timing-dependent plasticity for M0.
//!
//! This rule is a **nearest-neighbor pair-based STDP** variant: each weight
//! update couples a spike exclusively with the *most recent* stored
//! pre- or postsynaptic spike inside the finite pair window. The maintained
//! pre- and postsynaptic traces record local history and enforce window
//! membership exactly, but an update's magnitude depends only on the single
//! nearest pair partner, not on an all-to-all trace-weighted sum over every
//! previous spike. An all-to-all trace formulation is a deliberate future
//! extension, not a property of this rule.

use std::{collections::HashMap, error::Error, fmt};

use crate::{
    config::LearningConfig,
    core::{Neuron, NeuronId, SimTime, Synapse, SynapseId},
};

use super::{
    arrival_confirmation::{ArrivalConfirmation, ArrivalConfirmationConfig, ArrivalUpdate},
    bounds::{WeightBounds, WeightBoundsError},
    metaplasticity::{LocalMetaplasticity, MetaplasticityConfig, MetaplasticityFactors},
    rule::{DelayedLearningUpdate, PlasticityRule},
    traces::{DecayingTrace, decay_value},
    weight_update::{ContributionPolicy, WeightContribution, WeightUpdateMode, publish},
};

/// Share of the pair window in which the kernel is tapered towards zero.
///
/// The taper only softens the window edge; inside the remaining window the
/// exponential kernel is unchanged.
const WINDOW_TAPER_FRACTION: f32 = 1.0 / 16.0;

/// Optional potentiation on arrival at an already depolarized cell.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct SubthresholdPlasticity {
    /// Minimum fraction of the interval from rest to the current threshold.
    pub onset: f32,
    /// Upper bound on the requested step for one arrival.
    pub gain: f32,
}

impl SubthresholdPlasticity {
    pub fn validate(self) -> Result<(), PairStdpError> {
        if !(0. ..1.).contains(&self.onset) || !valid_amplitude(self.gain) {
            return Err(PairStdpError::InvalidSubthresholdPlasticity);
        }
        Ok(())
    }

    fn potentiation(self, post: &Neuron, time: SimTime) -> Option<f32> {
        if time < post.refractory_until() {
            return None;
        }
        let rest = f64::from(post.params().resting_potential);
        let potential = f64::from(post.membrane_potential());
        let threshold = f64::from(post.threshold());
        let level = (potential - rest) / (threshold - rest);
        let onset = f64::from(self.onset);
        if level <= onset || level >= 1. {
            return None;
        }
        Some((f64::from(self.gain) * (level - onset) / (1. - onset)) as f32)
    }
}

/// Optional delayed local learning: signed pair tags are integrated against
/// the postsynaptic receptor signal rather than immediately changing weights.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct ThreeFactorConfig {
    /// Exponential eligibility lifetime in microseconds.
    pub eligibility_tau_us: f32,
    /// Weight change per eligibility × local signal × second.
    pub learning_rate: f32,
    /// Symmetric bound on the signed eligibility trace.
    pub max_abs_eligibility: f32,
}
impl Default for ThreeFactorConfig {
    fn default() -> Self {
        Self {
            eligibility_tau_us: 500_000.,
            learning_rate: 1.,
            max_abs_eligibility: 10.,
        }
    }
}
impl ThreeFactorConfig {
    /// Bounds numerical state without introducing any reward or task label.
    pub fn validate(self) -> Result<(), PairStdpError> {
        if !self.eligibility_tau_us.is_finite()
            || self.eligibility_tau_us <= 0.
            || !self.learning_rate.is_finite()
            || !(0. ..=1_000_000.).contains(&self.learning_rate)
            || !self.max_abs_eligibility.is_finite()
            || self.max_abs_eligibility <= 0.
            || self.max_abs_eligibility > 1_000_000.
        {
            return Err(PairStdpError::InvalidThreeFactorConfig);
        }
        Ok(())
    }
}

/// Invalid parameters supplied directly to [`PairStdp`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PairStdpError {
    /// Invalid finite bounds or time constants for delayed learning.
    InvalidThreeFactorConfig,
    /// A learning-only diagnostic override must be finite and bounded.
    InvalidLearningSignal,
    /// Voltage-gated potentiation requires a valid threshold fraction and gain.
    InvalidSubthresholdPlasticity,
    /// Potentiation and depression amplitudes must be finite and non-negative.
    InvalidLearningAmplitude,
    /// Trace time constants must be finite and strictly positive.
    InvalidTimeConstant,
    /// The finite pair window must contain at least one microsecond.
    EmptyStdpWindow,
    /// Confirmation requires distinct local afferents and valid time and step bounds.
    InvalidArrivalConfirmation,
    /// The weight interval is not a valid non-negative magnitude interval.
    InvalidWeightBounds(WeightBoundsError),
    /// Invalid metaplasticity configuration or an incompatible delayed rule.
    InvalidMetaplasticity,
}

impl fmt::Display for PairStdpError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "invalid local STDP configuration: {self:?}")
    }
}
impl Error for PairStdpError {}

/// Pair-STDP state shared by local hooks in one network runtime.
///
/// Synapses own their presynaptic traces. This rule owns one postsynaptic
/// trace per neuron plus the latest local spike timestamps required to
/// enforce the finite STDP window exactly. Each update pairs a spike with
/// only the most recent opposite spike inside the window
/// (nearest-neighbor pairing), rather than summing over all trace partners.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct PairStdp {
    enabled: bool,
    arrival_confirmation: Option<ArrivalConfirmation>,
    three_factor: Option<ThreeFactorConfig>,
    learning_signal_override: Option<f32>,
    learning_signal_gain: f32,
    #[cfg_attr(feature = "checkpoint", serde(default))]
    subthreshold: Option<SubthresholdPlasticity>,
    #[cfg_attr(feature = "checkpoint", serde(default))]
    modulate_pair_steps: bool,
    contribution: ContributionPolicy,
    weight_update_mode: WeightUpdateMode,
    a_plus: f32,
    a_minus: f32,
    tau_plus_us: f32,
    tau_minus_us: f32,
    stdp_window_us: u64,
    bounds: WeightBounds,
    #[cfg_attr(feature = "checkpoint", serde(serialize_with = "crate::ordered_map"))]
    post_traces: HashMap<NeuronId, DecayingTrace>,
    #[cfg_attr(feature = "checkpoint", serde(serialize_with = "crate::ordered_map"))]
    last_pre_spikes: HashMap<SynapseId, SimTime>,
    #[cfg_attr(feature = "checkpoint", serde(serialize_with = "crate::ordered_map"))]
    last_post_spikes: HashMap<NeuronId, SimTime>,
    rate_correction: Option<RateCorrection>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct RateCorrection {
    tau_us: f32,
    #[cfg_attr(feature = "checkpoint", serde(serialize_with = "crate::ordered_map"))]
    pre: HashMap<SynapseId, DecayingTrace>,
    #[cfg_attr(feature = "checkpoint", serde(serialize_with = "crate::ordered_map"))]
    post: HashMap<NeuronId, DecayingTrace>,
}

impl RateCorrection {
    /// The expected contribution of one event, and with it the correction the
    /// rule subtracts from every update.
    ///
    /// The rule applies the window mask to the exponential timing kernel, so
    /// the correction has to average **exactly this product** over the window:
    /// `∫₀^W λ·e^{-λt}·M(t)·e^{-t/τ} dt`. Averaging the bare exponential
    /// kernel would ignore the mass of the taper and over-correct by it.
    ///
    /// The correction is subtracted from *every* event, also from events whose
    /// nearest partner lies outside the window. The expectation-preserving
    /// value is therefore the unconditional expectation of the masked kernel,
    /// not its conditional counterpart: dividing by the partner probability
    /// `1 - e^{-λW}` would leave a surplus of `A·K·(1-P)/P` and turn the
    /// removed background into an artificial depression.
    fn expectation(
        &self,
        trace: Option<&DecayingTrace>,
        time: SimTime,
        exclude_coincident: bool,
        fast_tau_us: f32,
        window_us: u64,
    ) -> f32 {
        let Some((trace, elapsed)) =
            trace.and_then(|trace| Some((trace, time.duration_since(trace.updated_at())?)))
        else {
            return 0.0;
        };
        let count = if exclude_coincident && elapsed == 0 {
            (trace.value() - 1.0).max(0.0)
        } else {
            decay_value(trace.value(), elapsed, self.tau_us)
        };

        // The rate of the local Poisson process, in events per microsecond.
        let rate = f64::from(count) / f64::from(self.tau_us);
        // The expectation of the kernel the rule applies.
        masked_kernel_expectation(rate, f64::from(fast_tau_us), window_us).clamp(0.0, 1.0) as f32
    }
}

/// The continuous window mask of the pair window.
///
/// One in the interior of the window, falling quadratically to zero over the
/// last [`WINDOW_TAPER_FRACTION`] of the window and zero beyond its edge.
///
/// This is the single definition of the mask: [`PairStdp::window_mask`] is its
/// `f32` view at an exact integer age, and the correction of the expected
/// update integrates it over the window.
fn window_mask_real(window_us: u64, elapsed_us: f64) -> f64 {
    let window = window_us as f64;
    if window <= 0.0 || elapsed_us >= window {
        return 0.0;
    }
    let taper = window * WINDOW_TAPER_FRACTION as f64;
    if elapsed_us <= window - taper {
        return 1.0;
    }
    // The taper reaches one at its start and zero at the window edge, so the
    // mask stays continuous across both boundaries.
    let remaining = (window - elapsed_us) / taper;
    remaining * remaining
}

/// The mass of the tapered window edge: `∫₀¹ e^{-a·u}·(1-u)² du`.
///
/// The closed form `(a² - 2a + 2 - 2·e^{-a})/a³` cancels its leading digits
/// for small `a`; the Taylor series `1/3 - a/12 + a²/60 - …` is used there.
fn taper_mass(a: f64) -> f64 {
    if a >= 0.5 {
        return (a * a - 2.0 * a + 2.0 - 2.0 * (-a).exp()) / (a * a * a);
    }
    let a2 = a * a;
    1.0 / 3.0 - a / 12.0 + a2 / 60.0 - a2 * a / 360.0 + a2 * a2 / 2520.0 - a2 * a2 * a / 20160.0
        + a2 * a2 * a2 / 181440.0
        - a2 * a2 * a2 * a / 1814400.0
}

/// The expectation of the kernel the rule applies, over the pair window.
///
/// `∫₀^W λ·e^{-λt}·M(t)·e^{-t/τ} dt` with the window mask `M`.
///
/// The mask is one on the interior of the window and falls quadratically over
/// the last sixteenth, so the integral splits into an analytic interior and
/// an analytic taper.
fn masked_kernel_expectation(rate: f64, tau_us: f64, window_us: u64) -> f64 {
    let window = window_us as f64;
    let taper = window * WINDOW_TAPER_FRACTION as f64;
    let interior_us = window - taper;
    let q = rate + 1.0 / tau_us;
    // The interior carries the whole kernel: `∫₀^{W-ε} λ·e^{-q·t} dt`.
    let interior = (rate / q) * -(-q * interior_us).exp_m1();
    // The taper carries the kernel weighted with the falling mask.
    let edge = rate * taper * (-q * interior_us).exp() * taper_mass(q * taper);
    interior + edge
}

impl PairStdp {
    #[cfg(feature = "development")]
    pub(crate) fn maximum_weight(&self) -> f32 {
        self.bounds.max().get()
    }

    /// Constructs a rule from an already validated learning configuration.
    ///
    /// Use [`Self::try_from_config`] when the configuration has not been
    /// validated at the application boundary.
    pub fn new(config: &LearningConfig) -> Self {
        Self::try_from_config(config).expect("LearningConfig must be validated before use")
    }

    /// Validates the parameters needed by Pair-STDP and constructs the rule.
    pub fn try_from_config(config: &LearningConfig) -> Result<Self, PairStdpError> {
        if !valid_amplitude(config.a_plus) || !valid_amplitude(config.a_minus) {
            return Err(PairStdpError::InvalidLearningAmplitude);
        }
        if !valid_tau(config.tau_plus_us) || !valid_tau(config.tau_minus_us) {
            return Err(PairStdpError::InvalidTimeConstant);
        }
        if config.stdp_window_us == 0 {
            return Err(PairStdpError::EmptyStdpWindow);
        }

        let bounds = WeightBounds::new(config.min_weight, config.max_weight)
            .map_err(PairStdpError::InvalidWeightBounds)?;

        Ok(Self {
            enabled: config.enabled,
            arrival_confirmation: None,
            three_factor: None,
            learning_signal_override: None,
            learning_signal_gain: 1.,
            subthreshold: None,
            modulate_pair_steps: false,
            contribution: ContributionPolicy::All,
            weight_update_mode: WeightUpdateMode::DirectF32,
            a_plus: config.a_plus,
            a_minus: config.a_minus,
            tau_plus_us: config.tau_plus_us,
            tau_minus_us: config.tau_minus_us,
            stdp_window_us: config.stdp_window_us,
            bounds,
            post_traces: HashMap::new(),
            last_pre_spikes: HashMap::new(),
            last_post_spikes: HashMap::new(),
            rate_correction: None,
        })
    }

    /// Selects delayed three-factor learning while retaining the same nearest-
    /// pair timing rule. The default constructor remains immediate Pair-STDP.
    pub fn with_three_factor(mut self, config: ThreeFactorConfig) -> Result<Self, PairStdpError> {
        config.validate()?;
        if self.metaplasticity_config().is_some() {
            return Err(PairStdpError::InvalidMetaplasticity);
        }
        self.three_factor = Some(config);
        Ok(self)
    }

    /// Routes selected afferents to local arrival confirmation. Other plastic
    /// connections keep their configured pair rule. Confirmation updates use
    /// the pair rule's weight bounds and publication policy.
    pub fn with_arrival_confirmation(
        mut self,
        config: ArrivalConfirmationConfig,
    ) -> Result<Self, PairStdpError> {
        self.arrival_confirmation = Some(
            ArrivalConfirmation::from_config(config)
                .ok_or(PairStdpError::InvalidArrivalConfirmation)?,
        );
        Ok(self)
    }

    #[cfg(feature = "development")]
    pub(crate) fn configure_growing_confirmation(
        &mut self,
        config: ArrivalConfirmationConfig,
    ) -> Result<(), PairStdpError> {
        if self.arrival_confirmation.is_some() {
            return Err(PairStdpError::InvalidArrivalConfirmation);
        }
        self.arrival_confirmation = Some(
            ArrivalConfirmation::growing(config)
                .ok_or(PairStdpError::InvalidArrivalConfirmation)?,
        );
        Ok(())
    }

    /// Explicit diagnostic intervention in the third factor only. Neuron state,
    /// concentrations, excitability and transmission modulation remain untouched.
    /// Absent by default; never inferred from reward or task labels.
    pub fn with_learning_signal_override(mut self, signal: f32) -> Result<Self, PairStdpError> {
        if !signal.is_finite() || signal.abs() > 1_000_000. {
            return Err(PairStdpError::InvalidLearningSignal);
        }
        self.learning_signal_override = Some(signal);
        Ok(self)
    }

    /// Uniform gain of the natural learning signal; other receptor effects stay native.
    pub fn with_learning_signal_gain(mut self, gain: f32) -> Result<Self, PairStdpError> {
        if !gain.is_finite() || !(0. ..=1_000_000.).contains(&gain) {
            return Err(PairStdpError::InvalidLearningSignal);
        }
        self.learning_signal_gain = gain;
        Ok(self)
    }

    /// Select or scale requested weight contributions, before rounding or carry.
    pub fn with_contribution_filter(mut self, filter: WeightContribution) -> Self {
        self.contribution = filter.into();
        self
    }

    /// Returns the fixed filter. The adaptive mode has no separate fixed filter.
    pub const fn contribution_filter(&self) -> WeightContribution {
        self.contribution.fixed()
    }

    /// Enable local gain adaptation while keeping immediate pair timing.
    pub fn with_metaplasticity(
        mut self,
        config: MetaplasticityConfig,
    ) -> Result<Self, PairStdpError> {
        if self.three_factor.is_some() {
            return Err(PairStdpError::InvalidMetaplasticity);
        }
        self.contribution = ContributionPolicy::Adaptive(
            LocalMetaplasticity::new(config).map_err(|_| PairStdpError::InvalidMetaplasticity)?,
        );
        Ok(self)
    }

    pub fn metaplasticity_config(&self) -> Option<MetaplasticityConfig> {
        match &self.contribution {
            ContributionPolicy::Adaptive(state) => Some(state.config()),
            _ => None,
        }
    }

    pub fn metaplasticity_factors(
        &self,
        id: SynapseId,
        post: &Neuron,
        time: SimTime,
    ) -> Option<MetaplasticityFactors> {
        match &self.contribution {
            ContributionPolicy::Adaptive(state) => state.factors(id, post, time),
            _ => None,
        }
    }

    /// Active delayed-learning parameters, or none on the original baseline.
    pub const fn three_factor_config(&self) -> Option<ThreeFactorConfig> {
        self.three_factor
    }

    /// Select only numerical publication; pair timing and eligibility stay unchanged.
    pub fn with_weight_update_mode(mut self, mode: WeightUpdateMode) -> Self {
        self.weight_update_mode = mode;
        self
    }

    /// Numerical publication policy, independent of pair and eligibility timing.
    pub const fn weight_update_mode(&self) -> WeightUpdateMode {
        self.weight_update_mode
    }

    /// Sets voltage-gated potentiation and optional immediate receptor gain.
    /// The gain scales immediate updates. Delayed three-factor learning keeps
    /// using the receptor signal at the time of consolidation.
    pub fn set_local_pair_options(
        &mut self,
        subthreshold: Option<SubthresholdPlasticity>,
        modulate_pair_steps: bool,
    ) -> Result<(), PairStdpError> {
        if let Some(config) = subthreshold {
            config.validate()?;
        }
        self.subthreshold = subthreshold;
        self.modulate_pair_steps = modulate_pair_steps;
        Ok(())
    }

    fn apply_weight_delta(
        &mut self,
        synapse: &mut Synapse,
        post: &Neuron,
        time: SimTime,
        delta: f64,
    ) {
        let delta = match &mut self.contribution {
            ContributionPolicy::Adaptive(state) => state.apply(synapse.id(), post, time, delta),
            fixed => fixed.fixed().retain_for(delta, post.role()),
        };
        let update = publish(
            synapse.weight,
            synapse.learning_weight_residual,
            delta,
            self.bounds,
            self.weight_update_mode,
        );
        synapse.weight = update.weight;
        synapse.learning_weight_residual = update.residual;
    }

    fn apply_pair_delta(
        &mut self,
        synapse: &mut Synapse,
        post: &Neuron,
        time: SimTime,
        delta: f32,
    ) {
        if let Some(config) = self.three_factor {
            self.advance_eligibility(synapse, post, time, true);
            synapse.learning_eligibility = (synapse.learning_eligibility + delta)
                .clamp(-config.max_abs_eligibility, config.max_abs_eligibility);
        } else {
            let gain = if self.modulate_pair_steps {
                (1. + f64::from(self.learning_signal(post))).max(0.)
            } else {
                1.
            };
            self.apply_weight_delta(synapse, post, time, f64::from(delta) * gain);
        }
    }

    fn advance_eligibility(
        &self,
        synapse: &mut Synapse,
        post: &Neuron,
        time: SimTime,
        enabled: bool,
    ) {
        let Some(update) = self.delayed_update_diagnostics(synapse, post, time, enabled) else {
            return;
        };
        if update.apply_weight {
            synapse.weight = update.next_weight;
            synapse.learning_weight_residual = update.residual_after;
        }
        synapse.learning_eligibility = update.decayed_tag;
        synapse.learning_eligibility_updated_at = Some(time);
    }

    /// Enables or freezes this rule without replacing it in the runtime.
    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns whether learning and learning-trace updates are enabled.
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Time constant of the local rate estimator, in microseconds. Reading
    /// this setting leaves all accumulated estimates intact on restore.
    pub fn rate_correction_tau_us(&self) -> Option<f32> {
        self.rate_correction.as_ref().map(|state| state.tau_us)
    }

    /// Selects experimental correction for the expected nearest-pair update
    /// under independently firing neurons. The optional time constant controls
    /// the local spike-rate estimates and is expressed in microseconds.
    ///
    /// Changing the setting clears its rate estimates and preserves native
    /// pair history, eligibility and weights.
    pub fn set_rate_correction(&mut self, tau_us: Option<f32>) -> Result<(), PairStdpError> {
        if tau_us.is_some_and(|tau| !valid_tau(tau)) {
            return Err(PairStdpError::InvalidTimeConstant);
        }
        if tau_us != self.rate_correction_tau_us() {
            self.rate_correction = tau_us.map(|tau_us| RateCorrection {
                tau_us,
                pre: HashMap::new(),
                post: HashMap::new(),
            });
        }
        Ok(())
    }

    /// Returns the stored postsynaptic trace at its most recent update.
    pub fn post_trace(&self, neuron_id: NeuronId) -> Option<&DecayingTrace> {
        self.post_traces.get(&neuron_id)
    }

    /// Clears all rule-owned traces and pair timestamps.
    ///
    /// Presynaptic traces remain owned by each synapse and can be reset by the
    /// network when starting an independent run.
    pub fn clear_rule_state(&mut self) {
        self.post_traces.clear();
        self.last_pre_spikes.clear();
        self.last_post_spikes.clear();
        if let ContributionPolicy::Adaptive(state) = &mut self.contribution {
            state.clear();
        }
        self.on_learning_disabled();
        if let Some(state) = &mut self.rate_correction {
            state.pre.clear();
            state.post.clear();
        }
    }

    fn eligible(&self, synapse: &Synapse) -> bool {
        self.enabled
            && synapse.enabled
            && synapse.plastic
            && synapse.weight.is_finite()
            && synapse.weight.get() >= 0.0
            && synapse.pre_trace.is_finite()
            && !self
                .arrival_confirmation
                .as_ref()
                .is_some_and(|state| state.handles(synapse))
    }

    fn can_advance_pre_trace(&self, synapse: &Synapse, time: SimTime) -> bool {
        synapse
            .pre_trace_updated_at
            .is_none_or(|updated_at| time.duration_since(updated_at).is_some())
    }

    fn advance_pre_trace(&self, synapse: &mut Synapse, time: SimTime) {
        if let Some(updated_at) = synapse.pre_trace_updated_at {
            let elapsed_us = time
                .duration_since(updated_at)
                .expect("pre-trace time was checked before mutation");
            synapse.pre_trace = decay_value(synapse.pre_trace, elapsed_us, self.tau_plus_us);
        }
        synapse.pre_trace_updated_at = Some(time);
    }

    fn within_window(&self, later: SimTime, earlier: SimTime) -> Option<u64> {
        let elapsed_us = later.duration_since(earlier)?;
        (elapsed_us <= self.stdp_window_us).then_some(elapsed_us)
    }

    /// Continuous mask of the pair window.
    ///
    /// The mask is `1` in the interior of the window, falls quadratically to
    /// `0` at the window edge and stays `0` beyond it. The update is therefore
    /// continuous in the time difference: a pair just inside the window no
    /// longer jumps to a finite value while a pair just outside gives zero.
    /// The mask never exceeds one, so the update is never stronger than with
    /// the former hard window.
    ///
    /// The mask itself is defined by [`window_mask_real`]; the rate correction
    /// integrates the same mask over the window.
    fn window_mask(&self, elapsed_us: u64) -> f32 {
        window_mask_real(self.stdp_window_us, elapsed_us as f64) as f32
    }

    /// The update of one pair opportunity.
    ///
    /// Without a rate correction the update is the masked kernel alone. With
    /// a rate correction the expected contribution of the event is subtracted,
    /// also when the nearest partner lies outside the window: that is what
    /// removes the background of independent firing.
    fn pair_delta(
        &self,
        elapsed_us: Option<u64>,
        amplitude: f32,
        tau_us: f32,
        expectation: Option<f32>,
    ) -> Option<f32> {
        let kernel =
            elapsed_us.map(|elapsed| self.window_mask(elapsed) * decay_factor(elapsed, tau_us));
        match expectation {
            Some(mean) if mean != 0.0 => Some(amplitude * (kernel.unwrap_or(0.0) - mean)),
            _ => kernel.map(|value| amplitude * value),
        }
    }
}

impl PlasticityRule for PairStdp {
    fn learning_signal(&self, post: &Neuron) -> f32 {
        self.learning_signal_override
            .unwrap_or(post.modulation().learning_signal)
            * self.learning_signal_gain
    }

    fn needs_time_updates(&self) -> bool {
        self.three_factor.is_some()
    }

    fn neutral_eligibility_decay(&self) -> Option<(f32, WeightBounds)> {
        let config = self.three_factor?;
        if self.learning_signal_override.is_some()
            || self.weight_update_mode != WeightUpdateMode::DirectF32
        {
            return None;
        }
        Some((config.eligibility_tau_us, self.bounds))
    }

    fn advance_time(&mut self, synapse: &mut Synapse, post: &Neuron, time: SimTime, enabled: bool) {
        self.advance_eligibility(synapse, post, time, enabled);
    }

    fn delayed_update_diagnostics(
        &self,
        synapse: &Synapse,
        post: &Neuron,
        time: SimTime,
        enabled: bool,
    ) -> Option<DelayedLearningUpdate> {
        let config = self.three_factor?;
        let elapsed = match synapse.learning_eligibility_updated_at {
            Some(previous) => time.duration_since(previous)?,
            None => 0,
        };
        let fraction = -(elapsed as f64) / f64::from(config.eligibility_tau_us);
        let tag_integral_seconds = f64::from(synapse.learning_eligibility)
            * f64::from(config.eligibility_tau_us)
            * 1e-6
            * -fraction.exp_m1();
        let apply_weight = enabled && self.eligible(synapse);
        let unfiltered_delta = if apply_weight {
            f64::from(config.learning_rate)
                * tag_integral_seconds
                * f64::from(self.learning_signal(post))
        } else {
            0.
        };
        let unrounded_delta = self
            .contribution_filter()
            .retain_for(unfiltered_delta, post.role());
        let publication = if apply_weight {
            publish(
                synapse.weight,
                synapse.learning_weight_residual,
                unrounded_delta,
                self.bounds,
                self.weight_update_mode,
            )
        } else {
            super::weight_update::Publication {
                weight: synapse.weight,
                residual: synapse.learning_weight_residual,
                clipped_delta: 0.,
                rounding_error: 0.,
            }
        };
        Some(DelayedLearningUpdate {
            apply_weight,
            decayed_tag: (f64::from(synapse.learning_eligibility) * fraction.exp()) as f32,
            tag_integral_seconds,
            unrounded_delta,
            unfiltered_delta,
            next_weight: publication.weight,
            residual_before: synapse.learning_weight_residual,
            residual_after: publication.residual,
            clipped_delta: publication.clipped_delta,
            rounding_error: publication.rounding_error,
        })
    }

    fn accepts(&self, synapse: &Synapse, presynaptic_polarity: crate::core::Polarity) -> bool {
        presynaptic_polarity == crate::core::Polarity::Excitatory
            && self.enabled
            && synapse.enabled
            && (self.eligible(synapse)
                || self
                    .arrival_confirmation
                    .as_ref()
                    .is_some_and(|state| state.handles(synapse)))
    }

    fn on_learning_disabled(&mut self) {
        if let Some(state) = &mut self.arrival_confirmation {
            state.clear_pending();
        }
    }

    fn on_synapse_removed(&mut self, synapse_id: SynapseId) {
        self.last_pre_spikes.remove(&synapse_id);
        if let ContributionPolicy::Adaptive(state) = &mut self.contribution {
            state.remove_synapse(synapse_id);
        }
        if let Some(state) = &mut self.arrival_confirmation {
            state.remove_synapse(synapse_id);
        }
        if let Some(state) = &mut self.rate_correction {
            state.pre.remove(&synapse_id);
        }
    }

    #[cfg(feature = "development")]
    fn on_confirmed_afferent_formed(&mut self, synapse: &Synapse) {
        if let Some(state) = &mut self.arrival_confirmation {
            state.register_candidate(synapse);
        }
    }

    #[cfg(feature = "development")]
    fn on_confirmed_afferent_ambiguity(&mut self, synapse_id: SynapseId, arrival: SimTime) {
        if let Some(state) = &mut self.arrival_confirmation {
            state.mark_ambiguous(synapse_id, arrival);
        }
    }

    fn on_neuron_removed(&mut self, neuron_id: NeuronId) {
        if let ContributionPolicy::Adaptive(state) = &mut self.contribution {
            state.remove_neuron(neuron_id);
        }
        if let Some(state) = &mut self.arrival_confirmation {
            state.remove_neuron(neuron_id);
        }
        if let Some(state) = &mut self.rate_correction {
            state.post.remove(&neuron_id);
        }
    }

    fn on_pre_arrival(&mut self, synapse: &mut Synapse, post: &Neuron, time: SimTime) {
        if self.enabled
            && synapse.enabled
            && let Some(state) = &mut self.arrival_confirmation
        {
            match state.arrive(synapse, time) {
                ArrivalUpdate::Unrelated => {}
                ArrivalUpdate::Recorded => return,
                ArrivalUpdate::WeightDelta(delta) => {
                    self.apply_weight_delta(synapse, post, time, f64::from(delta));
                    return;
                }
            }
        }
        if !self.eligible(synapse) || !self.can_advance_pre_trace(synapse, time) {
            return;
        }

        let post_id = post.id();
        if self
            .post_traces
            .get(&post_id)
            .is_some_and(|trace| time.duration_since(trace.updated_at()).is_none())
        {
            return;
        }

        self.advance_pre_trace(synapse, time);

        let post_trace = self
            .post_traces
            .entry(post_id)
            .or_insert_with(|| DecayingTrace::new(time));
        post_trace
            .advance_to(time, self.tau_minus_us)
            .expect("post-trace time and tau were validated");

        let elapsed_us = self
            .last_post_spikes
            .get(&post_id)
            .copied()
            .and_then(|post_time| self.within_window(time, post_time));
        let expectation = self.rate_correction.as_ref().map(|state| {
            state.expectation(
                state.post.get(&post_id),
                time,
                false,
                self.tau_minus_us,
                self.stdp_window_us,
            )
        });
        if let Some(delta) =
            self.pair_delta(elapsed_us, -self.a_minus, self.tau_minus_us, expectation)
        {
            self.apply_pair_delta(synapse, post, time, delta);
        }
        if elapsed_us.is_none()
            && let Some(delta) = self
                .subthreshold
                .and_then(|rule| rule.potentiation(post, time))
        {
            self.apply_pair_delta(synapse, post, time, delta);
        }

        // The arriving spike contributes only after LTD has paired it with a
        // previous postsynaptic spike.
        synapse.pre_trace += 1.0;
        self.last_pre_spikes.insert(synapse.id, time);
        if let Some(state) = &mut self.rate_correction {
            state
                .pre
                .entry(synapse.id)
                .or_insert_with(|| DecayingTrace::new(time))
                .add_impulse(time, state.tau_us, 1.0)
                .expect("pre-trace time, tau and impulse were validated");
        }
    }

    fn on_post_spike(&mut self, neuron: &Neuron, incoming: &mut [Synapse], time: SimTime) {
        if !self.enabled {
            return;
        }

        let neuron_id = neuron.id();
        if self
            .post_traces
            .get(&neuron_id)
            .is_some_and(|trace| time.duration_since(trace.updated_at()).is_none())
        {
            return;
        }

        for synapse in incoming {
            if synapse.post != neuron_id
                || !self.eligible(synapse)
                || !self.can_advance_pre_trace(synapse, time)
            {
                continue;
            }

            self.advance_pre_trace(synapse, time);

            let elapsed_us = self
                .last_pre_spikes
                .get(&synapse.id)
                .copied()
                .and_then(|pre_time| self.within_window(time, pre_time));
            let expectation = self.rate_correction.as_ref().map(|state| {
                // A coincident arrival contributes to the native pair but
                // its own impulse is excluded from the baseline estimate.
                state.expectation(
                    state.pre.get(&synapse.id),
                    time,
                    true,
                    self.tau_plus_us,
                    self.stdp_window_us,
                )
            });
            if let Some(delta) =
                self.pair_delta(elapsed_us, self.a_plus, self.tau_plus_us, expectation)
            {
                self.apply_pair_delta(synapse, neuron, time, delta);
            }
        }

        // Recording is idempotent for a given neuron and timestamp, while every
        // locally supplied incoming synapse receives its own LTP update above.
        if self.last_post_spikes.get(&neuron_id) != Some(&time) {
            if let ContributionPolicy::Adaptive(state) = &mut self.contribution {
                state.record_spike(neuron, time);
            }
            self.post_traces
                .entry(neuron_id)
                .or_insert_with(|| DecayingTrace::new(time))
                .add_impulse(time, self.tau_minus_us, 1.0)
                .expect("post-trace time, tau, and impulse were validated");
            self.last_post_spikes.insert(neuron_id, time);
            if let Some(state) = &mut self.rate_correction {
                state
                    .post
                    .entry(neuron_id)
                    .or_insert_with(|| DecayingTrace::new(time))
                    .add_impulse(time, state.tau_us, 1.0)
                    .expect("post-trace time, tau and impulse were validated");
            }
        }
    }
}

fn decay_factor(elapsed_us: u64, tau_us: f32) -> f32 {
    (-(elapsed_us as f32) / tau_us).exp()
}

fn valid_amplitude(value: f32) -> bool {
    value.is_finite() && value >= 0.0
}

fn valid_tau(value: f32) -> bool {
    value.is_finite() && value > 0.0
}

#[cfg(test)]
mod tests {
    use crate::{
        config::{NeuronConfig, RuntimeConfig},
        core::{Network, NeuronId, Polarity, SynapseId},
        math::Position3D,
        primitives::Weight,
        runtime::Simulation,
    };

    use super::*;

    fn config() -> LearningConfig {
        LearningConfig {
            enabled: true,
            a_plus: 0.2,
            a_minus: 0.1,
            tau_plus_us: 100.0,
            tau_minus_us: 200.0,
            stdp_window_us: 500,
            min_weight: 0.2,
            max_weight: 0.8,
            ..LearningConfig::default()
        }
    }

    fn neuron(id: u64) -> Neuron {
        neuron_with_role(id, None)
    }

    fn neuron_with_role(id: u64, role: Option<crate::core::NeuronRole>) -> Neuron {
        Neuron::new(
            NeuronId(id),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            role,
            NeuronConfig {
                resting_potential: 0.0,
                reset_potential: 0.0,
                threshold: 1.0,
                membrane_tau_us: 1_000.0,
                refractory_period_us: 0,
                activity_trace_tau_us: 1_000.0,
                intrinsic: Default::default(),
            },
            SimTime::ZERO,
        )
        .expect("valid test neuron")
    }

    fn synapse(id: u64, weight: f32) -> Synapse {
        Synapse::new(
            SynapseId(id),
            NeuronId(1),
            NeuronId(2),
            Weight::new(weight).expect("valid test weight"),
            1,
            true,
        )
        .expect("valid test synapse")
    }

    fn weight(value: f32) -> Weight {
        Weight::new(value).expect("valid test weight")
    }

    fn close(left: f32, right: f32) {
        assert!((left - right).abs() <= 1.0e-6, "{left} != {right}");
    }

    /// The weight after a learning step, as the soft landing realises it.
    fn soft_weight(weight: f32, delta: f32, min: f32, max: f32) -> f32 {
        let room = if delta >= 0.0 {
            max - weight
        } else {
            weight - min
        };
        if room <= 0.0 {
            return if delta >= 0.0 { max } else { min };
        }
        let step = room * -(-(delta.abs() / room)).exp_m1();
        if delta >= 0.0 {
            weight + step
        } else {
            weight - step
        }
    }

    /// The rate correction as an independent reference: the expectation of the
    /// masked kernel over the pair window, computed by numerical quadrature.
    ///
    /// The rule computes the same quantity in closed form, so the tests
    /// compare two independent evaluations of one integral.
    fn corrected_mean(rate: f32, tau_us: f32, window_us: f32) -> f32 {
        let rate = f64::from(rate);
        let tau = f64::from(tau_us);
        let window = f64::from(window_us);
        let steps = 100_000;
        let step = window / steps as f64;
        let mut total = 0.0;
        for index in 0..steps {
            let age = (index as f64 + 0.5) * step;
            total += rate
                * (-rate * age).exp()
                * (-age / tau).exp()
                * window_mask_real(window_us as u64, age)
                * step;
        }
        total as f32
    }

    #[test]
    fn causal_pair_potentiates_by_exact_time_difference() {
        let mut rule = PairStdp::new(&config());
        let post = neuron(2);
        let mut synapse = synapse(10, 0.5);

        rule.on_pre_arrival(&mut synapse, &post, SimTime(100));
        rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(150));

        let expected = soft_weight(0.5, 0.2 * (-0.5_f32).exp(), 0.2, 0.8);
        close(synapse.weight().get(), expected);
        close(synapse.pre_trace(), (-0.5_f32).exp());
    }

    #[test]
    fn anti_causal_pair_depresses_by_exact_time_difference() {
        let mut rule = PairStdp::new(&config());
        let post = neuron(2);
        let mut synapse = synapse(10, 0.5);

        rule.on_post_spike(&post, &mut [], SimTime(100));
        rule.on_pre_arrival(&mut synapse, &post, SimTime(150));

        let expected = soft_weight(0.5, -0.1 * (-0.25_f32).exp(), 0.2, 0.8);
        close(synapse.weight().get(), expected);
    }

    #[test]
    fn selective_motor_scaling_attenuates_depression_without_disabling_potentiation() {
        use crate::{core::NeuronRole, learning::PlasticityScale};

        let scoped = PairStdp::new(&config()).with_contribution_filter(
            WeightContribution::PostsynapticRole {
                role: NeuronRole::Motor,
                scale: PlasticityScale::new(1.0, 0.25).unwrap(),
            },
        );
        for (role, depression) in [(NeuronRole::Motor, 0.25), (NeuronRole::Processing, 1.0)] {
            let post = neuron_with_role(2, Some(role));
            let mut rule = scoped.clone();
            let mut edge = synapse(10, 0.5);
            rule.on_post_spike(&post, &mut [], SimTime(100));
            rule.on_pre_arrival(&mut edge, &post, SimTime(150));
            let expected = soft_weight(0.5, -0.1 * (-0.25_f32).exp() * depression, 0.2, 0.8);
            close(edge.weight().get(), expected);

            let mut rule = scoped.clone();
            let mut edge = synapse(10, 0.5);
            rule.on_pre_arrival(&mut edge, &post, SimTime(100));
            rule.on_post_spike(&post, std::slice::from_mut(&mut edge), SimTime(150));
            close(
                edge.weight().get(),
                soft_weight(0.5, 0.2 * (-0.5_f32).exp(), 0.2, 0.8),
            );
        }
    }

    #[test]
    fn delayed_motor_scaling_acts_on_weight_publication_and_keeps_eligibility() {
        use crate::{core::NeuronRole, learning::PlasticityScale};

        let native = PairStdp::new(&config())
            .with_three_factor(ThreeFactorConfig::default())
            .unwrap()
            .with_learning_signal_override(1.0)
            .unwrap();
        let scoped =
            native
                .clone()
                .with_contribution_filter(WeightContribution::PostsynapticRole {
                    role: NeuronRole::Motor,
                    scale: PlasticityScale::new(1.0, 0.25).unwrap(),
                });
        let post = neuron_with_role(2, Some(NeuronRole::Motor));
        let mut edge = synapse(10, 0.5);
        edge.learning_eligibility = -0.5;
        edge.learning_eligibility_updated_at = Some(SimTime(0));
        let before = native
            .delayed_update_diagnostics(&edge, &post, SimTime(1_000), true)
            .unwrap();
        let after = scoped
            .delayed_update_diagnostics(&edge, &post, SimTime(1_000), true)
            .unwrap();
        assert!(before.unrounded_delta < 0.0);
        assert_eq!(after.unrounded_delta, 0.25 * before.unrounded_delta);
        assert_eq!(after.unfiltered_delta, before.unfiltered_delta);
        assert_eq!(after.decayed_tag, before.decayed_tag);
    }

    #[test]
    fn metaplasticity_consolidates_repeated_proposals_and_reacts_locally_to_change() {
        use crate::{core::NeuronRole, learning::PlasticityScale};

        let setup = MetaplasticityConfig {
            role: NeuronRole::Motor,
            floor: PlasticityScale::new(0.25, 0.125).unwrap(),
            ceiling: PlasticityScale::new(1.0, 0.5).unwrap(),
            regional: PlasticityScale::new(0.5, 0.5).unwrap(),
            adaptation: 0.5,
            reference_step: 0.125,
            firing_tau_us: 1_000_000.0,
            firing_target_hz: 0.5,
        };
        let mut rule = PairStdp::new(&config()).with_metaplasticity(setup).unwrap();
        let post = neuron_with_role(2, Some(NeuronRole::Motor));
        let mut first = synapse(10, 0.5);
        let second = synapse(11, 0.5);
        rule.apply_weight_delta(&mut first, &post, SimTime(1), -0.03125);
        close(
            first.weight().get(),
            soft_weight(0.5, -0.03125 * 0.25, 0.2, 0.8),
        );
        for now in 2..18 {
            rule.apply_weight_delta(&mut first, &post, SimTime(now), -0.03125);
        }
        let settled = rule
            .metaplasticity_factors(first.id(), &post, SimTime(18))
            .unwrap();
        assert!(<[f32; 2]>::from(settled.synapse)[1] < 0.126);
        assert_eq!(<[f32; 2]>::from(settled.synapse)[0], 1.0);
        rule.apply_weight_delta(&mut first, &post, SimTime(18), -0.125);
        let changed = rule
            .metaplasticity_factors(first.id(), &post, SimTime(18))
            .unwrap();
        assert!(<[f32; 2]>::from(changed.synapse)[1] > 0.25);
        assert_eq!(
            rule.metaplasticity_factors(second.id(), &post, SimTime(18))
                .unwrap()
                .synapse,
            setup.ceiling
        );

        rule.on_post_spike(&post, &mut [], SimTime(20));
        rule.on_post_spike(&post, &mut [], SimTime(20));
        let active = rule
            .metaplasticity_factors(first.id(), &post, SimTime(20))
            .unwrap();
        assert_eq!(active.neuron, PlasticityScale::new(0.5, 0.5).unwrap());
        assert_eq!(
            active.effective(),
            active
                .synapse
                .compose(active.neuron)
                .compose(setup.regional)
        );
        assert_eq!(
            rule.metaplasticity_factors(second.id(), &post, SimTime(20))
                .unwrap()
                .neuron,
            active.neuron
        );

        rule.on_synapse_removed(first.id());
        assert_eq!(
            rule.metaplasticity_factors(first.id(), &post, SimTime(20))
                .unwrap()
                .synapse,
            setup.ceiling
        );
        rule.on_neuron_removed(post.id());
        assert_eq!(
            rule.metaplasticity_factors(second.id(), &post, SimTime(20))
                .unwrap()
                .neuron,
            PlasticityScale::new(1.0, 1.0).unwrap()
        );
        assert!(
            rule.with_three_factor(ThreeFactorConfig::default())
                .is_err()
        );
    }

    #[test]
    fn the_window_mask_is_continuous_across_its_boundaries() {
        let rule = PairStdp::new(&config());
        let window = 500u64;
        let taper_start = (window as f32 * (1.0 - WINDOW_TAPER_FRACTION)) as u64;

        // The mask is one in the interior and leaves it continuously.
        assert_eq!(rule.window_mask(0), 1.0);
        assert_eq!(rule.window_mask(taper_start), 1.0);
        let after_taper = rule.window_mask(taper_start + 1);
        assert!(after_taper < 1.0 && after_taper > 0.95);

        // It reaches zero at the window edge and stays zero beyond it.
        let before_edge = rule.window_mask(window - 1);
        assert!(before_edge < 0.01);
        assert_eq!(rule.window_mask(window), 0.0);
        assert_eq!(rule.window_mask(window + 100), 0.0);
    }

    #[test]
    fn pairs_outside_the_finite_window_do_not_learn() {
        let mut rule = PairStdp::new(&config());
        let post = neuron(2);
        let mut synapse = synapse(10, 0.5);

        rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
        rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(501));

        assert_eq!(synapse.weight(), weight(0.5));
    }

    #[test]
    fn isolated_coincidence_has_its_native_update() {
        let post = neuron(2);
        let mut baseline = PairStdp::new(&config());
        let mut corrected = baseline.clone();
        corrected.set_rate_correction(Some(1_000.0)).unwrap();
        let mut native_synapse = synapse(10, 0.5);
        let mut corrected_synapse = native_synapse.clone();
        for (rule, synapse) in [
            (&mut baseline, &mut native_synapse),
            (&mut corrected, &mut corrected_synapse),
        ] {
            let time = SimTime(10);
            rule.on_pre_arrival(synapse, &post, time);
            rule.on_post_spike(&post, std::slice::from_mut(synapse), time);
        }
        assert_eq!(native_synapse, corrected_synapse);
    }

    #[test]
    fn runtime_coincident_learning_and_rate_history_replay_exactly() {
        let setup = || {
            let mut network = Network::new();
            network.add_neuron(neuron(1)).unwrap();
            network.add_neuron(neuron(2)).unwrap();
            network.add_synapse(synapse(10, 0.5)).unwrap();
            let mut simulation = Simulation::new(
                network,
                PairStdp::new(&config()),
                RuntimeConfig::default(),
                1.0,
            )
            .unwrap();
            simulation
                .configure_pair_rate_correction(Some(1_000.0))
                .unwrap();
            simulation
                .schedule_external_input(SimTime(0), NeuronId(1), 1.0)
                .unwrap();
            simulation
                .schedule_external_input(SimTime(1), NeuronId(2), 0.6)
                .unwrap();
            simulation
                .schedule_external_input(SimTime(600), NeuronId(1), 1.0)
                .unwrap();
            simulation
        };
        let mut first = setup();
        let mut replay = setup();
        for simulation in [&mut first, &mut replay] {
            simulation.run().unwrap();
            let weight = simulation
                .network()
                .synapse(SynapseId(10))
                .unwrap()
                .weight();
            // The coincident pair adds a potentiating step, then the isolated
            // arrival adds the background correction from the old post spike.
            // The step is damped softly, so the weight stays below the bound.
            assert!(weight.get() > 0.6 && weight.get() < 0.71);
        }
        assert!(first.same_replay_state(&replay));
    }

    #[test]
    fn rate_correction_removes_background_even_outside_the_pair_window() {
        let post = neuron(2);
        let mut rule = PairStdp::new(&config());
        rule.set_rate_correction(Some(1_000.0)).unwrap();
        let mut pre_history = synapse(10, 0.5);
        let mut post_history = synapse(11, 0.5);
        rule.on_pre_arrival(&mut pre_history, &post, SimTime(0));
        rule.on_post_spike(&post, &mut [], SimTime(0));
        rule.on_post_spike(&post, &mut [], SimTime(0));

        // The duplicate post hook does not count another spike. Neither
        // event at 600 µs has a nearest partner within the pair window.
        let rate = (-0.6_f32).exp() / 1_000.0;
        let mean = |tau: f32| corrected_mean(rate, tau, 500.0);
        rule.on_pre_arrival(&mut post_history, &post, SimTime(600));
        rule.on_post_spike(&post, std::slice::from_mut(&mut pre_history), SimTime(600));
        close(
            post_history.weight().get(),
            soft_weight(0.5, 0.1 * mean(200.0), 0.2, 0.8),
        );
        close(
            pre_history.weight().get(),
            soft_weight(0.5, -0.2 * mean(100.0), 0.2, 0.8),
        );
    }

    #[test]
    fn the_rate_correction_integrates_the_masked_kernel_of_the_rule() {
        // The rule applies `M(t)·e^{-t/τ}` to a pair. The correction has to
        // average exactly this product; the closed form of the rule and the
        // numerical quadrature of the same integral must agree.
        for (rate, tau, window) in [
            (5.488_116e-4_f32, 200.0_f32, 500u64),
            (1.0e-3, 20_000.0, 100_000),
            (1.0e-5, 20_000.0, 100_000),
            (1.0e-2, 1_000.0, 10_000),
        ] {
            let closed = masked_kernel_expectation(f64::from(rate), f64::from(tau), window);
            let reference = f64::from(corrected_mean(rate, tau, window as f32));
            assert!(
                (closed - reference).abs() <= 1e-6 * (1.0 + closed.abs()),
                "{closed} != {reference}"
            );
        }
    }

    #[test]
    fn the_real_window_mask_mirrors_the_mask_the_rule_applies() {
        let rule = PairStdp::new(&config());
        let window = rule.stdp_window_us;
        for elapsed in [0, 1, 100, 468, 469, 470, 480, 495, 499, 500, 501] {
            let real = window_mask_real(window, elapsed as f64);
            let applied = f64::from(rule.window_mask(elapsed));
            assert!((real - applied).abs() <= 1e-6, "{real} != {applied}");
        }
    }

    #[test]
    fn the_conditional_expectation_would_over_correct_the_background() {
        // The rule charges the correction on every event, also on events whose
        // nearest partner lies outside the window. The former conditional
        // expectation therefore over-corrects and leaves a surplus depression.
        let rate = 5.488_116e-4_f64;
        let tau = 200.0_f64;
        let window = 500u64;
        let masked = masked_kernel_expectation(rate, tau, window);
        let partner_probability = -(-rate * window as f64).exp_m1();
        assert!(masked / partner_probability > masked);
        assert!(masked < 1.0);
    }

    #[test]
    fn same_time_arrival_excludes_only_its_own_impulse_from_the_estimate() {
        let post = neuron(2);
        let mut rule = PairStdp::new(&config());
        rule.set_rate_correction(Some(1_000.0)).unwrap();
        let mut synapse = synapse(10, 0.5);
        rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
        rule.on_pre_arrival(&mut synapse, &post, SimTime(100));
        rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(100));
        let rate = (-0.1_f32).exp() / 1_000.0;
        let mean = corrected_mean(rate, 100.0, 500.0);
        close(
            synapse.weight().get(),
            soft_weight(0.5, 0.2 * (1.0 - mean), 0.2, 0.8),
        );
    }

    #[test]
    fn changing_rate_correction_resets_only_the_slow_history() {
        let post = neuron(2);
        let mut rule = PairStdp::new(&config());
        assert_eq!(rule.rate_correction_tau_us(), None);
        rule.set_rate_correction(Some(1_000.0)).unwrap();
        assert_eq!(rule.rate_correction_tau_us(), Some(1_000.0));
        let mut synapse = synapse(10, 0.5);
        rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
        let previous = rule.clone();
        rule.set_rate_correction(Some(1_000.0)).unwrap();
        assert_eq!(rule, previous);
        for invalid in [0.0, -1.0, f32::INFINITY, f32::NAN] {
            assert_eq!(
                rule.set_rate_correction(Some(invalid)),
                Err(PairStdpError::InvalidTimeConstant)
            );
            assert_eq!(rule, previous);
        }
        rule.set_rate_correction(Some(2_000.0)).unwrap();
        rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(50));
        close(
            synapse.weight().get(),
            soft_weight(0.5, 0.2 * (-0.5_f32).exp(), 0.2, 0.8),
        );
        rule.clear_rule_state();
        let state = rule.rate_correction.as_ref().unwrap();
        assert!(state.pre.is_empty() && state.post.is_empty());
    }

    #[test]
    fn removals_clear_local_rate_history() {
        let post = neuron(2);
        let mut rule = PairStdp::new(&config());
        rule.set_rate_correction(Some(1_000.0)).unwrap();
        let mut synapse = synapse(10, 0.5);
        rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
        rule.on_post_spike(&post, &mut [], SimTime(0));
        rule.on_synapse_removed(synapse.id());
        assert!(rule.last_pre_spikes.is_empty());
        rule.on_neuron_removed(post.id());
        let state = rule.rate_correction.as_ref().unwrap();
        assert!(state.pre.is_empty() && state.post.is_empty());
    }

    #[test]
    fn weight_updates_approach_the_magnitude_bounds_without_leaving_them() {
        let mut strong_config = config();
        strong_config.a_plus = 10.0;
        strong_config.a_minus = 10.0;
        let post = neuron(2);

        let mut potentiated = synapse(10, 0.5);
        let mut ltp = PairStdp::new(&strong_config);
        ltp.on_pre_arrival(&mut potentiated, &post, SimTime(0));
        ltp.on_post_spike(&post, std::slice::from_mut(&mut potentiated), SimTime(1));
        assert!(potentiated.weight().get() > 0.5);
        assert!(potentiated.weight().get() <= strong_config.max_weight);

        let mut depressed = synapse(11, 0.5);
        let mut ltd = PairStdp::new(&strong_config);
        ltd.on_post_spike(&post, &mut [], SimTime(0));
        ltd.on_pre_arrival(&mut depressed, &post, SimTime(1));
        assert!(depressed.weight().get() < 0.5);
        assert!(depressed.weight().get() >= strong_config.min_weight);
    }

    #[test]
    fn fixed_and_disabled_synapses_remain_completely_unchanged() {
        let post = neuron(2);
        for (plastic, enabled) in [(false, true), (true, false)] {
            let mut rule = PairStdp::new(&config());
            let mut synapse = synapse(10, 0.5);
            synapse.set_plastic(plastic);
            synapse.set_enabled(enabled);

            rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
            rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(1));

            assert_eq!(synapse.weight(), weight(0.5));
            assert_eq!(synapse.pre_trace(), 0.0);
            assert_eq!(synapse.pre_trace_updated_at(), None);
        }
    }

    #[test]
    fn sparse_per_synapse_post_hooks_record_only_one_post_event() {
        let mut rule = PairStdp::new(&config());
        let post = neuron(2);
        let mut first = synapse(10, 0.5);
        let mut second = synapse(11, 0.5);
        rule.on_pre_arrival(&mut first, &post, SimTime(0));
        rule.on_pre_arrival(&mut second, &post, SimTime(0));

        rule.on_post_spike(&post, std::slice::from_mut(&mut first), SimTime(10));
        rule.on_post_spike(&post, std::slice::from_mut(&mut second), SimTime(10));

        close(first.weight().get(), second.weight().get());
        assert_eq!(
            rule.post_trace(post.id()).map(|trace| trace.value()),
            Some(1.0)
        );
    }

    #[test]
    fn disabled_rule_freezes_weights_and_traces() {
        let mut disabled = config();
        disabled.enabled = false;
        let mut rule = PairStdp::new(&disabled);
        let post = neuron(2);
        let mut synapse = synapse(10, 0.5);

        rule.on_pre_arrival(&mut synapse, &post, SimTime(0));
        rule.on_post_spike(&post, std::slice::from_mut(&mut synapse), SimTime(1));

        assert_eq!(synapse.weight(), weight(0.5));
        assert_eq!(synapse.pre_trace(), 0.0);
        assert_eq!(rule.post_trace(post.id()), None);
    }
}
