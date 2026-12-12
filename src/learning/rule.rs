//! Runtime-facing boundary for local plasticity.

use crate::core::{Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId};
use crate::primitives::Weight;

/// Read-only prediction of one delayed local update, before f32 rounding/bounds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DelayedLearningUpdate {
    pub apply_weight: bool,
    pub decayed_tag: f32,
    pub tag_integral_seconds: f64,
    pub unrounded_delta: f64,
    /// Native request before an optional contribution filter.
    pub unfiltered_delta: f64,
    /// Preview of the exact f32 value published by this integration.
    pub next_weight: Weight,
    /// Signed unpublished mass before and after this time integration.
    pub residual_before: f64,
    pub residual_after: f64,
    /// Signed mass rejected by weight bounds; never retained as hidden debt.
    pub clipped_delta: f64,
    /// Signed mass that did not reach the published weight: the rounding of the
    /// f32 publication and, without a carry, the damping of the soft landing.
    pub rounding_error: f64,
}

/// A local learning rule notified by the event runtime.
///
/// Implementations may inspect only the affected synapse, its postsynaptic
/// neuron, and incoming synapses of a neuron that just fired. The core does not
/// depend on this trait.
pub trait PlasticityRule {
    /// Effective learning-only signal. Overrides must not mutate cellular modulation.
    fn learning_signal(&self, post: &Neuron) -> f32 {
        post.modulation().learning_signal
    }

    /// Whether delayed local state needs advancement even without new pairs.
    /// Neutral rules retain the original event path and incur no graph scan.
    fn needs_time_updates(&self) -> bool {
        false
    }

    /// Optional exact specialization of `advance_time` at zero raw postsynaptic
    /// signal. Return the eligibility lifetime and safe weight interval only
    /// when the entire update is exponential tag decay and time anchoring.
    /// No carry publication, custom rule state change or other effects allowed.
    fn neutral_eligibility_decay(&self) -> Option<(f32, super::WeightBounds)> {
        None
    }

    /// Advances a synapse-local delayed learning state against its current
    /// postsynaptic receptor signal. Disabled weight learning still lets time
    /// pass, so a frozen interval is never learned retroactively on resume.
    fn advance_time(
        &mut self,
        _synapse: &mut Synapse,
        _post: &Neuron,
        _time: SimTime,
        _enabled: bool,
    ) {
    }

    /// Optional read-only local arithmetic for diagnostic observation.
    /// This must not advance traces or mutate the rule.
    fn delayed_update_diagnostics(
        &self,
        _synapse: &Synapse,
        _post: &Neuron,
        _time: SimTime,
        _enabled: bool,
    ) -> Option<DelayedLearningUpdate> {
        None
    }

    /// Whether this concrete local rule accepts one affected synapse.
    ///
    /// The runtime supplies presynaptic polarity but owns no learning policy.
    /// Pair-STDP uses this to admit only plastic internal excitation; a future
    /// inhibitory rule can choose a different local eligibility predicate.
    fn accepts(&self, synapse: &Synapse, presynaptic_polarity: Polarity) -> bool;

    /// Handles delivery of one presynaptic spike at a synapse.
    fn on_pre_arrival(&mut self, synapse: &mut Synapse, post: &Neuron, time: SimTime);

    /// Handles a postsynaptic spike for the neuron's incoming synapses.
    fn on_post_spike(&mut self, neuron: &Neuron, incoming: &mut [Synapse], time: SimTime);

    /// Drops incomplete observations before entering a weight-learning pause.
    fn on_learning_disabled(&mut self) {}

    /// Drops local state after the runtime commits removal of a synapse.
    fn on_synapse_removed(&mut self, _synapse_id: SynapseId) {}

    /// Registers an afferent formed at a configured local observation site.
    #[cfg(feature = "development")]
    fn on_confirmed_afferent_formed(&mut self, _synapse: &Synapse) {}

    /// Marks a pending arrival whose alternative targets disagree at window close.
    #[cfg(feature = "development")]
    fn on_confirmed_afferent_ambiguity(&mut self, _synapse_id: SynapseId, _arrival: SimTime) {}

    /// Drops local state after the runtime commits removal of an isolated neuron.
    fn on_neuron_removed(&mut self, _neuron_id: NeuronId) {}
}

/// A rule that deliberately leaves all local state unchanged.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPlasticity;

impl PlasticityRule for NoPlasticity {
    fn accepts(&self, _synapse: &Synapse, _presynaptic_polarity: Polarity) -> bool {
        false
    }

    fn on_pre_arrival(&mut self, _synapse: &mut Synapse, _post: &Neuron, _time: SimTime) {}

    fn on_post_spike(&mut self, _neuron: &Neuron, _incoming: &mut [Synapse], _time: SimTime) {}
}
