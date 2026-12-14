//! Native pair learning with a persistent rule at each postsynaptic cell.
use super::{PairStdp, PlasticityRule};
use crate::core::{Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId};
use std::collections::BTreeMap;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct SpatialPlasticity {
    rules: BTreeMap<NeuronId, PairStdp>,
    // Only edges that have used a pre-arrival trace need removal notification.
    owners: BTreeMap<SynapseId, NeuronId>,
}

impl SpatialPlasticity {
    pub(crate) fn register(&mut self, rules: impl IntoIterator<Item = (NeuronId, PairStdp)>) {
        self.rules.extend(rules);
    }

    pub fn rule_for(&self, post: NeuronId) -> Option<&PairStdp> {
        self.rules.get(&post)
    }

    #[cfg(feature = "development")]
    pub(crate) fn rule_for_mut(&mut self, post: NeuronId) -> Option<&mut PairStdp> {
        self.rules.get_mut(&post)
    }
}

impl PlasticityRule for SpatialPlasticity {
    fn accepts(&self, synapse: &Synapse, polarity: Polarity) -> bool {
        self.rule_for(synapse.post())
            .is_some_and(|rule| rule.accepts(synapse, polarity))
    }

    fn on_pre_arrival(&mut self, edge: &mut Synapse, post: &Neuron, time: SimTime) {
        if let Some(rule) = self.rules.get_mut(&post.id()) {
            self.owners.insert(edge.id(), post.id());
            rule.on_pre_arrival(edge, post, time);
        }
    }

    fn on_post_spike(&mut self, post: &Neuron, incoming: &mut [Synapse], time: SimTime) {
        if let Some(rule) = self.rules.get_mut(&post.id()) {
            rule.on_post_spike(post, incoming, time);
        }
    }

    fn on_synapse_removed(&mut self, id: SynapseId) {
        if let Some(post) = self.owners.remove(&id)
            && let Some(rule) = self.rules.get_mut(&post)
        {
            rule.on_synapse_removed(id);
        }
    }
}
