use std::{
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    num::NonZeroUsize,
};

use crate::{
    core::{Network, NeuronId, SimTime, Synapse, SynapseId},
    runtime::SimulationError,
};

use super::{ConfirmedChanges, Site, new_candidate};

type RouteKey = (NeuronId, u64);
type LocalObservations = BTreeMap<RouteKey, BTreeSet<SynapseId>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Challenge {
    target: NeuronId,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Owner {
    synapse: SynapseId,
    target: NeuronId,
    challenge: Option<Challenge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct ExclusiveRoutes {
    threshold: NonZeroUsize,
    waiting: BTreeMap<SimTime, LocalObservations>,
    owners: BTreeMap<RouteKey, Owner>,
    keys_by_synapse: BTreeMap<SynapseId, RouteKey>,
}

impl ExclusiveRoutes {
    pub(super) fn new(threshold: NonZeroUsize) -> Self {
        Self {
            threshold,
            waiting: BTreeMap::new(),
            owners: BTreeMap::new(),
            keys_by_synapse: BTreeMap::new(),
        }
    }

    pub(super) fn clear_evidence(&mut self) {
        self.waiting.clear();
        for owner in self.owners.values_mut() {
            owner.challenge = None;
        }
    }

    pub(super) fn forget_synapse(&mut self, synapse: SynapseId) {
        if let Some(key) = self.keys_by_synapse.remove(&synapse) {
            self.owners.remove(&key);
        }
    }

    pub(super) fn forget_source(&mut self, neuron: NeuronId) {
        for observations in self.waiting.values_mut() {
            observations.retain(|(source, _), _| *source != neuron);
        }
    }

    pub(super) fn observe(
        &mut self,
        observed: SimTime,
        closes: SimTime,
        key: RouteKey,
        observation: SynapseId,
        boundaries: &mut Vec<SimTime>,
    ) {
        let waiting = match self.waiting.entry(closes) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                if closes > observed {
                    boundaries.push(closes);
                }
                entry.insert(BTreeMap::new())
            }
        };
        waiting.entry(key).or_default().insert(observation);
    }

    fn destination(
        &mut self,
        key: RouteKey,
        observations: &BTreeMap<NeuronId, SynapseId>,
    ) -> Option<(NeuronId, SynapseId)> {
        let proposed = observations
            .first_key_value()
            .filter(|_| observations.len() == 1)
            .map(|(&target, &id)| (target, id));
        let Some(owner) = self.owners.get_mut(&key) else {
            return proposed;
        };
        let Some((target, id)) = proposed.filter(|(target, _)| *target != owner.target) else {
            // The incumbent was seen, or several targets make the window ambiguous.
            owner.challenge = None;
            return None;
        };
        let count = owner
            .challenge
            .filter(|challenge| challenge.target == target)
            .map_or(1, |challenge| challenge.count.saturating_add(1));
        owner.challenge = Some(Challenge { target, count });
        (count >= self.threshold.get()).then_some((target, id))
    }

    pub(super) fn close(
        &mut self,
        time: SimTime,
        sites: &BTreeMap<SynapseId, Site>,
        network: &Network,
        capacity: usize,
        next: &mut u64,
        changes: &mut ConfirmedChanges,
    ) -> Result<(), SimulationError> {
        let Some(waiting) = self.waiting.remove(&time) else {
            return Ok(());
        };
        let mut proposals = BTreeMap::<(NeuronId, u64), (SynapseId, Vec<RouteKey>)>::new();
        for (key, observations) in waiting {
            let targets = observations
                .into_iter()
                .filter_map(|id| {
                    let site = sites.get(&id)?;
                    network.synapse(id).filter(|edge| edge.is_enabled())?;
                    Some((site.target, id))
                })
                .collect::<BTreeMap<_, _>>();
            if targets.is_empty() {
                continue;
            }
            if let Some((target, observation)) = self.destination(key, &targets) {
                proposals
                    .entry((target, key.1))
                    .or_insert_with(|| (observation, Vec::new()))
                    .1
                    .push(key);
            }
        }
        for ((target, delay), (observation, mut keys)) in proposals {
            let existing = network
                .incoming_synapse_ids(target)
                .iter()
                .copied()
                .filter(|&id| id != observation)
                .filter_map(|id| network.synapse(id))
                .filter(|edge| edge.delay_us() == delay)
                .map(Synapse::pre)
                .collect::<BTreeSet<_>>();
            keys.retain(|(source, _)| !existing.contains(source));
            if keys.len() > capacity.saturating_sub(existing.len()) {
                // Capacity conflicts in one closed batch have no arbitrary winner.
                continue;
            }
            for key in keys {
                let new = new_candidate(network, next, key.0, target, delay)?;
                if let Some(previous) = self.owners.insert(
                    key,
                    Owner {
                        synapse: new.id(),
                        target,
                        challenge: None,
                    },
                ) {
                    self.keys_by_synapse.remove(&previous.synapse);
                    changes.removals.push(previous.synapse);
                }
                self.keys_by_synapse.insert(new.id(), key);
                changes.additions.push(new);
            }
        }
        Ok(())
    }
}
