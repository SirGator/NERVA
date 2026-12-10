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
type Slot = (NeuronId, u64);
type LocalObservations = BTreeMap<RouteKey, BTreeSet<SynapseId>>;

struct Requests {
    observation: SynapseId,
    routes: Vec<RouteKey>,
    occupied: usize,
}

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
    exchanges: bool,
    waiting: BTreeMap<SimTime, LocalObservations>,
    ready: BTreeMap<RouteKey, SynapseId>,
    owners: BTreeMap<RouteKey, Owner>,
    keys_by_synapse: BTreeMap<SynapseId, RouteKey>,
}

impl ExclusiveRoutes {
    pub(super) fn new(threshold: NonZeroUsize, exchanges: bool) -> Self {
        Self {
            threshold,
            exchanges,
            waiting: BTreeMap::new(),
            ready: BTreeMap::new(),
            owners: BTreeMap::new(),
            keys_by_synapse: BTreeMap::new(),
        }
    }

    pub(super) fn clear_evidence(&mut self) {
        self.waiting.clear();
        self.ready.clear();
        for owner in self.owners.values_mut() {
            owner.challenge = None;
        }
    }

    pub(super) fn forget_synapse(&mut self, synapse: SynapseId) {
        if let Some(key) = self.keys_by_synapse.remove(&synapse) {
            self.owners.remove(&key);
            self.ready.remove(&key);
        }
    }

    pub(super) fn forget_observation(&mut self, observation: SynapseId) {
        self.ready.retain(|_, candidate| *candidate != observation);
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
        window: u64,
        next: &mut u64,
        changes: &mut ConfirmedChanges,
    ) -> Result<(), SimulationError> {
        let Some(waiting) = self.waiting.remove(&time) else {
            return Ok(());
        };
        let mut proposals = BTreeMap::<Slot, Requests>::new();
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
            let destination = self.destination(key, &targets);
            if self.exchanges && self.owners.contains_key(&key) {
                self.ready.remove(&key);
                if let Some((_, observation)) = destination {
                    self.ready.insert(key, observation);
                }
            } else if let Some((target, observation)) = destination {
                request(&mut proposals, key, target, observation);
            }
        }
        if self.exchanges {
            for (&key, &observation) in &self.ready {
                let Some(site) = sites.get(&observation) else {
                    continue;
                };
                let Some(edge) = network.synapse(observation) else {
                    continue;
                };
                if !edge.is_enabled() {
                    continue;
                }
                if let Some(closes) = newer_window_end(network, key, time, window) {
                    // A silent window may have no observation to schedule its close.
                    if let Entry::Vacant(entry) = self.waiting.entry(closes) {
                        entry.insert(BTreeMap::new());
                        changes.boundaries.push(closes);
                    }
                    continue;
                }
                request(&mut proposals, key, site.target, observation);
            }
        }
        for (&(target, delay), requests) in &mut proposals {
            let existing = network
                .incoming_synapse_ids(target)
                .iter()
                .copied()
                .filter(|&id| id != requests.observation)
                .filter_map(|id| network.synapse(id))
                .filter(|edge| edge.delay_us() == delay)
                .map(Synapse::pre)
                .collect::<BTreeSet<_>>();
            requests
                .routes
                .retain(|(source, _)| !existing.contains(source));
            requests.occupied = existing.len();
        }
        if self.exchanges {
            discard_overbooked(&mut proposals, network, &self.owners, capacity);
        } else {
            proposals.retain(|_, requests| {
                requests.routes.len() <= capacity.saturating_sub(requests.occupied)
            });
        }
        for ((target, delay), requests) in proposals {
            for key in requests.routes {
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
                self.ready.remove(&key);
                self.keys_by_synapse.insert(new.id(), key);
                changes.additions.push(new);
            }
        }
        Ok(())
    }
}

fn request(
    proposals: &mut BTreeMap<Slot, Requests>,
    key: RouteKey,
    target: NeuronId,
    observation: SynapseId,
) {
    proposals
        .entry((target, key.1))
        .or_insert_with(|| Requests {
            observation,
            routes: Vec::new(),
            occupied: 0,
        })
        .routes
        .push(key);
}

fn newer_window_end(
    network: &Network,
    key: RouteKey,
    time: SimTime,
    window: u64,
) -> Option<SimTime> {
    let emitted = network.neuron(key.0)?.last_spike()?;
    let closes = emitted
        .saturating_add_us(key.1)
        .saturating_add_us(window - 1);
    (closes > time).then_some(closes)
}

fn discard_overbooked(
    proposals: &mut BTreeMap<Slot, Requests>,
    network: &Network,
    owners: &BTreeMap<RouteKey, Owner>,
    capacity: usize,
) {
    let mut releases = BTreeMap::new();
    let mut released_by = BTreeMap::new();
    for requests in proposals.values() {
        for &key in &requests.routes {
            let Some(owner) = owners.get(&key) else {
                continue;
            };
            let slot = (owner.target, key.1);
            let Some(source_slot) = proposals.get(&slot) else {
                continue;
            };
            let parallel = network
                .incoming_synapse_ids(owner.target)
                .iter()
                .copied()
                .filter(|&id| id != owner.synapse && id != source_slot.observation)
                .filter_map(|id| network.synapse(id))
                .any(|edge| edge.pre() == key.0 && edge.delay_us() == key.1);
            if !parallel {
                released_by.insert(key, slot);
                *releases.entry(slot).or_insert(0_usize) += 1;
            }
        }
    }
    let overbooked = |requests: &Requests, departing: usize| {
        requests.routes.len() > capacity.saturating_sub(requests.occupied.saturating_sub(departing))
    };
    let mut rejected = proposals
        .iter()
        .filter_map(|(&slot, requests)| {
            overbooked(requests, releases.get(&slot).copied().unwrap_or(0)).then_some(slot)
        })
        .collect::<BTreeSet<_>>();
    while let Some(slot) = rejected.pop_first() {
        let Some(requests) = proposals.remove(&slot) else {
            continue;
        };
        for key in requests.routes {
            if let Some(from) = released_by.get(&key)
                && let Some(source_slot) = proposals.get(from)
            {
                let departing = releases.get_mut(from).expect("planned release");
                *departing -= 1;
                if overbooked(source_slot, *departing) {
                    rejected.insert(*from);
                }
            }
        }
    }
}
