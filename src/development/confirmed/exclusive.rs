use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet, btree_map::Entry},
    num::NonZeroUsize,
};

use crate::{
    core::{Network, NeuronId, SimTime, Synapse, SynapseId},
    runtime::SimulationError,
};

use super::{ConfirmedChanges, ConfirmedRouteMode, Site, new_candidate};

type RouteKey = (NeuronId, u64);
type Slot = (NeuronId, u64);
type LocalObservations = BTreeMap<RouteKey, BTreeSet<SynapseId>>;

struct Requests {
    observation: SynapseId,
    routes: Vec<RouteKey>,
    occupied: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Challenge {
    target: NeuronId,
    count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Owner {
    synapse: SynapseId,
    target: NeuronId,
    domain: usize,
    challenge: Option<Challenge>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct ExclusiveRoutes {
    threshold: NonZeroUsize,
    mode: ConfirmedRouteMode,
    hold_ambiguous_weights: bool,
    waiting: BTreeMap<SimTime, BTreeMap<usize, LocalObservations>>,
    ready: BTreeMap<usize, BTreeMap<RouteKey, SynapseId>>,
    owners: BTreeMap<RouteKey, Owner>,
    keys_by_synapse: BTreeMap<SynapseId, RouteKey>,
}

impl ExclusiveRoutes {
    pub(super) fn new(threshold: NonZeroUsize, mode: ConfirmedRouteMode) -> Self {
        Self {
            threshold,
            mode,
            hold_ambiguous_weights: false,
            waiting: BTreeMap::new(),
            ready: BTreeMap::new(),
            owners: BTreeMap::new(),
            keys_by_synapse: BTreeMap::new(),
        }
    }

    pub(super) fn hold_ambiguous_weights(&mut self) {
        self.hold_ambiguous_weights = true;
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
            if let Some(owner) = self.owners.remove(&key) {
                self.forget_move(owner.domain, key);
            }
        }
    }

    fn forget_move(&mut self, domain: usize, key: RouteKey) {
        if let Entry::Occupied(mut entry) = self.ready.entry(domain) {
            entry.get_mut().remove(&key);
            if entry.get().is_empty() {
                entry.remove();
            }
        }
    }

    pub(super) fn forget_observation(&mut self, observation: SynapseId, domain: usize) {
        if let Entry::Occupied(mut entry) = self.ready.entry(domain) {
            entry
                .get_mut()
                .retain(|_, candidate| *candidate != observation);
            if entry.get().is_empty() {
                entry.remove();
            }
        }
    }

    pub(super) fn forget_source(&mut self, neuron: NeuronId, domain: usize) {
        for waiting in self.waiting.values_mut() {
            if let Some(observations) = waiting.get_mut(&domain) {
                observations.retain(|(source, _), _| *source != neuron);
            }
        }
    }

    fn local_window(
        &mut self,
        time: SimTime,
        closes: SimTime,
        domain: usize,
        boundaries: &mut Vec<SimTime>,
    ) -> &mut LocalObservations {
        let waiting = match self.waiting.entry(closes) {
            Entry::Occupied(entry) => entry.into_mut(),
            Entry::Vacant(entry) => {
                if closes > time {
                    boundaries.push(closes);
                }
                entry.insert(BTreeMap::new())
            }
        };
        waiting.entry(domain).or_default()
    }

    pub(super) fn observe(
        &mut self,
        observed: SimTime,
        closes: SimTime,
        key: RouteKey,
        observation: (usize, SynapseId),
        boundaries: &mut Vec<SimTime>,
    ) {
        let (domain, id) = observation;
        self.local_window(observed, closes, domain, boundaries)
            .entry(key)
            .or_default()
            .insert(id);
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
        let rank_by_evidence = self.mode == ConfirmedRouteMode::RankedExchange;
        let exchanges = self.mode != ConfirmedRouteMode::Exclusive;
        let mut proposals = BTreeMap::<Slot, Requests>::new();
        let mut open_destinations = BTreeSet::new();
        for (domain, observations) in waiting {
            let mut ready = self.ready.remove(&domain).unwrap_or_default();
            for (key, observations) in observations {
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
                if self.hold_ambiguous_weights
                    && targets.len() > 1
                    && let Some(owner) = self.owners.get(&key)
                    && !targets.contains_key(&owner.target)
                {
                    // This window was created from arrival plus window minus one.
                    let arrival = SimTime(time.0 - (window - 1));
                    changes.ambiguous_arrivals.push((owner.synapse, arrival));
                }
                let destination = self.destination(key, &targets);
                if exchanges && self.owners.contains_key(&key) {
                    ready.remove(&key);
                    if let Some((_, observation)) = destination {
                        ready.insert(key, observation);
                    }
                } else if let Some((target, observation)) = destination {
                    request(&mut proposals, key, target, observation);
                }
            }
            for (&key, &observation) in &ready {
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
                    self.local_window(time, closes, domain, &mut changes.boundaries);
                    if rank_by_evidence {
                        open_destinations.insert((site.target, key.1));
                    }
                    continue;
                }
                request(&mut proposals, key, site.target, observation);
            }
            if !ready.is_empty() {
                self.ready.insert(domain, ready);
            }
        }
        if !open_destinations.is_empty() {
            proposals.retain(|slot, _| !open_destinations.contains(slot));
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
        if exchanges {
            discard_overbooked(
                &mut proposals,
                network,
                &self.owners,
                capacity,
                rank_by_evidence,
            );
        } else {
            proposals.retain(|_, requests| {
                requests.routes.len() <= capacity.saturating_sub(requests.occupied)
            });
        }
        for ((target, delay), requests) in proposals {
            let domain = sites[&requests.observation].domain;
            for key in requests.routes {
                let new = new_candidate(network, next, key.0, target, delay)?;
                if let Some(previous) = self.owners.insert(
                    key,
                    Owner {
                        synapse: new.id(),
                        target,
                        domain,
                        challenge: None,
                    },
                ) {
                    self.keys_by_synapse.remove(&previous.synapse);
                    changes.removals.push(previous.synapse);
                }
                self.forget_move(domain, key);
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

fn ranked_admission_limit(
    routes: &mut [RouteKey],
    free: usize,
    owners: &BTreeMap<RouteKey, Owner>,
) -> usize {
    if free == 0 {
        return 0;
    }
    let evidence = |key: &RouteKey| {
        owners
            .get(key)
            .and_then(|owner| owner.challenge)
            .map_or(1, |challenge| challenge.count)
    };
    routes.sort_by_cached_key(|key| Reverse(evidence(key)));
    let cutoff = evidence(&routes[free]);
    routes[..free].partition_point(|key| evidence(key) > cutoff)
}

// Revoke tentative releases promptly whenever a proposed move no longer fits.
// A shared release may support either cycle on its own without supporting their union.
fn discard_overbooked(
    proposals: &mut BTreeMap<Slot, Requests>,
    network: &Network,
    owners: &BTreeMap<RouteKey, Owner>,
    capacity: usize,
    rank_by_evidence: bool,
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
    let remaining_capacity = |requests: &Requests, departing: usize| {
        capacity.saturating_sub(requests.occupied.saturating_sub(departing))
    };
    let overbooked = |requests: &Requests, departing: usize| {
        requests.routes.len() > remaining_capacity(requests, departing)
    };
    let mut rejected = proposals
        .iter()
        .filter_map(|(&slot, requests)| {
            overbooked(requests, releases.get(&slot).copied().unwrap_or(0)).then_some(slot)
        })
        .collect::<BTreeSet<_>>();
    while let Some(slot) = rejected.pop_first() {
        let Some(requests) = proposals.get_mut(&slot) else {
            continue;
        };
        let free = remaining_capacity(requests, releases.get(&slot).copied().unwrap_or(0));
        if requests.routes.len() <= free {
            continue;
        }
        let admitted = if rank_by_evidence {
            ranked_admission_limit(&mut requests.routes, free, owners)
        } else {
            0
        };
        let denied = if admitted == 0 {
            proposals.remove(&slot).expect("processed requests").routes
        } else {
            requests.routes.split_off(admitted)
        };
        for key in denied {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranking_admits_only_complete_evidence_groups() {
        let routes = [
            (NeuronId(0), 50),
            (NeuronId(1), 50),
            (NeuronId(2), 50),
            (NeuronId(3), 50),
        ];
        let owners = routes
            .into_iter()
            .zip([4, 2, 6, 4])
            .map(|(key, count)| {
                let owner = Owner {
                    synapse: SynapseId(key.0.0),
                    target: NeuronId(4),
                    domain: 0,
                    challenge: Some(Challenge {
                        target: NeuronId(5),
                        count,
                    }),
                };
                (key, owner)
            })
            .collect();
        for (free, admitted) in [(0, 0), (1, 1), (2, 1), (3, 3)] {
            let mut candidates = routes;
            assert_eq!(
                ranked_admission_limit(&mut candidates, free, &owners),
                admitted
            );
            if admitted > 0 {
                assert_eq!(candidates[0], routes[2]);
            }
        }
    }
}
