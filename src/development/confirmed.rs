//! Sparse formation from locally confirmed, delay-aligned source activity.

mod exclusive;

use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
    ops::RangeInclusive,
};

use crate::{
    core::{
        EventKind, Network, NetworkError, NeuronId, Polarity, SimTime, Spike, Synapse, SynapseId,
    },
    learning::ArrivalConfirmationSite,
    primitives::Weight,
    runtime::{ScheduledEvent, SimulationError},
};
use exclusive::ExclusiveRoutes;

/// A group of excitatory cells and the afferents that carry observations to
/// their associated prediction cells. Groups have disjoint source sets.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConfirmedGrowthDomain {
    /// Cells whose recent spike times this group can observe.
    pub sources: Vec<NeuronId>,
    /// One established observation afferent per prediction cell.
    pub observations: Vec<SynapseId>,
}

/// Bounded formation of prediction afferents on local observations.
#[derive(Clone, Debug, PartialEq)]
pub struct ConfirmedGrowthConfig {
    /// Anatomically available conduction delays for all cells in the group.
    pub delays_us: Vec<u64>,
    /// A delayed input must precede the observation by less than this window.
    pub window_us: u64,
    /// Maximum candidate afferents of each delay to any one target.
    pub candidates_per_delay: usize,
    /// Weight gain from one confirmed candidate.
    pub potentiation: f32,
    /// Weight loss from one expired and unconfirmed candidate.
    pub depression: f32,
    /// Each target looks only at history in its configured group.
    pub domains: Vec<ConfirmedGrowthDomain>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Site {
    domain: usize,
    target: NeuronId,
}

type History = BTreeSet<(SimTime, NeuronId)>;

fn confirmation_range(
    time: SimTime,
    delay: u64,
    window: u64,
) -> Option<RangeInclusive<(SimTime, NeuronId)>> {
    let end = time.0.checked_sub(delay)?.checked_sub(1)?;
    let begin = end.saturating_sub(window - 2);
    Some((SimTime(begin), NeuronId(0))..=(SimTime(end), NeuronId(u64::MAX)))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Challenge {
    source: NeuronId,
    count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Replacement {
    observations: NonZeroUsize,
    managed: BTreeMap<SynapseId, Option<Challenge>>,
}

impl Replacement {
    fn select<'a>(
        &mut self,
        existing: impl Iterator<Item = &'a Synapse>,
        selected: &BTreeSet<NeuronId>,
        sources: impl Iterator<Item = NeuronId>,
    ) -> Option<(SynapseId, NeuronId)> {
        let sources = sources.collect::<Vec<_>>();
        let challenger = sources
            .iter()
            .copied()
            .find(|source| !selected.contains(source));
        let mut ready = None;
        for edge in existing {
            let Some(challenge) = self.managed.get_mut(&edge.id()) else {
                continue;
            };
            *challenge = challenger
                .filter(|_| !sources.contains(&edge.pre()))
                .map(|source| {
                    let count = challenge
                        .filter(|old| old.source == source)
                        .map_or(1, |old| old.count.saturating_add(1));
                    Challenge { source, count }
                });
            if let Some(challenge) = challenge
                && challenge.count >= self.observations.get()
                && ready.is_none()
            {
                ready = Some((edge.id(), challenge.source));
            }
        }
        ready
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) enum ConfirmedRouteMode {
    Exclusive,
    Exchange,
    RankedExchange,
}

#[derive(Default)]
pub(crate) struct ConfirmedChanges {
    pub(crate) additions: Vec<Synapse>,
    pub(crate) removals: Vec<SynapseId>,
    pub(crate) ambiguous_arrivals: Vec<(SynapseId, SimTime)>,
    pub(crate) boundaries: Vec<SimTime>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct ConfirmedGrowth {
    delays: Vec<u64>,
    window: u64,
    max_age: u64,
    limit: usize,
    domains_by_source: BTreeMap<NeuronId, usize>,
    sites_by_observation: BTreeMap<SynapseId, Site>,
    history: Vec<History>,
    next_id: u64,
    replacement: Option<Replacement>,
    exclusive: Option<ExclusiveRoutes>,
}

impl ConfirmedGrowth {
    pub(crate) fn new(
        config: &ConfirmedGrowthConfig,
        network: &Network,
    ) -> Result<Self, SimulationError> {
        let invalid = SimulationError::ConfirmedGrowth;
        let delays = config.delays_us.iter().copied().collect::<BTreeSet<_>>();
        let max_age = delays
            .last()
            .and_then(|delay| delay.checked_add(config.window_us))
            .ok_or(invalid(
                "delays must be nonempty and fit the history window",
            ))?;
        if delays.contains(&0)
            || delays.len() != config.delays_us.len()
            || config.window_us < 2
            || config.candidates_per_delay == 0
            || config.domains.is_empty()
        {
            return Err(invalid(
                "distinct positive delays, a finite window, and a positive budget are required",
            ));
        }

        let mut sources = BTreeMap::new();
        for (domain, group) in config.domains.iter().enumerate() {
            if group.sources.is_empty() || group.observations.is_empty() {
                return Err(invalid(
                    "a domain needs excitatory sources and observations",
                ));
            }
            for &source in &group.sources {
                if network
                    .neuron(source)
                    .is_none_or(|cell| cell.polarity() != Polarity::Excitatory)
                    || sources.insert(source, domain).is_some()
                {
                    return Err(invalid(
                        "each source must be excitatory and belong to one domain",
                    ));
                }
            }
        }

        let mut sites = BTreeMap::new();
        let mut targets = BTreeSet::new();
        for (domain, group) in config.domains.iter().enumerate() {
            for &id in &group.observations {
                let edge = network
                    .synapse(id)
                    .ok_or(invalid("unknown observation afferent"))?;
                let target = edge.post();
                if sources.get(&edge.pre()) != Some(&domain)
                    || sources.contains_key(&target)
                    || !edge.is_enabled()
                    || edge.is_plastic()
                    || edge.weight() == Weight::ZERO
                    || !targets.insert(target)
                {
                    return Err(invalid(
                        "each target needs one fixed positive observation from its domain",
                    ));
                }
                sites.insert(id, Site { domain, target });
            }
        }

        Ok(Self {
            delays: delays.into_iter().collect(),
            window: config.window_us,
            max_age,
            limit: config.candidates_per_delay,
            domains_by_source: sources,
            sites_by_observation: sites,
            history: vec![BTreeSet::new(); config.domains.len()],
            next_id: 0,
            replacement: None,
            exclusive: None,
        })
    }

    pub(crate) fn enable_replacement(
        &mut self,
        observations: NonZeroUsize,
    ) -> Result<(), SimulationError> {
        if self.exclusive.is_some() {
            return Err(SimulationError::ConfirmedGrowth(
                "target-slot replacement and exclusive source routes are alternative policies",
            ));
        }
        self.replacement = Some(Replacement {
            observations,
            managed: BTreeMap::new(),
        });
        Ok(())
    }

    pub(crate) fn enable_exclusive_routes(
        &mut self,
        observations: NonZeroUsize,
        mode: ConfirmedRouteMode,
    ) -> Result<(), SimulationError> {
        if self.replacement.is_some() || self.exclusive.is_some() {
            return Err(SimulationError::ConfirmedGrowth(
                "exclusive source routes must be configured once without target-slot replacement",
            ));
        }
        self.exclusive = Some(ExclusiveRoutes::new(observations, mode));
        Ok(())
    }

    pub(crate) fn hold_ambiguous_weights(&mut self) -> Result<(), SimulationError> {
        self.exclusive
            .as_mut()
            .ok_or(SimulationError::ConfirmedGrowth(
                "install exclusive routes before protecting ambiguous arrivals",
            ))?
            .hold_ambiguous_weights();
        Ok(())
    }

    pub(crate) fn confirmation_sites(&self) -> impl Iterator<Item = ArrivalConfirmationSite> + '_ {
        self.sites_by_observation
            .iter()
            .map(|(&observation, site)| ArrivalConfirmationSite {
                target: site.target,
                observation,
                candidates: Vec::new(),
            })
    }

    pub(crate) fn clear_history(&mut self) {
        for history in &mut self.history {
            history.clear();
        }
        if let Some(replacement) = &mut self.replacement {
            for challenge in replacement.managed.values_mut() {
                *challenge = None;
            }
        }
        if let Some(exclusive) = &mut self.exclusive {
            exclusive.clear_evidence();
        }
    }

    pub(crate) fn forget_neuron(&mut self, neuron: NeuronId) {
        if let Some(domain) = self.domains_by_source.remove(&neuron) {
            self.history[domain].retain(|&(_, source)| source != neuron);
            if let Some(exclusive) = &mut self.exclusive {
                exclusive.forget_source(neuron, domain);
            }
        }
    }

    pub(crate) fn forget_synapse(&mut self, id: SynapseId) {
        let observation = self.sites_by_observation.remove(&id);
        if let Some(replacement) = &mut self.replacement {
            replacement.managed.remove(&id);
        }
        if let Some(exclusive) = &mut self.exclusive {
            if let Some(site) = observation {
                exclusive.forget_observation(id, site.domain);
            }
            exclusive.forget_synapse(id);
        }
    }

    fn expire(history: &mut History, now: SimTime, max_age: u64) {
        let oldest = SimTime(now.0.saturating_sub(max_age));
        while history.first().is_some_and(|&(time, _)| time < oldest) {
            history.pop_first();
        }
    }

    pub(crate) fn record_spikes(&mut self, now: SimTime, spikes: &[Spike]) {
        for spike in spikes {
            if let Some(&domain) = self.domains_by_source.get(&spike.neuron_id) {
                let history = &mut self.history[domain];
                Self::expire(history, now, self.max_age);
                history.insert((now, spike.neuron_id));
            }
        }
    }

    /// Plan changes against the same batch input state. Reserve every
    /// identity and endpoint before publishing the plan.
    pub(crate) fn form(
        &mut self,
        network: &Network,
        time: SimTime,
        events: &[ScheduledEvent<EventKind>],
    ) -> Result<ConfirmedChanges, SimulationError> {
        let observations = events
            .iter()
            .filter_map(|event| match event.payload {
                EventKind::SynapticArrival { synapse_id, .. }
                    if self.sites_by_observation.contains_key(&synapse_id)
                        && network.synapse(synapse_id).is_some_and(Synapse::is_enabled) =>
                {
                    Some(synapse_id)
                }
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        let mut next_id = self.next_id;
        let mut changes = ConfirmedChanges::default();
        if let Some(exclusive) = &mut self.exclusive {
            for observation in observations {
                let site = self.sites_by_observation[&observation];
                let history = &mut self.history[site.domain];
                Self::expire(history, time, self.max_age);
                for &delay in &self.delays {
                    let Some(range) = confirmation_range(time, delay, self.window) else {
                        continue;
                    };
                    let mut seen = BTreeSet::new();
                    for &(emitted, source) in history.range(range).rev() {
                        if !seen.insert(source) {
                            continue;
                        }
                        let closes = emitted
                            .checked_add_us(delay)
                            .and_then(|arrival| arrival.checked_add_us(self.window - 1))
                            .ok_or(SimulationError::ConfirmedGrowth(
                                "confirmation window time overflow",
                            ))?;
                        exclusive.observe(
                            time,
                            closes,
                            (source, delay),
                            (site.domain, observation),
                            &mut changes.boundaries,
                        );
                    }
                }
            }
            exclusive.close(
                time,
                &self.sites_by_observation,
                network,
                self.limit,
                self.window,
                &mut next_id,
                &mut changes,
            )?;
            self.next_id = next_id;
            return Ok(changes);
        }
        for observation in observations {
            let site = self.sites_by_observation[&observation];
            let history = &mut self.history[site.domain];
            Self::expire(history, time, self.max_age);
            let existing = network
                .incoming_synapse_ids(site.target)
                .iter()
                .filter(|&&id| id != observation)
                .filter_map(|&id| network.synapse(id))
                .collect::<Vec<_>>();
            for &delay in &self.delays {
                let Some(range) = confirmation_range(time, delay, self.window) else {
                    continue;
                };
                let delayed = existing
                    .iter()
                    .copied()
                    .filter(|edge| edge.delay_us() == delay);
                let mut selected = delayed.clone().map(Synapse::pre).collect::<BTreeSet<_>>();
                let sources = history.range(range).rev().map(|&(_, source)| source);
                if selected.len() >= self.limit {
                    if let Some(replacement) = &mut self.replacement
                        && let Some((incumbent, challenger)) =
                            replacement.select(delayed, &selected, sources)
                    {
                        changes.removals.push(incumbent);
                        changes.additions.push(new_candidate(
                            network,
                            &mut next_id,
                            challenger,
                            site.target,
                            delay,
                        )?);
                    }
                    continue;
                }
                if let Some(replacement) = &mut self.replacement {
                    for edge in delayed {
                        if let Some(challenge) = replacement.managed.get_mut(&edge.id()) {
                            *challenge = None;
                        }
                    }
                }
                for source in sources {
                    if selected.insert(source) {
                        changes.additions.push(new_candidate(
                            network,
                            &mut next_id,
                            source,
                            site.target,
                            delay,
                        )?);
                        if selected.len() == self.limit {
                            break;
                        }
                    }
                }
            }
        }
        if let Some(replacement) = &mut self.replacement {
            for candidate in &changes.additions {
                replacement.managed.insert(candidate.id(), None);
            }
        }
        self.next_id = next_id;
        Ok(changes)
    }
}

fn new_candidate(
    network: &Network,
    next_id: &mut u64,
    source: NeuronId,
    target: NeuronId,
    delay: u64,
) -> Result<Synapse, SimulationError> {
    while network.synapse(SynapseId(*next_id)).is_some() {
        *next_id = next_id
            .checked_add(1)
            .ok_or(SimulationError::NoSynapseIdsAvailable)?;
    }
    let id = SynapseId(*next_id);
    *next_id = next_id
        .checked_add(1)
        .ok_or(SimulationError::NoSynapseIdsAvailable)?;
    Synapse::new(id, source, target, Weight::ZERO, delay, true)
        .map_err(|error| SimulationError::InvalidNetwork(NetworkError::InvalidSynapse(error)))
}
