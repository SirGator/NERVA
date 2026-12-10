//! Sparse formation from locally confirmed, delay-aligned source activity.

use std::collections::{BTreeMap, BTreeSet};

use crate::{
    core::{
        EventKind, Network, NetworkError, NeuronId, Polarity, SimTime, Spike, Synapse, SynapseId,
    },
    learning::ArrivalConfirmationSite,
    primitives::Weight,
    runtime::{ScheduledEvent, SimulationError},
};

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
struct Site {
    domain: usize,
    target: NeuronId,
}

type History = BTreeSet<(SimTime, NeuronId)>;

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ConfirmedGrowth {
    delays: Vec<u64>,
    window: u64,
    max_age: u64,
    limit: usize,
    domains_by_source: BTreeMap<NeuronId, usize>,
    sites_by_observation: BTreeMap<SynapseId, Site>,
    history: Vec<History>,
    next_id: u64,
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
        })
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
    }

    pub(crate) fn forget_neuron(&mut self, neuron: NeuronId) {
        if let Some(domain) = self.domains_by_source.remove(&neuron) {
            self.history[domain].retain(|&(_, source)| source != neuron);
        }
    }

    pub(crate) fn forget_synapse(&mut self, id: SynapseId) {
        self.sites_by_observation.remove(&id);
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

    /// Build all new afferents against the same batch input state. Every ID
    /// and endpoint is reserved before publication. No existing event changes.
    pub(crate) fn form(
        &mut self,
        network: &Network,
        time: SimTime,
        events: &[ScheduledEvent<EventKind>],
    ) -> Result<Vec<Synapse>, SimulationError> {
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
        let mut additions = Vec::new();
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
                let Some(end) = time
                    .0
                    .checked_sub(delay)
                    .and_then(|upper| upper.checked_sub(1))
                else {
                    continue;
                };
                let begin = end.saturating_sub(self.window - 2);
                let mut selected = existing
                    .iter()
                    .filter(|edge| edge.delay_us() == delay)
                    .map(|edge| edge.pre())
                    .collect::<BTreeSet<_>>();
                let history = history
                    .range((SimTime(begin), NeuronId(0))..=(SimTime(end), NeuronId(u64::MAX)));
                for &(_, source) in history.rev() {
                    if selected.len() >= self.limit {
                        break;
                    }
                    if !selected.insert(source) {
                        continue;
                    }
                    while network.synapse(SynapseId(next_id)).is_some() {
                        next_id = next_id
                            .checked_add(1)
                            .ok_or(SimulationError::NoSynapseIdsAvailable)?;
                    }
                    let id = SynapseId(next_id);
                    next_id = next_id
                        .checked_add(1)
                        .ok_or(SimulationError::NoSynapseIdsAvailable)?;
                    additions.push(
                        Synapse::new(id, source, site.target, Weight::ZERO, delay, true).map_err(
                            |error| {
                                SimulationError::InvalidNetwork(NetworkError::InvalidSynapse(error))
                            },
                        )?,
                    );
                }
            }
        }
        self.next_id = next_id;
        Ok(additions)
    }
}
