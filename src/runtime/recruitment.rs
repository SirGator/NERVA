//! Optional local coincidence and ranked lateral inhibition in a cell pool.

use std::{
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
};

use crate::core::{EventKind, Network, NeuronId, Polarity, SimTime, Synapse, SynapseId};

use super::{EventScheduler, ScheduledEvent, SimulationError};

/// How a cell with formed excitatory afferents recognizes a spike volley.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum RecruitmentMatch {
    /// At least one arriving afferent has a positive weight.
    Overlap,
    /// At least one afferent arrives and every arriving afferent has a positive weight.
    Covered,
    /// Require covered arrivals. Prefer more distinct formed sources and then
    /// the older positive support. Fixed priority breaks a remaining tie.
    EstablishedCovered,
    /// Also require an arriving afferent from every distinct source visible
    /// to this pool in the same window. A vacant cell can win only while
    /// learning is enabled.
    EstablishedPoolCovered,
    /// For larger volleys, select established cells with disjoint complete
    /// support. The confirmed cells together must cover the observed sources.
    RecombinedPoolCovered,
    /// For larger volleys, select the unique irredundant cover by complete
    /// learned supports. Distinct selected cells may share observed sources.
    UniquePoolCover,
    /// Like `UniquePoolCover`, with complete supports required in frozen
    /// recall even for volleys at or below the recruitment minimum.
    CompletePoolCover,
    /// Require complete learned supports also while learning. A volley of
    /// exactly the recruitment size can still activate a vacant cell when
    /// no established cover exists.
    ContinualPoolCover,
}

impl RecruitmentMatch {
    fn tracks_support(self) -> bool {
        matches!(
            self,
            Self::EstablishedCovered
                | Self::EstablishedPoolCovered
                | Self::RecombinedPoolCovered
                | Self::UniquePoolCover
                | Self::CompletePoolCover
                | Self::ContinualPoolCover
        )
    }

    fn covers_pool(self) -> bool {
        matches!(
            self,
            Self::EstablishedPoolCovered
                | Self::RecombinedPoolCovered
                | Self::UniquePoolCover
                | Self::CompletePoolCover
                | Self::ContinualPoolCover
        )
    }
}

/// A local pool of input-driven cells. Members are ordered by increasing
/// priority, independent of which afferents happen to be active.
#[derive(Clone, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct RecruitmentPool {
    /// Unique members of this lateral inhibition pool.
    pub members: Vec<NeuronId>,
    /// Minimum distinct coincident excitatory sources to recruit a vacant cell.
    pub minimum_sources: usize,
    /// Match criterion for an occupied cell.
    pub match_rule: RecruitmentMatch,
}

#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Recruitment {
    pools: Vec<RecruitmentPool>,
    members: BTreeMap<NeuronId, usize>,
    window_us: u64,
    open: BTreeMap<usize, Window>,
}

type Arrivals = BTreeMap<NeuronId, BTreeSet<SynapseId>>;

#[derive(Default)]
pub(super) struct Decisions {
    pub(super) winners: Arrivals,
    pub(super) vetoes: BTreeSet<SynapseId>,
}

impl Decisions {
    fn select(
        &mut self,
        pool: &RecruitmentPool,
        network: &Network,
        time: SimTime,
        arrivals: Arrivals,
        learning_enabled: bool,
    ) {
        let pool_sources = pool.match_rule.covers_pool().then(|| {
            arrivals
                .values()
                .flatten()
                .filter_map(|&id| network.synapse(id))
                .filter(|edge| excitatory_afferent(network, edge))
                .map(Synapse::pre)
                .collect::<BTreeSet<_>>()
        });
        if matches!(
            pool.match_rule,
            RecruitmentMatch::RecombinedPoolCovered
                | RecruitmentMatch::UniquePoolCover
                | RecruitmentMatch::CompletePoolCover
                | RecruitmentMatch::ContinualPoolCover
        ) && let Some(sources) = &pool_sources
            && (sources.len() > pool.minimum_sources
                || pool.match_rule == RecruitmentMatch::ContinualPoolCover
                || (pool.match_rule == RecruitmentMatch::CompletePoolCover && !learning_enabled))
        {
            let candidates = complete_supports(pool, network, time, &arrivals);
            let has_candidate = !candidates.is_empty();
            let selected = if pool.match_rule == RecruitmentMatch::RecombinedPoolCovered {
                disjoint_cover(candidates, sources)
            } else {
                unique_cover(candidates, sources)
            };
            if has_candidate
                || pool.match_rule != RecruitmentMatch::ContinualPoolCover
                || !learning_enabled
                || sources.len() != pool.minimum_sources
            {
                self.winners.extend(selected);
                return;
            }
        }
        self.winners.extend(winner(
            pool,
            network,
            time,
            arrivals,
            pool_sources.as_ref(),
            learning_enabled,
            &mut self.vetoes,
        ));
    }
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Window {
    closes_at: SimTime,
    arrivals: Arrivals,
}

impl Recruitment {
    pub(super) fn new(
        network: &Network,
        pools: Vec<RecruitmentPool>,
        window_us: u64,
    ) -> Result<Self, &'static str> {
        if pools.is_empty() {
            return Err("at least one recruitment pool is required");
        }
        let mut members = BTreeMap::new();
        for (index, pool) in pools.iter().enumerate() {
            if pool.members.is_empty() || pool.minimum_sources == 0 {
                return Err("a recruitment pool needs cells and a positive coincidence minimum");
            }
            for &id in &pool.members {
                if network.neuron(id).is_none() || members.insert(id, index).is_some() {
                    return Err("unknown or duplicate recruitment pool member");
                }
            }
        }
        Ok(Self {
            pools,
            members,
            window_us,
            open: BTreeMap::new(),
        })
    }

    pub(super) fn is_empty(&self) -> bool {
        self.pools.is_empty()
    }

    #[cfg(feature = "development")]
    pub(super) fn pools(&self) -> &[RecruitmentPool] {
        &self.pools
    }

    pub(super) fn contains(&self, id: NeuronId) -> bool {
        self.members.contains_key(&id)
    }

    pub(super) fn tracks_support(&self, id: NeuronId) -> bool {
        self.members
            .get(&id)
            .is_some_and(|&index| self.pools[index].match_rule.tracks_support())
    }

    pub(super) fn uses_window(&self) -> bool {
        self.window_us != 0
    }

    pub(super) fn has_open_window(&self, pool: usize) -> bool {
        self.open.contains_key(&pool)
    }

    pub(super) fn remove_afferent(&mut self, target: NeuronId, edge: SynapseId) {
        if let Some(window) = self
            .members
            .get(&target)
            .and_then(|pool| self.open.get_mut(pool))
            && let Some(arrivals) = window.arrivals.get_mut(&target)
        {
            arrivals.remove(&edge);
        }
    }

    /// Both boundary timestamps are included. A pool's first arrival starts
    /// its own clock. Closing decisions run after every arrival in that batch
    /// has joined its window, independently of queue insertion order.
    pub(super) fn decide(
        &mut self,
        network: &Network,
        scheduler: &mut EventScheduler<EventKind>,
        time: SimTime,
        events: &[ScheduledEvent<EventKind>],
        learning_enabled: bool,
    ) -> Result<Decisions, SimulationError> {
        let mut arrivals = BTreeMap::<usize, Arrivals>::new();
        for event in events {
            if let EventKind::SynapticArrival {
                synapse_id, target, ..
            } = event.payload
                && let Some(&pool) = self.members.get(&target)
                && let Some(synapse) = network.synapse(synapse_id)
                && excitatory_afferent(network, synapse)
            {
                arrivals
                    .entry(pool)
                    .or_default()
                    .entry(target)
                    .or_default()
                    .insert(synapse_id);
            }
        }
        let mut decisions = Decisions::default();
        if !self.uses_window() {
            for (pool, arrivals) in arrivals {
                decisions.select(&self.pools[pool], network, time, arrivals, learning_enabled);
            }
            return Ok(decisions);
        }

        for (pool, arrivals) in arrivals {
            match self.open.entry(pool) {
                std::collections::btree_map::Entry::Occupied(mut entry) => {
                    for (id, edges) in arrivals {
                        entry
                            .get_mut()
                            .arrivals
                            .entry(id)
                            .or_default()
                            .extend(edges);
                    }
                }
                std::collections::btree_map::Entry::Vacant(entry) => {
                    let closes_at =
                        time.checked_add_us(self.window_us)
                            .ok_or(SimulationError::Recruitment(
                                "coincidence window time overflow",
                            ))?;
                    scheduler.schedule(closes_at, EventKind::RecruitmentWindowClose { pool })?;
                    entry.insert(Window {
                        closes_at,
                        arrivals,
                    });
                }
            }
        }

        for event in events {
            if let EventKind::RecruitmentWindowClose { pool } = event.payload {
                let window = self
                    .open
                    .remove(&pool)
                    .filter(|window| window.closes_at == time)
                    .ok_or(SimulationError::Recruitment(
                        "unbooked coincidence window boundary",
                    ))?;
                decisions.select(
                    &self.pools[pool],
                    network,
                    time,
                    window.arrivals,
                    learning_enabled,
                );
            }
        }
        Ok(decisions)
    }
}

fn winner(
    pool: &RecruitmentPool,
    network: &Network,
    time: SimTime,
    mut arrivals: Arrivals,
    pool_sources: Option<&BTreeSet<NeuronId>>,
    learning_enabled: bool,
    vetoes: &mut BTreeSet<SynapseId>,
) -> Option<(NeuronId, BTreeSet<SynapseId>)> {
    pool.members
        .iter()
        .enumerate()
        .filter_map(|(rank, &id)| {
            if network.neuron(id)?.is_refractory_at(time) {
                return None;
            }
            let mut active = arrivals.remove(&id)?;
            active.retain(|&edge| {
                network.synapse(edge).is_some_and(|synapse| {
                    synapse.post() == id && excitatory_afferent(network, synapse)
                })
            });
            if active.is_empty() {
                return None;
            }
            let edges = || active.iter().filter_map(|&edge| network.synapse(edge));
            if pool_sources.is_some_and(|sources| {
                edges().map(Synapse::pre).collect::<BTreeSet<_>>() != *sources
            }) {
                return None;
            }
            let matched = match pool.match_rule {
                RecruitmentMatch::Overlap => edges().any(formed),
                RecruitmentMatch::ContinualPoolCover => false,
                RecruitmentMatch::Covered
                | RecruitmentMatch::EstablishedCovered
                | RecruitmentMatch::EstablishedPoolCovered
                | RecruitmentMatch::RecombinedPoolCovered
                | RecruitmentMatch::UniquePoolCover
                | RecruitmentMatch::CompletePoolCover => {
                    let covered = edges().all(formed);
                    if !covered && edges().any(formed) {
                        vetoes.extend(edges().filter(|edge| !formed(edge)).map(Synapse::id));
                    }
                    covered
                }
            };
            if !matched {
                if pool_sources.is_some() && !learning_enabled {
                    return None;
                }
                let occupied = network
                    .incoming_synapses(id)
                    .ok()?
                    .any(|edge| excitatory_afferent(network, edge) && formed(edge));
                if occupied
                    || edges().map(Synapse::pre).collect::<BTreeSet<_>>().len()
                        < pool.minimum_sources
                {
                    return None;
                }
            }
            let (support, since) = if matched && pool.match_rule.tracks_support() {
                let mut first_support = BTreeMap::new();
                for edge in edges() {
                    let since = edge.recruitment_support_since().unwrap_or(SimTime::ZERO);
                    first_support
                        .entry(edge.pre())
                        .and_modify(|earliest: &mut SimTime| *earliest = (*earliest).min(since))
                        .or_insert(since);
                }
                (
                    first_support.len(),
                    first_support.into_values().max().unwrap_or(SimTime::ZERO),
                )
            } else {
                (0, SimTime::ZERO)
            };
            Some(((matched, support, Reverse(since), rank), (id, active)))
        })
        .max_by_key(|(priority, _)| *priority)
        .map(|(_, winner)| winner)
}

struct Candidate {
    priority: (Reverse<usize>, SimTime, Reverse<usize>),
    id: NeuronId,
    sources: BTreeSet<NeuronId>,
    arrivals: BTreeSet<SynapseId>,
}

fn complete_supports(
    pool: &RecruitmentPool,
    network: &Network,
    time: SimTime,
    arrivals: &Arrivals,
) -> Vec<Candidate> {
    let mut candidates = Vec::new();
    for (rank, &id) in pool.members.iter().enumerate() {
        if network
            .neuron(id)
            .is_none_or(|cell| cell.is_refractory_at(time))
        {
            continue;
        }
        let Some(active) = arrivals.get(&id) else {
            continue;
        };
        let active = active
            .iter()
            .copied()
            .filter(|&edge| {
                network.synapse(edge).is_some_and(|synapse| {
                    synapse.post() == id && excitatory_afferent(network, synapse) && formed(synapse)
                })
            })
            .collect::<BTreeSet<_>>();
        let mut support_by_source = BTreeMap::<NeuronId, SimTime>::new();
        for synapse in active.iter().filter_map(|&edge| network.synapse(edge)) {
            let since = synapse.recruitment_support_since().unwrap_or(SimTime::ZERO);
            support_by_source
                .entry(synapse.pre())
                .and_modify(|previous| *previous = (*previous).min(since))
                .or_insert(since);
        }
        if support_by_source.len() < pool.minimum_sources
            || network
                .incoming_synapse_ids(id)
                .iter()
                .filter_map(|&edge| network.synapse(edge))
                .filter(|synapse| excitatory_afferent(network, synapse) && formed(synapse))
                .any(|synapse| !support_by_source.contains_key(&synapse.pre()))
        {
            continue;
        }
        let since = support_by_source
            .values()
            .copied()
            .max()
            .unwrap_or(SimTime::ZERO);
        let support = support_by_source.into_keys().collect::<BTreeSet<_>>();
        candidates.push(Candidate {
            priority: (Reverse(support.len()), since, Reverse(rank)),
            id,
            sources: support,
            arrivals: active,
        });
    }
    candidates
}

fn disjoint_cover(mut candidates: Vec<Candidate>, pool_sources: &BTreeSet<NeuronId>) -> Arrivals {
    candidates.sort_unstable_by_key(|candidate| candidate.priority);

    // Competition is local to this volley. A candidate may silence another
    // candidate through shared support, but cannot claim an independent input.
    let mut covered = BTreeSet::new();
    let mut winners = BTreeMap::new();
    for candidate in candidates {
        if covered.is_disjoint(&candidate.sources) {
            covered.extend(candidate.sources);
            winners.insert(candidate.id, candidate.arrivals);
        }
    }
    if covered == *pool_sources {
        winners
    } else {
        Arrivals::new()
    }
}

fn unique_cover(candidates: Vec<Candidate>, pool_sources: &BTreeSet<NeuronId>) -> Arrivals {
    let mut owners = BTreeMap::<NeuronId, Option<NeuronId>>::new();
    for candidate in &candidates {
        for &source in &candidate.sources {
            owners
                .entry(source)
                .and_modify(|owner| *owner = None)
                .or_insert(Some(candidate.id));
        }
    }
    // A private source makes its candidate necessary in every cover.
    let forced = owners.into_values().flatten().collect::<BTreeSet<_>>();
    let mut covered = BTreeSet::new();
    let mut winners = BTreeMap::new();
    for candidate in candidates
        .into_iter()
        .filter(|candidate| forced.contains(&candidate.id))
    {
        covered.extend(candidate.sources);
        winners.insert(candidate.id, candidate.arrivals);
    }
    if covered == *pool_sources {
        winners
    } else {
        Arrivals::new()
    }
}

fn formed(synapse: &Synapse) -> bool {
    synapse.weight().get() > 0.0
}

fn excitatory_afferent(network: &Network, synapse: &Synapse) -> bool {
    synapse.is_enabled()
        && network
            .neuron(synapse.pre())
            .is_some_and(|source| source.polarity() == Polarity::Excitatory)
}
