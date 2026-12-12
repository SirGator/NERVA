//! Spike-driven formation of coincident afferents and optional utility pruning.

mod replacement;

use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
    num::{NonZeroU64, NonZeroUsize},
};

use crate::{
    core::{Network, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::PlasticityRule,
    primitives::Weight,
    runtime::{BatchReport, RecruitmentMatch, RecruitmentPool, SchedulerError, Simulation},
};

use super::{
    DevelopmentPlan, DevelopmentPlanError, FormationConfig, IncomingGrowthDrive, PlannedFormation,
    PruningConfig, PruningController, PruningError, local_candidates_in,
};
use replacement::{Replacement, Request};

/// One local population competing for input from the given candidate sources.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct CoincidentGrowthPool {
    /// The matching recruitment pool already installed in the simulation.
    pub recruitment: RecruitmentPool,
    /// Anatomically available source neurons for this pool.
    pub sources: Vec<NeuronId>,
    /// Inclusive limit on incoming edges for each target neuron.
    pub max_incoming: usize,
}

impl CoincidentGrowthPool {
    /// Extend occupied rows seeing part of the active set and reserve at most
    /// one vacant row for the full set. Append only complete source groups.
    pub fn append_formations(
        &self,
        plan: &mut DevelopmentPlan,
        network: &Network,
        now: SimTime,
        formation: &FormationConfig,
        source_age_us: u64,
        coincidence_window_us: u64,
    ) -> Result<(), DevelopmentPlanError> {
        let recent: Vec<_> = self
            .sources
            .iter()
            .filter_map(|&id| {
                let source = network.neuron(id)?;
                if source.polarity() != Polarity::Excitatory {
                    return None;
                }
                let age = now.duration_since(source.last_spike()?)?;
                (age <= source_age_us).then_some((id, age))
            })
            .collect();
        let Some(newest) = recent.iter().map(|&(_, age)| age).min() else {
            return Ok(());
        };
        let active: BTreeSet<_> = recent
            .into_iter()
            .filter_map(|(id, age)| (age - newest <= coincidence_window_us).then_some(id))
            .collect();
        if active.len() < self.recruitment.minimum_sources {
            return Ok(());
        }
        self.append_active_formations(plan, network, now, formation, &active, false)
    }

    fn append_active_formations(
        &self,
        plan: &mut DevelopmentPlan,
        network: &Network,
        now: SimTime,
        formation: &FormationConfig,
        active: &BTreeSet<NeuronId>,
        vacant_only: bool,
    ) -> Result<(), DevelopmentPlanError> {
        let mut represented = false;
        let mut reservation = None;
        for &target in self.recruitment.members.iter().rev() {
            let incoming: Vec<_> = network
                .incoming_synapses(target)
                .map_err(|_| DevelopmentPlanError::UnknownTarget(target))?
                .collect();
            let positive: BTreeSet<_> = incoming
                .iter()
                .filter(|edge| edge.is_enabled() && edge.weight() > Weight::ZERO)
                .filter(|edge| {
                    network
                        .neuron(edge.pre())
                        .is_some_and(|source| source.polarity() == Polarity::Excitatory)
                })
                .map(|edge| edge.pre())
                .collect();
            if active.is_subset(&positive) {
                represented = true;
                continue;
            }
            let vacant = positive.is_empty()
                && incoming
                    .iter()
                    .all(|edge| edge.is_enabled() && active.contains(&edge.pre()));
            if !vacant && (vacant_only || positive.is_disjoint(active)) {
                continue;
            }
            let present = incoming
                .iter()
                .filter(|edge| edge.is_enabled())
                .map(|edge| edge.pre())
                .collect();
            let missing: Vec<_> = active.difference(&present).copied().collect();
            if missing.is_empty() {
                represented |= vacant;
                continue;
            }
            let cell = network
                .neuron(target)
                .ok_or(DevelopmentPlanError::UnknownTarget(target))?;
            let demand = IncomingGrowthDrive::from_neuron(cell)?.demand;
            if (vacant && reservation.is_some())
                || missing.len() > self.max_incoming.saturating_sub(incoming.len())
                || demand <= formation.growth_threshold
                || demand < missing.len() as f32 * formation.drive_consumption
            {
                continue;
            }
            let candidates =
                local_candidates_in(network, target, now, &formation.candidate_search, &missing)?;
            if candidates.len() != missing.len() {
                continue;
            }
            let additions = candidates
                .into_iter()
                .map(move |candidate| PlannedFormation {
                    target,
                    source: candidate.source,
                    score: candidate.score,
                });
            if vacant {
                reservation = Some(additions);
            } else {
                plan.formations.extend(additions);
            }
        }
        if let Some(additions) = reservation.filter(|_| !represented) {
            plan.formations.extend(additions);
        }
        Ok(())
    }
}

/// Periodic pruning, checked at the first processed event batch at or after
/// each deadline. Recurring maintenance provides these batches during silence.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct DevelopmentPruning {
    /// Local synaptic utility criterion.
    pub criterion: PruningConfig,
    /// Interval between pruning deadlines on the simulation clock.
    pub interval_us: NonZeroU64,
}

/// Configuration for structure changes after completed native event batches.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct CoincidentDevelopmentConfig {
    /// Local recruitment pools and their anatomical sources.
    pub pools: Vec<CoincidentGrowthPool>,
    /// Parameters of formed afferents. Their initial weight must be zero.
    pub formation: FormationConfig,
    /// Maximum age of a source spike considered for formation.
    pub source_age_us: u64,
    /// Inclusive maximum distance from the newest considered spike.
    pub coincidence_window_us: u64,
    /// Optional pruning of synapses entering configured target cells.
    pub pruning: Option<DevelopmentPruning>,
}

/// One edge observed immediately before removal or after formation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DevelopmentEdge {
    /// Runtime identity of the synapse.
    pub id: SynapseId,
    /// Presynaptic neuron.
    pub source: NeuronId,
    /// Postsynaptic neuron.
    pub target: NeuronId,
    /// Synaptic weight at the change.
    pub weight: Weight,
    /// Stored local utility at the change.
    pub utility: f32,
}

impl From<&Synapse> for DevelopmentEdge {
    fn from(edge: &Synapse) -> Self {
        Self {
            id: edge.id(),
            source: edge.pre(),
            target: edge.post(),
            weight: edge.weight(),
            utility: edge.utility(),
        }
    }
}

/// Optional read-only record of one committed structural change.
#[derive(Clone, Debug, PartialEq)]
pub struct DevelopmentChange {
    /// Time of the processed batch preceding the change.
    pub time: SimTime,
    /// Newly formed afferents.
    pub additions: Vec<DevelopmentEdge>,
    /// Pruned afferents in their state immediately before removal.
    pub removals: Vec<DevelopmentEdge>,
}

/// Configuration, planning, or pruning failure.
#[derive(Clone, Debug, PartialEq)]
pub enum CoincidentDevelopmentError {
    /// The developmental population or timing was invalid.
    InvalidConfig(&'static str),
    /// Formation or atomic topology commit failed.
    Plan(DevelopmentPlanError),
    /// The utility-based pruning criterion failed.
    Pruning(PruningError),
    /// Scheduling the end of a formation window failed.
    Schedule(SchedulerError),
}

impl fmt::Display for CoincidentDevelopmentError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig(reason) => out.write_str(reason),
            Self::Plan(error) => error.fmt(out),
            Self::Pruning(error) => error.fmt(out),
            Self::Schedule(error) => error.fmt(out),
        }
    }
}

impl Error for CoincidentDevelopmentError {}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct CoincidentDevelopment {
    config: CoincidentDevelopmentConfig,
    targets: BTreeSet<NeuronId>,
    pruning: Option<PruningController>,
    next_pruning: Option<SimTime>,
    next_synapse: SynapseId,
    open: BTreeMap<usize, GrowthWindow>,
    replacement: Option<Replacement>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct GrowthWindow {
    closes_at: SimTime,
    sources: BTreeSet<NeuronId>,
}

impl CoincidentDevelopment {
    pub(crate) fn new(
        config: CoincidentDevelopmentConfig,
        network: &Network,
        installed_pools: &[RecruitmentPool],
    ) -> Result<Self, CoincidentDevelopmentError> {
        use CoincidentDevelopmentError::InvalidConfig;
        config
            .formation
            .validate()
            .map_err(|e| CoincidentDevelopmentError::Plan(e.into()))?;
        if config.formation.initial_weight != Weight::ZERO {
            return Err(InvalidConfig(
                "coincident formation requires zero initial weight",
            ));
        }
        if config.pools.is_empty() {
            return Err(InvalidConfig(
                "coincident development needs at least one pool",
            ));
        }
        let installed_by_member = installed_pools
            .iter()
            .filter_map(|pool| pool.members.first().map(|&member| (member, pool)))
            .collect::<BTreeMap<_, _>>();
        let mut targets = BTreeSet::new();
        for pool in &config.pools {
            if pool.recruitment.match_rule == RecruitmentMatch::ContinualPoolCover
                && config.coincidence_window_us > config.source_age_us
            {
                return Err(InvalidConfig(
                    "formation window exceeds the source age limit",
                ));
            }
            let installed = pool
                .recruitment
                .members
                .first()
                .and_then(|member| installed_by_member.get(member))
                .copied();
            if installed != Some(&pool.recruitment)
                || pool
                    .recruitment
                    .members
                    .iter()
                    .any(|&id| !targets.insert(id))
            {
                return Err(InvalidConfig(
                    "growth targets must use distinct installed recruitment pools",
                ));
            }
            if pool.max_incoming < pool.recruitment.minimum_sources
                || pool.sources.iter().copied().collect::<BTreeSet<_>>().len()
                    < pool.recruitment.minimum_sources
            {
                return Err(InvalidConfig(
                    "growth pool has insufficient capacity or candidate sources",
                ));
            }
            if pool.sources.iter().any(|id| {
                pool.recruitment.members.contains(id)
                    || network
                        .neuron(*id)
                        .is_none_or(|cell| cell.polarity() != Polarity::Excitatory)
            }) {
                return Err(InvalidConfig(
                    "growth sources must be existing excitatory neurons outside the target pool",
                ));
            }
        }
        let pruning = config
            .pruning
            .map(|p| PruningController::new(p.criterion))
            .transpose()
            .map_err(CoincidentDevelopmentError::Pruning)?;
        Ok(Self {
            next_pruning: config.pruning.map(|p| SimTime(p.interval_us.get())),
            config,
            targets,
            pruning,
            next_synapse: SynapseId(0),
            open: BTreeMap::new(),
            replacement: None,
        })
    }

    pub(crate) fn enable_replacement(
        &mut self,
        observations: NonZeroUsize,
    ) -> Result<(), CoincidentDevelopmentError> {
        if self.replacement.is_some()
            || !self.config.formation.plastic
            || !self.config.pools.iter().any(|pool| {
                pool.recruitment.match_rule == RecruitmentMatch::ContinualPoolCover
                    && pool.recruitment.minimum_sources >= 2
            })
        {
            return Err(CoincidentDevelopmentError::InvalidConfig(
                "replacement requires plastic formation in a continual pool of at least two sources",
            ));
        }
        self.replacement = Some(Replacement::new(observations));
        Ok(())
    }

    pub(crate) fn forget_synapse(&mut self, id: SynapseId) {
        if let Some(pruning) = &mut self.pruning {
            pruning.forget(id);
        }
        if let Some(replacement) = &mut self.replacement {
            replacement.forget(id);
        }
    }

    pub(crate) fn clear_windows(&mut self) {
        self.open.clear();
        if let Some(replacement) = &mut self.replacement {
            replacement.clear();
        }
    }

    fn plan_formations<R: PlasticityRule>(
        &mut self,
        simulation: &mut Simulation<R>,
        batch: BatchReport,
        plan: &mut DevelopmentPlan,
        replacements: &mut Vec<Request>,
    ) -> Result<(), CoincidentDevelopmentError> {
        use CoincidentDevelopmentError::{InvalidConfig, Plan, Schedule};
        let mut new_boundary = None;
        let network = simulation.network();
        for (index, pool) in self.config.pools.iter().enumerate() {
            if pool.recruitment.match_rule != RecruitmentMatch::ContinualPoolCover {
                if batch.spikes_emitted != 0 {
                    pool.append_formations(
                        plan,
                        network,
                        batch.time,
                        &self.config.formation,
                        self.config.source_age_us,
                        self.config.coincidence_window_us,
                    )
                    .map_err(Plan)?;
                }
                continue;
            }
            if !simulation.learning_enabled() {
                continue;
            }
            if batch.spikes_emitted != 0 {
                for &source in &pool.sources {
                    if network.neuron(source).is_some_and(|cell| {
                        cell.polarity() == Polarity::Excitatory
                            && cell.last_spike() == Some(batch.time)
                    }) {
                        let window = match self.open.entry(index) {
                            std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
                            std::collections::btree_map::Entry::Vacant(entry) => {
                                let closes_at = batch
                                    .time
                                    .checked_add_us(self.config.coincidence_window_us)
                                    .ok_or(InvalidConfig("formation window time overflow"))?;
                                if closes_at > batch.time {
                                    new_boundary = Some(closes_at);
                                }
                                entry.insert(GrowthWindow {
                                    closes_at,
                                    sources: BTreeSet::new(),
                                })
                            }
                        };
                        window.sources.insert(source);
                    }
                }
            }
            if self
                .open
                .get(&index)
                .is_some_and(|window| window.closes_at == batch.time)
            {
                let mut window = self.open.remove(&index).expect("due formation window");
                window.sources.retain(|&source| {
                    network
                        .neuron(source)
                        .is_some_and(|cell| cell.polarity() == Polarity::Excitatory)
                });
                if window.sources.len() == pool.recruitment.minimum_sources {
                    pool.append_active_formations(
                        plan,
                        network,
                        batch.time,
                        &self.config.formation,
                        &window.sources,
                        true,
                    )
                    .map_err(Plan)?;
                }
                if let Some(replacement) = &mut self.replacement
                    && let Some(request) = replacement
                        .observe(
                            pool,
                            network,
                            batch.time,
                            &self.config.formation,
                            &window.sources,
                        )
                        .map_err(Plan)?
                {
                    replacements.push(request);
                }
            }
        }
        if let Some(at) = new_boundary {
            simulation
                .schedule_development_window(at)
                .map_err(Schedule)?;
        }
        Ok(())
    }

    pub(crate) fn after_batch<R: PlasticityRule>(
        &mut self,
        simulation: &mut Simulation<R>,
        batch: BatchReport,
        audit: bool,
    ) -> Result<Option<DevelopmentChange>, CoincidentDevelopmentError> {
        use CoincidentDevelopmentError::{Plan, Pruning};
        let mut plan = DevelopmentPlan::default();
        let mut replacements = Vec::new();
        self.plan_formations(simulation, batch, &mut plan, &mut replacements)?;
        if let (Some(pruning), Some(schedule), Some(due)) =
            (&mut self.pruning, self.config.pruning, self.next_pruning)
            && batch.time >= due
        {
            pruning
                .observe_targets(simulation, &self.targets)
                .map_err(Pruning)?;
            pruning
                .populate_plan(&mut plan, simulation)
                .map_err(Pruning)?;
            let period = schedule.interval_us.get();
            self.next_pruning = batch.time.checked_add_us(period - batch.time.0 % period);
        }
        let mut weights = BTreeMap::new();
        let pruned_targets = plan
            .prunings
            .iter()
            .map(|step| step.target)
            .collect::<BTreeSet<_>>();
        for request in replacements {
            if pruned_targets.contains(&request.removal.target) {
                continue;
            }
            weights.insert(
                (request.addition.target, request.addition.source),
                request.weight,
            );
            plan.formations.push(request.addition);
            plan.prunings.push(request.removal);
        }
        if plan.is_empty() {
            return Ok(None);
        }
        let removals = audit
            .then(|| {
                plan.prunings
                    .iter()
                    .map(|pruning| {
                        simulation
                            .network()
                            .synapse(pruning.synapse_id)
                            .map(DevelopmentEdge::from)
                            .ok_or(DevelopmentPlanError::UnknownSynapse(pruning.synapse_id))
                    })
                    .collect::<Result<Vec<_>, _>>()
            })
            .transpose()
            .map_err(Plan)?;
        let created = plan
            .commit_with_weights(
                simulation,
                &self.config.formation,
                self.next_synapse,
                &weights,
            )
            .map_err(Plan)?;
        if let Some(pruning) = &mut self.pruning {
            pruning.forget_plan(&plan);
        }
        if let Some(replacement) = &mut self.replacement
            && !plan.prunings.is_empty()
        {
            replacement.forget_pruned(&plan.prunings);
        }
        if let Some(last) = created.last() {
            // The plan reserves the successor before creating each synapse.
            self.next_synapse = SynapseId(last.synapse_id.get() + 1);
        }
        Ok(removals.map(|removals| DevelopmentChange {
            time: batch.time,
            additions: created
                .iter()
                .map(|new| {
                    DevelopmentEdge::from(
                        simulation
                            .network()
                            .synapse(new.synapse_id)
                            .expect("committed formation must exist"),
                    )
                })
                .collect(),
            removals,
        }))
    }
}
