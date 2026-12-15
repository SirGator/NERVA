//! Optional energy-constrained spatial and temporal development on the native graph.
//!
//! Use [`GraphBuilder::build_aesm`] to start and [`Aesm::fork`] for matched probes.
//! Each completed interval is one accounting and development window.
//! Only impulses, positions, local traces and resource balances enter the rules.
#[cfg(feature = "checkpoint")]
mod compat;
mod config;
mod energy;
mod growth;
mod plan;
mod plasticity;
pub use config::*;
use plan::WindowPolicy;
pub use plan::{
    BirthContacts, ContactCompetition, DevelopingTissue, DevelopmentPlan, EntryWeight, WiringGate,
};

use super::GraphBuilder;
use crate::{
    core::{Network, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
    runtime::{GeometryUpdate, ObservationEvent, Simulation, SimulationError},
};
use energy::{credit, length_cost};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug)]
pub enum AesmError {
    Invalid(&'static str),
    Overflow,
    Runtime(SimulationError),
}
impl From<SimulationError> for AesmError {
    fn from(e: SimulationError) -> Self {
        Self::Runtime(e)
    }
}
impl std::fmt::Display for AesmError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Invalid(s) => f.write_str(s),
            Self::Overflow => f.write_str("AESM identity or accounting overflow"),
            Self::Runtime(e) => std::fmt::Display::fmt(e, f),
        }
    }
}
impl std::error::Error for AesmError {}
type Result<T> = std::result::Result<T, AesmError>;

/// Aggregate observations. Costs use integer model quanta, changes are counts.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct WindowStats {
    pub spikes: u64,
    pub arrivals: u64,
    pub weight_changes: u64,
    pub demand: u64,
    pub spent: u64,
    pub supplied: u64,
    pub shortage: u64,
    pub rejected: u64,
    pub delay_changes: u64,
    pub formed: u64,
    pub pruned: u64,
    /// Retained for the LR-0077 report format. Always zero in new windows.
    pub moved: u64,
    pub born: u64,
    pub removed: u64,
    pub protected: u64,
    pub before: u64,
    pub after: u64,
    pub overflow: u64,
    pub transferred: u64,
    pub uncovered_operation: u64,
    pub discarded: u64,
    pub masked: u64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct WindowReport {
    pub events: Vec<ObservationEvent>,
    pub stats: WindowStats,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct Cell {
    pub energy: Option<u64>,
    pub deficit: bool,
    pub idle: u32,
    pub overload: u16,
    pub children: u16,
    pub parent: Option<NeuronId>,
    pub starter: Option<SynapseId>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Trace {
    pub idle: u32,
    pub pairs: u16,
    pub hold: u32,
    pub sign: i8,
    pub streak: u16,
}

#[derive(Clone, Default)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct State {
    cells: BTreeMap<NeuronId, Cell>,
    edges: BTreeMap<SynapseId, Trace>,
    candidates: BTreeMap<(NeuronId, NeuronId), u16>,
    stores: Vec<u64>,
    last_cell: u64,
    last_edge: u64,
    epoch: u64,
    completed: Option<SimTime>,
}

#[derive(Default)]
struct Activity {
    spikes: BTreeMap<NeuronId, Vec<u64>>,
    arrivals: BTreeSet<SynapseId>,
    first: BTreeMap<SynapseId, u64>,
    inputs: BTreeMap<NeuronId, u32>,
}

/// One owner of the simulation, queue, evidence, development clock and accounts.
/// With `checkpoint`, serialize the entire object and validate it after decoding.
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct Aesm {
    sim: Simulation<PairStdp>,
    cfg: AesmConfig,
    state: State,
}

impl GraphBuilder<PairStdp> {
    pub fn build_aesm(self, cfg: AesmConfig) -> Result<Aesm> {
        Aesm::new(self.build()?, cfg)
    }
}

impl Aesm {
    /// Start from an unrun graph. Other structural writers must be disabled.
    pub fn new(sim: Simulation<PairStdp>, cfg: AesmConfig) -> Result<Self> {
        cfg.validate()?;
        if sim.current_time() != SimTime::ZERO || !sim.event_log().is_empty() {
            return Err(AesmError::Invalid("expected a fresh graph"));
        }
        let mut state = State::default();
        for n in sim.network().neurons() {
            state.last_cell = state.last_cell.max(n.id().0);
            state.cells.insert(
                n.id(),
                Cell {
                    energy: cfg.budget.map(|b| b.initial),
                    ..Default::default()
                },
            );
        }
        for e in sim.network().synapses() {
            state.last_edge = state.last_edge.max(e.id().0);
            state.edges.insert(e.id(), Trace::default());
        }
        state.stores = cfg.reservoirs.iter().map(|r| r.budget.initial).collect();
        Ok(Self { sim, cfg, state })
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            sim: self.sim.diagnostic_fork().map_err(AesmError::Invalid)?,
            cfg: self.cfg.clone(),
            state: self.state.clone(),
        })
    }
    pub fn config(&self) -> &AesmConfig {
        &self.cfg
    }
    pub fn network(&self) -> &Network {
        self.sim.network()
    }
    pub fn cell(&self, id: NeuronId) -> Option<&Cell> {
        self.state.cells.get(&id)
    }
    pub fn trace(&self, id: SynapseId) -> Option<&Trace> {
        self.state.edges.get(&id)
    }
    pub fn reservoir_balances(&self) -> &[u64] {
        &self.state.stores
    }
    pub fn completed_until(&self) -> Option<SimTime> {
        self.state.completed
    }
    pub fn windows(&self) -> u64 {
        self.state.epoch
    }
    pub fn schedule_external_input(
        &mut self,
        time: SimTime,
        id: NeuronId,
        amount: f32,
    ) -> Result<u64> {
        if self.state.completed.is_some_and(|t| time <= t) {
            return Err(AesmError::Invalid("closed AESM window"));
        }
        Ok(self.sim.schedule_external_input(time, id, amount)?)
    }

    /// One isolated non-learning trial. Mute selected contacts for new
    /// emissions only. Pending impulses retain their original delivery.
    /// The caller can compare against an empty list from the same boundary.
    pub fn probe(
        &self,
        until: SimTime,
        inputs: impl IntoIterator<Item = (SimTime, NeuronId, f32)>,
        muted: &[SynapseId],
    ) -> Result<WindowReport> {
        let mut branch = self.fork()?;
        if !muted.is_empty() {
            let at = self.completed_until().ok_or(AesmError::Invalid(
                "a contact intervention needs a completed boundary",
            ))?;
            branch.sim.apply_geometry(
                at,
                GeometryUpdate {
                    enabled: muted.iter().map(|&id| (id, false)).collect(),
                    ..Default::default()
                },
            )?;
        }
        for (t, id, stimulus) in inputs {
            if t > until {
                return Err(AesmError::Invalid(
                    "probe stimulus exceeds observation window",
                ));
            }
            branch.schedule_external_input(t, id, stimulus)?;
        }
        branch.advance(until, false, WindowPolicy::default())
    }

    fn check_graph(&self) -> Result<()> {
        let s = &self.state;
        let net = self.network();
        if s.cells.len() != net.neurons().len()
            || s.edges.len() != net.synapses().len()
            || net
                .neurons()
                .any(|n| !s.cells.contains_key(&n.id()) || n.id().0 > s.last_cell)
            || net
                .synapses()
                .any(|e| !s.edges.contains_key(&e.id()) || e.id().0 > s.last_edge)
        {
            return Err(AesmError::Invalid("unexpected change of graph identities"));
        }
        Ok(())
    }

    #[cfg(feature = "checkpoint")]
    pub fn validate_checkpoint(&self) -> Result<()> {
        self.validate_state(None)
    }
    #[cfg(feature = "checkpoint")]
    fn validate_state(&self, starters: Option<BirthContacts>) -> Result<()> {
        self.cfg.validate()?;
        self.sim.validate_checkpoint().map_err(AesmError::Invalid)?;
        self.check_graph()?;
        let s = &self.state;
        if s.completed.is_some() != (s.epoch > 0)
            || self.sim.current_time() > s.completed.unwrap_or(SimTime::ZERO)
            || s.completed
                .is_some_and(|t| self.sim.next_event_time().is_some_and(|q| q <= t))
            || !self.sim.event_log().is_empty()
        {
            return Err(AesmError::Invalid("inconsistent AESM clock"));
        }
        if s.stores.len() != self.cfg.reservoirs.len()
            || s.stores
                .iter()
                .zip(&self.cfg.reservoirs)
                .any(|(&n, r)| n > r.budget.capacity)
        {
            return Err(AesmError::Invalid("invalid reservoir state"));
        }
        let mut living = BTreeMap::<NeuronId, usize>::new();
        for parent in s.cells.values().filter_map(|c| c.parent) {
            *living.entry(parent).or_default() += 1;
        }
        let limit = self.cfg.growth.map_or(0, |g| g.max_children);
        for (&id, c) in &s.cells {
            if living.get(&id).copied().unwrap_or(0) > usize::from(c.children)
                || c.children > limit
                || (c.parent.is_some() && (c.children > 0 || self.cfg.growth.is_none()))
                || c.energy.is_some() != self.cfg.budget.is_some()
                || c.energy
                    .zip(self.cfg.budget)
                    .is_some_and(|(n, b)| n > b.capacity)
                || c.parent
                    .is_some_and(|p| p == id || s.cells.get(&p).is_none_or(|a| a.parent.is_some()))
                || (starters.is_some() && c.parent.is_some() != c.starter.is_some())
            {
                return Err(AesmError::Invalid("invalid cell account or lineage"));
            }
        }
        // A starter block reserves consecutive, never reused IDs. Its
        // anchor persists after pruning only for a multi-contact plan.
        let mut reserved = BTreeSet::new();
        for (&id, c) in &s.cells {
            let Some(first) = c.starter else {
                continue;
            };
            for offset in 0..starters.map_or(1, |b| b.count) {
                let edge = SynapseId(
                    first
                        .0
                        .checked_add(u64::from(offset))
                        .ok_or(AesmError::Overflow)?,
                );
                if edge.0 > s.last_edge || !reserved.insert(edge) {
                    return Err(AesmError::Invalid("invalid starter identity range"));
                }
                match self.network().synapse(edge) {
                    Some(e)
                        if e.post() == id
                            && ((offset == 0 && Some(e.pre()) == c.parent)
                                || (offset > 0
                                    && Some(e.pre()) != c.parent
                                    && s.cells[&e.pre()].parent.is_none()
                                    && self.network().neuron(e.pre()).unwrap().polarity()
                                        == Polarity::Excitatory)) => {}
                    None if starters.is_some() => {}
                    _ => return Err(AesmError::Invalid("invalid starter endpoints")),
                }
            }
        }
        let max_hold = self.cfg.protection.map_or(0, |p| p.hold_windows);
        if s.edges.values().any(|e| {
            e.hold > max_hold || !(-1..=1).contains(&e.sign) || (e.streak == 0) != (e.sign == 0)
        }) {
            return Err(AesmError::Invalid("invalid contact trace"));
        }
        if s.candidates
            .keys()
            .any(|(a, b)| a == b || !s.cells.contains_key(a) || !s.cells.contains_key(b))
        {
            return Err(AesmError::Invalid("missing candidate endpoint"));
        }
        Ok(())
    }

    /// Advance through the inclusive horizon. On failure the original queue,
    /// graph and all balances are unchanged. Probes should use a fork.
    pub fn run_window(&mut self, until: SimTime, learn: bool) -> Result<WindowReport> {
        let mut working = self.fork()?;
        let report = working.advance(until, learn, WindowPolicy::default())?;
        *self = working;
        Ok(report)
    }

    fn advance(
        &mut self,
        until: SimTime,
        learn: bool,
        policy: WindowPolicy,
    ) -> Result<WindowReport> {
        if self.state.completed.is_some_and(|t| until <= t) {
            return Err(AesmError::Invalid("AESM windows must advance"));
        }
        let mut stats = WindowStats::default();
        let stdp = learn && self.cfg.weight_plasticity;
        let mask = self.maintenance(stdp, &mut stats)?;
        self.sim.set_learning_enabled(stdp);
        if !mask.is_empty() {
            // A fixed competition pool defines membership through the
            // plastic flag. Silently changing that set would change its budget.
            if self.sim.competition_pools().iter().any(|pool| {
                pool.synapses
                    .iter()
                    .any(|id| mask.binary_search(id).is_ok())
            }) {
                return Err(AesmError::Invalid(
                    "plasticity mask intersects a fixed competition pool",
                ));
            }
            self.sim.set_synapses_plastic(&mask, false)?;
        }
        self.sim.run_until(until)?;
        if !mask.is_empty() {
            self.sim.set_synapses_plastic(&mask, true)?;
        }
        let events = self.sim.drain_event_log().into_events();
        self.check_graph()?;
        let activity = self.account(&events, &mut stats)?;
        if learn {
            let update = plasticity::develop(
                &self.sim,
                &self.cfg,
                &mut self.state,
                &activity,
                policy,
                until,
                &mut stats,
            )?;
            if update != GeometryUpdate::default() {
                for &id in &update.remove_synapses {
                    self.state.edges.remove(&id);
                    let edge = self
                        .sim
                        .network()
                        .synapse(id)
                        .ok_or(AesmError::Invalid("missing deletion"))?;
                    if let Some(c) = self.state.cells.get_mut(&edge.post())
                        && policy.plan.birth_contacts.is_none()
                        && c.starter == Some(id)
                    {
                        c.starter = None;
                    }
                }
                for edge in &update.synapses {
                    self.state.edges.insert(edge.id(), Trace::default());
                }
                if !update.removals.is_empty() {
                    let cells = &self.state.cells;
                    self.state
                        .candidates
                        .retain(|(a, b), _| cells.contains_key(a) && cells.contains_key(b));
                }
                self.sim.apply_geometry(until, update)?;
            }
        }
        for balance in self
            .state
            .cells
            .values()
            .filter_map(|c| c.energy)
            .chain(self.state.stores.iter().copied())
        {
            credit(&mut stats.after, balance)?;
        }
        if stats.spent.checked_add(stats.shortage) != Some(stats.demand)
            || (self.cfg.budget.is_some()
                && stats.before as u128 + stats.supplied as u128
                    != stats.after as u128 + stats.spent as u128 + stats.discarded as u128)
        {
            return Err(AesmError::Invalid("unbalanced AESM window"));
        }
        self.state.completed = Some(until);
        credit(&mut self.state.epoch, 1)?;
        Ok(WindowReport { events, stats })
    }

    fn maintenance(&mut self, stdp: bool, stats: &mut WindowStats) -> Result<Vec<SynapseId>> {
        let state = &mut self.state;
        let net = self.sim.network();
        let cfg = &self.cfg;
        energy::supply(
            net,
            cfg,
            &mut state.cells,
            &mut state.stores,
            state.epoch,
            stats,
        )?;
        let mut insolvent = BTreeSet::new();
        for (&id, c) in &mut state.cells {
            if std::mem::take(&mut c.deficit) {
                insolvent.insert(id);
            }
            c.pay(cfg.prices.cell, false, stats)?;
        }
        for e in net.synapses().filter(|e| e.is_enabled()) {
            let mut cost = cfg.prices.contact;
            credit(
                &mut cost,
                length_cost(
                    net.neuron(e.pre()).unwrap().position(),
                    net.neuron(e.post()).unwrap().position(),
                    cfg.prices.per_length,
                )?,
            )?;
            state
                .cells
                .get_mut(&e.post())
                .unwrap()
                .pay(cost, false, stats)?;
        }
        let mut mask = vec![];
        for e in net.synapses() {
            let held = state.edges[&e.id()].hold > 0;
            if held {
                credit(&mut stats.protected, 1)?;
            }
            let lock = held && cfg.protection.is_some_and(|p| p.lock);
            if stdp
                && e.is_plastic()
                && (lock
                    || insolvent.contains(&e.post())
                    || state.cells[&e.post()]
                        .energy
                        .is_some_and(|n| n < cfg.prices.weight))
            {
                mask.push(e.id());
            }
        }
        stats.masked = mask.len() as u64;
        Ok(mask)
    }

    fn account(
        &mut self,
        events: &[ObservationEvent],
        stats: &mut WindowStats,
    ) -> Result<Activity> {
        let mut a = Activity::default();
        let prices = self.cfg.prices;
        for event in events {
            let (id, price) = match *event {
                ObservationEvent::SpikeEmitted(spike) => {
                    a.spikes
                        .entry(spike.neuron_id)
                        .or_default()
                        .push(spike.time.0);
                    credit(&mut stats.spikes, 1)?;
                    (spike.neuron_id, prices.spike)
                }
                ObservationEvent::SynapticArrival {
                    time,
                    target,
                    synapse_id,
                    amplitude,
                    ..
                } => {
                    a.arrivals.insert(synapse_id);
                    if amplitude > 0. {
                        a.first.entry(synapse_id).or_insert(time.0);
                    }
                    let count = a.inputs.entry(target).or_default();
                    *count = count.saturating_add(1);
                    credit(&mut stats.arrivals, 1)?;
                    (target, prices.arrival)
                }
                ObservationEvent::WeightChanged { synapse_id, .. } => {
                    let e = self
                        .sim
                        .network()
                        .synapse(synapse_id)
                        .ok_or(AesmError::Invalid("missing changed edge"))?;
                    credit(&mut stats.weight_changes, 1)?;
                    (e.post(), prices.weight)
                }
                _ => continue,
            };
            self.state
                .cells
                .get_mut(&id)
                .ok_or(AesmError::Invalid("missing account"))?
                .pay(price, false, stats)?;
        }
        Ok(a)
    }
}

fn contact(
    id: SynapseId,
    pre: NeuronId,
    post: NeuronId,
    weight: f32,
    delay: u64,
) -> Result<Synapse> {
    let w = Weight::new(weight).map_err(|_| AesmError::Invalid("invalid new weight"))?;
    Synapse::new(id, pre, post, w, delay, true)
        .map_err(|_| AesmError::Invalid("invalid new contact"))
}
