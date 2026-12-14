//! Native coactivity-driven replacement at a fixed incoming contact budget.

use super::{GrowthField, SynapseProfile, SystemError, topology};
use crate::{
    core::{NeuronId, NeuronRole, SimTime, Spike, Synapse, SynapseId},
    development::{SensoryEvidence, SensoryRules, regionalization::covariance},
    learning::SpatialPlasticity,
    rng::DeterministicRng,
    runtime::Simulation,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroU64,
    sync::Arc,
};

#[derive(Clone)]
pub(super) enum Sources {
    Tissue,
    Sensory(Arc<[NeuronId]>),
}

#[derive(Clone)]
pub(super) struct Row {
    target: NeuronId,
    first_window: u64,
    slots: Vec<SynapseId>,
    support: Vec<u8>,
    sources: Sources,
    synapses: SynapseProfile,
    profile: GrowthField,
    gain: f32,
}

impl Row {
    pub fn new(
        target: NeuronId,
        edges: &[Synapse],
        sources: Sources,
        synapses: SynapseProfile,
        profile: GrowthField,
        gain: f32,
    ) -> Self {
        Self {
            target,
            first_window: 0,
            slots: edges.iter().map(Synapse::id).collect(),
            support: vec![0; edges.len()],
            sources,
            synapses,
            profile,
            gain,
        }
    }
}

pub(super) struct SynapticGrowth {
    sample: u64,
    width: u64,
    start: Option<u64>,
    last_window: Option<u64>,
    spikes: BTreeMap<NeuronId, u64>,
    rows: Vec<Row>,
}

impl SynapticGrowth {
    pub fn new(period: Option<NonZeroU64>) -> Result<Self, SystemError> {
        let sample = period.map_or(0, NonZeroU64::get);
        let width = sample
            .checked_mul(64)
            .ok_or(SystemError::Invalid("growth window time overflow"))?;
        Ok(Self {
            sample,
            width,
            start: None,
            last_window: None,
            spikes: BTreeMap::new(),
            rows: Vec::new(),
        })
    }

    pub fn is_enabled(&self) -> bool {
        self.sample != 0
    }

    pub fn extend(&mut self, mut rows: Vec<Row>, birth: SimTime) {
        if self.is_enabled() {
            for row in &mut rows {
                row.first_window = birth.0.div_ceil(self.width);
            }
            self.rows.extend(rows);
        }
    }

    pub fn clear(&mut self) {
        self.start = None;
        self.last_window = None;
        self.spikes.clear();
    }

    pub fn observe(&mut self, spikes: &[Spike]) {
        if self.rows.is_empty() || spikes.is_empty() {
            return;
        }
        let start = *self
            .start
            .get_or_insert_with(|| spikes[0].time.0 / self.width * self.width);
        for spike in spikes {
            let bit = (spike.time.0 - start) / self.sample;
            debug_assert!(bit < 64);
            *self.spikes.entry(spike.neuron_id).or_default() |= 1 << bit;
        }
    }

    pub fn boundary(&self) -> Option<SimTime> {
        self.start?.checked_add(self.width).map(SimTime)
    }

    pub fn finish_window(
        &mut self,
        simulation: &mut Simulation<SpatialPlasticity>,
        next: &mut u64,
        seed: u64,
    ) -> Result<(), SystemError> {
        const SAMPLE_LIMIT: usize = 32;
        let start = self.start.expect("open coactivity window");
        let window = start / self.width;
        let idle = self
            .last_window
            .map_or(0, |last| window.saturating_sub(last + 1))
            .min(8) as u8;
        let net = simulation.network();
        let mut next_id = *next;
        let mut rows = self.rows.clone();
        let mut removed = Vec::new();
        let mut added = Vec::new();
        let mut proposed = BTreeSet::new();
        let history = |source| self.spikes.get(&source).copied().unwrap_or(0);
        let active_tissue: Vec<_> = self
            .spikes
            .keys()
            .filter_map(|&id| net.neuron(id))
            .filter(|cell| cell.role() == Some(NeuronRole::Processing))
            .collect();
        for row in &mut rows {
            if window < row.first_window {
                continue;
            }
            let response = history(row.target);
            let slot = (window % row.slots.len() as u64) as usize;
            let post = net.neuron(row.target).unwrap();
            let lag_and_arrivals = |edge: &Synapse| {
                let lag = (edge.delay_us() / self.sample).min(64) as u32;
                let arrivals = if edge.is_enabled() {
                    history(edge.pre()).checked_shl(lag).unwrap_or(0)
                } else {
                    0
                };
                (lag, arrivals)
            };
            for (index, id) in row.slots.iter().enumerate() {
                let edge = net.synapse(*id).unwrap();
                let (lag, arrived) = lag_and_arrivals(edge);
                let support = &mut row.support[index];
                *support = support.saturating_sub(idle);
                *support = if covariance(arrived, response, lag) > 0 {
                    (*support + 1).min(8)
                } else {
                    support.saturating_sub(1)
                };
            }
            let old = net.synapse(row.slots[slot]).unwrap();
            if response == 0 || !old.is_enabled() {
                continue;
            }
            let occupied: BTreeSet<_> = net
                .incoming_synapses(row.target)
                .unwrap()
                .map(Synapse::pre)
                .collect();
            let mut rng = DeterministicRng::new(seed ^ window.rotate_left(32) ^ old.id().0);
            let old_polarity = net.neuron(old.pre()).unwrap().polarity();
            let valid = |cell: &&crate::core::Neuron| {
                cell.id() != row.target
                    && cell.polarity() == old_polarity
                    && !occupied.contains(&cell.id())
                    && !proposed.contains(&(cell.id(), row.target))
                    && cell.position().distance_to(post.position()).is_finite()
            };
            let candidates: Vec<_> = match &row.sources {
                Sources::Tissue => active_tissue.iter().copied().filter(valid).collect(),
                Sources::Sensory(ids) => ids
                    .iter()
                    .filter(|&&id| history(id) != 0)
                    .filter_map(|&id| net.neuron(id))
                    .filter(valid)
                    .collect(),
            };
            if candidates.is_empty() {
                continue;
            }
            let pool = topology::select(
                &candidates,
                post,
                SAMPLE_LIMIT.min(candidates.len()),
                row.profile,
                &mut rng,
                &occupied,
            )?;
            let evidence = |pre: NeuronId, delay: u64| {
                let lag = (delay / self.sample).min(64) as u32;
                let signal = history(pre).checked_shl(lag).unwrap_or(0);
                let redundancy = row
                    .slots
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != slot)
                    .map(|(_, id)| {
                        let (other_lag, other) = lag_and_arrivals(net.synapse(*id).unwrap());
                        covariance(signal, other, lag.max(other_lag))
                    })
                    .max()
                    .unwrap_or(0)
                    .max(0) as u16;
                let position = net.neuron(pre).unwrap().position();
                let relative_distance =
                    topology::distance(position, post.position()) / f64::from(row.profile.length);
                SensoryEvidence {
                    coincidence: covariance(signal, response, lag),
                    distance: (100. * relative_distance).round() as u32,
                    redundancy,
                }
            };
            let rules = SensoryRules {
                distance_cost: (4. * row.profile.locality).round() as u16,
                ..SensoryRules::default()
            };
            let incumbent = evidence(old.pre(), old.delay_us());
            let protection = 100 * i64::from(rules.protection) * i64::from(row.support[slot]);
            let required = (incumbent.score(&rules) + protection).max(0);
            let mut best = None;
            let mut best_score = 0;
            for pre in pool {
                let candidate = evidence(pre.id(), row.synapses.delay_us);
                let score = candidate.score(&rules);
                if candidate.coincidence > 0
                    && score > best_score
                    && (score - required) as f64 * f64::from(row.profile.adaptation) > 800.
                {
                    best_score = score;
                    best = Some(pre);
                }
            }
            if let Some(pre) = best {
                let edge = row.synapses.edge(&mut next_id, pre, row.target, row.gain)?;
                proposed.insert((pre.id(), row.target));
                removed.push(row.slots[slot]);
                row.slots[slot] = edge.id();
                row.support[slot] = 0;
                added.push(edge);
            }
        }
        if !removed.is_empty() {
            simulation.replace_synapses(&removed, added)?;
        }
        self.rows = rows;
        *next = next_id;
        self.last_window = Some(window);
        self.start = None;
        self.spikes.clear();
        Ok(())
    }
}
