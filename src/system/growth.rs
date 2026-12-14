//! Native coactivity-driven replacement at a fixed incoming contact budget.

use super::{GrowthField, SynapseProfile, SystemError, topology};
use crate::{
    core::{Network, Neuron, NeuronId, NeuronRole, Polarity, SimTime, Spike, Synapse, SynapseId},
    development::{SensoryEvidence, SensoryRules, regionalization::covariance},
    learning::SpatialPlasticity,
    primitives::Weight,
    rng::DeterministicRng,
    runtime::Simulation,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    num::{NonZeroU8, NonZeroU16, NonZeroU64},
    sync::Arc,
};

/// Limits optional excitatory replacement in the positive x direction.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DirectedGrowthConfig {
    /// Minimum positive displacement along x, in geometry units.
    pub min_dx: f32,
    /// Maximum Euclidean distance, in geometry units.
    pub max_distance: f32,
    /// Total number of successful replacements allowed per cell.
    pub replacements_per_cell: usize,
    /// Largest number of occupied target bins that allows replacement.
    pub max_active_bins: u32,
}

impl DirectedGrowthConfig {
    fn validate(self) -> Result<(), SystemError> {
        if !self.min_dx.is_finite()
            || self.min_dx <= 0.
            || !self.max_distance.is_finite()
            || self.max_distance < self.min_dx
            || self.replacements_per_cell == 0
            || !(1..=64).contains(&self.max_active_bins)
        {
            return Err(SystemError::Invalid("invalid directed growth limits"));
        }
        Ok(())
    }

    fn candidates<'a>(self, sources: &'a [&Neuron], target: &Neuron) -> &'a [&'a Neuron] {
        let x = f64::from(target.position().x);
        let lower = x - f64::from(self.max_distance);
        let upper = x - f64::from(self.min_dx);
        let from = sources.partition_point(|cell| f64::from(cell.position().x) < lower);
        let to = sources.partition_point(|cell| f64::from(cell.position().x) <= upper);
        &sources[from..to]
    }

    fn admits(self, source: &Neuron, target: &Neuron) -> bool {
        let dx = f64::from(target.position().x) - f64::from(source.position().x);
        dx >= f64::from(self.min_dx)
            && topology::distance(source.position(), target.position())
                <= f64::from(self.max_distance)
    }
}

/// Local weight competition after a target has used its directed growth budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GrowthCompetitionConfig {
    /// Largest fraction of a frozen donor's current weight transferred per window.
    pub fraction: f32,
    /// Number of windows of positive covariance required for a new contact.
    pub confirmations: NonZeroU8,
}

impl GrowthCompetitionConfig {
    fn transfer(
        self,
        row: &Row,
        network: &Network,
        directed: DirectedGrowthConfig,
        response: u64,
        maximum: f32,
        arrivals: impl Fn(&Synapse) -> (u32, u64),
    ) -> Option<[(SynapseId, Weight); 2]> {
        let post = network.neuron(row.target).unwrap();
        let (receiver, receiver_matches, _) = row
            .slots
            .iter()
            .zip(&row.confirmations)
            .filter_map(|(&id, &confirmations)| {
                let edge = network.synapse(id).unwrap();
                if id <= row.last_initial_contact
                    || confirmations < self.confirmations.get()
                    || !edge.is_plastic()
                    || edge.weight().get() >= maximum
                {
                    return None;
                }
                let source = network.neuron(edge.pre()).unwrap();
                if source.polarity() != Polarity::Excitatory || !directed.admits(source, post) {
                    return None;
                }
                let (lag, signal) = arrivals(edge);
                (covariance(signal, response, lag) > 0).then_some((
                    edge,
                    signal & response,
                    confirmations,
                ))
            })
            .max_by_key(|&(_, matches, confirmations)| (matches.count_ones(), confirmations))?;
        let (donor, _) = row
            .slots
            .iter()
            .filter_map(|&id| {
                let edge = network.synapse(id).unwrap();
                if id > row.last_initial_contact
                    || edge.is_plastic()
                    || edge.weight() == Weight::ZERO
                {
                    return None;
                }
                let source = network.neuron(edge.pre()).unwrap();
                if source.polarity() != Polarity::Excitatory || !directed.admits(source, post) {
                    return None;
                }
                let (_, signal) = arrivals(edge);
                let matches = signal & response;
                (matches != 0 && matches & !receiver_matches == 0)
                    .then_some((edge, matches.count_ones()))
            })
            .max_by(|(a, a_matches), (b, b_matches)| {
                a_matches
                    .cmp(b_matches)
                    .then_with(|| a.weight().get().total_cmp(&b.weight().get()))
            })?;
        let old = f64::from(donor.weight().get());
        let new = f64::from(receiver.weight().get());
        let movement = (old * f64::from(self.fraction)).min(f64::from(maximum) - new);
        let reduced = Weight::from_valid((old - movement) as f32);
        let increased = Weight::from_valid((new + movement) as f32);
        (reduced < donor.weight() && increased > receiver.weight())
            .then_some([(donor.id(), reduced), (receiver.id(), increased)])
    }
}

#[derive(Clone)]
pub(super) enum Sources {
    Tissue,
    Sensory(Arc<[NeuronId]>),
}

#[derive(Clone, Copy)]
struct GrowthProtection {
    observation_windows: NonZeroU16,
    confirmations: Option<NonZeroU8>,
}

#[derive(Clone)]
pub(super) struct Row {
    target: NeuronId,
    first_window: u64,
    replacements: usize,
    observed_windows: u16,
    last_initial_contact: SynapseId,
    slots: Vec<SynapseId>,
    support: Vec<u8>,
    confirmations: Vec<u8>,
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
            replacements: 0,
            observed_windows: 0,
            last_initial_contact: edges
                .iter()
                .map(Synapse::id)
                .max()
                .expect("nonempty growth row"),
            slots: edges.iter().map(Synapse::id).collect(),
            support: vec![0; edges.len()],
            confirmations: vec![0; edges.len()],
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
    directed: Option<DirectedGrowthConfig>,
    protection: Option<GrowthProtection>,
    evidence_weight_gain: f32,
    competition: Option<GrowthCompetitionConfig>,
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
            directed: None,
            protection: None,
            evidence_weight_gain: 0.,
            competition: None,
        })
    }

    pub fn set_directed(&mut self, config: DirectedGrowthConfig) -> Result<(), SystemError> {
        config.validate()?;
        self.directed = Some(config);
        Ok(())
    }

    pub fn protect(&mut self, observation_windows: NonZeroU16, confirmations: Option<NonZeroU8>) {
        self.protection = Some(GrowthProtection {
            observation_windows,
            confirmations,
        });
    }

    pub fn set_evidence_weight_gain(&mut self, gain: f32) -> Result<(), SystemError> {
        if !(0. ..=1.).contains(&gain) {
            return Err(SystemError::Invalid("growth weight gain must be in [0, 1]"));
        }
        self.evidence_weight_gain = gain;
        Ok(())
    }

    pub fn set_competition(&mut self, config: GrowthCompetitionConfig) -> Result<(), SystemError> {
        if !(config.fraction > 0. && config.fraction <= 1.) {
            return Err(SystemError::Invalid(
                "growth competition fraction must be in (0, 1]",
            ));
        }
        self.competition = Some(config);
        Ok(())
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
        let mut weights = Vec::new();
        let mut proposed = BTreeSet::new();
        let history = |source| self.spikes.get(&source).copied().unwrap_or(0);
        let mut active_tissue: Vec<_> = self
            .spikes
            .keys()
            .filter_map(|&id| net.neuron(id))
            .filter(|cell| cell.role() == Some(NeuronRole::Processing))
            .collect();
        if self.directed.is_some() {
            active_tissue.sort_unstable_by(|a, b| {
                a.position()
                    .x
                    .total_cmp(&b.position().x)
                    .then(a.id().cmp(&b.id()))
            });
        }
        for row in &mut rows {
            if window < row.first_window {
                continue;
            }
            let response = history(row.target);
            let directed = self
                .directed
                .filter(|_| matches!(row.sources, Sources::Tissue));
            let competition = self.competition.filter(|_| directed.is_some());
            let spent =
                directed.is_some_and(|config| row.replacements >= config.replacements_per_cell);
            if (spent && competition.is_none())
                || directed.is_some_and(|config| response.count_ones() > config.max_active_bins)
            {
                continue;
            }
            let protection = self.protection.filter(|_| directed.is_some());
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
                let agrees = covariance(arrived, response, lag) > 0;
                if agrees
                    && (competition.is_some()
                        || protection.is_some_and(|p| p.confirmations.is_some()))
                {
                    row.confirmations[index] = row.confirmations[index].saturating_add(1);
                }
                *support = if agrees {
                    (*support + 1).min(8)
                } else {
                    support.saturating_sub(1)
                };
            }
            if spent {
                if let (Some(competition), Some(directed), Some(rule)) = (
                    competition,
                    directed,
                    simulation.plasticity_rule().rule_for(row.target),
                ) && let Some(updates) = competition.transfer(
                    row,
                    net,
                    directed,
                    response,
                    rule.maximum_weight(),
                    lag_and_arrivals,
                ) {
                    weights.extend(updates);
                }
                continue;
            }
            let first_slot = (window % row.slots.len() as u64) as usize;
            let slot = if let Some(protection) = protection {
                if response == 0 {
                    continue;
                }
                if row.observed_windows < protection.observation_windows.get() {
                    row.observed_windows += 1;
                    continue;
                }
                let Some(slot) = (0..row.slots.len())
                    .map(|offset| (first_slot + offset) % row.slots.len())
                    .find(|&slot| {
                        let edge = net.synapse(row.slots[slot]).unwrap();
                        let unused = match protection.confirmations {
                            Some(count) => row.confirmations[slot] < count.get(),
                            None => edge.transmission_count() == 0 && history(edge.pre()) == 0,
                        };
                        edge.is_enabled()
                            && unused
                            && net.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
                    })
                else {
                    continue;
                };
                slot
            } else {
                first_slot
            };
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
            if directed.is_some() && old_polarity != Polarity::Excitatory {
                continue;
            }
            let valid = |cell: &&crate::core::Neuron| {
                cell.id() != row.target
                    && cell.polarity() == old_polarity
                    && !occupied.contains(&cell.id())
                    && !proposed.contains(&(cell.id(), row.target))
                    && cell.position().distance_to(post.position()).is_finite()
                    && directed.is_none_or(|config| config.admits(cell, post))
            };
            let candidates: Vec<_> = match &row.sources {
                Sources::Tissue => directed
                    .map_or(active_tissue.as_slice(), |config| {
                        config.candidates(&active_tissue, post)
                    })
                    .iter()
                    .copied()
                    .filter(valid)
                    .collect(),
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
                let mut profile = row.synapses;
                let lag = (profile.delay_us / self.sample).min(64) as u32;
                if directed.is_some()
                    && profile.plastic
                    && self.evidence_weight_gain > 0.
                    && let Some(rule) = simulation.plasticity_rule().rule_for(row.target)
                {
                    let observed = response.checked_shr(lag).unwrap_or(0);
                    let coincident = (history(pre.id()) & observed).count_ones();
                    if coincident >= 2 {
                        let coverage = coincident as f32 / observed.count_ones() as f32;
                        let ceiling = rule.maximum_weight().max(profile.weight);
                        profile.weight +=
                            (ceiling - profile.weight) * coverage * self.evidence_weight_gain;
                        profile.weight = profile.weight.min(ceiling);
                    }
                }
                let edge = profile.edge(&mut next_id, pre, row.target, row.gain)?;
                proposed.insert((pre.id(), row.target));
                removed.push(row.slots[slot]);
                row.slots[slot] = edge.id();
                row.support[slot] = 0;
                row.confirmations[slot] = 0;
                if directed.is_some() {
                    row.replacements += 1;
                }
                added.push(edge);
            }
        }
        if !removed.is_empty() || !weights.is_empty() {
            simulation.apply_growth_changes(&removed, added, &weights)?;
        }
        self.rows = rows;
        *next = next_id;
        self.last_window = Some(window);
        self.start = None;
        self.spikes.clear();
        Ok(())
    }
}
