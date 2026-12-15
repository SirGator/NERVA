//! Native coactivity-driven replacement at a fixed incoming contact budget.

use super::{DevelopmentField, GrowthField, SynapseProfile, SystemError, topology};
use crate::{
    core::{
        Network, Neuron, NeuronId, NeuronRole, Polarity, ShortTermConfig, SimTime, Spike, Synapse,
        SynapseId,
    },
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
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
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

/// Limits optional excitatory replacement by Euclidean distance in any direction.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct RadialGrowthConfig {
    /// Minimum Euclidean distance, in geometry units.
    pub min_distance: f32,
    /// Maximum Euclidean distance, in geometry units.
    pub max_distance: f32,
    /// Total number of successful replacements allowed per cell.
    pub replacements_per_cell: usize,
    /// Largest number of occupied target bins that allows replacement.
    pub max_active_bins: u32,
}

/// Local regulation at the boundary of each observed growth window.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct TissueRegulationConfig {
    /// Optional upper bound on the sum of incoming excitatory tissue weights.
    pub excitatory_budget: Option<f32>,
    /// Inhibitory weight step per unit of signed occupied-bin fraction error.
    pub inhibitory_step: f32,
    /// Desired occupied bins out of 64 in a target's local window.
    pub target_active_bins: u32,
}

impl TissueRegulationConfig {
    fn validate(self) -> Result<(), SystemError> {
        if self
            .excitatory_budget
            .is_some_and(|x| !x.is_finite() || x <= 0.)
            || !self.inhibitory_step.is_finite()
            || self.inhibitory_step < 0.
            || self.target_active_bins > 64
        {
            return Err(SystemError::Invalid("invalid local tissue regulation"));
        }
        Ok(())
    }

    fn regulate(
        self,
        network: &Network,
        targets: impl Iterator<Item = NeuronId>,
        history: impl Fn(NeuronId) -> u64,
        removed: &[SynapseId],
        added: &mut [Synapse],
        weights: &mut Vec<(SynapseId, Weight)>,
    ) -> Result<(), SystemError> {
        let removed: BTreeSet<_> = removed.iter().copied().collect();
        let new_by_target: BTreeMap<_, _> = added
            .iter()
            .enumerate()
            .filter(|(_, edge)| {
                let source = network.neuron(edge.pre()).unwrap();
                source.role() == Some(NeuronRole::Processing)
                    && source.polarity() == Polarity::Excitatory
            })
            .map(|(index, edge)| (edge.post(), index))
            .collect();
        let mut edits: BTreeMap<_, _> = weights.drain(..).collect();
        for target in targets {
            let incoming = network.incoming_synapses(target).unwrap().filter(|edge| {
                edge.is_enabled()
                    && !removed.contains(&edge.id())
                    && network.neuron(edge.pre()).unwrap().role() == Some(NeuronRole::Processing)
            });
            let mut positive = Vec::new();
            let error = (f64::from(history(target).count_ones())
                - f64::from(self.target_active_bins))
                / 64.;
            for edge in incoming {
                let old = edits
                    .get(&edge.id())
                    .copied()
                    .unwrap_or_else(|| edge.weight());
                match network.neuron(edge.pre()).unwrap().polarity() {
                    Polarity::Excitatory if self.excitatory_budget.is_some() => {
                        positive.push((edge.id(), old))
                    }
                    Polarity::Inhibitory
                        if self.inhibitory_step > 0. && error != 0. && history(edge.pre()) != 0 =>
                    {
                        let requested =
                            f64::from(old.get()) + f64::from(self.inhibitory_step) * error;
                        let weight = Weight::from_valid(requested.clamp(0.1, 2.) as f32);
                        if old != weight {
                            edits.insert(edge.id(), weight);
                        }
                    }
                    _ => {}
                }
            }
            if let Some(budget) = self.excitatory_budget {
                // Bounded tissue growth forms at most one excitatory edge per
                // target in a window. Include it in the same row projection.
                let new_edge = new_by_target.get(&target).map(|&index| &mut added[index]);
                let new_weight = new_edge
                    .as_ref()
                    .map_or(0., |edge| f64::from(edge.weight().get()));
                let total = new_weight
                    + positive
                        .iter()
                        .map(|(_, weight)| f64::from(weight.get()))
                        .sum::<f64>();
                if total > f64::from(budget) {
                    let scale = f64::from(budget) / total;
                    for (id, old) in positive {
                        let next = Weight::from_valid((f64::from(old.get()) * scale) as f32);
                        if old != next {
                            edits.insert(id, next);
                        }
                    }
                    if let Some(edge) = new_edge {
                        edge.set_weight(Weight::from_valid((new_weight * scale) as f32))
                            .map_err(crate::runtime::SimulationError::InvalidNetworkMutation)?;
                    }
                }
            }
        }
        weights.extend(edits);
        Ok(())
    }
}

#[derive(Clone, Copy)]
enum Reach {
    Forward { min_dx: f32 },
    Radial { min_distance: f32 },
}

#[derive(Clone, Copy)]
struct TissueGrowth {
    reach: Reach,
    max_distance: f32,
    replacements_per_cell: usize,
    max_active_bins: u32,
}

impl TissueGrowth {
    fn validate(self) -> Result<(), SystemError> {
        let valid_reach = match self.reach {
            Reach::Forward { min_dx } => min_dx > 0. && min_dx <= self.max_distance,
            Reach::Radial { min_distance } => (0. ..=self.max_distance).contains(&min_distance),
        };
        if valid_reach
            && self.max_distance.is_finite()
            && self.max_distance > 0.
            && self.replacements_per_cell > 0
            && (1..=64).contains(&self.max_active_bins)
        {
            Ok(())
        } else {
            Err(SystemError::Invalid("invalid bounded tissue growth limits"))
        }
    }

    fn candidates<'a>(self, sources: &'a [&Neuron], target: &Neuron) -> &'a [&'a Neuron] {
        let x = f64::from(target.position().x);
        let lower = x - f64::from(self.max_distance);
        let upper = match self.reach {
            Reach::Forward { min_dx } => x - f64::from(min_dx),
            Reach::Radial { .. } => x + f64::from(self.max_distance),
        };
        let from = sources.partition_point(|cell| f64::from(cell.position().x) < lower);
        let to = sources.partition_point(|cell| f64::from(cell.position().x) <= upper);
        &sources[from..to]
    }

    fn admits(self, source: &Neuron, target: &Neuron) -> bool {
        let distance = topology::distance(source.position(), target.position());
        distance <= f64::from(self.max_distance)
            && match self.reach {
                Reach::Forward { min_dx } => {
                    let dx = f64::from(target.position().x) - f64::from(source.position().x);
                    dx >= f64::from(min_dx)
                }
                Reach::Radial { min_distance } => distance >= f64::from(min_distance),
            }
    }
}

/// Local weight competition after a target has used its growth budget.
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
        growth: TissueGrowth,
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
                if source.polarity() != Polarity::Excitatory || !growth.admits(source, post) {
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
                if source.polarity() != Polarity::Excitatory || !growth.admits(source, post) {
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
    tissue_growth: Option<TissueGrowth>,
    field: Option<DevelopmentField>,
    protection: Option<GrowthProtection>,
    require_temporal_lead: bool,
    evidence_weight_gain: f32,
    competition: Option<GrowthCompetitionConfig>,
    regulation: Option<TissueRegulationConfig>,
    tissue_release: Option<ShortTermConfig>,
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
            tissue_growth: None,
            field: None,
            protection: None,
            require_temporal_lead: false,
            evidence_weight_gain: 0.,
            competition: None,
            regulation: None,
            tissue_release: None,
        })
    }

    pub fn set_directed(&mut self, config: DirectedGrowthConfig) -> Result<(), SystemError> {
        self.set_tissue_growth(TissueGrowth {
            reach: Reach::Forward {
                min_dx: config.min_dx,
            },
            max_distance: config.max_distance,
            replacements_per_cell: config.replacements_per_cell,
            max_active_bins: config.max_active_bins,
        })
    }

    pub fn set_radial(&mut self, config: RadialGrowthConfig) -> Result<(), SystemError> {
        self.set_tissue_growth(TissueGrowth {
            reach: Reach::Radial {
                min_distance: config.min_distance,
            },
            max_distance: config.max_distance,
            replacements_per_cell: config.replacements_per_cell,
            max_active_bins: config.max_active_bins,
        })
    }

    fn set_tissue_growth(&mut self, config: TissueGrowth) -> Result<(), SystemError> {
        config.validate()?;
        self.tissue_growth = Some(config);
        Ok(())
    }

    pub fn set_field(&mut self, field: DevelopmentField) -> Result<(), SystemError> {
        if !self.is_enabled() || self.field.is_some() {
            return Err(SystemError::Invalid(
                "expected active growth windows and no existing field",
            ));
        }
        self.field = Some(field);
        Ok(())
    }

    pub fn field(&self) -> Option<&DevelopmentField> {
        self.field.as_ref()
    }

    pub fn protect(&mut self, observation_windows: NonZeroU16, confirmations: Option<NonZeroU8>) {
        self.protection = Some(GrowthProtection {
            observation_windows,
            confirmations,
        });
    }

    pub fn require_temporal_lead(&mut self) {
        self.require_temporal_lead = true;
    }

    pub fn set_regulation(&mut self, config: TissueRegulationConfig) -> Result<(), SystemError> {
        config.validate()?;
        self.regulation = Some(config);
        Ok(())
    }

    pub fn set_tissue_release(&mut self, config: ShortTermConfig) {
        self.tissue_release = Some(config);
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
        if self.tissue_growth.is_some() {
            active_tissue.sort_unstable_by(|a, b| {
                a.position()
                    .x
                    .total_cmp(&b.position().x)
                    .then(a.id().cmp(&b.id()))
            });
        }
        let mut field = self.field.clone();
        let mut requests = Vec::new();
        let mut proposals = Vec::new();
        for (row_index, row) in rows.iter_mut().enumerate() {
            if window < row.first_window {
                continue;
            }
            let response = history(row.target);
            let bounded = self
                .tissue_growth
                .filter(|_| matches!(row.sources, Sources::Tissue));
            let competition = self.competition.filter(|_| bounded.is_some());
            let spent =
                bounded.is_some_and(|config| row.replacements >= config.replacements_per_cell);
            if (spent && competition.is_none())
                || bounded.is_some_and(|config| response.count_ones() > config.max_active_bins)
            {
                continue;
            }
            let protection = self.protection.filter(|_| bounded.is_some());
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
                if let (Some(competition), Some(growth), Some(rule)) = (
                    competition,
                    bounded,
                    simulation.plasticity_rule().rule_for(row.target),
                ) && let Some(updates) = competition.transfer(
                    row,
                    net,
                    growth,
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
            if bounded.is_some() && old_polarity != Polarity::Excitatory {
                continue;
            }
            let valid = |cell: &&crate::core::Neuron| {
                cell.id() != row.target
                    && cell.polarity() == old_polarity
                    && !occupied.contains(&cell.id())
                    && !proposed.contains(&(cell.id(), row.target))
                    && cell.position().distance_to(post.position()).is_finite()
                    && bounded.is_none_or(|config| config.admits(cell, post))
            };
            let mut candidates: Vec<_> = match &row.sources {
                Sources::Tissue => bounded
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
            if bounded.is_some_and(|config| matches!(config.reach, Reach::Radial { .. })) {
                // The slab shortlists candidates. IDs make seeded draws independent
                // of their order along the indexing axis.
                candidates.sort_unstable_by_key(|cell| cell.id());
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
            let lead_lag = (row.synapses.delay_us / self.sample).clamp(1, 64) as u32;
            let mut best = None;
            let mut best_score = 0;
            for pre in pool {
                let candidate = evidence(pre.id(), row.synapses.delay_us);
                let score = candidate.score(&rules);
                if candidate.coincidence > 0
                    && score > best_score
                    && (score - required) as f64 * f64::from(row.profile.adaptation) > 800.
                    && (!self.require_temporal_lead
                        || bounded.is_none()
                        || leads(history(pre.id()), response, lead_lag))
                {
                    best_score = score;
                    best = Some(pre);
                }
            }
            if let Some(pre) = best {
                let mut profile = row.synapses;
                if matches!(row.sources, Sources::Tissue)
                    && pre.polarity() == Polarity::Excitatory
                    && let Some(release) = self.tissue_release
                {
                    profile.short_term = Some(release);
                }
                let lag = (profile.delay_us / self.sample).min(64) as u32;
                if bounded.is_some()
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
                let request =
                    (field.is_some() && matches!(row.sources, Sources::Tissue)).then(|| {
                        requests.push((row.target, post.position()));
                        requests.len() - 1
                    });
                proposed.insert((pre.id(), row.target));
                proposals.push((row_index, slot, pre, profile, request, bounded.is_some()));
            }
        }
        // Only successful local proposals compete. Stage supply, slots and IDs
        // together until the simulation has accepted the entire mutation.
        let grants = field.as_mut().map(|f| {
            f.replenish(self.last_window.map(|last| window.saturating_sub(last)));
            f.allocate(&requests, seed, window)
        });
        for (index, slot, pre, profile, request, bounded) in proposals {
            if let (Some(i), Some(winners)) = (request, &grants)
                && !winners[i]
            {
                continue;
            }
            let row = &mut rows[index];
            let edge = profile.edge(&mut next_id, pre, row.target, row.gain)?;
            removed.push(row.slots[slot]);
            row.slots[slot] = edge.id();
            row.support[slot] = 0;
            row.confirmations[slot] = 0;
            if bounded {
                row.replacements += 1;
            }
            added.push(edge);
        }
        if let Some(regulation) = self.regulation
            && self.tissue_growth.is_some()
        {
            regulation.regulate(
                net,
                rows.iter()
                    .filter(|row| {
                        matches!(row.sources, Sources::Tissue) && window >= row.first_window
                    })
                    .map(|row| row.target),
                history,
                &removed,
                &mut added,
                &mut weights,
            )?;
        }
        if !removed.is_empty() || !weights.is_empty() {
            simulation.apply_growth_changes(&removed, added, &weights)?;
        }
        self.field = field;
        self.rows = rows;
        *next = next_id;
        self.last_window = Some(window);
        self.start = None;
        self.spikes.clear();
        Ok(())
    }
}

fn leads(source: u64, target: u64, lag: u32) -> bool {
    let forward = covariance(source.checked_shl(lag).unwrap_or(0), target, lag);
    let backward = covariance(target.checked_shl(lag).unwrap_or(0), source, lag);
    forward > backward.max(0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{config::NeuronConfig, math::Position3D};

    #[test]
    fn tissue_regulation_projects_surviving_and_new_excitation_together() {
        let target = NeuronId(4);
        let mut network = Network::new();
        for id in 0..=5 {
            let polarity = if id == 2 {
                Polarity::Inhibitory
            } else {
                Polarity::Excitatory
            };
            let role = if id == 5 {
                NeuronRole::Sensory
            } else {
                NeuronRole::Processing
            };
            network
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::ORIGIN,
                        polarity,
                        Some(role),
                        NeuronConfig::default(),
                        SimTime(0),
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let edge = |source, weight| {
            Synapse::new(
                SynapseId(source),
                NeuronId(source),
                target,
                Weight::from_valid(weight),
                1_000,
                true,
            )
            .unwrap()
        };
        network.add_synapse(edge(0, 0.6)).unwrap();
        network.add_synapse(edge(1, 0.9)).unwrap();
        network.add_synapse(edge(2, 0.4)).unwrap();
        let mut added = [edge(3, 0.5), edge(5, 0.9)];
        let mut weights = vec![(SynapseId(0), Weight::from_valid(1.))];
        TissueRegulationConfig {
            excitatory_budget: Some(0.75),
            inhibitory_step: 0.8,
            target_active_bins: 4,
        }
        .regulate(
            &network,
            std::iter::once(target),
            |id| match id.0 {
                4 => 0xff,
                2 => 1,
                _ => 0,
            },
            &[SynapseId(1)],
            &mut added,
            &mut weights,
        )
        .unwrap();

        assert_eq!(weights.len(), 2);
        assert_eq!(weights[0], (SynapseId(0), Weight::from_valid(0.5)));
        assert_eq!(weights[1].0, SynapseId(2));
        assert!((weights[1].1.get() - 0.45).abs() < 1e-6);
        assert_eq!(added[0].weight(), Weight::from_valid(0.25));
        assert_eq!(added[1].weight(), Weight::from_valid(0.9));
    }

    #[test]
    fn temporal_lead_distinguishes_precedence_from_symmetric_coactivity() {
        let target = (3..60).step_by(4).fold(0, |bits, bin| bits | 1_u64 << bin);
        let earlier = target >> 1;
        let later = target << 1;
        let symmetric = earlier | later;
        assert!(covariance(symmetric << 1, target, 1) > 0);
        assert!(leads(earlier, target, 1));
        assert!(!leads(later, target, 1));
        assert!(!leads(symmetric, target, 1));
        assert!(!leads(target, symmetric, 1));
    }
}
