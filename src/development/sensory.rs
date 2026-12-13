//! Experience-dependent receptive fields and recurrent contacts.
//!
//! The host specifies positions, polarities and ordered anatomical pools.
//! The first contacts of each pool seed the projection. No task labels,
//! regions, feature detectors or movement directions enter the model.
//!
//! Each independent 64-sample episode runs on the native spike scheduler.
//! The graph, weights, thresholds and structural support survive episodes.
//! Membrane potentials, pair traces and pending events do not. See
//! [`AdaptiveSensoryTissue::respond`] for a frozen probe.

mod circuit;
mod selection;
pub use selection::SensoryEvidence;

use std::{collections::BTreeSet, error::Error, fmt};

use crate::{core::Polarity, math::Position3D, runtime::SimulationError};

/// Anatomically reachable sources for one cell. The first entries up to
/// each budget define the initial projection. Indices are local to each list
/// of positions. Unconnected candidates remain available for replacement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SensoryPool {
    /// Receptor indices.
    pub receptors: Vec<usize>,
    /// Internal cell indices, excluding this cell.
    pub cells: Vec<usize>,
}

/// Fixed local parameters, shared across modalities. Costs are nonnegative.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SensoryRules {
    /// Number of receptor contacts per cell.
    pub receptor_inputs: usize,
    /// Number of recurrent contacts per cell, possibly zero.
    pub lateral_inputs: usize,
    /// Cost per unit of Euclidean distance.
    pub distance_cost: u16,
    /// Cost per point of redundant coincidence, in percent.
    pub redundancy_percent: u16,
    /// Extra points an alternative must pay per unit of current support.
    pub protection: u16,
    /// Allow receptor replacement.
    pub adapt_projection: bool,
    /// Allow replacement and retiming of recurrent contacts.
    pub adapt_lateral: bool,
    /// Enable native Pair-STDP within training episodes.
    pub stdp: bool,
    /// Allow threshold adaptation between training episodes.
    pub homeostasis: bool,
}

impl Default for SensoryRules {
    fn default() -> Self {
        Self {
            receptor_inputs: 4,
            lateral_inputs: 2,
            distance_cost: 2,
            redundancy_percent: 25,
            protection: 8,
            adapt_projection: true,
            adapt_lateral: true,
            stdp: true,
            homeostasis: true,
        }
    }
}

/// A source index in its own anatomical population.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SensorySource {
    /// An external receptor.
    Receptor(usize),
    /// An internal cell. Its polarity determines the sign of this contact.
    Cell(usize),
}

/// A single current contact. Returned slices are read-only.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SensoryContact {
    /// Current source.
    pub source: SensorySource,
    /// Magnitude in the native network.
    pub weight: f32,
    /// Sample lag. Zero for sensory inputs, one or two for internal ones.
    pub lag: u8,
    /// Repeated local evidence, bounded by eight.
    pub support: u8,
}

impl SensoryContact {
    fn new(source: SensorySource, lag: u8) -> Self {
        let weight = match source {
            SensorySource::Receptor(_) => 0.85,
            SensorySource::Cell(_) => 0.35,
        };
        Self {
            source,
            weight,
            lag,
            support: 0,
        }
    }
}

/// Counts of committed changes after a training episode.
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
pub struct SensoryChanges {
    /// Replaced receptor contacts.
    pub receptors: usize,
    /// Replaced internal sources.
    pub lateral: usize,
    /// Changed delay with unchanged source.
    pub retimed: usize,
    /// Existing weights updated by Pair-STDP before structural selection.
    pub weights: usize,
    /// Adjusted cell thresholds.
    pub thresholds: usize,
}

/// Observations or anatomy were rejected before any persistent mutation.
#[derive(Debug)]
pub enum SensoryError {
    /// Invalid candidate pool, budget or position.
    Anatomy(&'static str),
    /// A receptor or feedback block has the wrong number of channels.
    Shape,
    /// The native simulation rejected the episode.
    Simulation(SimulationError),
}

impl fmt::Display for SensoryError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Anatomy(msg) => write!(out, "invalid sensory anatomy: {msg}"),
            Self::Shape => {
                out.write_str("expected one history per receptor and optional feedback per cell")
            }
            Self::Simulation(e) => e.fmt(out),
        }
    }
}
impl Error for SensoryError {}
impl From<SimulationError> for SensoryError {
    fn from(error: SimulationError) -> Self {
        Self::Simulation(error)
    }
}

/// A sparse anatomical scaffold and its current learned state.
/// Clone to branch an experiment at the same developmental stage.
#[derive(Clone, Debug, PartialEq)]
pub struct AdaptiveSensoryTissue {
    receptors: Vec<Position3D>,
    cells: Vec<(Position3D, Polarity)>,
    pools: Vec<SensoryPool>,
    rules: SensoryRules,
    contacts: Vec<Vec<SensoryContact>>,
    thresholds: Vec<f32>,
    round: usize,
}

impl AdaptiveSensoryTissue {
    /// Construct a sparse tissue. Supply one candidate pool per cell.
    /// No source may occur twice in one pool and self-contacts are excluded.
    pub fn new(
        receptors: Vec<Position3D>,
        cells: Vec<(Position3D, Polarity)>,
        pools: Vec<SensoryPool>,
        rules: SensoryRules,
    ) -> Result<Self, SensoryError> {
        use SensoryError::Anatomy;
        if cells.is_empty() || cells.len() != pools.len() || rules.receptor_inputs == 0 {
            return Err(Anatomy(
                "need cells, one pool per cell and a nonzero sensory budget",
            ));
        }
        if receptors
            .iter()
            .chain(cells.iter().map(|c| &c.0))
            .any(|p| !p.is_finite())
        {
            return Err(Anatomy("non-finite coordinate"));
        }
        let mut contacts = Vec::with_capacity(cells.len());
        for (i, pool) in pools.iter().enumerate() {
            if pool.receptors.len() < rules.receptor_inputs
                || pool.cells.len() < rules.lateral_inputs
            {
                return Err(Anatomy("pool smaller than contact budget"));
            }
            for (indices, positions) in [
                (&pool.receptors, receptors.len()),
                (&pool.cells, cells.len()),
            ] {
                let mut seen = BTreeSet::new();
                if indices.iter().any(|&j| j >= positions || !seen.insert(j)) {
                    return Err(Anatomy("duplicate or unknown source"));
                }
            }
            if pool.cells.contains(&i) {
                return Err(Anatomy("self-contact"));
            }
            for pos in pool
                .receptors
                .iter()
                .map(|&j| receptors[j])
                .chain(pool.cells.iter().map(|&j| cells[j].0))
            {
                if f64::from(pos.distance_to(cells[i].0)) * 100.0 > f64::from(u32::MAX) {
                    return Err(Anatomy("distance outside fixed-point range"));
                }
            }
            let sensor = pool
                .receptors
                .iter()
                .take(rules.receptor_inputs)
                .map(|&j| SensoryContact::new(SensorySource::Receptor(j), 0));
            let lateral = pool
                .cells
                .iter()
                .take(rules.lateral_inputs)
                .map(|&j| SensoryContact::new(SensorySource::Cell(j), 1));
            contacts.push(sensor.chain(lateral).collect());
        }
        let thresholds = vec![1.5; cells.len()];
        Ok(Self {
            receptors,
            cells,
            pools,
            rules,
            contacts,
            thresholds,
            round: 0,
        })
    }

    /// Convenience constructor for small experiments. For each cell, take
    /// the nearest candidates in 3D, breaking ties by source index. For large
    /// populations, use [`Self::new`] with externally indexed sparse pools.
    pub fn nearest(
        receptors: Vec<Position3D>,
        cells: Vec<(Position3D, Polarity)>,
        receptor_candidates: usize,
        lateral_candidates: usize,
        rules: SensoryRules,
    ) -> Result<Self, SensoryError> {
        if receptor_candidates > receptors.len() || lateral_candidates >= cells.len() {
            return Err(SensoryError::Anatomy("too few distinct candidate sources"));
        }
        let pools = cells
            .iter()
            .enumerate()
            .map(|(i, &(p, _))| {
                let mut r: Vec<_> = (0..receptors.len()).collect();
                r.sort_by(|&a, &b| {
                    p.distance_to(receptors[a])
                        .total_cmp(&p.distance_to(receptors[b]))
                });
                r.truncate(receptor_candidates);
                let mut c: Vec<_> = (0..cells.len()).filter(|&j| j != i).collect();
                c.sort_by(|&a, &b| {
                    p.distance_to(cells[a].0)
                        .total_cmp(&p.distance_to(cells[b].0))
                });
                c.truncate(lateral_candidates);
                SensoryPool {
                    receptors: r,
                    cells: c,
                }
            })
            .collect();
        Self::new(receptors, cells, pools, rules)
    }

    /// One row per target, with receptor contacts first.
    pub fn incoming(&self) -> impl ExactSizeIterator<Item = &[SensoryContact]> {
        self.contacts.iter().map(Vec::as_slice)
    }

    /// Current firing thresholds, in cell order.
    pub fn thresholds(&self) -> &[f32] {
        &self.thresholds
    }

    /// Run 64 samples with frozen weights, thresholds and connectivity.
    /// Bit zero is earliest. Optional input to internal cells can carry
    /// feedback from another population. Returns one spike history per cell.
    pub fn respond(
        &self,
        receptors: &[u64],
        feedback: Option<&[u64]>,
    ) -> Result<Vec<u64>, SensoryError> {
        self.run_episode(receptors, feedback, false)
            .map(|(spikes, _)| spikes)
    }

    /// Run one training episode. All structural decisions see the same spike
    /// histories. The returned spikes precede the end-of-episode rewiring.
    pub fn develop(
        &mut self,
        receptors: &[u64],
        feedback: Option<&[u64]>,
    ) -> Result<(Vec<u64>, SensoryChanges), SensoryError> {
        let (spikes, network) = self.run_episode(receptors, feedback, self.rules.stdp)?;
        let mut changes = SensoryChanges::default();
        for (edge, synapse) in self.contacts.iter_mut().flatten().zip(network.synapses()) {
            let next = synapse.weight().get();
            changes.weights += usize::from(edge.weight != next);
            edge.weight = next;
        }
        if self.rules.homeostasis {
            for (threshold, history) in self.thresholds.iter_mut().zip(&spikes) {
                let next = match history.count_ones() {
                    0..=3 => (*threshold - 0.05).max(0.75),
                    20.. => (*threshold + 0.05).min(2.5),
                    _ => *threshold,
                };
                changes.thresholds += usize::from(*threshold != next);
                *threshold = next;
            }
        }
        self.rewire(receptors, &spikes, &mut changes);
        self.round = self.round.wrapping_add(1);
        Ok((spikes, changes))
    }
}
