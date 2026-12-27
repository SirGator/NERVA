//! Formation of missing incoming contacts from local, lagged activity covariance.
use super::plan::sources_in_x_range;
use crate::{
    core::{Network, NeuronId, SimTime, Synapse, SynapseError, SynapseId},
    primitives::Weight,
    runtime::iterative::{IterativeExecution, StructuralPlan},
};
use std::{collections::BTreeSet, error::Error, fmt};

/// Spatial and evidence budgets for one observation window.
#[derive(Clone, Copy, Debug)]
pub struct ActivityFormationConfig {
    pub radius: f32,
    pub candidates_per_target: usize,
    pub min_samples: usize,
    pub min_covariance: f64,
    pub max_new_synapses: usize,
    pub initial_weight: Weight,
    pub delay_us: u64,
}

/// A rejected configuration, observation or proposed contact.
#[derive(Debug)]
pub enum ActivityFormationError {
    InvalidConfig,
    ContinuousExecutionRequired,
    UnknownCell(NeuronId),
    LayoutChanged(NeuronId),
    InvalidActivity,
    RepeatedOrEarlierTime,
    SampleCountExhausted,
    SynapseIdExhausted,
    Synapse(SynapseError),
}

impl fmt::Display for ActivityFormationError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidConfig => out.write_str("invalid activity-based formation configuration"),
            Self::ContinuousExecutionRequired => {
                out.write_str("formation requires continuous execution")
            }
            Self::UnknownCell(id) => write!(out, "formation cell {id:?} is missing"),
            Self::LayoutChanged(id) => write!(
                out,
                "formation cell {id:?} changed rows; rebind the observation window"
            ),
            Self::InvalidActivity => out.write_str("formation requires finite activity"),
            Self::RepeatedOrEarlierTime => {
                out.write_str("formation observations must advance in time")
            }
            Self::SampleCountExhausted => out.write_str("formation sample count exhausted"),
            Self::SynapseIdExhausted => out.write_str("formation synapse identities exhausted"),
            Self::Synapse(error) => error.fmt(out),
        }
    }
}

impl Error for ActivityFormationError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Synapse(error) => Some(error),
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Cell {
    id: NeuronId,
    row: usize,
}

struct Source {
    cell: Cell,
    mean: f64,
    co_moment: f64,
}

struct Site {
    target: Cell,
    mean: f64,
    sources: Vec<Source>,
}

/// Evidence for nearby source/target pairs whose direct contact is absent.
///
/// The caller supplies eligible receiver IDs. Nearest missing sources are
/// chosen by distance, then stable ID, within the configured per-target cap.
/// During observation, only these pairs are tracked. A proposed source is
/// selected by the centered covariance of its previous activity magnitude
/// and the receiver's current activity magnitude. A constant high activity
/// alone supplies no evidence. No gradients or external scores are needed.
pub struct ActivityFormation {
    config: ActivityFormationConfig,
    sites: Vec<Site>,
    samples: usize,
    last_time: SimTime,
}

impl ActivityFormation {
    /// Bind a window to the current Fast row layout. Existing connections
    /// include disabled and zero-weight contacts. Bind a new observer after
    /// a change to the row layout or the desired set of candidate locations.
    pub fn new(
        execution: &IterativeExecution,
        targets: &[NeuronId],
        config: ActivityFormationConfig,
    ) -> Result<Self, ActivityFormationError> {
        if !config.radius.is_finite()
            || config.radius <= 0.0
            || config.candidates_per_target == 0
            || config.min_samples < 2
            || !config.min_covariance.is_finite()
            || config.min_covariance <= 0.0
            || config.max_new_synapses == 0
            || config.initial_weight.get() <= 0.0
            || config.delay_us == 0
        {
            return Err(ActivityFormationError::InvalidConfig);
        }
        if execution.continuous_params().is_none() {
            return Err(ActivityFormationError::ContinuousExecutionRequired);
        }

        let network = execution.network();
        let targets: BTreeSet<_> = targets.iter().copied().collect();
        let mut spatial: Vec<_> = network.neurons().collect();
        spatial.sort_unstable_by(|a, b| a.position().x.total_cmp(&b.position().x));
        let bind = |id| {
            let row = execution
                .edges()
                .row_of(id)
                .ok_or(ActivityFormationError::UnknownCell(id))?;
            Ok(Cell { id, row })
        };
        let mut sites = Vec::with_capacity(targets.len());
        for id in targets {
            let target = bind(id)?;
            let position = network
                .neuron(id)
                .ok_or(ActivityFormationError::UnknownCell(id))?
                .position();
            let incoming = incoming_sources(network, id);
            let mut candidates: Vec<_> = sources_in_x_range(&spatial, position.x, config.radius)
                .iter()
                .filter(|cell| cell.id() != id && !incoming.contains(&cell.id()))
                .filter_map(|cell| {
                    let distance = position.distance_to(cell.position());
                    (distance <= config.radius).then_some((distance, cell.id()))
                })
                .collect();
            if candidates.len() > config.candidates_per_target {
                let order = |a: &(f32, NeuronId), b: &(f32, NeuronId)| {
                    a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1))
                };
                candidates.select_nth_unstable_by(config.candidates_per_target, order);
                candidates.truncate(config.candidates_per_target);
            }
            candidates.sort_unstable_by_key(|&(_, id)| id);
            let sources = candidates
                .into_iter()
                .map(|(_, id)| {
                    Ok(Source {
                        cell: bind(id)?,
                        mean: 0.0,
                        co_moment: 0.0,
                    })
                })
                .collect::<Result<Vec<_>, ActivityFormationError>>()?;
            sites.push(Site {
                target,
                mean: 0.0,
                sources,
            });
        }
        Ok(Self {
            config,
            sites,
            samples: 0,
            last_time: execution.state().time(),
        })
    }

    fn check_layout(&self, execution: &IterativeExecution) -> Result<(), ActivityFormationError> {
        if execution.continuous_params().is_none() {
            return Err(ActivityFormationError::ContinuousExecutionRequired);
        }
        let layout = execution.neuron_ids();
        for site in &self.sites {
            let cells = std::iter::once(site.target).chain(site.sources.iter().map(|s| s.cell));
            for cell in cells {
                if layout.get(cell.row) != Some(&cell.id) {
                    return Err(ActivityFormationError::LayoutChanged(cell.id));
                }
            }
        }
        Ok(())
    }

    /// Observe the latest transition after an actual tick. Observations must
    /// have strictly increasing time. Calls may omit ticks. Each sample still
    /// refers to the previous and current activity of the same transition.
    pub fn observe(
        &mut self,
        execution: &IterativeExecution,
    ) -> Result<(), ActivityFormationError> {
        let now = execution.state().time();
        if now <= self.last_time {
            return Err(ActivityFormationError::RepeatedOrEarlierTime);
        }
        self.check_layout(execution)?;
        let previous = execution.state().previous_outputs();
        let current = execution.outputs();
        if self.sites.iter().any(|site| {
            !current[site.target.row].is_finite()
                || site
                    .sources
                    .iter()
                    .any(|source| !previous[source.cell.row].is_finite())
        }) {
            return Err(ActivityFormationError::InvalidActivity);
        }

        let count = self
            .samples
            .checked_add(1)
            .ok_or(ActivityFormationError::SampleCountExhausted)?;
        let n = count as f64;
        for site in &mut self.sites {
            let y = f64::from(current[site.target.row].abs());
            site.mean += (y - site.mean) / n;
            for source in &mut site.sources {
                let x = f64::from(previous[source.cell.row].abs());
                let delta = x - source.mean;
                source.mean += delta / n;
                source.co_moment += delta * (y - site.mean);
            }
        }
        self.samples = count;
        self.last_time = now;
        Ok(())
    }

    /// Discard used evidence while retaining the row layout and clock.
    pub fn clear_window(&mut self) {
        self.samples = 0;
        for site in &mut self.sites {
            site.mean = 0.0;
            for source in &mut site.sources {
                source.mean = 0.0;
                source.co_moment = 0.0;
            }
        }
    }

    /// Maximum number of contacts from one window before host phase limits.
    pub fn contact_budget(&self) -> usize {
        self.config.max_new_synapses
    }

    /// Propose at most one new contact per receiver and respect both edge
    /// budgets. The historical ID floor lets a caller avoid reusing pruned IDs.
    /// The plan is passive until installed by the host.
    pub fn plan(
        &self,
        execution: &IterativeExecution,
        last_synapse_id: SynapseId,
        edge_limit: usize,
    ) -> Result<StructuralPlan, ActivityFormationError> {
        self.check_layout(execution)?;
        let mut plan = StructuralPlan::default();
        if self.samples < self.config.min_samples || edge_limit == 0 {
            return Ok(plan);
        }

        let min_moment = self.config.min_covariance * self.samples as f64;
        let mut choices = Vec::new();
        for site in &self.sites {
            let incoming = incoming_sources(execution.network(), site.target.id);
            if let Some(source) = site
                .sources
                .iter()
                .filter(|source| {
                    source.co_moment >= min_moment && !incoming.contains(&source.cell.id)
                })
                .max_by(|a, b| {
                    a.co_moment
                        .total_cmp(&b.co_moment)
                        .then_with(|| b.cell.id.cmp(&a.cell.id))
                })
            {
                choices.push((source.co_moment, site.target.id, source.cell.id));
            }
        }
        choices.sort_unstable_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });
        let mut identity = execution
            .edges()
            .synapse_ids()
            .last()
            .copied()
            .unwrap_or(last_synapse_id)
            .max(last_synapse_id)
            .get();
        for (_, target, source) in choices
            .into_iter()
            .take(edge_limit.min(self.config.max_new_synapses))
        {
            identity = identity
                .checked_add(1)
                .ok_or(ActivityFormationError::SynapseIdExhausted)?;
            let edge = Synapse::new(
                SynapseId(identity),
                source,
                target,
                self.config.initial_weight,
                self.config.delay_us,
                true,
            )
            .map_err(ActivityFormationError::Synapse)?;
            plan.synapses.push(edge);
        }
        Ok(plan)
    }
}

fn incoming_sources(network: &Network, target: NeuronId) -> BTreeSet<NeuronId> {
    network
        .incoming_synapse_ids(target)
        .iter()
        .map(|&id| {
            network
                .synapse(id)
                .expect("incoming index refers to a live edge")
                .pre()
        })
        .collect()
}
