//! Optional local competition at explicit simulation boundaries.
//!
//! Each selected cell owns one upper bound. Only magnitudes incident in
//! the chosen direction compete. Topology is read at the current boundary.
//! The caller owns the schedule and stores it with the experiment parameters.

use std::collections::BTreeSet;

use crate::{
    core::{NeuronId, SynapseId},
    learning::{CompetitionError, PlasticityRule},
    primitives::Weight,
    runtime::{Simulation, SimulationError},
};

/// Which end of a contact supplies the budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum BudgetSide {
    /// Each presynaptic cell limits the total magnitude of its own outputs.
    Outgoing,
    /// Corresponding control on the postsynaptic side.
    Incoming,
}

/// Per-cell upper bound and protected magnitude per plastic contact.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct ContactBudget {
    /// Finite, nonnegative sum in synaptic weight units.
    pub maximum: f64,
    /// Protect up to this amount of each current weight. Never increase a weight.
    pub reserve: Weight,
}

/// The change at one boundary. No measurement is fed to the learning rule.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct BudgetReport {
    pub pools: usize,
    pub limited: usize,
    pub changed: usize,
    pub removed: f64,
    pub max_before: f64,
    pub max_after: f64,
}

fn invalid(reason: &'static str) -> SimulationError {
    SimulationError::Competition(CompetitionError(reason))
}

impl BudgetSide {
    /// Apply one simultaneous local projection. Unlisted cells have no limit.
    /// A frozen simulation is left untouched. Disabled and nonplastic
    /// contacts consume their full magnitude and are never edited.
    ///
    /// For an overloaded cell with total A, protected sum R and limit B,
    /// keep the protected part and scale each remainder by (B-R)/(A-R).
    /// Sum in stable contact order using f64 and round magnitudes down to
    /// f32. An impossible reserve, duplicate or invalid input aborts *all*
    /// edits. The existing fixed equality pools require separate simulations.
    /// Already travelling impulses retain their emission amplitudes.
    pub fn apply<R: PlasticityRule>(
        self,
        sim: &mut Simulation<R>,
        limits: &[(NeuronId, ContactBudget)],
    ) -> Result<BudgetReport, SimulationError> {
        let mut report = BudgetReport::default();
        if limits.is_empty() || !sim.learning_enabled() {
            return Ok(report);
        }
        if !sim.competition_pools().is_empty() {
            return Err(invalid("upper bounds conflict with fixed incoming pools"));
        }
        let net = sim.network();
        let mut seen = BTreeSet::new();
        let mut changes = Vec::new();
        let mut row = Vec::new();
        for &(cell, limit) in limits {
            if !limit.maximum.is_finite() || limit.maximum < 0. {
                return Err(invalid("invalid contact budget"));
            }
            if !seen.insert(cell) || net.neuron(cell).is_none() {
                return Err(invalid("unknown or duplicate budget owner"));
            }
            let ids = match self {
                Self::Outgoing => net.outgoing_synapse_ids(cell),
                Self::Incoming => net.incoming_synapse_ids(cell),
            };
            row.clear();
            let (mut total, mut protected) = (0., 0.);
            for &id in ids {
                let edge = net
                    .synapse(id)
                    .expect("adjacency references a live contact");
                let w = edge.weight().get();
                let floor = if edge.is_enabled() && edge.is_plastic() {
                    w.min(limit.reserve.get())
                } else {
                    w
                };
                total += f64::from(w);
                protected += f64::from(floor);
                row.push((id, w, floor));
            }
            report.pools += 1;
            report.max_before = report.max_before.max(total);
            let final_sum = if total > limit.maximum {
                if protected > limit.maximum {
                    return Err(invalid("protected contacts exceed budget"));
                }
                report.limited += 1;
                let scale = (limit.maximum - protected) / (total - protected);
                let sum = project(&row, scale, &mut changes)?;
                if sum > limit.maximum {
                    return Err(invalid("contact budget rounding overflow"));
                }
                report.removed += total - sum;
                sum
            } else {
                total
            };
            report.max_after = report.max_after.max(final_sum);
        }
        if !changes.is_empty() {
            sim.set_synapse_weights(&changes)?;
        }
        report.changed = changes.len();
        Ok(report)
    }
}

fn project(
    row: &[(SynapseId, f32, f32)],
    scale: f64,
    changes: &mut Vec<(SynapseId, Weight)>,
) -> Result<f64, SimulationError> {
    let mut total = 0.;
    for &(id, w, floor) in row {
        let keep = f64::from(floor);
        let exact = keep + (f64::from(w) - keep) * scale;
        let mut next = exact as f32;
        if f64::from(next) > exact {
            next = next.next_down();
        }
        let next = next.clamp(floor, w);
        if next < w {
            changes.push((
                id,
                Weight::new(next).map_err(|_| invalid("invalid projected weight"))?,
            ));
        }
        total += f64::from(next);
    }
    Ok(total)
}
