//! Atomic host interventions between completed neural event batches.

use super::{
    Neuron, NeuronId, PlasticityRule, SimTime, Simulation, SimulationError, Synapse, SynapseId,
};
use crate::core::{EventKind, NeuronError};
use std::collections::BTreeSet;

/// One proposed geometry change. All times and delays use microseconds.
///
/// Edits refer to surviving, pre-existing objects. Supply fresh identities
/// for births. An edge can change both delay and enabled state, but duplicate
/// assignments to any one property are rejected. The caller owns identity
/// allocation across windows and any external spatial indices. Positions
/// are fixed at birth. This operation cannot change an existing cell's site.
///
/// ```compile_fail,E0560
/// use nerva::runtime::GeometryUpdate;
/// let _ = GeometryUpdate { positions: vec![], ..Default::default() };
/// ```
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GeometryUpdate {
    /// Positive delays for future emissions, independent of position.
    pub delays: Vec<(SynapseId, u64)>,
    /// Enable or silence future emissions without deleting the contact.
    pub enabled: Vec<(SynapseId, bool)>,
    /// Fresh cells constructed with the boundary timestamp as their birth time.
    pub neurons: Vec<Neuron>,
    /// Fresh edges may refer to cells born in the same update.
    pub synapses: Vec<Synapse>,
    /// Hard deletion requires no queued arrival on the selected edges.
    pub remove_synapses: Vec<SynapseId>,
    /// Hard deletion of cells isolated after the listed edges are removed.
    pub removals: Vec<NeuronId>,
}

fn unique<T: Ord + Copy, P>(edits: &[(T, P)]) -> bool {
    let mut ids = BTreeSet::new();
    edits.iter().all(|&(id, _)| ids.insert(id))
}

impl<R: PlasticityRule> Simulation<R> {
    /// Current distance attenuation of one contact at the simulation's
    /// own spatial decay length. Does not read activity or pending events.
    pub fn contact_attenuation(&self, id: SynapseId) -> Result<f32, SimulationError> {
        self.network
            .synaptic_attenuation(id, self.distance_decay_length)
            .map_err(SimulationError::InvalidNetwork)
    }

    /// Does a travelling spike still reference this contact? A disabled
    /// contact can have outstanding arrivals. Unknown IDs return false.
    pub fn has_pending_arrival(&self, id: SynapseId) -> bool {
        self.scheduler.any_payload(|event| {
            matches!(
                event, EventKind::SynapticArrival { synapse_id, .. } if *synapse_id == id
            )
        })
    }

    /// Is this cell the source or target of a queued delivery, release,
    /// input, intrinsic crossing or maintenance event? Global field and
    /// pool updates have no explicit cell address. This is a queue query,
    /// separate from checking adjacency or fixed membership.
    pub fn has_pending_neuron_event(&self, id: NeuronId) -> bool {
        self.pending_geometry_reference(|cell| cell == id, |_| false)
    }

    fn pending_geometry_reference(
        &self,
        cell: impl Fn(NeuronId) -> bool,
        edge: impl Fn(SynapseId) -> bool,
    ) -> bool {
        self.scheduler.any_payload(|&event| match event {
            EventKind::SynapticArrival {
                synapse_id, target, ..
            } => {
                edge(synapse_id)
                    || cell(target)
                    || self
                        .network
                        .synapse(synapse_id)
                        .is_some_and(|s| cell(s.pre()))
            }
            EventKind::ChemicalRelease { source, .. } => cell(source),
            EventKind::ExternalInput { target, .. } => cell(target),
            EventKind::Homeostasis { neuron_id } | EventKind::IntrinsicSpike { neuron_id } => {
                cell(neuron_id)
            }
            EventKind::ChemicalUpdate
            | EventKind::RecruitmentWindowClose { .. }
            | EventKind::DevelopmentWindowClose
            | EventKind::ConfirmationWindowClose => false,
        })
    }

    /// Apply local current proposals at the inclusive end of an observation.
    /// Each named cell integrates under its previous drive up to this time,
    /// then the new drive determines the next autonomous spike. This matters
    /// after a silent interval when [Self::current_time] still refers to an
    /// earlier event. Unobserved cells keep their lazy numerical state.
    ///
    /// Run pending events first. As in [Self::apply_geometry] an empty batch
    /// also seals this time. Duplicate assignments, invalid values and missed
    /// events reject the entire batch.
    pub fn apply_intrinsic_currents(
        &mut self,
        at: SimTime,
        currents: &[(NeuronId, f32)],
    ) -> Result<(), SimulationError> {
        self.ensure_not_poisoned()?;
        if !unique(currents) {
            return Err(SimulationError::InvalidGeometry("duplicate cell current"));
        }
        self.transaction(|sim| {
            if !sim.scheduler.close_geometry_window(at) {
                return Err(SimulationError::InvalidGeometry(
                    "past boundary or unprocessed events through boundary",
                ));
            }
            for &(id, current) in currents {
                sim.update_neuron_inner(id, |neuron| {
                    neuron.advance_to(at)?;
                    neuron.set_intrinsic_current(current)
                })?;
            }
            Ok(())
        })
    }

    /// Apply a complete intervention at the inclusive end of a window.
    ///
    /// First process all events through `at` with [`Self::run_until`]. This
    /// operation never runs pending events. On success it explicitly closes
    /// the timestamp, even in a silent interval. Subsequent inputs must be
    /// later than `at`. No tick, spike or learning sample is synthesized.
    /// On error the graph, time, clocks and queued deliveries are unchanged.
    ///
    /// Synaptic arrivals already in transit retain their target, amplitude
    /// and delivery time, even on a newly disabled edge. Eligibility and
    /// learning still follow the native rules at delivery. Later emissions
    /// with shorter delays can overtake earlier ones. For a severed path
    /// that also cancels old arrivals use [`Self::disable_synapses_and_cancel_arrivals`].
    ///
    /// Hard deletion requires no [pending arrivals](Self::has_pending_arrival)
    /// on the removed edges and no [pending events](Self::has_pending_neuron_event)
    /// for the removed cells. Unrelated work may remain queued. Remove all
    /// incident edges explicitly. Fixed recruitment and competition memberships
    /// must remain valid. Callbacks run only after commit.
    /// A geometry edit does not resample external backend fields, add local
    /// learning profiles or change earlier chemical releases. Scheduled
    /// chemical releases use the source's position at the release time.
    pub fn apply_geometry(
        &mut self,
        at: SimTime,
        update: GeometryUpdate,
    ) -> Result<(), SimulationError> {
        use SimulationError::InvalidGeometry;

        self.ensure_not_poisoned()?;
        let GeometryUpdate {
            delays,
            enabled,
            neurons,
            synapses,
            remove_synapses,
            removals,
        } = update;
        if !remove_synapses.is_empty() || !removals.is_empty() {
            let cells: BTreeSet<_> = removals.iter().copied().collect();
            let edges: BTreeSet<_> = remove_synapses.iter().copied().collect();
            if self.pending_geometry_reference(|id| cells.contains(&id), |id| edges.contains(&id)) {
                return Err(InvalidGeometry("pending event references a deletion"));
            }
        }
        if !unique(&delays) || !unique(&enabled) {
            return Err(InvalidGeometry("duplicate property assignment"));
        }
        if neurons
            .iter()
            .any(|cell| self.network.neuron(cell.id()).is_some())
            || synapses
                .iter()
                .any(|edge| self.network.synapse(edge.id()).is_some())
        {
            return Err(InvalidGeometry("birth requires a fresh identity"));
        }

        self.transaction(|sim| {
            if !sim.scheduler.close_geometry_window(at) {
                return Err(InvalidGeometry(
                    "past boundary or unprocessed events through boundary",
                ));
            }
            sim.remove_synapses_inner(remove_synapses.iter().copied())?;
            for &id in &removals {
                if sim.recruitment.contains(id) {
                    return Err(SimulationError::Recruitment("pool membership is fixed"));
                }
                sim.network
                    .remove_neuron(id)
                    .map_err(SimulationError::InvalidNetwork)?;
                if let Some(selected) = &mut sim.homeostasis_population {
                    selected.remove(&id);
                }
            }
            for (id, delay) in delays {
                if at.checked_add_us(delay).is_none() {
                    return Err(InvalidGeometry("delay exceeds remaining time"));
                }
                sim.update_synapse_inner(id, |edge| edge.set_delay_us(delay))?;
            }
            for (id, active) in enabled {
                sim.update_synapse_inner(id, |edge| {
                    edge.set_enabled(active);
                    Ok(())
                })?;
            }
            for cell in neurons {
                if cell.last_update() != at {
                    return Err(InvalidGeometry("cell birth does not match boundary"));
                }
                cell.position()
                    .validate()
                    .map_err(NeuronError::InvalidPosition)?;
                cell.params()
                    .validate()
                    .map_err(SimulationError::InvalidConfig)?;
                cell.validate_numerical_state(&cell.numerical_state())?;
                sim.add_neuron_inner(cell, at)?;
            }
            for edge in synapses {
                let id = edge.id();
                if at.checked_add_us(edge.delay_us()).is_none() {
                    return Err(InvalidGeometry("delay exceeds remaining time"));
                }
                sim.add_synapse_inner(edge)?;
                sim.network
                    .synaptic_attenuation(id, sim.distance_decay_length)
                    .map_err(SimulationError::InvalidNetwork)?;
            }
            if let Some(competition) = &sim.competition {
                competition
                    .validate(&sim.network)
                    .map_err(SimulationError::Competition)?;
            }
            Ok(())
        })?;
        for id in remove_synapses {
            self.notify_synapse_removed(id);
        }
        for id in removals {
            self.notify_neuron_removed(id);
        }
        Ok(())
    }
}
