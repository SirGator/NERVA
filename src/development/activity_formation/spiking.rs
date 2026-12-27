//! Event-driven adapter for the same lagged covariance and endpoint controls
//! used by the iterative engine. No secondary execution or graph is built.
use super::{
    ActivityFormation, ActivityFormationConfig, ActivityFormationError, FormationEvidence,
    FormationSelection,
};
use crate::{
    core::{Network, NeuronId, SimTime, SynapseId},
    ports::{NeuronPortError, read_spike_traces},
    runtime::iterative::StructuralPlan,
};
use std::collections::{BTreeMap, BTreeSet};

/// Observe successive samples of local decaying spike traces. The first
/// observation in each recording only supplies the preceding activity.
/// Centering uses all valid transitions across recordings.
#[derive(Clone)]
pub struct SpikeFormation {
    window: ActivityFormation,
    ids: Vec<NeuronId>,
    previous: Option<Vec<f32>>,
    last: Option<SimTime>,
}

impl SpikeFormation {
    /// Bind candidate (source, target) identities. The window owns only
    /// endpoint IDs, one preceding sample and sparse covariance statistics.
    pub fn from_candidates(
        network: &Network,
        candidates: impl IntoIterator<Item = (NeuronId, NeuronId)>,
        config: ActivityFormationConfig,
    ) -> Result<Self, ActivityFormationError> {
        let mut allowed: BTreeMap<NeuronId, BTreeSet<NeuronId>> = BTreeMap::new();
        let mut ids = BTreeSet::new();
        for (source, target) in candidates {
            for id in [source, target] {
                if ids.insert(id) && network.neuron(id).is_none() {
                    return Err(ActivityFormationError::UnknownCell(id));
                }
            }
            allowed.entry(target).or_default().insert(source);
        }
        let ids: Vec<_> = ids.into_iter().collect();
        let window = ActivityFormation::bind_graph(
            network,
            |id| ids.binary_search(&id).ok(),
            SimTime::ZERO,
            allowed.keys().copied().collect(),
            config,
            Some(allowed),
        )?;
        Ok(Self {
            window,
            ids,
            previous: None,
            last: None,
        })
    }

    /// The caller has advanced the simulation through the requested time.
    /// No state is changed if a sample is stale, incomplete or invalid.
    pub fn sample(
        &mut self,
        network: &Network,
        now: SimTime,
    ) -> Result<(), ActivityFormationError> {
        if self.last.is_some_and(|last| now <= last) {
            return Err(ActivityFormationError::RepeatedOrEarlierTime);
        }
        let current = read_spike_traces(network, &self.ids, now).map_err(|error| match error {
            NeuronPortError::MissingNeuron(id) => ActivityFormationError::UnknownCell(id),
            NeuronPortError::StaleObservation(_) => ActivityFormationError::RepeatedOrEarlierTime,
            _ => ActivityFormationError::InvalidActivity,
        })?;
        if !current.iter().all(|value| value.is_finite()) {
            return Err(ActivityFormationError::InvalidActivity);
        }
        if let Some(previous) = &self.previous {
            if self.window.samples() == usize::MAX {
                return Err(ActivityFormationError::SampleCountExhausted);
            }
            self.window.accumulate(previous, &current);
        }
        self.previous = Some(current);
        self.last = Some(now);
        Ok(())
    }

    /// Allow a new independent recording with its own clock. Never insert a
    /// transition across this boundary. Existing evidence remains pooled.
    pub fn end_recording(&mut self) {
        self.previous = None;
        self.last = None;
    }

    pub fn clear_window(&mut self) {
        self.end_recording();
        self.window.clear_window();
    }

    pub fn samples(&self) -> usize {
        self.window.samples()
    }

    /// See [`ActivityFormation::evidence`]. Reading these values has no
    /// effect on the event queue, the graph or the next proposal.
    pub fn evidence(&self) -> impl Iterator<Item = FormationEvidence> + '_ {
        self.window.evidence()
    }

    #[must_use]
    pub fn with_selection(mut self, selection: FormationSelection) -> Self {
        self.window = self.window.with_selection(selection);
        self
    }

    /// Passive structural proposal. The host applies its own live editing
    /// checks. Previously installed contacts cannot be proposed twice.
    pub fn plan(
        &self,
        network: &Network,
        last_synapse_id: SynapseId,
        edge_limit: usize,
    ) -> Result<StructuralPlan, ActivityFormationError> {
        for &id in &self.ids {
            if network.neuron(id).is_none() {
                return Err(ActivityFormationError::UnknownCell(id));
            }
        }
        self.window.propose(
            network,
            network.synapse_ids().last(),
            last_synapse_id,
            edge_limit,
        )
    }
}
