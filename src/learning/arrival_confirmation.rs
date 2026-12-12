//! Optional local plasticity driven by observed afferent arrivals.

use std::collections::{BTreeMap, BTreeSet};

use crate::core::{NeuronId, SimTime, Synapse, SynapseId};

/// A postsynaptic cell's observation path and plastic prediction candidates.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ArrivalConfirmationSite {
    /// Cell receiving the observation and the candidate arrivals.
    pub target: NeuronId,
    /// Incoming connection carrying the actual local observation.
    pub observation: SynapseId,
    /// Incoming connections whose past arrivals can be confirmed.
    pub candidates: Vec<SynapseId>,
}

/// Bounded local weight steps for separately observed spike arrivals.
#[derive(Clone, Debug, PartialEq)]
pub struct ArrivalConfirmationConfig {
    /// An observation must arrive strictly after the candidate and before
    /// this interval expires. A later candidate commits the completed step.
    pub window_us: u64,
    /// Weight gain from one confirmed candidate.
    pub potentiation: f32,
    /// Weight loss from one expired and unconfirmed candidate.
    pub depression: f32,
    /// Sites use anatomical synapse identities, independently of stimuli.
    pub sites: Vec<ArrivalConfirmationSite>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
enum Evidence {
    Unconfirmed,
    Confirmed,
    #[cfg(feature = "development")]
    Ambiguous,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct PendingArrival {
    at: SimTime,
    evidence: Evidence,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Site {
    observation: Option<SynapseId>,
    candidates: BTreeSet<SynapseId>,
    pending: BTreeMap<SynapseId, PendingArrival>,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct ArrivalConfirmation {
    window_us: u64,
    potentiation: f32,
    depression: f32,
    sites: BTreeMap<NeuronId, Site>,
    targets_by_afferent: BTreeMap<SynapseId, NeuronId>,
}

pub(super) enum ArrivalUpdate {
    Unrelated,
    Recorded,
    WeightDelta(f32),
}

impl ArrivalConfirmation {
    pub(super) fn from_config(config: ArrivalConfirmationConfig) -> Option<Self> {
        Self::with_sites(config, false)
    }

    #[cfg(feature = "development")]
    pub(super) fn growing(config: ArrivalConfirmationConfig) -> Option<Self> {
        Self::with_sites(config, true)
    }

    fn with_sites(config: ArrivalConfirmationConfig, allow_empty_candidates: bool) -> Option<Self> {
        let valid_step = |step: f32| step.is_finite() && step >= 0.0;
        if config.window_us == 0
            || !valid_step(config.potentiation)
            || !valid_step(config.depression)
            || config.sites.is_empty()
        {
            return None;
        }

        let mut targets_by_afferent = BTreeMap::new();
        let mut sites = BTreeMap::new();
        for site in config.sites {
            if (!allow_empty_candidates && site.candidates.is_empty())
                || targets_by_afferent
                    .insert(site.observation, site.target)
                    .is_some()
                || !site
                    .candidates
                    .iter()
                    .all(|&edge| targets_by_afferent.insert(edge, site.target).is_none())
                || sites.contains_key(&site.target)
            {
                return None;
            }
            sites.insert(
                site.target,
                Site {
                    observation: Some(site.observation),
                    candidates: site.candidates.into_iter().collect(),
                    pending: BTreeMap::new(),
                },
            );
        }
        Some(Self {
            window_us: config.window_us,
            potentiation: config.potentiation,
            depression: config.depression,
            sites,
            targets_by_afferent,
        })
    }

    #[cfg(feature = "development")]
    pub(super) fn register_candidate(&mut self, synapse: &Synapse) {
        if let Some(site) = self.sites.get_mut(&synapse.post()) {
            site.candidates.insert(synapse.id());
            self.targets_by_afferent
                .insert(synapse.id(), synapse.post());
        }
    }

    pub(super) fn handles(&self, synapse: &Synapse) -> bool {
        self.sites.get(&synapse.post()).is_some_and(|site| {
            site.observation == Some(synapse.id()) || site.candidates.contains(&synapse.id())
        })
    }

    pub(super) fn arrive(&mut self, synapse: &Synapse, time: SimTime) -> ArrivalUpdate {
        let Some(site) = self.sites.get_mut(&synapse.post()) else {
            return ArrivalUpdate::Unrelated;
        };
        let edge = synapse.id();
        if site.observation == Some(edge) {
            for pending in site.pending.values_mut() {
                if time
                    .duration_since(pending.at)
                    .is_some_and(|age| age > 0 && age < self.window_us)
                {
                    pending.evidence = Evidence::Confirmed;
                }
            }
            return ArrivalUpdate::Recorded;
        }
        if !site.candidates.contains(&edge) {
            return ArrivalUpdate::Unrelated;
        }
        if !synapse.is_plastic() {
            site.pending.remove(&edge);
            return ArrivalUpdate::Recorded;
        }
        if site.pending.get(&edge).is_some_and(|prev| time < prev.at) {
            return ArrivalUpdate::Recorded;
        }
        let previous = site.pending.insert(
            edge,
            PendingArrival {
                at: time,
                evidence: Evidence::Unconfirmed,
            },
        );
        match previous {
            Some(pending) if time.duration_since(pending.at).unwrap_or(0) >= self.window_us => {
                match pending.evidence {
                    Evidence::Confirmed => ArrivalUpdate::WeightDelta(self.potentiation),
                    Evidence::Unconfirmed => ArrivalUpdate::WeightDelta(-self.depression),
                    #[cfg(feature = "development")]
                    Evidence::Ambiguous => ArrivalUpdate::Recorded,
                }
            }
            _ => ArrivalUpdate::Recorded,
        }
    }

    #[cfg(feature = "development")]
    pub(super) fn mark_ambiguous(&mut self, edge: SynapseId, arrival: SimTime) {
        if let Some(target) = self.targets_by_afferent.get(&edge)
            && let Some(site) = self.sites.get_mut(target)
            && let Some(pending) = site.pending.get_mut(&edge)
            && pending.at == arrival
            && pending.evidence == Evidence::Unconfirmed
        {
            pending.evidence = Evidence::Ambiguous;
        }
    }

    pub(super) fn clear_pending(&mut self) {
        for site in self.sites.values_mut() {
            site.pending.clear();
        }
    }

    pub(super) fn remove_synapse(&mut self, edge: SynapseId) {
        let Some(target) = self.targets_by_afferent.remove(&edge) else {
            return;
        };
        let site = self
            .sites
            .get_mut(&target)
            .expect("an indexed afferent has a site");
        if site.observation == Some(edge) {
            site.observation = None;
            site.pending.clear();
        } else {
            site.candidates.remove(&edge);
            site.pending.remove(&edge);
        }
    }

    pub(super) fn remove_neuron(&mut self, neuron: NeuronId) {
        if let Some(site) = self.sites.remove(&neuron) {
            for edge in site.observation.into_iter().chain(site.candidates) {
                self.targets_by_afferent.remove(&edge);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::{LearningConfig, NeuronConfig, RuntimeConfig},
        core::{Network, Neuron, Polarity},
        learning::{PairStdp, WeightBounds},
        math::Position3D,
        primitives::Weight,
        runtime::{ObservationEvent, Simulation},
    };

    fn setup() -> Simulation<PairStdp> {
        let mut network = Network::new();
        for id in 0..3 {
            network
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::ORIGIN,
                        Polarity::Excitatory,
                        None,
                        NeuronConfig {
                            threshold: 1.0,
                            resting_potential: 0.0,
                            reset_potential: 0.0,
                            refractory_period_us: 1_000,
                            ..Default::default()
                        },
                        SimTime::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        for (edge, value, plastic) in [(0, 1.5, true), (1, 1.25, false)] {
            network
                .add_synapse(
                    Synapse::new(
                        SynapseId(edge),
                        NeuronId(edge),
                        NeuronId(2),
                        Weight::new(value).unwrap(),
                        10,
                        plastic,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let rule = PairStdp::new(&LearningConfig {
            enabled: true,
            min_weight: 0.0,
            max_weight: 2.0,
            ..Default::default()
        })
        .with_arrival_confirmation(ArrivalConfirmationConfig {
            window_us: 50,
            potentiation: 0.25,
            depression: 0.5,
            sites: vec![ArrivalConfirmationSite {
                target: NeuronId(2),
                observation: SynapseId(1),
                candidates: vec![SynapseId(0)],
            }],
        })
        .unwrap();
        Simulation::new(network, rule, RuntimeConfig::default(), 1.0).unwrap()
    }

    fn stimulate(sim: &mut Simulation<PairStdp>, time: u64, source: u64) {
        sim.schedule_external_input(SimTime(time), NeuronId(source), 1.5)
            .unwrap();
        sim.run_until(SimTime(time + 10)).unwrap();
    }

    fn candidate_weight(sim: &Simulation<PairStdp>) -> f32 {
        sim.network().synapse(SynapseId(0)).unwrap().weight().get()
    }

    fn step(weight: f32, delta: f32) -> f32 {
        WeightBounds::new(0.0, 2.0)
            .unwrap()
            .apply_delta(Weight::new(weight).unwrap(), delta)
            .get()
    }

    #[test]
    fn actual_arrival_confirms_during_refractory_period_and_self_spike_does_not() {
        let mut sim = setup();
        stimulate(&mut sim, 100, 0);
        stimulate(&mut sim, 120, 1);
        assert_eq!(
            sim.event_log()
                .iter()
                .filter(|event| matches!(event,
                    ObservationEvent::SpikeEmitted(spike) if spike.neuron_id == NeuronId(2)
                ))
                .count(),
            1
        );
        assert_eq!(candidate_weight(&sim), 1.5);
        stimulate(&mut sim, 2_000, 0);
        let reinforced = step(1.5, 0.25);
        assert_eq!(candidate_weight(&sim), reinforced);
        stimulate(&mut sim, 4_000, 0);
        let weakened = step(reinforced, -0.5);
        assert_eq!(candidate_weight(&sim), weakened);
        stimulate(&mut sim, 4_050, 1);
        stimulate(&mut sim, 6_000, 0);
        assert_eq!(candidate_weight(&sim), step(weakened, -0.5));
    }

    #[test]
    fn freezing_discards_the_incomplete_window_instead_of_learning_across_it() {
        let mut sim = setup();
        stimulate(&mut sim, 100, 0);
        sim.freeze_learning();
        stimulate(&mut sim, 120, 1);
        sim.set_learning_enabled(true);
        stimulate(&mut sim, 2_000, 0);
        assert_eq!(candidate_weight(&sim), 1.5);
        stimulate(&mut sim, 4_000, 0);
        assert_eq!(candidate_weight(&sim), step(1.5, -0.5));
    }

    #[test]
    fn coincident_input_does_not_confirm_under_either_insertion_order() {
        for sources in [[0, 1], [1, 0]] {
            let mut sim = setup();
            for id in sources {
                sim.schedule_external_input(SimTime(100), NeuronId(id), 1.5)
                    .unwrap();
            }
            sim.run_until(SimTime(110)).unwrap();
            stimulate(&mut sim, 2_000, 0);
            assert_eq!(candidate_weight(&sim), step(1.5, -0.5));
        }
    }
}
