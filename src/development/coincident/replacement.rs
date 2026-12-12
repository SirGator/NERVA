use std::{
    collections::{BTreeMap, BTreeSet},
    num::NonZeroUsize,
};

use crate::{
    core::{Network, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    development::{
        DevelopmentPlanError, FormationConfig, IncomingGrowthDrive, PlannedFormation,
        PlannedPruning, local_candidates_in,
    },
    primitives::Weight,
};

use super::CoincidentGrowthPool;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Challenge {
    incumbent: SynapseId,
    source: NeuronId,
    count: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct Replacement {
    required: NonZeroUsize,
    pending: BTreeMap<NeuronId, Challenge>,
}

pub(super) struct Request {
    pub(super) addition: PlannedFormation,
    pub(super) removal: PlannedPruning,
    pub(super) weight: Weight,
}

impl Replacement {
    pub(super) fn new(required: NonZeroUsize) -> Self {
        Self {
            required,
            pending: BTreeMap::new(),
        }
    }

    pub(super) fn clear(&mut self) {
        self.pending.clear();
    }

    pub(super) fn forget(&mut self, synapse: SynapseId) {
        self.pending.retain(|_, entry| entry.incumbent != synapse);
    }

    pub(super) fn forget_pruned(&mut self, prunings: &[PlannedPruning]) {
        let removed = prunings
            .iter()
            .map(|pruning| pruning.synapse_id)
            .collect::<BTreeSet<_>>();
        self.pending
            .retain(|_, entry| !removed.contains(&entry.incumbent));
    }

    pub(super) fn observe(
        &mut self,
        pool: &CoincidentGrowthPool,
        network: &Network,
        time: SimTime,
        formation: &FormationConfig,
        active: &BTreeSet<NeuronId>,
    ) -> Result<Option<Request>, DevelopmentPlanError> {
        let minimum = pool.recruitment.minimum_sources;
        if active.len() < minimum || minimum < 2 {
            return Ok(None);
        }

        let mut saturated = true;
        let mut represented = false;
        let mut candidates = Vec::new();
        for &target in &pool.recruitment.members {
            let incoming = network
                .incoming_synapses(target)
                .map_err(|_| DevelopmentPlanError::UnknownTarget(target))?;
            let support = incoming
                .filter(|edge| {
                    edge.is_enabled()
                        && edge.weight() > Weight::ZERO
                        && network
                            .neuron(edge.pre())
                            .is_some_and(|source| source.polarity() == Polarity::Excitatory)
                })
                .collect::<Vec<_>>();
            saturated &= !support.is_empty();
            if support.is_empty() {
                self.pending.remove(&target);
                continue;
            }

            let existing = support
                .iter()
                .map(|edge| edge.pre())
                .collect::<BTreeSet<_>>();
            if existing.is_subset(active) {
                self.pending.remove(&target);
                represented |= existing == *active;
            }
            if active.len() != minimum
                || existing.len() != minimum
                || network.incoming_synapse_ids(target).len() != support.len()
                || support.len() != minimum
            {
                continue;
            }

            // Require one absent incumbent and one different incoming source.
            let mut absent = support
                .into_iter()
                .filter(|edge| !active.contains(&edge.pre()));
            if let Some(incumbent) = absent.next()
                && absent.next().is_none()
                && incumbent.is_plastic()
                && let Some(&source) = active.difference(&existing).next()
            {
                candidates.push((target, incumbent, source));
            }
        }

        if !saturated {
            for target in &pool.recruitment.members {
                self.pending.remove(target);
            }
        }
        if !saturated || represented {
            return Ok(None);
        }
        let [(target, incumbent, source)] = candidates.as_slice() else {
            for (target, _, _) in candidates {
                self.pending.remove(&target);
            }
            return Ok(None);
        };
        let entry = self.pending.entry(*target).or_insert(Challenge {
            incumbent: incumbent.id(),
            source: *source,
            count: 0,
        });
        *entry = Challenge {
            incumbent: incumbent.id(),
            source: *source,
            count: if entry.incumbent == incumbent.id() && entry.source == *source {
                entry.count.saturating_add(1)
            } else {
                1
            },
        };
        if entry.count < self.required.get() {
            return Ok(None);
        }
        let cell = network
            .neuron(*target)
            .ok_or(DevelopmentPlanError::UnknownTarget(*target))?;
        let demand = IncomingGrowthDrive::from_neuron(cell)?.demand;
        if demand <= formation.growth_threshold || demand < formation.drive_consumption {
            return Ok(None);
        }
        let sources = local_candidates_in(
            network,
            *target,
            time,
            &formation.candidate_search,
            &[*source],
        )?;
        let Some(candidate) = sources.first() else {
            return Ok(None);
        };
        self.pending.remove(target);
        Ok(Some(request(
            *target,
            incumbent,
            candidate.source,
            candidate.score,
        )))
    }
}

fn request(target: NeuronId, incumbent: &Synapse, source: NeuronId, score: f32) -> Request {
    Request {
        addition: PlannedFormation {
            target,
            source,
            score,
        },
        removal: PlannedPruning {
            target,
            synapse_id: incumbent.id(),
        },
        weight: incumbent.weight(),
    }
}
