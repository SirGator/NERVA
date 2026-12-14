//! Native projections selected from coordinates and local growth conditions.

use super::{GrowthField, SynapseProfile, SystemError, SystemError::Invalid};
use crate::{
    core::{Neuron, NeuronId, Polarity, Synapse, SynapseId},
    math::Position3D,
    primitives::Weight,
    rng::DeterministicRng,
    runtime::SimulationError,
};
use std::collections::BTreeSet;

impl SynapseProfile {
    pub(super) fn validate(self) -> Result<(), SystemError> {
        if self.delay_us == 0 || !self.weight.is_finite() || self.weight < 0. {
            return Err(Invalid(
                "expected a positive delay and a finite nonnegative weight",
            ));
        }
        if let Some(config) = self.short_term {
            config
                .validate()
                .map_err(|_| Invalid("invalid short-term release profile"))?;
        }
        Ok(())
    }

    pub(super) fn edge(
        self,
        next: &mut u64,
        pre: &Neuron,
        post: NeuronId,
        gain: f32,
    ) -> Result<Synapse, SystemError> {
        let excitatory = pre.polarity() == Polarity::Excitatory;
        let weight = if excitatory {
            self.weight
        } else {
            self.weight * gain
        };
        let id = SynapseId(*next);
        *next = next.checked_add(1).ok_or(Invalid("synapse ID overflow"))?;
        let mut edge = Synapse::new(
            id,
            pre.id(),
            post,
            Weight::new(weight).map_err(|_| Invalid("invalid weight"))?,
            self.delay_us,
            self.plastic && excitatory,
        )
        .map_err(SimulationError::InvalidNetworkMutation)?;
        edge.set_short_term(self.short_term)
            .map_err(SimulationError::InvalidNetworkMutation)?;
        Ok(edge)
    }
}

/// Draw a stable, seeded local and distributed subset without replacement.
/// A local source gets an exponential race weighted by distance. The cost is
/// evaluated in log space, so distant sources also have a defined ranking.
pub(super) fn select<'a>(
    sources: &[&'a Neuron],
    target: &Neuron,
    count: usize,
    growth: GrowthField,
    rng: &mut DeterministicRng,
    excluded: &BTreeSet<NeuronId>,
) -> Result<Vec<&'a Neuron>, SystemError> {
    if count == 0 {
        return Ok(Vec::new());
    }
    let mut ranked = Vec::with_capacity(sources.len());
    let mut local = 0;
    for _ in 0..count {
        local += usize::from(rng.unit_f64() < f64::from(growth.locality));
    }
    for &source in sources {
        if source.id() == target.id() || excluded.contains(&source.id()) {
            continue;
        }
        let uniform = rng.unit_f64();
        let penalty = distance(source.position(), target.position()) / f64::from(growth.length);
        let score = if local > 0 {
            (-uniform.ln()).ln() + penalty
        } else {
            uniform
        };
        ranked.push((source, score));
    }
    if ranked.len() < count {
        return Err(Invalid("projection has too few distinct available sources"));
    }
    if local < ranked.len() {
        ranked.select_nth_unstable_by(local, order);
    }
    ranked[..local].sort_unstable_by(order);
    for index in local..count {
        let selected = index + (rng.next_u64() % (ranked.len() - index) as u64) as usize;
        ranked.swap(index, selected);
    }
    Ok(ranked
        .into_iter()
        .take(count)
        .map(|(cell, _)| cell)
        .collect())
}

fn order(a: &(&Neuron, f64), b: &(&Neuron, f64)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then(a.0.id().cmp(&b.0.id()))
}

pub(super) fn distance(a: Position3D, b: Position3D) -> f64 {
    let (x, y, z) = (
        f64::from(a.x) - f64::from(b.x),
        f64::from(a.y) - f64::from(b.y),
        f64::from(a.z) - f64::from(b.z),
    );
    (x * x + y * y + z * z).sqrt()
}

pub(super) fn validate_distance(pre: &Neuron, post: &Neuron) -> Result<(), SystemError> {
    if pre.position().distance_to(post.position()).is_finite() {
        Ok(())
    } else {
        Err(Invalid("non-finite propagation distance"))
    }
}
