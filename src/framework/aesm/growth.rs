//! Bounded first-generation growth. The founder pays for both the new cell
//! and all its initial contacts. The child receives no copy of its parent's balance,
//! voltage, traces or learned connections.
use super::*;
use crate::rng::DeterministicRng;
use std::collections::{BTreeMap, BTreeSet};

/// A reproducible local offset on the sphere. The direction for a given
/// founder and birth ordinal is independent of unrelated growth decisions.
fn neighbor(origin: Position3D, parent: NeuronId, ordinal: u16, radius: f32) -> Result<Position3D> {
    let seed = DeterministicRng::new(parent.0).next_u64() ^ u64::from(ordinal);
    let mut rng = DeterministicRng::new(seed);
    let (x, y, sq) = loop {
        let x = 2. * rng.unit_f64() - 1.;
        let y = 2. * rng.unit_f64() - 1.;
        let sq = x * x + y * y;
        if sq < 1. {
            break (x, y, sq);
        }
    };
    let scale = 2. * (1. - sq).sqrt();
    let point = Position3D::new(
        origin.x + radius * (scale * x) as f32,
        origin.y + radius * (scale * y) as f32,
        origin.z + radius * (1. - 2. * sq) as f32,
    );
    let distance = origin.distance_to(point);
    if !distance.is_finite() || distance == 0. {
        return Err(AesmError::Invalid("unrepresentable local birth offset"));
    }
    Ok(point)
}

/// The first donor is always the parent, including its original polarity.
/// Only founders can supply the additional excitatory contacts. Conditioning
/// on a spike looks at the current window, never at subsequent responses.
fn donors(
    parent: (NeuronId, Position3D),
    target: Position3D,
    count: u16,
    radius: f32,
    candidates: &[(NeuronId, Position3D)],
) -> Option<Vec<(NeuronId, Position3D)>> {
    let mut sources = vec![parent];
    if count > 1 {
        let mut near: Vec<_> = candidates
            .iter()
            .copied()
            .filter_map(|(id, p)| {
                let d = p.distance_to(target);
                (id != parent.0 && d <= radius).then_some((d, id, p))
            })
            .collect();
        let need = usize::from(count - 1);
        if near.len() < need {
            return None;
        }
        near.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
        sources.extend(near.into_iter().take(need).map(|(_, id, p)| (id, p)));
    }
    Some(sources)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn grow(
    sim: &Simulation<PairStdp>,
    cfg: &AesmConfig,
    birth_contacts: Option<BirthContacts>,
    state: &mut State,
    activity: &Activity,
    at: SimTime,
    update: &mut GeometryUpdate,
    stats: &mut WindowStats,
) -> Result<()> {
    let Some(policy) = cfg.growth else {
        return Ok(());
    };
    let net = sim.network();
    let moved: BTreeMap<_, _> = update.positions.iter().copied().collect();
    let mut candidates = Vec::new();
    if let Some(birth) = birth_contacts.filter(|b| b.count > 1) {
        for n in net.neurons() {
            let id = n.id();
            if n.polarity() == Polarity::Excitatory
                && state.cells[&id].parent.is_none()
                && (!birth.active_only || activity.spikes.contains_key(&id))
            {
                candidates.push((id, moved.get(&id).copied().unwrap_or(n.position())));
            }
        }
    }
    let count = birth_contacts.map_or(1, |b| b.count);
    // An earlier mechanism may have selected an apparently isolated child.
    // Defer retirement rather than invalidating a planned edit or connection.
    let mut busy: BTreeSet<_> = update.removals.iter().copied().collect();
    busy.extend(moved.keys().copied());
    for edge in &update.synapses {
        busy.extend([edge.pre(), edge.post()]);
    }
    let edited: BTreeSet<_> = update
        .delays
        .iter()
        .map(|&(id, _)| id)
        .chain(update.enabled.iter().map(|&(id, _)| id))
        .chain(update.remove_synapses.iter().copied())
        .collect();

    for cell in net.neurons() {
        let id = cell.id();
        let inputs = activity.inputs.get(&id).copied().unwrap_or_default();
        let spiked = activity.spikes.contains_key(&id);
        let local = state
            .cells
            .get_mut(&id)
            .ok_or(AesmError::Invalid("missing cell account"))?;
        if let Some(parent) = local.parent {
            // Legacy growth counts arrivals as activity. In the opt-in rule an
            // unresponsive child must not live forever on subthreshold inputs.
            local.idle = if spiked || (birth_contacts.is_none() && inputs > 0) {
                0
            } else {
                local.idle.saturating_add(1)
            };
            if policy.retire_after == 0
                || local.idle < policy.retire_after
                || busy.contains(&id)
                || !net.outgoing_synapse_ids(id).is_empty()
                || sim.has_pending_neuron_event(id)
            {
                continue;
            }
            // Birth contacts occupy one contiguous ID interval. Keep the
            // anchor in the opt-in state even after individual contacts were
            // pruned. Later contacts (even from the parent) are foreign.
            let incoming = net.incoming_synapse_ids(id);
            if !incoming.iter().all(|edge| {
                local.starter.is_some_and(|first| {
                    edge.0
                        .checked_sub(first.0)
                        .is_some_and(|i| i < u64::from(count))
                        && (*edge != first || net.synapse(*edge).is_some_and(|s| s.pre() == parent))
                }) && !edited.contains(edge)
                    && state.edges.get(edge).is_some_and(|t| t.hold == 0)
            }) {
                continue;
            }
            update.remove_synapses.extend_from_slice(incoming);
            energy::credit(&mut stats.pruned, incoming.len() as u64)?;
            energy::credit(&mut stats.discarded, local.energy.unwrap_or_default())?;
            energy::credit(&mut stats.removed, 1)?;
            update.removals.push(id);
            state.cells.remove(&id);
            continue;
        }

        // Eligibility is local to the founder. Retiring a child never restores
        // its lifetime slot. A successful birth consumes the accumulated run.
        if !spiked || inputs < policy.min_arrivals || local.children >= policy.max_children {
            local.overload = 0;
            continue;
        }
        local.overload = local.overload.saturating_add(1);
        if local.overload < policy.confirmations {
            continue;
        }
        let origin = moved.get(&id).copied().unwrap_or(cell.position());
        let target = neighbor(origin, id, local.children, policy.offset)?;
        let Some(sources) = donors(
            (id, origin),
            target,
            count,
            birth_contacts.map_or(0., |b| b.radius),
            &candidates,
        ) else {
            continue;
        };
        let mut price = cfg.prices.birth;
        for &(_, point) in &sources {
            energy::credit(&mut price, cfg.prices.formation)?;
            energy::credit(
                &mut price,
                energy::length_cost(point, target, cfg.prices.per_length)?,
            )?;
        }
        if !local.pay(price, true, stats)? {
            continue;
        }

        state.last_cell = state.last_cell.checked_add(1).ok_or(AesmError::Overflow)?;
        let child = NeuronId(state.last_cell);
        let starter = SynapseId(state.last_edge.checked_add(1).ok_or(AesmError::Overflow)?);
        let neuron =
            crate::core::Neuron::new(child, target, cell.polarity(), None, *cell.params(), at)
                .map_err(|_| AesmError::Invalid("invalid child cell"))?;
        for (pre, _) in sources {
            energy::credit(&mut state.last_edge, 1)?;
            update.synapses.push(contact(
                SynapseId(state.last_edge),
                pre,
                child,
                policy.weight,
                policy.delay_us,
            )?);
        }
        local.children += 1;
        local.overload = 0;
        state.cells.insert(
            child,
            Cell {
                parent: Some(id),
                starter: Some(starter),
                energy: cfg.budget.map(|_| 0),
                ..Default::default()
            },
        );
        update.neurons.push(neuron);
        energy::credit(&mut stats.born, 1)?;
        energy::credit(&mut stats.formed, u64::from(count))?;
    }
    Ok(())
}
