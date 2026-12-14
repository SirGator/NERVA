use super::{Trial, cycle_lesion};
use nerva::{
    core::{NeuronId, Polarity, SynapseId},
    primitives::Weight,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Lesion {
    Short,
    ShortMatched,
    Reciprocal,
    ReciprocalMatched,
    Inhibition,
    NewExcitation,
    NewExcitationMatched,
    Cycle,
    CycleMatched,
}

pub(super) fn intervene(
    trial: &mut Trial,
    initial: &BTreeMap<SynapseId, f32>,
    lesion: Lesion,
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    if matches!(lesion, Lesion::Cycle | Lesion::CycleMatched) {
        return cycle_lesion::intervene(
            trial,
            initial,
            matches!(lesion, Lesion::CycleMatched),
            seed,
        );
    }
    let net = trial.system.network();
    let tissue = || {
        net.synapses().filter(|edge| {
            edge.is_enabled()
                && trial.site_of.contains_key(&edge.pre())
                && trial.site_of.contains_key(&edge.post())
        })
    };
    if matches!(lesion, Lesion::Inhibition) {
        let edits = tissue()
            .filter(|edge| net.neuron(edge.pre()).unwrap().polarity() == Polarity::Inhibitory)
            .map(|edge| Ok((edge.id(), Weight::new(edge.weight().get() * 1.5)?)))
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        trial.system.set_synapse_weights(&edits)?;
        println!(
            "tissue_lesion={lesion:?} tissue_lesion_contacts={}",
            edits.len()
        );
        return Ok(());
    }
    let new: Vec<_> = tissue()
        .filter(|edge| !initial.contains_key(&edge.id()))
        .collect();
    let pairs: BTreeSet<_> = new.iter().map(|edge| (edge.pre(), edge.post())).collect();
    let selected: BTreeSet<_> = new
        .iter()
        .filter(|edge| match lesion {
            Lesion::Short | Lesion::ShortMatched => {
                let pre = net.neuron(edge.pre()).unwrap().position();
                let post = net.neuron(edge.post()).unwrap().position();
                pre.distance_to(post) < 1.
            }
            Lesion::Reciprocal | Lesion::ReciprocalMatched => {
                pairs.contains(&(edge.post(), edge.pre()))
            }
            Lesion::NewExcitation | Lesion::NewExcitationMatched => {
                net.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
            }
            Lesion::Inhibition | Lesion::Cycle | Lesion::CycleMatched => unreachable!(),
        })
        .map(|edge| edge.id())
        .collect();
    let contacts = if matches!(
        lesion,
        Lesion::ShortMatched | Lesion::ReciprocalMatched | Lesion::NewExcitationMatched
    ) {
        let mut target_counts = BTreeMap::<NeuronId, usize>::new();
        for &id in &selected {
            *target_counts
                .entry(net.synapse(id).unwrap().post())
                .or_default() += 1;
        }
        let pool = if matches!(lesion, Lesion::NewExcitationMatched) {
            tissue()
                .filter(|edge| net.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory)
                .collect()
        } else {
            new
        };
        let mut ranked: Vec<_> = pool
            .into_iter()
            .map(|edge| {
                let reuse =
                    matches!(lesion, Lesion::NewExcitationMatched) && selected.contains(&edge.id());
                (edge.post(), reuse, rank(seed ^ edge.id().0), edge.id())
            })
            .collect();
        ranked.sort_unstable();
        ranked
            .into_iter()
            .filter_map(|(post, _, _, id)| {
                let remaining = target_counts.get_mut(&post)?;
                if *remaining == 0 {
                    return None;
                }
                *remaining -= 1;
                Some(id)
            })
            .collect::<Vec<_>>()
    } else {
        selected.iter().copied().collect()
    };
    let overlap = contacts.iter().filter(|id| selected.contains(id)).count();
    trial
        .system
        .disable_synapses_and_cancel_arrivals(&contacts)?;
    println!(
        "tissue_lesion={lesion:?} tissue_lesion_contacts={} tissue_lesion_overlap={overlap}",
        contacts.len()
    );
    Ok(())
}

pub(super) fn rank(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}
