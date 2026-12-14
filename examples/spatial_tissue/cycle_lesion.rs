//! Paired cuts of newly grown excitatory edges with and without a short return path.

use super::{Trial, tissue_diagnostics::rank};
use nerva::core::{NeuronId, Polarity, SynapseId};
use std::{collections::BTreeMap, error::Error};

const DISTANCE_TOLERANCE: f64 = 0.30;
const WEIGHT_TOLERANCE: f64 = 0.12;
const DELAY_TOLERANCE_US: u64 = 250;

type Outgoing = BTreeMap<NeuronId, Vec<NeuronId>>;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Cycles {
    triangle: bool,
    quadrilateral: bool,
}

impl Cycles {
    fn contains_edge(self) -> bool {
        self.triangle || self.quadrilateral
    }
}

fn neighbors(outgoing: &Outgoing, cell: NeuronId) -> &[NeuronId] {
    outgoing.get(&cell).map_or(&[], Vec::as_slice)
}

fn cycles(outgoing: &Outgoing, source: NeuronId, target: NeuronId) -> Cycles {
    let mut found = Cycles::default();
    if source == target {
        return found;
    }
    for &first in neighbors(outgoing, target) {
        if first == source || first == target {
            continue;
        }
        for &second in neighbors(outgoing, first) {
            if second == source {
                found.triangle = true;
            } else if second != target && second != first {
                found.quadrilateral |= neighbors(outgoing, second).binary_search(&source).is_ok();
            }
        }
    }
    found
}

struct Contact {
    id: SynapseId,
    source_site: usize,
    distance: f64,
    delay_us: u64,
    weight: f64,
    cycles: Cycles,
}

#[derive(Clone, Copy)]
struct Pair {
    cycle: SynapseId,
    control: SynapseId,
    distance_gap: f64,
    weight_gap: f64,
    delay_gap_us: u64,
    cycles: Cycles,
}

impl Pair {
    fn between(cycle: &Contact, control: &Contact) -> Option<Self> {
        let distance_gap = (cycle.distance - control.distance).abs();
        let weight_gap = (cycle.weight - control.weight).abs();
        let delay_gap_us = cycle.delay_us.abs_diff(control.delay_us);
        (cycle.source_site == control.source_site
            && distance_gap <= DISTANCE_TOLERANCE
            && weight_gap <= WEIGHT_TOLERANCE
            && delay_gap_us <= DELAY_TOLERANCE_US)
            .then_some(Self {
                cycle: cycle.id,
                control: control.id,
                distance_gap,
                weight_gap,
                delay_gap_us,
                cycles: cycle.cycles,
            })
    }

    fn error(self) -> f64 {
        self.distance_gap / DISTANCE_TOLERANCE
            + self.weight_gap / WEIGHT_TOLERANCE
            + self.delay_gap_us as f64 / DELAY_TOLERANCE_US as f64
    }
}

pub(super) fn intervene(
    trial: &mut Trial,
    initial: &BTreeMap<SynapseId, f32>,
    control: bool,
    seed: u64,
) -> Result<(), Box<dyn Error>> {
    let network = trial.system.network();
    let excitatory = || {
        network.synapses().filter(|edge| {
            edge.is_enabled()
                && trial.site_of.contains_key(&edge.pre())
                && trial.site_of.contains_key(&edge.post())
                && network.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
                && network.neuron(edge.post()).unwrap().polarity() == Polarity::Excitatory
        })
    };
    let mut outgoing = Outgoing::new();
    for edge in excitatory() {
        outgoing.entry(edge.pre()).or_default().push(edge.post());
    }
    for targets in outgoing.values_mut() {
        targets.sort_unstable();
    }

    let mut incoming = BTreeMap::<_, Vec<_>>::new();
    for edge in excitatory().filter(|edge| !initial.contains_key(&edge.id())) {
        let source = network.neuron(edge.pre()).unwrap();
        let target = network.neuron(edge.post()).unwrap();
        incoming.entry(edge.post()).or_default().push(Contact {
            id: edge.id(),
            source_site: trial.site_of[&edge.pre()],
            distance: f64::from(source.position().distance_to(target.position())),
            delay_us: edge.delay_us(),
            weight: f64::from(edge.weight().get()),
            cycles: cycles(&outgoing, edge.pre(), edge.post()),
        });
    }
    let mut eligible = 0;
    let mut pairs = Vec::new();
    for contacts in incoming.values() {
        let (cyclic, outside_cycles): (Vec<_>, Vec<_>) = contacts
            .iter()
            .partition(|edge| edge.cycles.contains_edge());
        eligible += cyclic.len();
        let pair = cyclic
            .iter()
            .flat_map(|cycle| {
                outside_cycles
                    .iter()
                    .filter_map(|control| Pair::between(cycle, control))
            })
            .min_by(|a, b| {
                let key = |pair: &Pair| rank(seed ^ pair.cycle.0 ^ pair.control.0.rotate_left(32));
                a.error()
                    .total_cmp(&b.error())
                    .then_with(|| key(a).cmp(&key(b)))
            });
        pairs.extend(pair);
    }

    let cut = pairs
        .iter()
        .map(|pair| if control { pair.control } else { pair.cycle })
        .collect::<Vec<_>>();
    trial.system.disable_synapses_and_cancel_arrivals(&cut)?;
    let triangle = pairs.iter().filter(|pair| pair.cycles.triangle).count();
    let quadrilateral = pairs
        .iter()
        .filter(|pair| pair.cycles.quadrilateral)
        .count();
    let distance = pairs
        .iter()
        .map(|pair| pair.distance_gap)
        .fold(0., f64::max);
    let weight = pairs.iter().map(|pair| pair.weight_gap).fold(0., f64::max);
    let delay = pairs
        .iter()
        .map(|pair| pair.delay_gap_us)
        .max()
        .unwrap_or(0);
    println!(
        "cycle_lesion control={control} eligible={eligible} cut={} triangle={triangle} quadrilateral={quadrilateral} max_distance_gap={distance:.6} max_weight_gap={weight:.6} max_delay_gap_us={delay}",
        cut.len()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_simple_three_and_four_edge_returns_count() {
        let graph = |edges: &[(u64, &[u64])]| {
            edges
                .iter()
                .map(|&(cell, targets)| {
                    (
                        NeuronId(cell),
                        targets.iter().copied().map(NeuronId).collect(),
                    )
                })
                .collect()
        };
        let reciprocal = graph(&[(0, &[1, 2]), (1, &[0, 3]), (2, &[0]), (3, &[1])]);
        assert_eq!(
            cycles(&reciprocal, NeuronId(0), NeuronId(1)),
            Cycles::default()
        );
        let self_contact = graph(&[(0, &[0, 1]), (1, &[0])]);
        assert_eq!(
            cycles(&self_contact, NeuronId(0), NeuronId(0)),
            Cycles::default()
        );

        let triangle = graph(&[(0, &[1]), (1, &[2]), (2, &[0])]);
        assert_eq!(
            cycles(&triangle, NeuronId(0), NeuronId(1)),
            Cycles {
                triangle: true,
                quadrilateral: false
            }
        );

        let quadrilateral = graph(&[(0, &[1]), (1, &[2]), (2, &[3]), (3, &[0])]);
        assert_eq!(
            cycles(&quadrilateral, NeuronId(0), NeuronId(1)),
            Cycles {
                triangle: false,
                quadrilateral: true
            }
        );
    }
}
