//! Label-free discovery during training and external tests of retained responses.
use super::{
    TissueParameters, TransferPlasticity, Trial,
    input_gain::{Gain, InputGain},
    transfer::{
        EPISODE_US, QUIET_FROM_US, Stimulus, classify, cue_exposures, episodes, test_exposures,
    },
    trial,
};
use nerva::{
    SystemConfig,
    config::HomeostasisConfig,
    core::{NeuronId, Polarity, ShortTermConfig, SimTime},
    io::ReceptorSignal,
    runtime::ObservationEvent,
    system::{FieldMode, RadialGrowthConfig, TissueRegulationConfig},
};
use std::{
    cell::Cell,
    cmp::Reverse,
    collections::{BTreeMap, BTreeSet},
    error::Error,
    num::{NonZeroU8, NonZeroU16},
    rc::Rc,
};

const TRAIN: u64 = 48;
const BEFORE_A: u64 = TRAIN + 2;
const BEFORE_B: u64 = BEFORE_A + 9;
const SECOND: u64 = BEFORE_B + 9;
const AFTER_A: u64 = SECOND + TRAIN + 2;
const AFTER_B: u64 = AFTER_A + 9;
const GROUP_SIZE: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Condition {
    Naive,
    Learn,
    Frozen,
    Lesion,
    Matched,
}

fn family(
    signals: impl Iterator<Item = ReceptorSignal>,
    second: bool,
) -> impl Iterator<Item = ReceptorSignal> {
    signals.map(move |mut signal| {
        if second {
            let channel = signal.channel.0;
            signal.channel.0 = (channel & !3) | ((channel & 1) << 1) | ((channel & 2) >> 1);
        }
        signal
    })
}

fn train_exposures(seed: u64, offset: u64, second: bool) -> impl Iterator<Item = ReceptorSignal> {
    family(
        (0..TRAIN).flat_map(move |i| {
            cue_exposures(
                (offset + i) * EPISODE_US,
                Stimulus {
                    pattern: ((i + seed % 2) % 2) as usize,
                    variation: 3 + (i / 2) % 5,
                },
                3,
            )
        }),
        second,
    )
}

#[derive(Default)]
struct Sample {
    signature: Vec<NeuronId>,
    early: BTreeSet<NeuronId>,
    spikes: usize,
    late: usize,
    motor: usize,
}

fn sample(
    trial: &mut Trial,
    eligible: &BTreeSet<NeuronId>,
    episode: u64,
) -> Result<Sample, Box<dyn Error>> {
    let start = episode * EPISODE_US;
    trial.system.run_until(SimTime(start + EPISODE_US - 1))?;
    let mut result = Sample::default();
    for event in trial.system.drain_event_log().into_events() {
        if let ObservationEvent::SpikeEmitted(spike) = event
            && trial.site_of.contains_key(&spike.neuron_id)
        {
            let elapsed = spike.time.0 - start;
            result.spikes += 1;
            result.late += usize::from(elapsed >= QUIET_FROM_US);
            if (1_000..20_000).contains(&elapsed)
                && eligible.contains(&spike.neuron_id)
                && result.early.insert(spike.neuron_id)
                && result.signature.len() < 8
            {
                result.signature.push(spike.neuron_id);
            }
        }
    }
    let mut output = trial.output.borrow_mut();
    result.motor = output.len();
    result.late += output
        .drain(..)
        .filter(|pulse| pulse.at.0 >= start + QUIET_FROM_US)
        .count();
    Ok(result)
}

type Groups = [BTreeSet<NeuronId>; 2];

fn affinity(a: u16, b: u16) -> u32 {
    1_000 * (a & b).count_ones() / (a | b).count_ones().max(1)
}

fn discover(masks: &BTreeMap<NeuronId, u16>) -> Option<Groups> {
    let mut candidates: Vec<_> = masks
        .iter()
        .filter(|(_, bits)| bits.count_ones() >= 4)
        .map(|(&id, &bits)| (id, bits))
        .collect();
    if candidates.len() < 2 * GROUP_SIZE {
        return None;
    }
    let &(_, first) = candidates
        .iter()
        .max_by_key(|&&(id, bits)| (bits.count_ones(), Reverse(id)))?;
    candidates.sort_unstable_by_key(|&(id, bits)| (Reverse(affinity(bits, first)), id));
    let first_group = candidates.drain(..GROUP_SIZE).map(|(id, _)| id).collect();
    let &(_, second) = candidates
        .iter()
        .min_by_key(|&&(id, bits)| (affinity(bits, first), Reverse(bits.count_ones()), id))?;
    candidates.sort_unstable_by_key(|&(id, bits)| (Reverse(affinity(bits, second)), id));
    let second_group = candidates
        .iter()
        .take(GROUP_SIZE)
        .map(|&(id, _)| id)
        .collect();
    Some([first_group, second_group])
}

fn outgoing_degree(trial: &Trial, id: NeuronId) -> usize {
    trial
        .system
        .network()
        .outgoing_synapses(id)
        .unwrap()
        .filter(|edge| trial.site_of.contains_key(&edge.post()))
        .count()
}

fn matched_group(
    trial: &Trial,
    groups: &Groups,
    masks: &BTreeMap<NeuronId, u16>,
) -> Option<(BTreeSet<NeuronId>, [u32; 2])> {
    let mut remaining: BTreeSet<_> = masks
        .keys()
        .copied()
        .filter(|id| groups.iter().all(|group| !group.contains(id)))
        .collect();
    let degree: BTreeMap<_, _> = masks
        .keys()
        .map(|&id| (id, outgoing_degree(trial, id)))
        .collect();
    let mut matching = BTreeSet::new();
    let mut discrepancy = [0; 2];
    for &source in &groups[0] {
        let (&id, a, d) = remaining
            .iter()
            .filter(|id| trial.site_of.get(id) == trial.site_of.get(&source))
            .map(|id| {
                (
                    id,
                    masks[id].count_ones().abs_diff(masks[&source].count_ones()),
                    degree[id].abs_diff(degree[&source]) as u32,
                )
            })
            .min_by_key(|&(id, a, d)| (a, d, *id))?;
        discrepancy[0] = discrepancy[0].max(a);
        discrepancy[1] = discrepancy[1].max(d);
        remaining.remove(&id);
        matching.insert(id);
    }
    Some((matching, discrepancy))
}

#[derive(Default)]
struct Reading {
    distal: usize,
    tail: usize,
    templates: [Vec<NeuronId>; 2],
    preference: [i64; 2],
    correct: usize,
    complete: usize,
    quiet: usize,
    blanks: usize,
}

impl Reading {
    fn passes(&self) -> bool {
        self.correct == 4 && self.complete == 6 && self.quiet == 6 && self.blanks == 3
    }

    fn specialized(&self) -> bool {
        let [a, b] = self.preference;
        a.abs() >= 4 && b.abs() >= 4 && a.signum() != b.signum()
    }
}

fn read_family(
    trial: &mut Trial,
    eligible: &BTreeSet<NeuronId>,
    seed: u64,
    offset: u64,
    groups: Option<&Groups>,
    frozen_templates: Option<&[Vec<NeuronId>; 2]>,
) -> Result<Reading, Box<dyn Error>> {
    let mut reading = Reading::default();
    for (i, stimulus) in episodes(seed).into_iter().enumerate() {
        let observed = sample(trial, eligible, offset + i as u64)?;
        if let Some(stimulus) = stimulus {
            reading.distal += observed.early.len();
            reading.tail += observed.late;
            reading.complete += usize::from(observed.signature.len() == 8);
            reading.quiet += usize::from(observed.late == 0);
            if stimulus.variation == 0 {
                reading.templates[stimulus.pattern] = observed.signature;
            } else {
                let templates = frozen_templates.unwrap_or(&reading.templates);
                reading.correct += usize::from(
                    classify(&observed.signature, templates.each_ref().map(Vec::as_slice))
                        == Some(stimulus.pattern),
                );
                if let Some(groups) = groups {
                    for (preference, group) in reading.preference.iter_mut().zip(groups) {
                        let count = observed.early.intersection(group).count() as i64;
                        *preference += if stimulus.pattern == 0 { count } else { -count };
                    }
                }
            }
        } else {
            reading.blanks += usize::from(observed.spikes == 0 && observed.motor == 0);
        }
    }
    Ok(reading)
}

fn show(label: &str, reading: &Reading) {
    println!(
        "phase={label} correct={} complete={} quiet={} blank={} passed={} group_preference={:?} specialized={}",
        reading.correct,
        reading.complete,
        reading.quiet,
        reading.blanks,
        reading.passes(),
        reading.preference,
        reading.specialized()
    );
    println!(
        "response={label} distal={} tail={}",
        reading.distal, reading.tail
    );
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let seed = args.next().ok_or("Missing continuation seed")?.parse()?;
    let (radial, joint, half_release, gain) = match args.next().as_deref() {
        Some("shell") => (false, false, false, None),
        Some("joint") => (true, true, false, None),
        Some("release") => (true, false, true, None),
        Some("release-gain") => (
            true,
            false,
            true,
            Some(Gain::Voltage {
                onset: 0.35,
                maximum: 1.,
            }),
        ),
        Some("tonic") => (true, false, true, Some(Gain::Constant(1.))),
        Some("recovered") => (
            true,
            false,
            true,
            Some(Gain::Recovered {
                quiet_us: 12_000,
                maximum: 1.,
            }),
        ),
        _ => return Err("Expected shell, joint, release, release-gain, tonic or recovered".into()),
    };
    let condition = match args.next().as_deref() {
        Some("naive") => Condition::Naive,
        Some("learn") => Condition::Learn,
        Some("frozen") => Condition::Frozen,
        Some("lesion") => Condition::Lesion,
        Some("matched") => Condition::Matched,
        _ => return Err("Expected naive, learn, frozen, lesion or matched".into()),
    };
    if args.next().is_some() {
        return Err("Unexpected continuation argument".into());
    }
    let exposures = train_exposures(seed, 0, false)
        .chain(test_exposures(seed, BEFORE_A * EPISODE_US))
        .chain(family(test_exposures(seed, BEFORE_B * EPISODE_US), true))
        .chain(train_exposures(seed, SECOND, true))
        .chain(test_exposures(seed, AFTER_A * EPISODE_US))
        .chain(family(test_exposures(seed, AFTER_B * EPISODE_US), true));
    let mut trial = trial(
        SystemConfig {
            seed,
            field_mode: FieldMode::Homogeneous,
            ..Default::default()
        },
        TissueParameters {
            threshold_adaptation: 0.04,
            radial_growth: Some(RadialGrowthConfig {
                min_distance: if radial { 0. } else { 3.5 },
                max_distance: 6.5,
                replacements_per_cell: 3,
                max_active_bins: if joint { 4 } else { 16 },
            }),
            tissue_regulation: joint.then_some(TissueRegulationConfig {
                excitatory_budget: Some(4.16),
                inhibitory_step: 0.08,
                target_active_bins: 4,
            }),
            growth_protection: Some((NonZeroU16::new(4).unwrap(), NonZeroU8::new(4))),
            transfer_plasticity: Some(TransferPlasticity {
                rate_scale: 16.,
                max_weight: 1.05,
                window_us: 2_000,
            }),
            ..Default::default()
        },
        exposures.collect(),
    )?;
    if half_release {
        trial
            .system
            .set_excitatory_tissue_release(ShortTermConfig {
                utilization: 0.5,
                recovery_tau_us: 1.,
                facilitation_increment: 0.,
                facilitation_tau_us: 1.,
            })?;
    }
    if let Some(gain) = gain {
        gain.validate()?;
        let backend = InputGain::new(
            trial.site_of.keys().copied(),
            gain,
            Rc::new(Cell::new(Default::default())),
        );
        trial.system = trial.system.with_compute_backend(backend);
    }
    let eligible = trial
        .system
        .network()
        .neurons()
        .filter(|cell| {
            matches!(trial.site_of.get(&cell.id()), Some(1 | 2))
                && cell.polarity() == Polarity::Excitatory
        })
        .map(|cell| cell.id())
        .collect::<BTreeSet<_>>();
    trial.system = trial.system.with_homeostasis(
        HomeostasisConfig {
            enabled: true,
            update_interval_us: 20_000,
            target_rate_hz: 6.,
            target_input_rate: 4.,
            intrinsic_adjustment_rate: 40.,
            structural_adjustment_rate: 0.,
            min_intrinsic_current: -120.,
            max_intrinsic_current: 125.,
            ..Default::default()
        },
        Some(trial.site_of.keys().copied().collect()),
    )?;
    let fixed: Vec<_> = trial
        .system
        .network()
        .synapses()
        .filter(|edge| edge.is_plastic())
        .map(|edge| edge.id())
        .collect();
    trial.system.set_synapses_plastic(&fixed, false)?;
    if condition == Condition::Naive {
        trial.system.set_learning_enabled(false);
    }

    let mut masks = BTreeMap::<NeuronId, u16>::new();
    for epoch in 0..TRAIN {
        let observed = sample(&mut trial, &eligible, epoch)?;
        if epoch >= TRAIN - 16 {
            for id in observed.early {
                *masks.entry(id).or_default() |= 1 << (epoch - (TRAIN - 16));
            }
        }
    }
    let groups = discover(&masks);
    trial.system.set_learning_enabled(false);
    for epoch in TRAIN..BEFORE_A {
        sample(&mut trial, &eligible, epoch)?;
    }
    let before_a = read_family(&mut trial, &eligible, seed, BEFORE_A, groups.as_ref(), None)?;
    let before_b = read_family(&mut trial, &eligible, seed, BEFORE_B, None, None)?;
    trial
        .system
        .set_learning_enabled(!matches!(condition, Condition::Frozen | Condition::Naive));
    for epoch in SECOND..SECOND + TRAIN {
        sample(&mut trial, &eligible, epoch)?;
    }
    trial.system.set_learning_enabled(false);
    for epoch in SECOND + TRAIN..AFTER_A {
        sample(&mut trial, &eligible, epoch)?;
    }
    let matching = groups
        .as_ref()
        .and_then(|groups| matched_group(&trial, groups, &masks));
    let group = match condition {
        Condition::Lesion => groups
            .as_ref()
            .zip(matching.as_ref())
            .map(|(groups, _)| &groups[0]),
        Condition::Matched => matching.as_ref().map(|(group, _)| group),
        _ => None,
    };
    let mut cut = Vec::new();
    if let Some(group) = group {
        cut.extend(
            trial
                .system
                .network()
                .synapses()
                .filter(|edge| {
                    group.contains(&edge.pre()) && trial.site_of.contains_key(&edge.post())
                })
                .map(|edge| edge.id()),
        );
        trial.system.disable_synapses_and_cancel_arrivals(&cut)?;
    }
    let after_a = read_family(
        &mut trial,
        &eligible,
        seed,
        AFTER_A,
        groups.as_ref(),
        Some(&before_a.templates),
    )?;
    let after_b = read_family(&mut trial, &eligible, seed, AFTER_B, None, None)?;
    let match_error = matching.map(|(_, discrepancy)| discrepancy);
    println!(
        "seed={seed} joint_regulation={joint} condition={condition:?} activity_cells={} discovered={} matched={match_error:?} cut={} both_passed={}",
        masks.len(),
        groups.is_some(),
        cut.len(),
        after_a.passes() && after_b.passes()
    );
    show("old_before", &before_a);
    show("new_before", &before_b);
    show("old_after", &after_a);
    show("new_after", &after_b);
    Ok(())
}
