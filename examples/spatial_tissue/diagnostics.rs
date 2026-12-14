use super::{
    DEVICE_DELAY_US, DEVICE_SYNAPSE, HORIZON, INPUT_START_US, LAST_INPUT_US, TissueParameters,
    Trial, reference_exposures, trial,
};
use nerva::{
    SystemConfig,
    core::{NeuronId, NeuronRole, Polarity, SimTime},
    runtime::ObservationEvent,
    system::FieldMode,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
};

const TAIL_START_US: u64 = LAST_INPUT_US + 15_000;

#[derive(Clone, Copy)]
enum Learning {
    Full,
    WeightsOnly,
    Frozen,
}

#[derive(Clone, Copy)]
struct Condition {
    name: &'static str,
    mode: FieldMode,
    learning: Learning,
    distance_decay_length: f32,
    inhibition_scale: f32,
}

const BASELINE: Condition = Condition {
    name: "baseline",
    mode: FieldMode::Smooth,
    learning: Learning::Full,
    distance_decay_length: 10.,
    inhibition_scale: 1.,
};
const FROZEN: Condition = Condition {
    name: "frozen",
    learning: Learning::Frozen,
    ..BASELINE
};

#[derive(Default)]
struct SignedArrivals {
    positive: usize,
    negative: usize,
}

impl SignedArrivals {
    fn record(&mut self, amplitude: f32) {
        self.positive += usize::from(amplitude > 0.);
        self.negative += usize::from(amplitude < 0.);
    }

    fn counts(&self) -> [usize; 2] {
        [self.positive, self.negative]
    }
}

#[derive(Default)]
struct TissueDiagnostics {
    spikes: [usize; 3],
    active: [BTreeSet<NeuronId>; 3],
    first_us: [Option<u64>; 3],
    late_spikes: [usize; 3],
    sensory_spikes: usize,
    motor_spikes: usize,
    visual_to_association: SignedArrivals,
    motor_arrivals: SignedArrivals,
    anchor_spikes: [usize; 2],
}

impl TissueDiagnostics {
    fn measure(trial: &Trial, anchors: &BTreeMap<NeuronId, Polarity>) -> Self {
        let network = trial.system.network();
        let role = |id| network.neuron(id).and_then(|cell| cell.role());
        let mut diagnostics = Self::default();
        for event in trial.system.event_log() {
            match *event {
                ObservationEvent::SpikeEmitted(spike) => {
                    if let Some(&site) = trial.site_of.get(&spike.neuron_id) {
                        diagnostics.active[site].insert(spike.neuron_id);
                        diagnostics.spikes[site] += 1;
                        diagnostics.first_us[site].get_or_insert(spike.time.0);
                        diagnostics.late_spikes[site] += usize::from(spike.time.0 >= TAIL_START_US);
                        if let Some(polarity) = anchors.get(&spike.neuron_id) {
                            diagnostics.anchor_spikes
                                [usize::from(*polarity == Polarity::Inhibitory)] += 1;
                        }
                    } else {
                        diagnostics.sensory_spikes +=
                            usize::from(role(spike.neuron_id) == Some(NeuronRole::Sensory));
                        diagnostics.motor_spikes +=
                            usize::from(role(spike.neuron_id) == Some(NeuronRole::Motor));
                    }
                }
                ObservationEvent::SynapticArrival {
                    source,
                    target,
                    amplitude,
                    ..
                } => {
                    if trial.site_of.get(&source) == Some(&0)
                        && trial.site_of.get(&target) == Some(&1)
                    {
                        diagnostics.visual_to_association.record(amplitude);
                    }
                    if role(target) == Some(NeuronRole::Motor) {
                        diagnostics.motor_arrivals.record(amplitude);
                    }
                }
                _ => {}
            }
        }
        diagnostics
    }
}

type Anatomy = Vec<(NeuronId, NeuronId, Polarity, u64)>;

fn run_condition(condition: Condition, seed: u64) -> Result<Anatomy, Box<dyn Error>> {
    let mut config = SystemConfig {
        field_mode: condition.mode,
        seed,
        distance_decay_length: condition.distance_decay_length,
        ..Default::default()
    };
    if matches!(condition.learning, Learning::WeightsOnly) {
        config.growth_sample_us = None;
    }
    let parameters = TissueParameters {
        inhibition_scale: condition.inhibition_scale,
        ..Default::default()
    };
    let mut trial = trial(config, parameters, reference_exposures())?;
    if matches!(condition.learning, Learning::Frozen) {
        trial.system.set_learning_enabled(false);
    }
    let network = trial.system.network();
    let anatomy: Anatomy = network
        .synapses()
        .map(|edge| {
            (
                edge.pre(),
                edge.post(),
                network.neuron(edge.pre()).unwrap().polarity(),
                edge.delay_us(),
            )
        })
        .collect();
    let anchors = motor_anchors(&trial);
    trial.system.run_until(HORIZON)?;
    assert_eq!(trial.system.network().synapse_count(), anatomy.len());
    let diagnostics = TissueDiagnostics::measure(&trial, &anchors);
    let output = trial.output.borrow();
    let late_pulses = output
        .iter()
        .filter(|pulse| pulse.at.0 >= TAIL_START_US)
        .count();
    println!(
        "{:?} seed={seed} condition={} sensory={} spikes={:?} active={:?} first_us={:?} \
         late={:?} vis_to_assoc={:?} anchors={:?} motor_arrivals={:?} motor_spikes={} pulses={} \
         late_pulses={late_pulses}",
        condition.mode,
        condition.name,
        diagnostics.sensory_spikes,
        diagnostics.spikes,
        diagnostics.active.each_ref().map(BTreeSet::len),
        diagnostics.first_us,
        diagnostics.late_spikes,
        diagnostics.visual_to_association.counts(),
        diagnostics.anchor_spikes,
        diagnostics.motor_arrivals.counts(),
        diagnostics.motor_spikes,
        output.len(),
    );
    Ok(anatomy)
}

fn motor_anchors(trial: &Trial) -> BTreeMap<NeuronId, Polarity> {
    let network = trial.system.network();
    network
        .neurons()
        .filter(|cell| cell.role() == Some(NeuronRole::Motor))
        .flat_map(|cell| network.incoming_synapses(cell.id()).unwrap())
        .map(|edge| (edge.pre(), network.neuron(edge.pre()).unwrap().polarity()))
        .collect()
}

fn direct_anchor_control(seed: u64) -> Result<(), Box<dyn Error>> {
    let mut trial = trial(
        SystemConfig {
            seed,
            ..Default::default()
        },
        TissueParameters::default(),
        Default::default(),
    )?;
    trial.system.set_learning_enabled(false);
    let anchors = motor_anchors(&trial);
    assert_eq!(anchors.len(), 16);
    let excitatory = anchors
        .values()
        .filter(|&&polarity| polarity == Polarity::Excitatory)
        .count();
    assert!(excitatory > 0);
    for &anchor in anchors.keys() {
        trial
            .system
            .schedule_external_input(SimTime(INPUT_START_US), anchor, 1.3)?;
    }
    let delivery_time = SimTime(INPUT_START_US + DEVICE_SYNAPSE.delay_us + DEVICE_DELAY_US);
    trial.system.run_until(delivery_time)?;
    let diagnostics = TissueDiagnostics::measure(&trial, &anchors);
    let output = trial.output.borrow();
    assert_eq!(diagnostics.anchor_spikes, [excitatory, 16 - excitatory]);
    assert_eq!(
        diagnostics.motor_arrivals.counts(),
        [excitatory, 16 - excitatory]
    );
    assert_eq!(diagnostics.motor_spikes, excitatory);
    assert_eq!(output.len(), excitatory);
    assert!(output.iter().all(|pulse| pulse.at == delivery_time));
    println!(
        "Smooth seed={seed} condition=direct_anchors excitatory={excitatory} \
         inhibitory={} pulses={} delivery_us={}",
        16 - excitatory,
        output.len(),
        delivery_time.0,
    );
    Ok(())
}

pub(super) fn run(seed: u64) -> Result<(), Box<dyn Error>> {
    let smooth_anatomy = run_condition(BASELINE, seed)?;
    for mode in [FieldMode::Sharp, FieldMode::Homogeneous] {
        run_condition(Condition { mode, ..BASELINE }, seed)?;
    }
    for condition in [
        Condition {
            name: "weights_only",
            learning: Learning::WeightsOnly,
            ..BASELINE
        },
        FROZEN,
        Condition {
            name: "weak_attenuation",
            distance_decay_length: 1_000_000.,
            ..FROZEN
        },
        Condition {
            name: "half_inhibition",
            inhibition_scale: 0.5,
            ..FROZEN
        },
        Condition {
            name: "weak_attenuation_half_inhibition",
            distance_decay_length: 1_000_000.,
            inhibition_scale: 0.5,
            ..FROZEN
        },
    ] {
        assert_eq!(run_condition(condition, seed)?, smooth_anatomy);
    }
    direct_anchor_control(seed)
}
