use super::{SENSOR_CHANNELS, TissueParameters, Trial, trial};
use nerva::{
    SystemConfig,
    core::{NeuronId, NeuronRole, Polarity, SimTime},
    io::{ChannelId, ReceptorSignal},
    primitives::Weight,
    runtime::ObservationEvent,
};
use std::{collections::BTreeSet, error::Error};

pub(super) const EPISODE_US: u64 = 50_000;
const RESPONSE_US: u64 = 20_000;
pub(super) const QUIET_FROM_US: u64 = 35_000;
const SIGNATURE_CELLS: usize = 8;
const VOLLEYS: u64 = 3;
const OMITTED_CHANNELS: u64 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) enum Route {
    #[default]
    Intact,
    Cut,
    Direct,
    #[cfg(feature = "development")]
    ForwardSites,
}

#[derive(Clone, Copy)]
pub(super) struct Stimulus {
    pub(super) pattern: usize,
    pub(super) variation: u64,
}

pub(super) fn episodes(seed: u64) -> [Option<Stimulus>; 9] {
    let first = (seed % 2) as usize;
    let other = 1 - first;
    let cue = |pattern, variation| Some(Stimulus { pattern, variation });
    [
        cue(first, 0),
        cue(other, 0),
        None,
        cue(other, 1),
        cue(first, 1),
        None,
        cue(first, 2),
        cue(other, 2),
        None,
    ]
}

pub(super) fn test_exposures(seed: u64, offset: u64) -> impl Iterator<Item = ReceptorSignal> {
    episodes(seed)
        .into_iter()
        .enumerate()
        .filter_map(move |(i, stimulus)| stimulus.map(|s| (offset + i as u64 * EPISODE_US, s)))
        .flat_map(|(start, stimulus)| cue_exposures(start, stimulus, VOLLEYS))
}

pub(super) fn cue_exposures(
    start: u64,
    stimulus: Stimulus,
    volleys: u64,
) -> impl Iterator<Item = ReceptorSignal> {
    (0..volleys).flat_map(move |volley| {
        let omitted = OMITTED_CHANNELS * stimulus.variation;
        (0..SENSOR_CHANNELS / 2)
            .filter(move |index| !(omitted..omitted + OMITTED_CHANNELS).contains(index))
            .map(move |index| ReceptorSignal {
                at: SimTime(start + 1_000 + 3_000 * volley),
                channel: ChannelId(2 * index + stimulus.pattern as u64),
                value: 1.,
            })
    })
}

#[derive(Default)]
struct Response {
    signature: Vec<NeuronId>,
    latency_us: Option<u64>,
    sensory_spikes: usize,
    processing_spikes: usize,
    remote_spikes: usize,
    quiet_spikes: usize,
    motor_pulses: usize,
    quiet_motor_pulses: usize,
}

fn record_episode(
    trial: &mut Trial,
    distal: &BTreeSet<NeuronId>,
    start: u64,
) -> Result<Response, Box<dyn Error>> {
    trial.system.run_until(SimTime(start + EPISODE_US - 1))?;
    let mut response = Response::default();
    for event in trial.system.drain_event_log().into_events() {
        let ObservationEvent::SpikeEmitted(spike) = event else {
            continue;
        };
        let elapsed = spike.time.0 - start;
        if let Some(&site) = trial.site_of.get(&spike.neuron_id) {
            response.processing_spikes += 1;
            response.remote_spikes += usize::from(site != 0);
            response.quiet_spikes += usize::from(elapsed >= QUIET_FROM_US);
            if (1_000..RESPONSE_US).contains(&elapsed)
                && response.signature.len() < SIGNATURE_CELLS
                && distal.contains(&spike.neuron_id)
                && !response.signature.contains(&spike.neuron_id)
            {
                response.signature.push(spike.neuron_id);
                if response.signature.len() == SIGNATURE_CELLS {
                    response.latency_us = Some(elapsed - 1_000);
                }
            }
        } else {
            let role = trial
                .system
                .network()
                .neuron(spike.neuron_id)
                .unwrap()
                .role();
            response.sensory_spikes += usize::from(role == Some(NeuronRole::Sensory));
        }
    }
    let mut output = trial.output.borrow_mut();
    response.motor_pulses = output.len();
    response.quiet_motor_pulses = output
        .drain(..)
        .filter(|pulse| pulse.at.0 >= start + QUIET_FROM_US)
        .count();
    Ok(response)
}

pub(super) fn classify(signature: &[NeuronId], templates: [&[NeuronId]; 2]) -> Option<usize> {
    if signature.len() != SIGNATURE_CELLS
        || templates.iter().any(|cells| cells.len() != SIGNATURE_CELLS)
    {
        return None;
    }
    let overlap = templates.map(|cells| signature.iter().filter(|id| cells.contains(id)).count());
    match overlap[0].cmp(&overlap[1]) {
        std::cmp::Ordering::Greater => Some(0),
        std::cmp::Ordering::Less => Some(1),
        std::cmp::Ordering::Equal => None,
    }
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<(), Box<dyn Error>> {
    let seed = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(42);
    let decay = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(10.);
    let inhibition = args
        .next()
        .map(|value| value.parse())
        .transpose()?
        .unwrap_or(1.);
    let mut parameters = TissueParameters {
        inhibition_scale: inhibition,
        ..Default::default()
    };
    let mut route = Route::Intact;
    let mut projection_gain = 1.;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--weight" => {
                parameters.recurrent_weight_scale =
                    args.next().ok_or("Missing weight scale")?.parse()?;
            }
            "--adapt" => {
                parameters.threshold_adaptation =
                    args.next().ok_or("Missing adaptation gain")?.parse()?;
            }
            "--projection" => {
                projection_gain = args.next().ok_or("Missing projection gain")?.parse()?;
            }
            "--cut" if route == Route::Intact => route = Route::Cut,
            "--direct" if route == Route::Intact => route = Route::Direct,
            _ => return Err(format!("Unknown transfer option {flag}").into()),
        }
    }
    let mut trial = trial(
        SystemConfig {
            seed,
            distance_decay_length: decay,
            ..Default::default()
        },
        parameters,
        test_exposures(seed, 0).collect(),
    )?;
    trial.system.set_learning_enabled(false);
    let network = trial.system.network();
    if projection_gain != 1. {
        let weights = network
            .synapses()
            .filter(|edge| {
                trial.site_of.get(&edge.pre()) == Some(&0)
                    && trial.site_of.get(&edge.post()) == Some(&1)
                    && network.neuron(edge.pre()).unwrap().polarity() == Polarity::Excitatory
            })
            .map(|edge| {
                Ok((
                    edge.id(),
                    Weight::new(edge.weight().get() * projection_gain)?,
                ))
            })
            .collect::<Result<Vec<_>, Box<dyn Error>>>()?;
        assert!(!weights.is_empty());
        trial.system.set_synapse_weights(&weights)?;
    }
    apply_route(&mut trial, route)?;
    let score = evaluate(&mut trial, seed, 0, route)?;
    println!(
        "seed={seed} decay={decay} inhibition={inhibition} weight={} adapt={} \
         projection={projection_gain} route={route:?} {score}",
        parameters.recurrent_weight_scale, parameters.threshold_adaptation,
    );
    Ok(())
}

pub(super) fn apply_route(trial: &mut Trial, route: Route) -> Result<(), Box<dyn Error>> {
    if route == Route::Intact {
        return Ok(());
    }
    let contacts: Vec<_> = trial
        .system
        .network()
        .synapses()
        .filter(|edge| {
            let Some((&source, &target)) = trial
                .site_of
                .get(&edge.pre())
                .zip(trial.site_of.get(&edge.post()))
            else {
                return false;
            };
            match route {
                Route::Cut => source == 0 && target != 0,
                Route::Direct => (source, target) != (0, 1),
                #[cfg(feature = "development")]
                Route::ForwardSites => {
                    let regions = trial.system.regions();
                    regions[source].config.geometry.center.x
                        > regions[target].config.geometry.center.x
                }
                Route::Intact => false,
            }
        })
        .map(|edge| edge.id())
        .collect();
    assert!(!contacts.is_empty());
    trial
        .system
        .disable_synapses_and_cancel_arrivals(&contacts)?;
    Ok(())
}

pub(super) struct Score {
    complete: usize,
    correct: usize,
    quiet: usize,
    quiet_blanks: usize,
}

impl std::fmt::Display for Score {
    fn fmt(&self, out: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            complete,
            correct,
            quiet,
            quiet_blanks,
        } = *self;
        let passed = complete == 6 && correct == 4 && quiet == 6 && quiet_blanks == 3;
        write!(
            out,
            "complete={complete}/6 correct={correct}/4 quiet={quiet}/6 blank={quiet_blanks}/3 passed={passed}"
        )
    }
}

pub(super) fn evaluate(
    trial: &mut Trial,
    seed: u64,
    offset: u64,
    route: Route,
) -> Result<Score, Box<dyn Error>> {
    let distal: BTreeSet<_> = trial
        .system
        .network()
        .neurons()
        .filter(|cell| {
            trial.site_of.get(&cell.id()) == Some(&1)
                && cell.position().x >= 2.
                && cell.polarity() == Polarity::Excitatory
        })
        .map(|cell| cell.id())
        .collect();
    let mut templates = [Vec::new(), Vec::new()];
    let mut complete = 0;
    let mut correct = 0;
    let mut quiet = 0;
    let mut quiet_blanks = 0;
    for (index, stimulus) in episodes(seed).into_iter().enumerate() {
        let observed = record_episode(trial, &distal, offset + index as u64 * EPISODE_US)?;
        assert_eq!(
            observed.sensory_spikes as u64,
            if stimulus.is_some() {
                VOLLEYS * (SENSOR_CHANNELS / 2 - OMITTED_CHANNELS)
            } else {
                0
            }
        );
        if route == Route::Cut {
            assert_eq!(observed.remote_spikes, 0);
            assert_eq!(observed.motor_pulses, 0);
        }
        let mut predicted = None;
        if let Some(stimulus) = stimulus {
            complete += usize::from(observed.latency_us.is_some());
            quiet += usize::from(observed.quiet_spikes == 0 && observed.quiet_motor_pulses == 0);
            if stimulus.variation == 0 {
                templates[stimulus.pattern] = observed.signature.clone();
            } else {
                predicted = classify(&observed.signature, templates.each_ref().map(Vec::as_slice));
                correct += usize::from(predicted == Some(stimulus.pattern));
            }
        } else {
            quiet_blanks +=
                usize::from(observed.processing_spikes == 0 && observed.motor_pulses == 0);
        }
        println!(
            "episode={index} stimulus={:?} predicted={predicted:?} cells={} latency_us={:?} \
             spikes={} remote={} quiet_spikes={} motor={} quiet_motor={} signature={:?}",
            stimulus.map(|s| s.pattern),
            observed.signature.len(),
            observed.latency_us,
            observed.processing_spikes,
            observed.remote_spikes,
            observed.quiet_spikes,
            observed.motor_pulses,
            observed.quiet_motor_pulses,
            observed.signature.iter().map(|id| id.0).collect::<Vec<_>>(),
        );
    }
    Ok(Score {
        complete,
        correct,
        quiet,
        quiet_blanks,
    })
}
