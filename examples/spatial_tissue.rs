//! Matched probe of three spatial profiles sharing one recurrent network.

use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    config::NeuronConfig,
    core::{NeuronId, NeuronRole, SimTime},
    io::{ChannelId, Effector, EffectorSignal, Receptor, ReceptorSignal},
    math::Position3D,
    runtime::ObservationEvent,
    system::{ChannelBinding, EffectorConfig, FieldMode, SensorConfig, SynapseProfile},
};
use std::{
    cell::RefCell,
    collections::{BTreeMap, VecDeque},
    error::Error,
    rc::Rc,
};

#[cfg(feature = "development")]
#[path = "spatial_tissue/continuation.rs"]
mod continuation;
#[cfg(feature = "development")]
#[path = "spatial_tissue/cycle_lesion.rs"]
mod cycle_lesion;
#[cfg(feature = "development")]
#[path = "spatial_tissue/diagnostics.rs"]
mod diagnostics;
#[cfg(feature = "development")]
#[path = "spatial_tissue/input_gain.rs"]
mod input_gain;
#[cfg(feature = "development")]
#[path = "spatial_tissue/tissue_diagnostics.rs"]
mod tissue_diagnostics;
#[path = "spatial_tissue/transfer.rs"]
mod transfer;
#[cfg(feature = "development")]
#[path = "spatial_tissue/transfer_learning.rs"]
mod transfer_learning;

const INPUT_START_US: u64 = 1_000;
const INPUT_INTERVAL_US: u64 = 5_000;
const INPUT_WINDOWS: u64 = 18;
#[cfg(feature = "development")]
const LAST_INPUT_US: u64 = INPUT_START_US + (INPUT_WINDOWS - 1) * INPUT_INTERVAL_US;
const HORIZON: SimTime = SimTime(128_000);
const DEVICE_SYNAPSE: SynapseProfile = SynapseProfile {
    weight: 1.3,
    delay_us: 100,
    plastic: false,
    short_term: None,
};
const DEVICE_DELAY_US: u64 = 25;
const SENSOR_CHANNELS: u64 = 64;

struct PulseSource(VecDeque<ReceptorSignal>);
impl Receptor for PulseSource {
    fn observations_until(&mut self, until: SimTime) -> Vec<ReceptorSignal> {
        let count = self.0.partition_point(|event| event.at <= until);
        self.0.drain(..count).collect()
    }
}

struct PulseRecorder(Rc<RefCell<Vec<EffectorSignal>>>);
impl Effector for PulseRecorder {
    fn apply(&mut self, signal: EffectorSignal) {
        self.0.borrow_mut().push(signal);
    }
}

fn sites(size_multiplier: usize) -> [RegionConfig; 3] {
    let neuron = NeuronConfig {
        resting_potential: 0.,
        reset_potential: 0.,
        threshold: 1.15,
        refractory_period_us: 2_500,
        membrane_tau_us: 6_000.,
        ..NeuronConfig::default()
    };
    let experiments = [
        (1_024, (-2.0, -1.0), 0.008, 0.92, 0.15, 1.2, 0.65),
        (2_048, (2.0, -1.0), 0.003, 0.45, 0.18, 0.8, 0.50),
        (1_024, (0.0, 2.0), 0.024, 0.75, 0.22, 1.2, 0.82),
    ];
    experiments.map(
        |(size, (x, y), rate, locality, p_inhibitory, gain, adaptation)| {
            let mut config = RegionConfig::new(size * size_multiplier);
            config.geometry.center = Position3D::new(x, y, 0.);
            config.geometry.spread = Position3D::new(1.7, 1.5, 1.);
            config.geometry.spacing = 0.085;
            config.population.inhibitory_probability = p_inhibitory;
            config.neurons.base = neuron;
            config.plasticity.learning_rate = rate;
            config.plasticity.depression_rate = 1.2 * rate;
            config.synapses.weight = 0.52;
            config.growth.locality = locality;
            config.growth.adaptation = adaptation;
            config.growth.length = 0.32;
            config.regulation.inhibitory_gain = gain;
            config
        },
    )
}

struct Trial {
    system: NervousSystem,
    site_of: BTreeMap<NeuronId, usize>,
    output: Rc<RefCell<Vec<EffectorSignal>>>,
}

#[derive(Clone, Copy)]
struct TransferPlasticity {
    rate_scale: f32,
    max_weight: f32,
    window_us: u64,
}

#[derive(Clone, Copy)]
struct TissueParameters {
    size_multiplier: usize,
    inhibition_scale: f32,
    recurrent_weight_scale: f32,
    threshold_adaptation: f32,
    #[cfg(feature = "development")]
    association_intrinsic_drive: f32,
    transfer_plasticity: Option<TransferPlasticity>,
    #[cfg(feature = "development")]
    directed_growth: Option<nerva::system::DirectedGrowthConfig>,
    #[cfg(feature = "development")]
    radial_growth: Option<nerva::system::RadialGrowthConfig>,
    #[cfg(feature = "development")]
    tissue_regulation: Option<nerva::system::TissueRegulationConfig>,
    #[cfg(feature = "development")]
    growth_temporal_lead: bool,
    #[cfg(feature = "development")]
    growth_protection: Option<(std::num::NonZeroU16, Option<std::num::NonZeroU8>)>,
    #[cfg(feature = "development")]
    growth_evidence_gain: f32,
    #[cfg(feature = "development")]
    growth_competition: Option<nerva::system::GrowthCompetitionConfig>,
    #[cfg(feature = "development")]
    association_dopamine_sensitivity: f32,
}

impl Default for TissueParameters {
    fn default() -> Self {
        Self {
            size_multiplier: 1,
            inhibition_scale: 1.,
            recurrent_weight_scale: 1.,
            threshold_adaptation: 0.,
            #[cfg(feature = "development")]
            association_intrinsic_drive: 0.,
            transfer_plasticity: None,
            #[cfg(feature = "development")]
            directed_growth: None,
            #[cfg(feature = "development")]
            radial_growth: None,
            #[cfg(feature = "development")]
            tissue_regulation: None,
            #[cfg(feature = "development")]
            growth_temporal_lead: false,
            #[cfg(feature = "development")]
            growth_protection: None,
            #[cfg(feature = "development")]
            growth_evidence_gain: 0.,
            #[cfg(feature = "development")]
            growth_competition: None,
            #[cfg(feature = "development")]
            association_dopamine_sensitivity: 0.,
        }
    }
}

fn reference_exposures() -> VecDeque<ReceptorSignal> {
    let mut exposures = VecDeque::new();
    for window in 0..INPUT_WINDOWS {
        let time = INPUT_START_US + window * INPUT_INTERVAL_US;
        for channel in 0..SENSOR_CHANNELS {
            if (channel + window) % 4 != 0 {
                exposures.push_back(ReceptorSignal {
                    at: SimTime(time),
                    channel: ChannelId(channel),
                    value: 1.,
                });
            }
        }
    }
    exposures
}

fn trial(
    config: SystemConfig,
    parameters: TissueParameters,
    exposures: VecDeque<ReceptorSignal>,
) -> Result<Trial, Box<dyn Error>> {
    let mut system = NervousSystem::new(config)?;
    #[cfg(feature = "development")]
    if let Some(config) = parameters.directed_growth {
        system = system.with_directed_growth(config)?;
    }
    #[cfg(feature = "development")]
    if let Some(config) = parameters.radial_growth {
        system = system.with_radial_growth(config)?;
    }
    #[cfg(feature = "development")]
    if let Some(config) = parameters.tissue_regulation {
        system = system.with_tissue_regulation(config)?;
    }
    #[cfg(feature = "development")]
    if parameters.growth_temporal_lead {
        system = system.with_growth_temporal_lead();
    }
    #[cfg(feature = "development")]
    if let Some((windows, confirmations)) = parameters.growth_protection {
        system = match confirmations {
            Some(count) => system.with_growth_coactivity_protection(windows, count),
            None => system.with_growth_transmission_protection(windows),
        };
    }
    #[cfg(feature = "development")]
    if parameters.growth_evidence_gain != 0. {
        system = system.with_growth_evidence_weight(parameters.growth_evidence_gain)?;
    }
    #[cfg(feature = "development")]
    if let Some(config) = parameters.growth_competition {
        system = system.with_growth_weight_competition(config)?;
    }
    let mut sites = sites(parameters.size_multiplier);
    #[cfg(feature = "development")]
    {
        sites[1].neurons.base.intrinsic.intrinsic_drive = parameters.association_intrinsic_drive;
        if parameters.association_dopamine_sensitivity > 0. {
            sites[1].neurons.receptors = Some(nerva::core::ReceptorProfile {
                dopamine_d1_like: parameters.association_dopamine_sensitivity,
                ..Default::default()
            });
        }
    }
    for site in &mut sites {
        site.regulation.inhibitory_gain *= parameters.inhibition_scale;
        site.synapses.weight *= parameters.recurrent_weight_scale;
        site.neurons.base.intrinsic.threshold_adaptation_gain = parameters.threshold_adaptation;
        if let Some(plasticity) = parameters.transfer_plasticity {
            site.plasticity.learning_rate *= plasticity.rate_scale;
            site.plasticity.depression_rate *= plasticity.rate_scale;
            site.plasticity.max_weight = plasticity.max_weight;
            site.plasticity.window_us = plasticity.window_us;
        }
    }
    let ids = system.spawn_regions(sites)?;
    let site_of: BTreeMap<NeuronId, usize> = ids
        .iter()
        .enumerate()
        .flat_map(|(i, &id)| {
            system
                .region(id)
                .unwrap()
                .neurons
                .iter()
                .map(move |&cell| (cell, i))
        })
        .collect();
    let ports = |count: usize, stride: usize| {
        (0..count)
            .map(|i| ChannelBinding {
                channel: ChannelId(i as u64),
                cell: i * stride,
                delay_us: DEVICE_DELAY_US,
                gain: 1.,
            })
            .collect()
    };
    system.attach_sensor(
        ids[0],
        SensorConfig {
            name: "Synthetic pulses".into(),
            channels: ports(SENSOR_CHANNELS as usize, 16 * parameters.size_multiplier),
            fan_in: 1,
            synapses: DEVICE_SYNAPSE,
            adaptation: 0.,
        },
        PulseSource(exposures),
    )?;
    let output = Rc::new(RefCell::new(Vec::new()));
    system.attach_effector(
        ids[1],
        EffectorConfig {
            name: "Pulse counter".into(),
            channels: ports(16, 113 * parameters.size_multiplier),
            synapses: DEVICE_SYNAPSE,
        },
        PulseRecorder(output.clone()),
    )?;
    Ok(Trial {
        system,
        site_of,
        output,
    })
}

fn probe(mode: FieldMode, seed: u64) -> Result<(usize, usize), Box<dyn Error>> {
    let Trial {
        mut system,
        site_of,
        output,
    } = trial(
        SystemConfig {
            field_mode: mode,
            seed,
            ..Default::default()
        },
        TissueParameters::default(),
        reference_exposures(),
    )?;
    let internal = system
        .network()
        .neurons()
        .filter(|n| n.role() == Some(NeuronRole::Processing))
        .count();
    let budget = system.network().synapse_count();
    let cross_site = system
        .network()
        .synapses()
        .filter(|edge| {
            site_of
                .get(&edge.pre())
                .zip(site_of.get(&edge.post()))
                .is_some_and(|(a, b)| a != b)
        })
        .count();
    let report = system.run_until(HORIZON)?;
    let mut spikes = [0; 3];
    for event in system.event_log() {
        if let ObservationEvent::SpikeEmitted(spike) = event
            && let Some(&site) = site_of.get(&spike.neuron_id)
        {
            spikes[site] += 1;
        }
    }
    assert_eq!(system.network().synapse_count(), budget);
    assert_eq!(internal, 4_096);
    assert_eq!(system.network().neuron_count(), internal + 80);
    println!(
        "{mode:?} seed={seed} internal={internal} synapses={budget} initial_cross_site={cross_site}          spikes={spikes:?} total={} motor={}",
        report.spikes_emitted,
        output.borrow().len()
    );
    Ok((system.network().neuron_count(), budget))
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--transfer") {
        return transfer::run(args);
    }
    if first.as_deref() == Some("--learn-transfer") {
        #[cfg(feature = "development")]
        return transfer_learning::run(args);
        #[cfg(not(feature = "development"))]
        return Err("--learn-transfer requires the development feature".into());
    }
    if first.as_deref() == Some("--tissue-continuation") {
        #[cfg(feature = "development")]
        return continuation::run(args);
        #[cfg(not(feature = "development"))]
        return Err("--tissue-continuation requires the development feature".into());
    }
    if first.as_deref() == Some("--diagnose") {
        #[cfg(feature = "development")]
        return diagnostics::run(
            args.next()
                .map(|seed| seed.parse())
                .transpose()?
                .unwrap_or(42),
        );
        #[cfg(not(feature = "development"))]
        return Err("--diagnose requires the development feature".into());
    }
    let seed = first.map(|s| s.parse()).transpose()?.unwrap_or(42);
    let smooth = probe(FieldMode::Smooth, seed)?;
    assert_eq!(probe(FieldMode::Sharp, seed)?, smooth);
    assert_eq!(probe(FieldMode::Homogeneous, seed)?, smooth);
    Ok(())
}
