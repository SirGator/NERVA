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
    cell::Cell,
    collections::{BTreeMap, VecDeque},
    error::Error,
    rc::Rc,
};

struct PulseSource(VecDeque<ReceptorSignal>);
impl Receptor for PulseSource {
    fn observations_until(&mut self, until: SimTime) -> Vec<ReceptorSignal> {
        let count = self.0.partition_point(|event| event.at <= until);
        self.0.drain(..count).collect()
    }
}

struct PulseCounter(Rc<Cell<usize>>);
impl Effector for PulseCounter {
    fn apply(&mut self, _: EffectorSignal) {
        self.0.set(self.0.get() + 1);
    }
}

fn sites() -> [RegionConfig; 3] {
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
            let mut config = RegionConfig::new(size);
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

fn probe(mode: FieldMode, seed: u64) -> Result<(usize, usize), Box<dyn Error>> {
    let mut system = NervousSystem::new(SystemConfig {
        field_mode: mode,
        seed,
        ..Default::default()
    })?;
    let ids = system.spawn_regions(sites())?;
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
                delay_us: 25,
                gain: 1.,
            })
            .collect()
    };
    let synapses = SynapseProfile {
        weight: 1.3,
        delay_us: 100,
        plastic: false,
        short_term: None,
    };
    let channel_count = 64;
    let mut exposures = VecDeque::new();
    for time in (1_000..90_000).step_by(5_000) {
        for channel in 0..channel_count {
            if (channel + time / 5_000) % 4 != 0 {
                exposures.push_back(ReceptorSignal {
                    at: SimTime(time as u64),
                    channel: ChannelId(channel as u64),
                    value: 1.,
                });
            }
        }
    }
    system.attach_sensor(
        ids[0],
        SensorConfig {
            name: "Synthetic pulses".into(),
            channels: ports(channel_count, 16),
            fan_in: 1,
            synapses,
            adaptation: 0.,
        },
        PulseSource(exposures),
    )?;
    let output = Rc::new(Cell::new(0));
    system.attach_effector(
        ids[1],
        EffectorConfig {
            name: "Pulse counter".into(),
            channels: ports(16, 113),
            synapses,
        },
        PulseCounter(output.clone()),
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
    let report = system.run_until(SimTime(128_000))?;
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
        output.get()
    );
    Ok((system.network().neuron_count(), budget))
}

fn main() -> Result<(), Box<dyn Error>> {
    let seed = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(42);
    let smooth = probe(FieldMode::Smooth, seed)?;
    assert_eq!(probe(FieldMode::Sharp, seed)?, smooth);
    assert_eq!(probe(FieldMode::Homogeneous, seed)?, smooth);
    Ok(())
}
