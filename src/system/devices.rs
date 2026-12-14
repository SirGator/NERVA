//! Boundary adapters use native root mappings and real peripheral neurons.

use super::{NervousSystem, RegionId, SynapseProfile, SystemError, SystemError::Invalid};
use crate::{
    config::NeuronConfig,
    core::{Neuron, NeuronId, NeuronRole, Polarity, SimTime, Spike},
    io::{ChannelId, Effector, EffectorSignal, Receptor},
    learning::SpatialPlasticity,
    nerves::{Fiber, FiberDirection, FiberId, Mapping, Routing},
    roots::{Root, RootChannel, RootDirection, RootId},
    runtime::{Simulation, SimulationError},
    transduction::{DirectSensoryTransducer, SensoryTransducer},
};
use std::collections::{BTreeMap, BTreeSet};

/// One external channel and its reference position in the spawn grid.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ChannelBinding {
    pub channel: ChannelId,
    /// Index in the selected spawn record.
    pub cell: usize,
    pub delay_us: u64,
    pub gain: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SensorConfig {
    pub name: String,
    pub channels: Vec<ChannelBinding>,
    /// Number of nearby receptor cells connected to each anchor cell.
    pub fan_in: usize,
    pub synapses: SynapseProfile,
    /// Strength of observation-driven replacement within the sensor.
    pub adaptation: f32,
}

#[derive(Clone, Debug, PartialEq)]
pub struct EffectorConfig {
    pub name: String,
    pub channels: Vec<ChannelBinding>,
    /// Each selected processing cell drives a dedicated motor cell.
    pub synapses: SynapseProfile,
}

#[derive(Default)]
pub(super) struct Devices {
    mapping: Mapping,
    next_root: u64,
    roots: BTreeMap<RootId, Root>,
    pending_inputs: Vec<(SimTime, NeuronId, f32)>,
    sensors: BTreeMap<RootId, Sensor>,
    effectors: BTreeMap<RootId, Box<dyn Effector>>,
    outputs: BTreeMap<SimTime, Vec<(RootId, EffectorSignal)>>,
}

struct Sensor {
    source: Box<dyn Receptor>,
    encoder: Box<dyn SensoryTransducer>,
    polled_until: Option<SimTime>,
}

struct DevicePlan {
    root: Root,
    mapping: Mapping,
    cells: Vec<Neuron>,
    anchors: Vec<NeuronId>,
    next_neuron: u64,
}

impl NervousSystem {
    pub fn attach_sensor(
        &mut self,
        region: RegionId,
        config: SensorConfig,
        sensor: impl Receptor + 'static,
    ) -> Result<RootId, SystemError> {
        self.attach_sensor_with_transducer(region, config, sensor, DirectSensoryTransducer::new())
    }

    pub fn attach_sensor_with_transducer(
        &mut self,
        region: RegionId,
        config: SensorConfig,
        sensor: impl Receptor + 'static,
        encoder: impl SensoryTransducer + 'static,
    ) -> Result<RootId, SystemError> {
        config.synapses.validate()?;
        if config.fan_in == 0
            || config.fan_in > config.channels.len()
            || !(0. ..=1.).contains(&config.adaptation)
        {
            return Err(Invalid("invalid sensor contact budget or adaptation"));
        }
        #[cfg(not(feature = "development"))]
        if config.adaptation != 0. {
            return Err(Invalid(
                "sensor adaptation requires the development feature",
            ));
        }
        #[cfg(feature = "development")]
        if config.adaptation != 0. && !self.growth.is_enabled() {
            return Err(Invalid(
                "sensor adaptation requires a configured growth window",
            ));
        }
        let DevicePlan {
            root,
            mapping,
            cells,
            anchors,
            next_neuron,
        } = self.plan_device(
            region,
            config.name,
            &config.channels,
            RootDirection::Sensory,
        )?;
        #[cfg(feature = "development")]
        let ids: std::sync::Arc<[NeuronId]> = cells.iter().map(Neuron::id).collect();
        let mut synapses = Vec::new();
        let mut next = self.next_synapse;
        #[cfg(feature = "development")]
        let mut growth_rows = Vec::new();
        for post in anchors.into_iter().collect::<BTreeSet<_>>() {
            let post = self.network().neuron(post).unwrap();
            let mut candidates: Vec<_> = cells.iter().collect();
            candidates.sort_unstable_by(|a, b| {
                let position = post.position();
                a.position()
                    .distance_to(position)
                    .total_cmp(&b.position().distance_to(position))
                    .then(a.id().cmp(&b.id()))
            });
            let profile = self.profiles[&post.id()];
            let mut synapse_profile = config.synapses;
            let learning = profile.plasticity.native();
            if synapse_profile.plastic && learning.enabled {
                synapse_profile.weight = synapse_profile
                    .weight
                    .clamp(learning.min_weight, learning.max_weight);
            }
            #[cfg(feature = "development")]
            let first = synapses.len();
            for pre in candidates.into_iter().take(config.fan_in) {
                super::topology::validate_distance(pre, post)?;
                synapses.push(synapse_profile.edge(&mut next, pre, post.id(), 1.)?);
            }
            #[cfg(feature = "development")]
            if config.adaptation > 0. && config.fan_in < cells.len() {
                growth_rows.push(super::growth::Row::new(
                    post.id(),
                    &synapses[first..],
                    super::growth::Sources::Sensory(ids.clone()),
                    synapse_profile,
                    super::GrowthField {
                        adaptation: config.adaptation,
                        ..profile.growth
                    },
                    1.,
                ));
            }
        }
        self.simulation.extend_network(cells, synapses)?;
        self.next_neuron = next_neuron;
        self.next_synapse = next;
        let root = self.devices.register(root, mapping);
        self.devices.sensors.insert(
            root,
            Sensor {
                source: Box::new(sensor),
                encoder: Box::new(encoder),
                polled_until: self.completed_until(),
            },
        );
        #[cfg(feature = "development")]
        self.growth.extend(growth_rows, self.birth_time());
        Ok(root)
    }

    pub fn attach_effector(
        &mut self,
        region: RegionId,
        config: EffectorConfig,
        effector: impl Effector + 'static,
    ) -> Result<RootId, SystemError> {
        config.synapses.validate()?;
        let DevicePlan {
            root,
            mapping,
            cells,
            anchors,
            next_neuron,
        } = self.plan_device(region, config.name, &config.channels, RootDirection::Motor)?;
        let mut next = self.next_synapse;
        let mut synapses = Vec::with_capacity(cells.len());
        let profile = SynapseProfile {
            plastic: false,
            ..config.synapses
        };
        for (&anchor, post) in anchors.iter().zip(&cells) {
            let pre = self.network().neuron(anchor).unwrap();
            synapses.push(profile.edge(&mut next, pre, post.id(), 1.)?);
        }
        self.simulation.extend_network(cells, synapses)?;
        self.next_neuron = next_neuron;
        self.next_synapse = next;
        let root = self.devices.register(root, mapping);
        self.devices.effectors.insert(root, Box::new(effector));
        Ok(root)
    }

    /// Channel-to-neuron associations live only in the native mapping.
    pub fn mapping(&self) -> &Mapping {
        &self.devices.mapping
    }

    pub fn root(&self, id: RootId) -> Option<&Root> {
        self.devices.roots.get(&id)
    }

    fn plan_device(
        &self,
        id: RegionId,
        name: String,
        channels: &[ChannelBinding],
        direction: RootDirection,
    ) -> Result<DevicePlan, SystemError> {
        let region = self.region(id).ok_or(SystemError::UnknownRegion(id))?;
        if channels.is_empty() || self.devices.next_root == u64::MAX {
            return Err(Invalid("empty channel list or exhausted root IDs"));
        }
        let root_id = RootId(self.devices.next_root);
        let root = Root::new(
            root_id,
            name,
            direction,
            channels
                .iter()
                .map(|binding| RootChannel {
                    channel: binding.channel,
                })
                .collect(),
        )
        .map_err(Invalid)?;
        let mut mapping = self.devices.mapping.clone();
        let mut cells = Vec::with_capacity(channels.len());
        let mut anchors = Vec::with_capacity(channels.len());
        let mut next = self.next_neuron;
        let (role, fiber_direction) = match direction {
            RootDirection::Sensory => (NeuronRole::Sensory, FiberDirection::Sensory),
            RootDirection::Motor => (NeuronRole::Motor, FiberDirection::Motor),
        };
        for &binding in channels {
            let &anchor = region
                .neurons
                .get(binding.cell)
                .ok_or(Invalid("unknown channel anchor"))?;
            let position = self.network().neuron(anchor).unwrap().position();
            let id = NeuronId(next);
            next = next.checked_add(1).ok_or(Invalid("neuron ID overflow"))?;
            let fiber = Fiber::new(
                FiberId(id.0),
                fiber_direction,
                id,
                binding.delay_us,
                binding.gain,
            )
            .map_err(Invalid)?;
            mapping
                .add_fiber(fiber)
                .map_err(|_| Invalid("duplicate device fiber"))?;
            match direction {
                RootDirection::Sensory => mapping.map_sensory(&root, binding.channel, fiber.id),
                RootDirection::Motor => mapping.map_motor(&root, binding.channel, fiber.id),
            }
            .map_err(|_| Invalid("invalid device mapping"))?;
            cells.push(
                Neuron::new(
                    id,
                    position,
                    Polarity::Excitatory,
                    Some(role),
                    NeuronConfig {
                        resting_potential: 0.,
                        reset_potential: 0.,
                        threshold: 1.,
                        ..NeuronConfig::default()
                    },
                    self.birth_time(),
                )
                .map_err(SimulationError::Neuron)?,
            );
            anchors.push(anchor);
        }
        Ok(DevicePlan {
            root,
            mapping,
            cells,
            anchors,
            next_neuron: next,
        })
    }
}

impl Devices {
    fn register(&mut self, root: Root, mapping: Mapping) -> RootId {
        let id = root.id;
        self.roots.insert(id, root);
        self.mapping = mapping;
        self.next_root += 1;
        id
    }

    pub fn schedule_inputs(
        &mut self,
        simulation: &mut Simulation<SpatialPlasticity>,
        completed: Option<SimTime>,
        deadline: SimTime,
    ) -> Result<(), SystemError> {
        for (&root, sensor) in &mut self.sensors {
            if let Some(polled) = sensor.polled_until {
                if deadline < polled {
                    return Err(SystemError::CompletedTime {
                        completed: polled,
                        requested: deadline,
                    });
                }
                if deadline == polled {
                    continue;
                }
            }
            let previous = sensor.polled_until.or(completed);
            let observations = sensor.source.observations_until(deadline);
            if observations.iter().any(|signal| {
                signal.at > deadline
                    || previous.is_some_and(|time| signal.at <= time)
                    || self.mapping.sensory_fiber(root, signal.channel).is_none()
            }) {
                return Err(Invalid(
                    "sensor returned an unknown channel or a timestamp outside the requested interval",
                ));
            }
            for signal in observations {
                sensor.encoder.push(signal)?;
            }
            let mut spikes = Vec::new();
            sensor.encoder.advance_until(deadline, &mut spikes)?;
            let mut routed = Vec::with_capacity(spikes.len());
            for spike in spikes {
                if spike.at > deadline || previous.is_some_and(|time| spike.at <= time) {
                    return Err(Invalid(
                        "transducer returned a spike outside the requested interval",
                    ));
                }
                let impulse = Routing::sensory(&self.mapping, root, spike)?
                    .ok_or(Invalid("transducer returned an unknown channel"))?;
                routed.push((impulse.arrives_at, impulse.neuron, impulse.amplitude));
            }
            self.pending_inputs.extend(routed);
            sensor.polled_until = Some(deadline);
        }
        self.pending_inputs
            .sort_by_key(|&(time, neuron, _)| (time, neuron));
        simulation.schedule_external_inputs(&self.pending_inputs)?;
        self.pending_inputs.clear();
        Ok(())
    }

    pub fn route_outputs(&mut self, spikes: &[Spike]) -> Result<(), SystemError> {
        for spike in spikes {
            for impulse in Routing::motor(&self.mapping, spike.neuron_id, spike.time)? {
                self.outputs.entry(impulse.arrives_at).or_default().push((
                    impulse.root,
                    EffectorSignal {
                        channel: impulse.channel,
                        at: impulse.arrives_at,
                        value: impulse.amplitude,
                    },
                ));
            }
        }
        Ok(())
    }

    pub fn deliver_outputs(&mut self, deadline: SimTime) {
        while self
            .outputs
            .first_key_value()
            .is_some_and(|(&at, _)| at <= deadline)
        {
            let (_, signals) = self.outputs.pop_first().unwrap();
            for (root, signal) in signals {
                self.effectors
                    .get_mut(&root)
                    .expect("mapped effector")
                    .apply(signal);
            }
        }
    }
}
