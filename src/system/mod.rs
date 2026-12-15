//! Configurable spatial tissue over one event-driven simulation.

mod devices;
#[cfg(feature = "development")]
mod growth;
mod region;
#[cfg(feature = "development")]
mod supply;
mod topology;

pub use devices::{ChannelBinding, EffectorConfig, SensorConfig};
#[cfg(feature = "development")]
pub use growth::{
    DirectedGrowthConfig, GrowthCompetitionConfig, RadialGrowthConfig, TissueRegulationConfig,
};
pub use region::{
    CellProfile, FieldMode, GeometryConfig, GrowthField, LinkConfig, NeuralSpace, NeuronProfile,
    PlasticityConfig, PopulationConfig, Region, RegionConfig, RegionField, RegionId,
    RegulationConfig, SynapseProfile, SynapticFieldSample,
};
#[cfg(feature = "development")]
pub use supply::{DevelopmentField, GrowthSupply, SupplyState};

use crate::{
    cell_profiles::ProfileError,
    compute::ComputeBackend,
    config::{HomeostasisConfig, RuntimeConfig},
    core::{ChemicalSpecies, Network, Neuron, NeuronId, NeuronRole, Polarity, SimTime, SynapseId},
    learning::{LocalHomeostasis, PairStdp, SpatialPlasticity},
    neuromodulation::ChemicalConfig,
    primitives::Weight,
    rng::DeterministicRng,
    runtime::{ObservationEvent, RunReport, Simulation, SimulationError},
};
#[cfg(feature = "development")]
use crate::{core::ReleaseProfile, learning::SubthresholdPlasticity};
#[cfg(feature = "development")]
use std::num::{NonZeroU8, NonZeroU16, NonZeroU64};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    fmt,
};

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct SystemConfig {
    pub runtime: RuntimeConfig,
    pub distance_decay_length: f32,
    pub seed: u64,
    pub field_mode: FieldMode,
    /// Incoming tissue contacts per new cell, capped by available peers.
    pub fan_in: usize,
    pub chemistry: Option<ChemicalConfig>,
    /// Optional 64-sample evidence windows for structural plasticity.
    #[cfg(feature = "development")]
    pub growth_sample_us: Option<NonZeroU64>,
}

impl Default for SystemConfig {
    fn default() -> Self {
        Self {
            runtime: RuntimeConfig::default(),
            distance_decay_length: 10.,
            seed: 0,
            field_mode: FieldMode::Smooth,
            fan_in: 8,
            chemistry: None,
            #[cfg(feature = "development")]
            growth_sample_us: NonZeroU64::new(1_000),
        }
    }
}

#[derive(Debug)]
pub enum SystemError {
    Invalid(&'static str),
    UnknownRegion(RegionId),
    CompletedTime {
        completed: SimTime,
        requested: SimTime,
    },
    Profile(ProfileError),
    Simulation(SimulationError),
    Routing(crate::nerves::RoutingError),
    Transduction(crate::transduction::TransductionError),
}

impl fmt::Display for SystemError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Invalid(reason) => out.write_str(reason),
            Self::UnknownRegion(id) => write!(out, "unknown construction site {}", id.0),
            Self::CompletedTime {
                completed,
                requested,
            } => write!(
                out,
                "requested time {requested} conflicts with completed horizon {completed}"
            ),
            Self::Profile(error) => error.fmt(out),
            Self::Simulation(error) => error.fmt(out),
            Self::Routing(error) => error.fmt(out),
            Self::Transduction(error) => error.fmt(out),
        }
    }
}

impl Error for SystemError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Profile(error) => Some(error),
            Self::Simulation(error) => Some(error),
            Self::Routing(error) => Some(error),
            Self::Transduction(error) => Some(error),
            _ => None,
        }
    }
}

impl From<ProfileError> for SystemError {
    fn from(error: ProfileError) -> Self {
        Self::Profile(error)
    }
}
impl From<SimulationError> for SystemError {
    fn from(error: SimulationError) -> Self {
        Self::Simulation(error)
    }
}
impl From<crate::nerves::RoutingError> for SystemError {
    fn from(error: crate::nerves::RoutingError) -> Self {
        Self::Routing(error)
    }
}
impl From<crate::transduction::TransductionError> for SystemError {
    fn from(error: crate::transduction::TransductionError) -> Self {
        Self::Transduction(error)
    }
}

/// Owns the geometry, construction records and I/O of one live network.
pub struct NervousSystem {
    simulation: Simulation<SpatialPlasticity>,
    space: NeuralSpace,
    regions: Vec<Region>,
    profiles: BTreeMap<NeuronId, CellProfile>,
    next_neuron: u64,
    next_synapse: u64,
    completed: Option<SimTime>,
    config: SystemConfig,
    devices: devices::Devices,
    #[cfg(feature = "development")]
    growth: growth::SynapticGrowth,
}

impl NervousSystem {
    pub fn new(config: SystemConfig) -> Result<Self, SystemError> {
        let mut simulation = Simulation::new(
            Network::new(),
            SpatialPlasticity::default(),
            config.runtime,
            config.distance_decay_length,
        )?;
        if let Some(chemistry) = config.chemistry {
            simulation.enable_neuromodulation(chemistry)?;
        }
        Ok(Self {
            simulation,
            space: NeuralSpace {
                fields: Vec::new(),
                mode: config.field_mode,
            },
            regions: Vec::new(),
            profiles: BTreeMap::new(),
            next_neuron: 0,
            next_synapse: 0,
            completed: None,
            config,
            devices: devices::Devices::default(),
            #[cfg(feature = "development")]
            growth: growth::SynapticGrowth::new(config.growth_sample_us)?,
        })
    }

    pub fn with_compute_backend(mut self, backend: impl ComputeBackend + 'static) -> Self {
        self.simulation = self.simulation.with_compute_backend(backend);
        self
    }

    /// Applies cellular homeostasis to the selected cells, or to all cells
    /// when the population is unspecified.
    pub fn with_homeostasis(
        mut self,
        config: HomeostasisConfig,
        population: Option<BTreeSet<NeuronId>>,
    ) -> Result<Self, SystemError> {
        config.validate().map_err(SimulationError::InvalidConfig)?;
        self.simulation.set_homeostasis_population(population)?;
        self.simulation = self
            .simulation
            .with_homeostasis(LocalHomeostasis::new(&config))?;
        Ok(self)
    }

    /// Sets bounded directional replacement for processing tissue.
    #[cfg(feature = "development")]
    pub fn with_directed_growth(
        mut self,
        config: DirectedGrowthConfig,
    ) -> Result<Self, SystemError> {
        self.growth.set_directed(config)?;
        Ok(self)
    }

    /// Bounds excitatory replacement by distance without a preferred direction.
    #[cfg(feature = "development")]
    pub fn with_radial_growth(mut self, config: RadialGrowthConfig) -> Result<Self, SystemError> {
        self.growth.set_radial(config)?;
        Ok(self)
    }

    /// Constrain future tissue replacements by shared, renewable supplies.
    /// This does not resample cells, initialize projections or affect sensors.
    #[cfg(feature = "development")]
    pub fn with_development_field(mut self, field: DevelopmentField) -> Result<Self, SystemError> {
        self.growth.set_field(field)?;
        Ok(self)
    }

    /// The current local budgets and cumulative allocation counters.
    #[cfg(feature = "development")]
    pub fn development_field(&self) -> Option<&DevelopmentField> {
        self.growth.field()
    }

    /// Regulates incoming tissue weights in the same local windows as bounded growth.
    #[cfg(feature = "development")]
    pub fn with_tissue_regulation(
        mut self,
        config: TissueRegulationConfig,
    ) -> Result<Self, SystemError> {
        self.growth.set_regulation(config)?;
        Ok(self)
    }

    /// Installs a release profile on existing excitatory tissue contacts
    /// and on excitatory replacements formed by the native growth policy.
    #[cfg(feature = "development")]
    pub fn set_excitatory_tissue_release(
        &mut self,
        config: crate::core::ShortTermConfig,
    ) -> Result<(), SystemError> {
        config
            .validate()
            .map_err(|_| SystemError::Invalid("invalid tissue release profile"))?;
        let network = self.network();
        let edits: Vec<_> = network
            .synapses()
            .filter(|edge| {
                let source = network.neuron(edge.pre()).unwrap();
                source.role() == Some(NeuronRole::Processing)
                    && source.polarity() == Polarity::Excitatory
                    && network.neuron(edge.post()).unwrap().role() == Some(NeuronRole::Processing)
            })
            .map(|edge| (edge.id(), Some(config)))
            .collect();
        self.simulation.set_short_term_profiles(&edits)?;
        self.growth.set_tissue_release(config);
        Ok(())
    }

    /// Requires a bounded candidate's shifted source activity to predict its
    /// target better than the same shift in the reverse temporal order.
    #[cfg(feature = "development")]
    pub fn with_growth_temporal_lead(mut self) -> Self {
        self.growth.require_temporal_lead();
        self
    }

    /// Protects transmitting inputs from bounded tissue replacement.
    /// Each target first observes this many windows with its own activity.
    #[cfg(feature = "development")]
    pub fn with_growth_transmission_protection(mut self, observation_windows: NonZeroU16) -> Self {
        self.growth.protect(observation_windows, None);
        self
    }

    /// Protects inputs after a configured number of windows with positively
    /// correlated arrivals and target activity.
    #[cfg(feature = "development")]
    pub fn with_growth_coactivity_protection(
        mut self,
        observation_windows: NonZeroU16,
        confirmations: NonZeroU8,
    ) -> Self {
        self.growth
            .protect(observation_windows, Some(confirmations));
        self
    }

    /// Lets bounded tissue replacement use observed coincidence to raise a new
    /// contact's initial weight within its local plasticity bounds.
    #[cfg(feature = "development")]
    pub fn with_growth_evidence_weight(mut self, gain: f32) -> Result<Self, SystemError> {
        self.growth.set_evidence_weight_gain(gain)?;
        Ok(self)
    }

    /// Redistributes weight between local eligible inputs after replacements
    /// end at a target. A confirmed new input must match all of an eligible
    /// frozen incumbent's target coincidences in the current window.
    #[cfg(feature = "development")]
    pub fn with_growth_weight_competition(
        mut self,
        config: GrowthCompetitionConfig,
    ) -> Result<Self, SystemError> {
        self.growth.set_competition(config)?;
        Ok(self)
    }

    /// Configures the existing local learning rules of selected processing cells.
    #[cfg(feature = "development")]
    pub fn set_local_pair_options(
        &mut self,
        ids: &[NeuronId],
        subthreshold: Option<SubthresholdPlasticity>,
        modulate_pair_steps: bool,
    ) -> Result<(), SystemError> {
        let rules = self.simulation.plasticity_rule_mut();
        if ids.iter().any(|&id| rules.rule_for(id).is_none()) {
            return Err(SystemError::Invalid(
                "local learning requires a processing cell",
            ));
        }
        for &id in ids {
            rules
                .rule_for_mut(id)
                .unwrap()
                .set_local_pair_options(subthreshold, modulate_pair_steps)
                .map_err(|_| SystemError::Invalid("invalid subthreshold plasticity"))?;
        }
        Ok(())
    }

    /// Sets endogenous release on selected sources without injecting a pulse.
    #[cfg(feature = "development")]
    pub fn set_spike_release(
        &mut self,
        ids: &[NeuronId],
        profile: ReleaseProfile,
    ) -> Result<(), SystemError> {
        profile.validate().map_err(SimulationError::Chemical)?;
        self.simulation.transaction(|simulation| {
            for &id in ids {
                simulation.update_neuron_inner(id, |neuron| {
                    neuron
                        .set_release_profile(profile)
                        .expect("validated release profile");
                    Ok(())
                })?;
            }
            Ok(())
        })?;
        Ok(())
    }

    /// Original construction parameters, independent of later growth and learning.
    pub fn config(&self) -> &SystemConfig {
        &self.config
    }
    pub fn space(&self) -> &NeuralSpace {
        &self.space
    }
    pub fn network(&self) -> &Network {
        self.simulation.network()
    }
    pub fn simulation(&self) -> &Simulation<SpatialPlasticity> {
        &self.simulation
    }
    pub fn region(&self, id: RegionId) -> Option<&Region> {
        self.regions.get(id.0)
    }
    pub fn regions(&self) -> &[Region] {
        &self.regions
    }
    pub fn cell_profile(&self, id: NeuronId) -> Option<&CellProfile> {
        self.profiles.get(&id)
    }
    pub fn completed_until(&self) -> Option<SimTime> {
        self.completed
    }
    pub fn event_log(&self) -> &[ObservationEvent] {
        self.simulation.event_log()
    }
    pub fn drain_event_log(&mut self) -> crate::runtime::EventLog {
        self.simulation.drain_event_log()
    }

    fn birth_time(&self) -> SimTime {
        self.completed
            .unwrap_or(SimTime::ZERO)
            .max(self.simulation.current_time())
    }

    pub fn spawn_region(&mut self, config: RegionConfig) -> Result<RegionId, SystemError> {
        Ok(self.spawn_regions([config])?.remove(0))
    }

    /// Register all new fields before sampling any of their cells. Older
    /// cells, synapses, learning traces and queue entries are preserved.
    pub fn spawn_regions(
        &mut self,
        configs: impl IntoIterator<Item = RegionConfig>,
    ) -> Result<Vec<RegionId>, SystemError> {
        use SystemError::Invalid;
        let mut space = self.space.clone();
        let mut added = Vec::new();
        for config in configs {
            let id = RegionId(space.fields.len());
            space.fields.push(RegionField::new(id, config)?);
            added.push(Region {
                id,
                config,
                neurons: Vec::new(),
            });
        }
        if added.is_empty() {
            return Ok(Vec::new());
        }
        let mut cells = Vec::new();
        let mut profiles = Vec::new();
        let mut rules = Vec::new();
        let mut next = self.next_neuron;
        let birth = self.birth_time();
        let mut rng = DeterministicRng::new(self.config.seed ^ next);
        for region in &mut added {
            let count = region.config.population.size;
            cells
                .try_reserve(count)
                .map_err(|_| Invalid("population too large"))?;
            for i in 0..count {
                let position = region.config.geometry.position(i, count)?;
                let profile = space.sample(position)?;
                let id = NeuronId(next);
                next = next.checked_add(1).ok_or(Invalid("neuron ID overflow"))?;
                let (polarity, parameters) =
                    if rng.unit_f64() < f64::from(profile.inhibitory_probability) {
                        (Polarity::Inhibitory, profile.inhibitory)
                    } else {
                        (Polarity::Excitatory, profile.excitatory)
                    };
                let mut cell = Neuron::new(
                    id,
                    position,
                    polarity,
                    Some(NeuronRole::Processing),
                    parameters,
                    birth,
                )
                .map_err(SimulationError::Neuron)?;
                cell.set_receptor_profile(profile.receptors)
                    .map_err(SimulationError::Chemical)?;
                cell.set_release_profile(profile.release)
                    .map_err(SimulationError::Chemical)?;
                let learning = profile.plasticity.native();
                learning
                    .validate()
                    .map_err(SimulationError::InvalidConfig)?;
                rules.push((id, PairStdp::new(&learning)));
                if let Some(field) = self.simulation.chemical_field() {
                    let concentrations = field
                        .sample(position, birth)
                        .map_err(SimulationError::Chemical)?;
                    let modulation = profile
                        .receptors
                        .response(concentrations)
                        .map_err(SimulationError::Chemical)?;
                    cell.set_modulation(birth, modulation)
                        .map_err(SimulationError::Neuron)?;
                }
                region.neurons.push(id);
                profiles.push((id, profile));
                cells.push(cell);
            }
        }

        let mut synapses = Vec::new();
        let mut next_synapse = self.next_synapse;
        #[cfg(feature = "development")]
        let mut growth_rows = Vec::new();
        let sources: Vec<_> = self
            .network()
            .neurons()
            .filter(|cell| cell.role() == Some(NeuronRole::Processing))
            .chain(&cells)
            .collect();
        let budget = self.config.fan_in.min(sources.len() - 1);
        let empty = BTreeSet::new();
        for (post, (_, profile)) in cells.iter().zip(&profiles) {
            let mut rng = DeterministicRng::new(self.config.seed ^ post.id().0.rotate_left(32));
            let chosen =
                topology::select(&sources, post, budget, profile.growth, &mut rng, &empty)?;
            let mut synapse_profile = SynapseProfile {
                weight: profile.synapses.weight,
                delay_us: profile.synapses.delay_us,
                plastic: rng.unit_f64() < f64::from(profile.synapses.plastic_probability),
                short_term: profile.synapses.short_term.filter(|_| {
                    rng.unit_f64() < f64::from(profile.synapses.short_term_probability)
                }),
            };
            let native = profile.plasticity.native();
            if synapse_profile.plastic && native.enabled {
                synapse_profile.weight = synapse_profile
                    .weight
                    .clamp(native.min_weight, native.max_weight);
            }
            #[cfg(feature = "development")]
            let first = synapses.len();
            for pre in chosen {
                topology::validate_distance(pre, post)?;
                synapses.push(synapse_profile.edge(
                    &mut next_synapse,
                    pre,
                    post.id(),
                    profile.regulation.inhibitory_gain,
                )?);
            }
            #[cfg(feature = "development")]
            if first < synapses.len() && profile.growth.adaptation > 0. {
                growth_rows.push(growth::Row::new(
                    post.id(),
                    &synapses[first..],
                    growth::Sources::Tissue,
                    synapse_profile,
                    profile.growth,
                    profile.regulation.inhibitory_gain,
                ));
            }
        }
        self.simulation.extend_network(cells, synapses)?;
        self.simulation.plasticity_rule_mut().register(rules);
        self.space = space;
        self.profiles.extend(profiles);
        self.next_neuron = next;
        self.next_synapse = next_synapse;
        let ids = added.iter().map(|region| region.id).collect();
        self.regions.extend(added);
        #[cfg(feature = "development")]
        self.growth.extend(growth_rows, birth);
        Ok(ids)
    }

    /// Adds explicit directed contacts between the selected birth cohorts.
    pub fn connect_regions(
        &mut self,
        from: RegionId,
        to: RegionId,
        link: LinkConfig,
    ) -> Result<Vec<SynapseId>, SystemError> {
        self.add_links(&[(from, to)], link)
    }

    /// Adds both directions in a single transaction.
    pub fn connect_bidirectional(
        &mut self,
        first: RegionId,
        second: RegionId,
        link: LinkConfig,
    ) -> Result<Vec<SynapseId>, SystemError> {
        self.add_links(&[(first, second), (second, first)], link)
    }

    fn add_links(
        &mut self,
        directions: &[(RegionId, RegionId)],
        link: LinkConfig,
    ) -> Result<Vec<SynapseId>, SystemError> {
        link.synapses.validate()?;
        if link.fan_in == 0 {
            return Err(SystemError::Invalid("projection fan-in must be positive"));
        }
        let mut next = self.next_synapse;
        let mut synapses = Vec::new();
        for &(from, to) in directions {
            if from == to {
                return Err(SystemError::Invalid(
                    "explicit projection needs two construction sites",
                ));
            }
            let source = self.region(from).ok_or(SystemError::UnknownRegion(from))?;
            let target = self.region(to).ok_or(SystemError::UnknownRegion(to))?;
            let cells: Vec<_> = source
                .neurons
                .iter()
                .map(|&id| self.network().neuron(id).unwrap())
                .collect();
            for &id in &target.neurons {
                let post = self.network().neuron(id).unwrap();
                let excluded = self
                    .network()
                    .incoming_synapses(id)
                    .unwrap()
                    .map(|edge| edge.pre())
                    .collect();
                let profile = self.profiles[&id];
                let mut rng = DeterministicRng::new(self.config.seed ^ next ^ id.0.rotate_left(32));
                let candidates = topology::select(
                    &cells,
                    post,
                    link.fan_in,
                    profile.growth,
                    &mut rng,
                    &excluded,
                )?;
                let native = profile.plasticity.native();
                if link.synapses.plastic
                    && native.enabled
                    && !(native.min_weight..=native.max_weight).contains(&link.synapses.weight)
                {
                    return Err(SystemError::Invalid(
                        "projection weight outside local learning bounds",
                    ));
                }
                for pre in candidates {
                    topology::validate_distance(pre, post)?;
                    synapses.push(link.synapses.edge(
                        &mut next,
                        pre,
                        id,
                        profile.regulation.inhibitory_gain,
                    )?);
                }
            }
        }
        let ids = synapses.iter().map(|edge| edge.id()).collect();
        self.simulation.extend_network(Vec::new(), synapses)?;
        self.next_synapse = next;
        Ok(ids)
    }

    pub fn set_learning_enabled(&mut self, enabled: bool) {
        if self.simulation.learning_enabled() != enabled {
            self.simulation.set_learning_enabled(enabled);
            #[cfg(feature = "development")]
            self.growth.clear();
        }
    }

    /// Assigns synapse weights atomically at the current simulation boundary.
    /// Pending arrivals retain the amplitudes captured when they were emitted.
    pub fn set_synapse_weights(
        &mut self,
        updates: &[(SynapseId, Weight)],
    ) -> Result<(), SystemError> {
        Ok(self.simulation.set_synapse_weights(updates)?)
    }

    /// Enables or disables weight plasticity on the selected contacts in one transaction.
    pub fn set_synapses_plastic(
        &mut self,
        ids: &[SynapseId],
        plastic: bool,
    ) -> Result<(), SystemError> {
        Ok(self.simulation.set_synapses_plastic(ids, plastic)?)
    }

    /// Interrupts selected contacts including pulses already in flight.
    pub fn disable_synapses_and_cancel_arrivals(
        &mut self,
        ids: &[SynapseId],
    ) -> Result<usize, SystemError> {
        Ok(self.simulation.disable_synapses_and_cancel_arrivals(ids)?)
    }

    fn check_input_time(&self, requested: SimTime) -> Result<(), SystemError> {
        if let Some(completed) = self.completed
            && requested <= completed
        {
            return Err(SystemError::CompletedTime {
                completed,
                requested,
            });
        }
        Ok(())
    }

    pub fn schedule_external_input(
        &mut self,
        at: SimTime,
        target: NeuronId,
        amplitude: f32,
    ) -> Result<u64, SystemError> {
        self.check_input_time(at)?;
        Ok(self
            .simulation
            .schedule_external_input(at, target, amplitude)?)
    }

    pub fn schedule_chemical_release(
        &mut self,
        at: SimTime,
        source: NeuronId,
        species: ChemicalSpecies,
        amount: f32,
    ) -> Result<u64, SystemError> {
        self.check_input_time(at)?;
        Ok(self
            .simulation
            .schedule_chemical_release(at, source, species, amount)?)
    }

    /// Process native batches with timestamps at or before the deadline.
    pub fn run_until(&mut self, deadline: SimTime) -> Result<RunReport, SystemError> {
        if let Some(completed) = self.completed
            && deadline < completed
        {
            return Err(SystemError::CompletedTime {
                completed,
                requested: deadline,
            });
        }
        self.devices
            .schedule_inputs(&mut self.simulation, self.completed, deadline)?;
        let mut report = RunReport::default();
        loop {
            let next = self
                .simulation
                .next_event_time()
                .filter(|&time| time <= deadline);
            #[cfg(feature = "development")]
            if self.simulation.learning_enabled()
                && let Some(boundary) = self.growth.boundary()
                && boundary <= deadline
                && next.is_none_or(|time| boundary <= time)
            {
                self.growth.finish_window(
                    &mut self.simulation,
                    &mut self.next_synapse,
                    self.config.seed,
                )?;
                continue;
            }
            if next.is_none() {
                break;
            }
            let (batch, spikes) = self
                .simulation
                .step_with_spikes()?
                .expect("a native batch is due");
            report.include(batch);
            #[cfg(feature = "development")]
            if self.simulation.learning_enabled() {
                self.growth.observe(&spikes);
            }
            self.devices.route_outputs(&spikes)?;
        }
        self.completed = Some(deadline);
        self.devices.deliver_outputs(deadline);
        Ok(report)
    }
}
