//! Assemble a native runtime without duplicating its clock, queues or state.
//!
//! Use [`TissuePlan`](crate::framework::TissuePlan) for spatial construction and
//! [`GraphBuilder`](crate::framework::GraphBuilder) for an existing graph.
//! Both return the original runtime types. A plan describes initial conditions
//! only. Resumption belongs to the native checkpoint path.

#[cfg(feature = "development")]
pub mod aesm;
pub mod budget;
pub mod contacts;
/// Layered construction over the existing sparse graph.
pub mod layered;
pub mod mechanism;
pub mod relations;
pub use layered::{
    ConnectionPlan, LayerSpec, LayeredError, LayeredNetwork, LayeredPlan, select_targets,
};
pub use relations::RegionalRelations;

use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "development")]
use crate::system::{
    DevelopmentField, DirectedGrowthConfig, GrowthSupply, RadialGrowthConfig,
    TissueRegulationConfig,
};
use crate::{
    LinkConfig, NervousSystem, RegionConfig, RegionId, SystemConfig,
    config::{HomeostasisConfig, RuntimeConfig},
    core::{Network, SimTime},
    io::{Effector, Receptor},
    learning::{PlasticityRule, UtilityDynamicsConfig, UtilityRule},
    neuromodulation::ChemicalConfig,
    runtime::{ObservationEvent, RunReport, Simulation, SimulationError},
    system::{EffectorConfig, SensorConfig, SystemError},
};

/// Construction format. With the checkpoint feature use a self-describing
/// format (e.g. JSON) and record the enabled cargo features alongside it.
pub const PLAN_VERSION: u16 = 1;

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct TissuePlan {
    pub version: u16,
    /// Feature profile matters even when no explicit growth step is present.
    pub development: bool,
    pub system: SystemConfig,
    pub steps: Vec<Step>,
}

/// Ordered native operations. A simultaneous spawn first registers *all*
/// fields in that batch. Splitting it changes both sampling and connectivity.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub enum Step {
    Spawn(Vec<RegionConfig>),
    Link {
        from: RegionId,
        to: RegionId,
        config: LinkConfig,
        bidirectional: bool,
    },
    Homeostasis(HomeostasisConfig),
    Learning(bool),
    /// An explicitly registered, versioned host capability, installed once.
    Registered(String),
    #[cfg(feature = "development")]
    RadialGrowth(RadialGrowthConfig),
    #[cfg(feature = "development")]
    DirectedGrowth(DirectedGrowthConfig),
    #[cfg(feature = "development")]
    TemporalLead,
    #[cfg(feature = "development")]
    CoactivityProtection {
        windows: std::num::NonZeroU16,
        confirmations: std::num::NonZeroU8,
    },
    #[cfg(feature = "development")]
    EvidenceWeight(f32),
    #[cfg(feature = "development")]
    Supply(Vec<GrowthSupply>),
    #[cfg(feature = "development")]
    Regulation(TissueRegulationConfig),
}

type Installer = dyn Fn(NervousSystem) -> Result<NervousSystem, SystemError>;

/// Per-host factories. A plan can select only capabilities supplied by its
/// host. Each build should receive fresh devices and deterministic state.
#[derive(Default)]
pub struct Registry {
    installers: BTreeMap<String, Box<Installer>>,
    functions: BTreeMap<String, Box<relations::Function>>,
}

impl Registry {
    pub fn register(
        &mut self,
        key: &str,
        install: impl Fn(NervousSystem) -> Result<NervousSystem, SystemError> + 'static,
    ) -> Result<(), SystemError> {
        if key.trim().is_empty() || self.installers.contains_key(key) {
            return Err(SystemError::Invalid("empty or duplicate registry key"));
        }
        self.installers.insert(key.into(), Box::new(install));
        Ok(())
    }

    pub fn sensor<T: Receptor + 'static>(
        &mut self,
        key: &str,
        site: RegionId,
        config: SensorConfig,
        open: impl Fn() -> T + 'static,
    ) -> Result<(), SystemError> {
        self.register(key, move |mut system| {
            system.attach_sensor(site, config.clone(), open())?;
            Ok(system)
        })
    }

    pub fn effector<T: Effector + 'static>(
        &mut self,
        key: &str,
        site: RegionId,
        config: EffectorConfig,
        open: impl Fn() -> T + 'static,
    ) -> Result<(), SystemError> {
        self.register(key, move |mut system| {
            system.attach_effector(site, config.clone(), open())?;
            Ok(system)
        })
    }
}

impl TissuePlan {
    pub fn new(system: SystemConfig) -> Self {
        Self {
            version: PLAN_VERSION,
            development: cfg!(feature = "development"),
            system,
            steps: Vec::new(),
        }
    }

    #[must_use]
    pub fn with(mut self, step: Step) -> Self {
        self.steps.push(step);
        self
    }

    /// Reject unresolved names and duplicate capabilities before opening devices.
    /// Other validation follows the native order. No partial runtime is returned.
    pub fn build(&self, registry: &Registry) -> Result<NervousSystem, SystemError> {
        if self.version != PLAN_VERSION || self.development != cfg!(feature = "development") {
            return Err(SystemError::Invalid(
                "unsupported tissue plan version or feature profile",
            ));
        }
        let mut used = BTreeSet::new();
        for step in &self.steps {
            if let Step::Registered(key) = step {
                if !registry.installers.contains_key(key) {
                    return Err(SystemError::Invalid("unknown registry key"));
                }
                if !used.insert(key) {
                    return Err(SystemError::Invalid("duplicate capability in plan"));
                }
            }
        }
        let mut system = NervousSystem::new(self.system)?;
        for step in &self.steps {
            match step {
                Step::Spawn(sites) => {
                    system.spawn_regions(sites.iter().copied())?;
                }
                Step::Link {
                    from,
                    to,
                    config,
                    bidirectional,
                } => {
                    if *bidirectional {
                        system.connect_bidirectional(*from, *to, *config)?;
                    } else {
                        system.connect_regions(*from, *to, *config)?;
                    }
                }
                Step::Homeostasis(config) => system = system.with_homeostasis(*config, None)?,
                Step::Learning(enabled) => system.set_learning_enabled(*enabled),
                Step::Registered(key) => system = registry.installers[key](system)?,
                #[cfg(feature = "development")]
                Step::RadialGrowth(config) => system = system.with_radial_growth(*config)?,
                #[cfg(feature = "development")]
                Step::DirectedGrowth(config) => system = system.with_directed_growth(*config)?,
                #[cfg(feature = "development")]
                Step::TemporalLead => system = system.with_growth_temporal_lead(),
                #[cfg(feature = "development")]
                Step::CoactivityProtection {
                    windows,
                    confirmations,
                } => {
                    system = system.with_growth_coactivity_protection(*windows, *confirmations);
                }
                #[cfg(feature = "development")]
                Step::EvidenceWeight(gain) => system = system.with_growth_evidence_weight(*gain)?,
                #[cfg(feature = "development")]
                Step::Supply(sources) => {
                    system = system
                        .with_development_field(DevelopmentField::new(sources.iter().copied())?)?;
                }
                #[cfg(feature = "development")]
                Step::Regulation(config) => system = system.with_tissue_regulation(*config)?,
            }
        }
        Ok(system)
    }
}

/// Preserve externally constructed topology, identifiers and local rules.
/// An optional utility rule is installed at creation, before chemistry.
pub struct GraphBuilder<R> {
    network: Network,
    rule: R,
    runtime: RuntimeConfig,
    decay: f32,
    utility: Option<(Box<dyn UtilityRule>, UtilityDynamicsConfig)>,
    chemistry: Option<ChemicalConfig>,
}

impl<R: PlasticityRule> GraphBuilder<R> {
    pub fn new(network: Network, rule: R, runtime: RuntimeConfig, decay: f32) -> Self {
        Self {
            network,
            rule,
            runtime,
            decay,
            utility: None,
            chemistry: None,
        }
    }

    #[must_use]
    pub fn with_utility(
        mut self,
        rule: impl UtilityRule + 'static,
        config: UtilityDynamicsConfig,
    ) -> Self {
        self.utility = Some((Box::new(rule), config));
        self
    }

    #[must_use]
    pub fn with_chemistry(mut self, config: ChemicalConfig) -> Self {
        self.chemistry = Some(config);
        self
    }

    pub fn build(self) -> Result<Simulation<R>, SimulationError> {
        let mut simulation = match self.utility {
            Some((utility, config)) => Simulation::with_utility_rule(
                self.network,
                self.rule,
                utility,
                self.runtime,
                self.decay,
            )?
            .with_utility_dynamics(config)?,
            None => Simulation::new(self.network, self.rule, self.runtime, self.decay)?,
        };
        if let Some(config) = self.chemistry {
            simulation = simulation.with_neuromodulation(config)?;
        }
        Ok(simulation)
    }
}

/// Read-only view after a successful run. Events include the full retained
/// native log. The requested horizon need not equal the last event time.
pub struct Observation<'a> {
    pub horizon: SimTime,
    pub report: RunReport,
    pub network: &'a Network,
    pub events: &'a [ObservationEvent],
}

/// Common lifecycle for hosts. No extra polling, clock or implicit log drain.
pub trait Observe {
    type Error;
    fn advance(&mut self, horizon: SimTime) -> Result<Observation<'_>, Self::Error>;
}

impl Observe for NervousSystem {
    type Error = SystemError;
    fn advance(&mut self, horizon: SimTime) -> Result<Observation<'_>, Self::Error> {
        let report = self.run_until(horizon)?;
        Ok(Observation {
            horizon,
            report,
            network: self.network(),
            events: self.event_log(),
        })
    }
}

impl<R: PlasticityRule> Observe for Simulation<R> {
    type Error = SimulationError;
    fn advance(&mut self, horizon: SimTime) -> Result<Observation<'_>, Self::Error> {
        let report = self.run_until(horizon)?;
        Ok(Observation {
            horizon,
            report,
            network: self.network(),
            events: self.event_log(),
        })
    }
}
