//! Construction sites and overlapping, spatially sampled tissue profiles.

use super::{SystemError, SystemError::Invalid};
use crate::{
    cell_profiles::{self, AreaWeights},
    config::{IntrinsicDynamicsConfig, LearningConfig, NeuronConfig},
    core::{NeuronId, Polarity, ReceptorProfile, ReleaseProfile, ShortTermConfig},
    math::Position3D,
    runtime::SimulationError,
};
use std::num::NonZeroUsize;

/// Stable identifier for a construction site and its spawn record.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Ord, PartialOrd, Hash)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct RegionId(pub usize);

/// Cells born in one operation, in grid order.
#[derive(Clone, Debug, PartialEq)]
pub struct Region {
    pub id: RegionId,
    pub config: RegionConfig,
    pub neurons: Vec<NeuronId>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct PopulationConfig {
    pub size: usize,
    /// Local probability of inhibitory polarity at the field centre.
    pub inhibitory_probability: f32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct GeometryConfig {
    pub center: Position3D,
    /// Gaussian standard deviation along each axis, in geometry units.
    pub spread: Position3D,
    pub columns: usize,
    /// Number of grid rows per layer. The default places all cells on one layer.
    pub rows_per_layer: Option<NonZeroUsize>,
    pub spacing: f32,
}

impl GeometryConfig {
    fn validate(self) -> Result<(), SystemError> {
        if !self.center.is_finite()
            || !self.spread.is_finite()
            || self.spread.x <= 0.
            || self.spread.y <= 0.
            || self.spread.z <= 0.
            || self.columns == 0
            || !self.spacing.is_finite()
            || self.spacing <= 0.
        {
            return Err(Invalid("invalid field centre, spread or grid"));
        }
        Ok(())
    }

    pub(super) fn position(self, index: usize, size: usize) -> Result<Position3D, SystemError> {
        let columns = self.columns.min(size);
        let total_rows = size.div_ceil(columns);
        let rows = self
            .rows_per_layer
            .map_or(total_rows, NonZeroUsize::get)
            .min(total_rows);
        let layers = total_rows.div_ceil(rows);
        let x = index % columns;
        let y = index / columns % rows;
        let z = index / columns / rows;
        Position3D::try_new(
            self.center.x + (x as f32 - (columns - 1) as f32 * 0.5) * self.spacing,
            self.center.y + (y as f32 - (rows - 1) as f32 * 0.5) * self.spacing,
            self.center.z + (z as f32 - (layers - 1) as f32 * 0.5) * self.spacing,
        )
        .map_err(|_| Invalid("non-finite grid coordinate"))
    }
}

/// Electrical and chemical construction settings. Optional area weights reuse
/// the existing continuous cell profiles before mixing across fields.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct NeuronProfile {
    pub base: NeuronConfig,
    pub area: Option<AreaWeights>,
    pub receptors: Option<ReceptorProfile>,
    pub release: ReleaseProfile,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct SynapseProfile {
    pub weight: f32,
    pub delay_us: u64,
    pub plastic: bool,
    pub short_term: Option<ShortTermConfig>,
}

impl Default for SynapseProfile {
    fn default() -> Self {
        Self {
            weight: 0.5,
            delay_us: 1_000,
            plastic: true,
            short_term: None,
        }
    }
}

/// Local Pair-STDP parameters, applied to all eligible inputs to the cell.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct PlasticityConfig {
    pub learning_rate: f32,
    pub depression_rate: f32,
    pub tau_us: f32,
    pub window_us: u64,
    pub min_weight: f32,
    pub max_weight: f32,
}

impl Default for PlasticityConfig {
    fn default() -> Self {
        let base = LearningConfig::default();
        Self {
            learning_rate: base.a_plus,
            depression_rate: base.a_minus,
            tau_us: base.tau_plus_us,
            window_us: base.stdp_window_us,
            min_weight: base.min_weight,
            max_weight: base.max_weight,
        }
    }
}

impl PlasticityConfig {
    pub(super) fn native(self) -> LearningConfig {
        LearningConfig {
            enabled: self.learning_rate != 0. || self.depression_rate != 0.,
            a_plus: self.learning_rate,
            a_minus: self.depression_rate,
            tau_plus_us: self.tau_us,
            tau_minus_us: self.tau_us,
            stdp_window_us: self.window_us,
            min_weight: self.min_weight,
            max_weight: self.max_weight,
            ..LearningConfig::default()
        }
    }
}

/// Local conditions for selecting short- and long-distance connections.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct GrowthField {
    /// Probability of favouring nearby sources, in [0, 1].
    pub locality: f32,
    /// Scale of the distance penalty when favouring nearby sources.
    pub length: f32,
    /// Weight on observed coactivity during structural adjustment, in [0, 1].
    pub adaptation: f32,
}

impl Default for GrowthField {
    fn default() -> Self {
        Self {
            locality: 0.8,
            length: 1.,
            adaptation: 0.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct RegulationConfig {
    pub inhibitory_gain: f32,
}

impl Default for RegulationConfig {
    fn default() -> Self {
        Self {
            inhibitory_gain: 1.,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct RegionConfig {
    pub population: PopulationConfig,
    pub geometry: GeometryConfig,
    pub neurons: NeuronProfile,
    pub synapses: SynapseProfile,
    pub plasticity: PlasticityConfig,
    pub growth: GrowthField,
    pub regulation: RegulationConfig,
}

impl RegionConfig {
    pub fn new(size: usize) -> Self {
        Self {
            population: PopulationConfig {
                size,
                inhibitory_probability: 0.2,
            },
            geometry: GeometryConfig {
                center: Position3D::ORIGIN,
                spread: Position3D::new(1., 1., 1.),
                columns: size.max(1).isqrt(),
                rows_per_layer: None,
                spacing: 0.1,
            },
            neurons: NeuronProfile::default(),
            synapses: SynapseProfile::default(),
            plasticity: PlasticityConfig::default(),
            growth: GrowthField::default(),
            regulation: RegulationConfig::default(),
        }
    }
}

/// Interpretation of the same field geometry for controlled comparisons.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub enum FieldMode {
    #[default]
    Smooth,
    /// Use the field with maximal influence. Ties use insertion order.
    Sharp,
    /// Use the same population-size-weighted mixture everywhere.
    Homogeneous,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RegionField {
    pub id: RegionId,
    pub config: RegionConfig,
    excitatory: NeuronConfig,
    inhibitory: NeuronConfig,
    receptors: ReceptorProfile,
}

impl RegionField {
    pub(super) fn new(id: RegionId, config: RegionConfig) -> Result<Self, SystemError> {
        config.geometry.validate()?;
        config
            .plasticity
            .native()
            .validate()
            .map_err(SimulationError::InvalidConfig)?;
        config.synapses.validate()?;
        let GrowthField {
            locality,
            length,
            adaptation,
        } = config.growth;
        if config.population.size == 0
            || !(0. ..=1.).contains(&config.population.inhibitory_probability)
            || !(0. ..=1.).contains(&locality)
            || !(0. ..=1.).contains(&adaptation)
            || !length.is_finite()
            || length <= 0.
            || !config.regulation.inhibitory_gain.is_finite()
            || config.regulation.inhibitory_gain < 0.
            || !(config.synapses.weight * config.regulation.inhibitory_gain).is_finite()
        {
            return Err(Invalid(
                "invalid population, growth field or inhibitory gain",
            ));
        }
        let profile = config.neurons;
        profile
            .base
            .validate()
            .map_err(SimulationError::InvalidConfig)?;
        let mut excitatory = profile.base;
        let mut inhibitory = profile.base;
        let mut receptors = ReceptorProfile::default();
        if let Some(area) = profile.area {
            excitatory =
                cell_profiles::electrical_profile(profile.base, area, Polarity::Excitatory)?;
            inhibitory =
                cell_profiles::electrical_profile(profile.base, area, Polarity::Inhibitory)?;
            receptors = cell_profiles::receptor_profile(area)?;
        }
        let receptors = profile.receptors.unwrap_or(receptors);
        receptors.validate().map_err(SimulationError::Chemical)?;
        profile
            .release
            .validate()
            .map_err(SimulationError::Chemical)?;

        Ok(Self {
            id,
            config,
            excitatory,
            inhibitory,
            receptors,
        })
    }

    fn log_influence(&self, x: Position3D) -> f64 {
        let geometry = self.config.geometry;
        let terms = [x.x, x.y, x.z]
            .into_iter()
            .zip([geometry.center.x, geometry.center.y, geometry.center.z])
            .zip([geometry.spread.x, geometry.spread.y, geometry.spread.z]);
        -0.5 * terms
            .map(|((x, center), spread)| {
                ((f64::from(x) - f64::from(center)) / f64::from(spread)).powi(2)
            })
            .sum::<f64>()
    }
}

/// Connection parameters sampled from the fields at the receiving site.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynapticFieldSample {
    pub weight: f32,
    pub delay_us: u64,
    pub plastic_probability: f32,
    pub short_term_probability: f32,
    /// Continuous parameters conditional on using short-term release.
    pub short_term: Option<ShortTermConfig>,
}

/// Parameters sampled at a position. A cell retains the sample taken at birth.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CellProfile {
    pub excitatory: NeuronConfig,
    pub inhibitory: NeuronConfig,
    pub inhibitory_probability: f32,
    pub receptors: ReceptorProfile,
    pub release: ReleaseProfile,
    pub plasticity: PlasticityConfig,
    pub synapses: SynapticFieldSample,
    pub growth: GrowthField,
    pub regulation: RegulationConfig,
}

/// Shared 3D field geometry for one simulation.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct NeuralSpace {
    pub(super) fields: Vec<RegionField>,
    pub(super) mode: FieldMode,
}

impl NeuralSpace {
    pub fn fields(&self) -> &[RegionField] {
        &self.fields
    }

    /// Normalized field influence in insertion order. Relative exponents avoid
    /// underflow when querying far from all centres.
    pub fn influences(&self, x: Position3D) -> Result<Vec<f64>, SystemError> {
        if !x.is_finite() || self.fields.is_empty() {
            return Err(Invalid(
                "sampling requires a finite position and at least one field",
            ));
        }
        let mut weights = self
            .fields
            .iter()
            .map(|field| field.log_influence(x))
            .collect::<Vec<_>>();
        let mut strongest = 0;
        for i in 1..weights.len() {
            if weights[i] > weights[strongest] {
                strongest = i;
            }
        }
        match self.mode {
            FieldMode::Smooth => {
                let max = weights[strongest];
                for w in &mut weights {
                    *w = (*w - max).exp();
                }
            }
            FieldMode::Sharp => {
                weights.fill(0.);
                weights[strongest] = 1.;
            }
            FieldMode::Homogeneous => {
                for (w, field) in weights.iter_mut().zip(&self.fields) {
                    *w = field.config.population.size as f64;
                }
            }
        }
        let sum: f64 = weights.iter().sum();
        for w in &mut weights {
            *w /= sum;
        }
        Ok(weights)
    }

    pub fn sample(&self, x: Position3D) -> Result<CellProfile, SystemError> {
        let weights = self.influences(x)?;
        let fields = self.fields.iter().zip(&weights);
        let blend = |value: fn(&RegionField) -> f32| -> f32 {
            fields
                .clone()
                .map(|(f, w)| f64::from(value(f)) * w)
                .sum::<f64>() as f32
        };
        let duration = |value: fn(&RegionField) -> u64| -> u64 {
            fields
                .clone()
                .map(|(f, w)| value(f) as f64 * w)
                .sum::<f64>()
                .round() as u64
        };
        macro_rules! neuron {
            ($kind:ident) => {
                NeuronConfig {
                    resting_potential: blend(|f| f.$kind.resting_potential),
                    reset_potential: blend(|f| f.$kind.reset_potential),
                    threshold: blend(|f| f.$kind.threshold),
                    membrane_tau_us: blend(|f| f.$kind.membrane_tau_us),
                    refractory_period_us: duration(|f| f.$kind.refractory_period_us),
                    activity_trace_tau_us: blend(|f| f.$kind.activity_trace_tau_us),
                    intrinsic: IntrinsicDynamicsConfig {
                        intrinsic_drive: blend(|f| f.$kind.intrinsic.intrinsic_drive),
                        burst_gain: blend(|f| f.$kind.intrinsic.burst_gain),
                        burst_tau_us: blend(|f| f.$kind.intrinsic.burst_tau_us),
                        adaptation_gain: blend(|f| f.$kind.intrinsic.adaptation_gain),
                        adaptation_tau_us: blend(|f| f.$kind.intrinsic.adaptation_tau_us),
                        threshold_adaptation_gain: blend(|f| {
                            f.$kind.intrinsic.threshold_adaptation_gain
                        }),
                        threshold_adaptation_tau_us: blend(|f| {
                            f.$kind.intrinsic.threshold_adaptation_tau_us
                        }),
                        rebound_gain: blend(|f| f.$kind.intrinsic.rebound_gain),
                        rebound_tau_us: blend(|f| f.$kind.intrinsic.rebound_tau_us),
                    },
                }
            };
        }
        let short_term_mass: f64 = fields
            .clone()
            .filter(|(field, _)| field.config.synapses.short_term.is_some())
            .map(|(_, weight)| weight)
            .sum();
        let short_term = (short_term_mass > 0.).then(|| {
            let blend_short = |value: fn(ShortTermConfig) -> f32| -> f32 {
                (fields
                    .clone()
                    .filter_map(|(field, weight)| {
                        Some(f64::from(value(field.config.synapses.short_term?)) * weight)
                    })
                    .sum::<f64>()
                    / short_term_mass) as f32
            };
            ShortTermConfig {
                utilization: blend_short(|c| c.utilization),
                facilitation_increment: blend_short(|c| c.facilitation_increment),
                recovery_tau_us: blend_short(|c| c.recovery_tau_us),
                facilitation_tau_us: blend_short(|c| c.facilitation_tau_us),
            }
        });
        Ok(CellProfile {
            excitatory: neuron!(excitatory),
            inhibitory: neuron!(inhibitory),
            inhibitory_probability: blend(|f| f.config.population.inhibitory_probability),
            receptors: ReceptorProfile {
                dopamine_d1_like: blend(|f| f.receptors.dopamine_d1_like),
                dopamine_d2_like: blend(|f| f.receptors.dopamine_d2_like),
                acetylcholine: blend(|f| f.receptors.acetylcholine),
                noradrenaline: blend(|f| f.receptors.noradrenaline),
            },
            release: ReleaseProfile {
                dopamine: blend(|f| f.config.neurons.release.dopamine),
                acetylcholine: blend(|f| f.config.neurons.release.acetylcholine),
                noradrenaline: blend(|f| f.config.neurons.release.noradrenaline),
            },
            plasticity: PlasticityConfig {
                learning_rate: blend(|f| f.config.plasticity.learning_rate),
                depression_rate: blend(|f| f.config.plasticity.depression_rate),
                tau_us: blend(|f| f.config.plasticity.tau_us),
                window_us: duration(|f| f.config.plasticity.window_us),
                min_weight: blend(|f| f.config.plasticity.min_weight),
                max_weight: blend(|f| f.config.plasticity.max_weight),
            },
            synapses: SynapticFieldSample {
                weight: blend(|f| f.config.synapses.weight),
                delay_us: duration(|f| f.config.synapses.delay_us),
                plastic_probability: blend(|f| f32::from(u8::from(f.config.synapses.plastic))),
                short_term_probability: short_term_mass as f32,
                short_term,
            },
            growth: GrowthField {
                locality: blend(|f| f.config.growth.locality),
                length: blend(|f| f.config.growth.length),
                adaptation: blend(|f| f.config.growth.adaptation),
            },
            regulation: RegulationConfig {
                inhibitory_gain: blend(|f| f.config.regulation.inhibitory_gain),
            },
        })
    }
}

/// Optional explicit seeded projection between sets of birth sites.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct LinkConfig {
    pub fan_in: usize,
    pub synapses: SynapseProfile,
}

impl Default for LinkConfig {
    fn default() -> Self {
        Self {
            fan_in: 1,
            synapses: SynapseProfile::default(),
        }
    }
}
