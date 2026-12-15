//! Optional host-side comparisons of regional measurements. Evaluation never
//! updates a live system. Explicit experimental sizing uses one frozen set of
//! bounds and returns a separate construction plan.

use super::{Registry, Step, TissuePlan};
use crate::{
    NervousSystem, RegionId,
    core::{NeuronId, SimTime},
    system::SystemError::{self, Invalid, UnknownRegion},
};
use std::collections::{BTreeMap, BTreeSet};

/// Birth records count processing cells. Soft masses use the current spatial
/// fields, excluding peripheral cells and disabled connections.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum Metric {
    Births(RegionId),
    Mass(RegionId),
    /// Directed contact equivalents, including parallel contacts.
    Contacts(RegionId, RegionId),
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub enum Formula {
    Constant(f64),
    Sum(Vec<Metric>),
    /// factor × source^exponent. The host chooses consistent units.
    Power {
        source: Metric,
        factor: f64,
        exponent: f64,
    },
    /// A named function of the completed time in µs and ordered measurements.
    Custom {
        key: String,
        inputs: Vec<Metric>,
    },
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub enum Constraint {
    Equal { expected: Formula, tolerance: f64 },
    AtLeast(Formula),
    AtMost(Formula),
    Between { lower: Formula, upper: Formula },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum Mode {
    #[default]
    Reference,
    /// Eligible for a separate, explicitly requested sizing experiment.
    Experiment,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(deny_unknown_fields))]
pub struct Relation {
    pub name: String,
    pub target: Metric,
    pub constraint: Constraint,
    #[cfg_attr(feature = "checkpoint", serde(default))]
    pub mode: Mode,
}

/// Ordered external measurements. Keep the rules alongside the versioned
/// plan in the host manifest. The registry supplies any custom functions.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct RegionalRelations(pub Vec<Relation>);

#[derive(Clone, Debug, PartialEq)]
pub struct Reading {
    pub name: String,
    pub at: SimTime,
    pub target: Metric,
    pub mode: Mode,
    pub measured: f64,
    pub lower: Option<f64>,
    pub upper: Option<f64>,
}

impl Reading {
    /// Both bounds are inclusive. No implicit floating-point tolerance.
    pub fn satisfied(&self) -> bool {
        self.lower.is_none_or(|x| self.measured >= x)
            && self.upper.is_none_or(|x| self.measured <= x)
    }
}

pub(super) type Function = dyn Fn(SimTime, &[f64]) -> Result<f64, SystemError>;

impl Registry {
    /// Register a pure scalar function. Its contract includes the order,
    /// units and allowed arity of the supplied arguments.
    pub fn function(
        &mut self,
        key: &str,
        f: impl Fn(SimTime, &[f64]) -> Result<f64, SystemError> + 'static,
    ) -> Result<(), SystemError> {
        if key.trim().is_empty() || self.functions.contains_key(key) {
            return Err(Invalid("empty or duplicate relation function key"));
        }
        self.functions.insert(key.into(), Box::new(f));
        Ok(())
    }
}

fn finite(x: f64) -> Result<f64, SystemError> {
    x.is_finite()
        .then_some(x)
        .ok_or(Invalid("non-finite regional value"))
}

// Only build the position cache for soft measurements. Avoid a dense
// region-by-region flow matrix when only a few pairs are requested.
struct Sample<'a> {
    system: &'a NervousSystem,
    registry: &'a Registry,
    at: SimTime,
    weights: BTreeMap<NeuronId, Vec<f64>>,
    values: BTreeMap<Metric, f64>,
}

impl Sample<'_> {
    fn read(&mut self, metric: Metric) -> Result<f64, SystemError> {
        if let Some(&v) = self.values.get(&metric) {
            return Ok(v);
        }
        let region = |r| self.system.region(r).ok_or(UnknownRegion(r));
        let network = self.system.network();
        if self.weights.is_empty() && !matches!(metric, Metric::Births(_)) {
            for id in self.system.regions().iter().flat_map(|r| &r.neurons) {
                let cell = network.neuron(*id).ok_or(Invalid("missing tissue cell"))?;
                self.weights
                    .insert(*id, self.system.space().influences(cell.position())?);
            }
        }
        let value = match metric {
            Metric::Births(r) => region(r)?.neurons.len() as f64,
            Metric::Mass(r) => {
                region(r)?;
                self.weights.values().map(|w| w[r.0]).sum()
            }
            Metric::Contacts(r, s) => {
                region(r)?;
                region(s)?;
                network
                    .synapses()
                    .filter(|e| e.is_enabled())
                    .filter_map(|e| {
                        let pre = self.weights.get(&e.pre())?;
                        let post = self.weights.get(&e.post())?;
                        Some(pre[r.0] * post[s.0])
                    })
                    .sum()
            }
        };
        self.values.insert(metric, finite(value)?);
        Ok(value)
    }

    fn evaluate(&mut self, formula: &Formula) -> Result<f64, SystemError> {
        finite(match formula {
            Formula::Constant(v) => *v,
            Formula::Sum(inputs) => inputs
                .iter()
                .map(|&m| self.read(m))
                .sum::<Result<f64, _>>()?,
            Formula::Power {
                source,
                factor,
                exponent,
            } => {
                let x = self.read(*source)?;
                if x == 0. && *exponent <= 0. {
                    return Err(Invalid("zero base requires a positive exponent"));
                }
                finite(*factor)? * finite(x.powf(finite(*exponent)?))?
            }
            Formula::Custom { key, inputs } => {
                let f = self
                    .registry
                    .functions
                    .get(key)
                    .ok_or(Invalid("unknown relation function"))?;
                let args = inputs
                    .iter()
                    .map(|&m| self.read(m))
                    .collect::<Result<Vec<_>, _>>()?;
                f(self.at, &args)?
            }
        })
    }

    fn check(&mut self, rule: &Relation) -> Result<Reading, SystemError> {
        let measured = self.read(rule.target)?;
        let (lower, upper) = match &rule.constraint {
            Constraint::Equal {
                expected,
                tolerance,
            } => {
                if finite(*tolerance)? < 0. {
                    return Err(Invalid("negative tolerance"));
                }
                let x = self.evaluate(expected)?;
                (Some(finite(x - tolerance)?), Some(finite(x + tolerance)?))
            }
            Constraint::AtLeast(x) => (Some(self.evaluate(x)?), None),
            Constraint::AtMost(x) => (None, Some(self.evaluate(x)?)),
            Constraint::Between { lower, upper } => {
                let (lo, hi) = (self.evaluate(lower)?, self.evaluate(upper)?);
                if lo > hi {
                    return Err(Invalid("inverted regional interval"));
                }
                (Some(lo), Some(hi))
            }
        };
        Ok(Reading {
            name: rule.name.clone(),
            at: self.at,
            target: rule.target,
            mode: rule.mode,
            measured,
            lower,
            upper,
        })
    }
}

impl RegionalRelations {
    /// All right-hand sides see the same state, including in cyclic relations.
    pub fn observe(
        &self,
        system: &NervousSystem,
        registry: &Registry,
    ) -> Result<Vec<Reading>, SystemError> {
        let mut sample = Sample {
            system,
            registry,
            at: system.completed_until().unwrap_or(SimTime::ZERO),
            weights: BTreeMap::new(),
            values: BTreeMap::new(),
        };
        let mut names = BTreeSet::new();
        self.0
            .iter()
            .map(|rule| {
                if rule.name.trim().is_empty() || !names.insert(&rule.name) {
                    return Err(Invalid("empty or duplicate relation name"));
                }
                sample.check(rule)
            })
            .collect()
    }

    /// One simultaneous, bounded intervention on explicitly declared birth
    /// counts. For each target choose the closest permitted integer to its
    /// current size. The caller must build and reassess the resulting plan.
    /// This does not solve a fixed point or resize a running simulation.
    pub fn experimental_plan(
        &self,
        base: &TissuePlan,
        system: &NervousSystem,
        registry: &Registry,
        max_births: u32,
    ) -> Result<TissuePlan, SystemError> {
        if base.version != super::PLAN_VERSION
            || base.development != cfg!(feature = "development")
            || &base.system != system.config()
        {
            return Err(Invalid("incompatible reference plan"));
        }
        let mut limits = vec![(1., f64::from(u32::MAX)); system.regions().len()];
        for check in self.observe(system, registry)? {
            if check.mode == Mode::Reference {
                continue;
            }
            let Metric::Births(r) = check.target else {
                return Err(Invalid("only explicit birth counts are controllable"));
            };
            let (lo, hi) = &mut limits[r.0];
            if let Some(min) = check.lower {
                *lo = f64::max(*lo, min.ceil());
            }
            if let Some(max) = check.upper {
                *hi = hi.min(max.floor());
            }
        }
        let mut next = base.clone();
        let mut index = 0;
        let mut remaining = max_births;
        for step in &mut next.steps {
            let Step::Spawn(sites) = step else { continue };
            for site in sites {
                let original = system
                    .region(RegionId(index))
                    .ok_or(Invalid("missing cohort"))?;
                if original.config != *site {
                    return Err(Invalid("mismatched cohort"));
                }
                let (lo, hi) = limits[index];
                if lo > hi {
                    return Err(Invalid("no positive integer satisfies the frozen bounds"));
                }
                let current = u32::try_from(site.population.size)
                    .map_err(|_| Invalid("birth count exceeds supported range"))?;
                let count = f64::from(current).clamp(lo, hi) as u32;
                remaining = remaining
                    .checked_sub(count)
                    .ok_or(Invalid("proposed births exceed budget"))?;
                site.population.size = count as usize;
                index += 1;
            }
        }
        if index != limits.len() {
            return Err(Invalid("undeclared cohort in reference system"));
        }
        Ok(next)
    }
}
