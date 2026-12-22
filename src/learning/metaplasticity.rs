//! Local gain adaptation for immediate pair learning.

use super::{
    PlasticityScale,
    traces::{DecayingTrace, decay_value},
};
use crate::core::{Neuron, NeuronId, NeuronRole, SimTime, SynapseId};
use std::collections::BTreeMap;

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct MetaplasticityConfig {
    pub role: NeuronRole,
    pub floor: PlasticityScale,
    pub ceiling: PlasticityScale,
    pub regional: PlasticityScale,
    /// Blend per nonzero proposal, independently for each sign and synapse.
    pub adaptation: f32,
    /// Proposal magnitude at which the local observation reaches one.
    pub reference_step: f32,
    pub firing_tau_us: f32,
    /// Cell-wide attenuation begins above this local firing rate.
    pub firing_target_hz: f32,
}

impl MetaplasticityConfig {
    pub fn validate(self) -> Result<(), &'static str> {
        let floor = <[f32; 2]>::from(self.floor);
        let ceiling = <[f32; 2]>::from(self.ceiling);
        if floor.into_iter().zip(ceiling).any(|(lo, hi)| lo > hi)
            || !(self.adaptation > 0. && self.adaptation <= 1.)
            || [
                self.reference_step,
                self.firing_tau_us,
                self.firing_target_hz,
            ]
            .into_iter()
            .any(|value| !value.is_finite() || value <= 0.)
        {
            return Err("invalid local metaplasticity bounds or rates");
        }
        Ok(())
    }
}

/// A read-only decomposition of the factors used for the next update.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MetaplasticityFactors {
    pub synapse: PlasticityScale,
    pub neuron: PlasticityScale,
    pub region: PlasticityScale,
}

impl MetaplasticityFactors {
    pub fn effective(self) -> PlasticityScale {
        self.synapse.compose(self.neuron).compose(self.region)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct ProposalTrace {
    mean: f32,
    gain: f32,
}

#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(feature = "checkpoint", serde(try_from = "MetaplasticityRecord"))]
pub(crate) struct LocalMetaplasticity {
    config: MetaplasticityConfig,
    proposals: BTreeMap<SynapseId, [Option<ProposalTrace>; 2]>,
    firing: BTreeMap<NeuronId, DecayingTrace>,
}

#[cfg(feature = "checkpoint")]
#[derive(serde::Deserialize)]
struct MetaplasticityRecord {
    config: MetaplasticityConfig,
    proposals: BTreeMap<SynapseId, [Option<ProposalTrace>; 2]>,
    firing: BTreeMap<NeuronId, DecayingTrace>,
}

#[cfg(feature = "checkpoint")]
impl TryFrom<MetaplasticityRecord> for LocalMetaplasticity {
    type Error = &'static str;

    fn try_from(record: MetaplasticityRecord) -> Result<Self, Self::Error> {
        record.config.validate()?;
        let floor = <[f32; 2]>::from(record.config.floor);
        let ceiling = <[f32; 2]>::from(record.config.ceiling);
        for traces in record.proposals.values() {
            for (index, trace) in traces.iter().enumerate() {
                if let Some(trace) = trace
                    && (!(0. ..=1.).contains(&trace.mean)
                        || !(floor[index]..=ceiling[index]).contains(&trace.gain))
                {
                    return Err("invalid metaplasticity proposal trace");
                }
            }
        }
        if record
            .firing
            .values()
            .any(|t| !t.value().is_finite() || t.value() < 0.)
        {
            return Err("invalid metaplasticity firing trace");
        }
        Ok(Self {
            config: record.config,
            proposals: record.proposals,
            firing: record.firing,
        })
    }
}

impl LocalMetaplasticity {
    pub(crate) fn new(config: MetaplasticityConfig) -> Result<Self, &'static str> {
        config.validate()?;
        Ok(Self {
            config,
            proposals: BTreeMap::new(),
            firing: BTreeMap::new(),
        })
    }

    pub(crate) const fn config(&self) -> MetaplasticityConfig {
        self.config
    }

    pub(crate) fn factors(
        &self,
        id: SynapseId,
        post: &Neuron,
        time: SimTime,
    ) -> Option<MetaplasticityFactors> {
        if post.role() != Some(self.config.role) {
            return None;
        }
        let ceiling = <[f32; 2]>::from(self.config.ceiling);
        let gain = match self.proposals.get(&id) {
            Some(traces) => std::array::from_fn(|i| traces[i].map_or(ceiling[i], |t| t.gain)),
            None => ceiling,
        };
        let activity = self.firing.get(&post.id()).map_or(0., |trace| {
            let elapsed = time.duration_since(trace.updated_at()).unwrap_or_default();
            decay_value(trace.value(), elapsed, self.config.firing_tau_us)
        });
        let hz = f64::from(activity) * 1_000_000. / f64::from(self.config.firing_tau_us);
        let target = f64::from(self.config.firing_target_hz);
        let attenuation = (target / hz.max(target)) as f32;
        Some(MetaplasticityFactors {
            synapse: PlasticityScale::try_from(gain).expect("bounded synaptic scales"),
            neuron: PlasticityScale::new(attenuation, attenuation).expect("bounded neuronal scale"),
            region: self.config.regional,
        })
    }

    pub(crate) fn apply(&mut self, id: SynapseId, post: &Neuron, time: SimTime, delta: f64) -> f64 {
        if delta == 0. {
            return delta;
        }
        let Some(factors) = self.factors(id, post, time) else {
            return delta;
        };
        let index = usize::from(delta < 0.);
        let floor = <[f32; 2]>::from(self.config.floor)[index];
        let ceiling = <[f32; 2]>::from(self.config.ceiling)[index];
        let evidence = (delta.abs() / f64::from(self.config.reference_step)).min(1.) as f32;
        let trace = self.proposals.entry(id).or_default()[index].get_or_insert(ProposalTrace {
            mean: evidence,
            gain: ceiling,
        });
        let novelty = (evidence - trace.mean).abs();
        let requested = floor + (ceiling - floor) * novelty;
        trace.mean = (trace.mean + self.config.adaptation * (evidence - trace.mean)).clamp(0., 1.);
        trace.gain =
            (trace.gain + self.config.adaptation * (requested - trace.gain)).clamp(floor, ceiling);
        factors.effective().scale(delta)
    }

    pub(crate) fn record_spike(&mut self, neuron: &Neuron, time: SimTime) {
        if neuron.role() == Some(self.config.role) {
            self.firing
                .entry(neuron.id())
                .or_insert_with(|| DecayingTrace::new(time))
                .add_impulse(time, self.config.firing_tau_us, 1.)
                .expect("post-spike time and tau were validated");
        }
    }

    pub(crate) fn remove_synapse(&mut self, id: SynapseId) {
        self.proposals.remove(&id);
    }

    pub(crate) fn remove_neuron(&mut self, id: NeuronId) {
        self.firing.remove(&id);
    }

    pub(crate) fn clear(&mut self) {
        self.proposals.clear();
        self.firing.clear();
    }
}
