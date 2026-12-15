//! Optional cell-local regulation for a smoothly graded tissue in the CPU backend.
use crate::{
    compute::{ComputeBackend, ComputeError, CpuCompute, DenseNeuronBatch, FlatNeuronInputs},
    core::{Network, NeuronId, SimTime, Spike},
};
use std::collections::BTreeMap;

/// Subthreshold excitation increases sensitivity. Recent firing decreases
/// sensitivity. Both effects vary continuously with depth. Feedback influences
/// this mechanism only through the same postsynaptic state as any other input.
#[derive(Clone, Debug)]
pub struct RelayGain {
    influence: BTreeMap<NeuronId, f64>,
    facilitation: f64,
    suppression: f64,
}

impl RelayGain {
    /// Sample a Gaussian during assembly. Include later additions by
    /// sampling an updated backend after growth.
    pub fn new(
        net: &Network,
        depth: f64,
        spread: f64,
        facilitation: f64,
        suppression: f64,
    ) -> Result<Self, &'static str> {
        if !depth.is_finite()
            || !(spread > 0. && spread.is_finite())
            || ![facilitation, suppression]
                .into_iter()
                .all(|v| (0. ..=10.).contains(&v))
        {
            return Err("invalid relay field");
        }
        let influence = net
            .neurons()
            .map(|n| {
                let z = (f64::from(n.position().z) - depth) / spread;
                (n.id(), (-0.5 * z * z).exp())
            })
            .collect();
        Ok(Self {
            influence,
            facilitation,
            suppression,
        })
    }

    /// The brake acts only on excitation. Inhibitory transmission is untouched.
    fn scale(&self, id: NeuronId, voltage: f64, trace: f64) -> f64 {
        let local = self.influence.get(&id).copied().unwrap_or_default();
        (1. + local * self.facilitation * voltage.clamp(0., 1.))
            / (1. + local * self.suppression * trace.max(0.))
    }
}

impl ComputeBackend for RelayGain {
    fn diagnostic_fork(&self) -> Option<Box<dyn ComputeBackend>> {
        Some(Box::new(self.clone()))
    }

    fn advance_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        time: SimTime,
    ) -> Result<(), ComputeError> {
        CpuCompute.advance_neurons(neurons, time)
    }

    fn integrate_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError> {
        if neurons.neuron_ids() != inputs.neuron_ids() {
            return Err(ComputeError::InvalidBatch {
                reason: "relay input IDs differ from state",
            });
        }
        // Integrate is also valid without an explicit advance by the caller.
        // Decay voltage and trace to this instant before sampling the gain.
        CpuCompute.advance_neurons(neurons, time)?;
        for (i, &id) in neurons.neuron_ids().iter().enumerate() {
            let state = &neurons.states()[i];
            let rest = f64::from(neurons.params()[i].resting_potential);
            let span = f64::from(state.threshold)
                + f64::from(state.threshold_modulation)
                + f64::from(state.threshold_adaptation)
                - rest;
            let voltage = if span > 0. {
                (f64::from(state.membrane_potential) - rest) / span
            } else {
                0.
            };
            let scale = self.scale(id, voltage, f64::from(state.activity_trace));
            for v in inputs.row_mut(i).expect("matched neuron inputs") {
                if *v > 0. && v.is_finite() {
                    *v = (f64::from(*v) * scale).min(f64::from(f32::MAX)) as f32;
                }
            }
        }
        CpuCompute.integrate_neurons(neurons, inputs, time)
    }
}
