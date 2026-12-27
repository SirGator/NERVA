//! Commit a training batch without rebuilding a stable sparse topology.
use super::*;
use crate::primitives::Weight;

impl IterativeExecution {
    /// Commit continuous parameters and start a fresh independent training
    /// sequence at the configured start time. This is a batch boundary. Use
    /// ordinary ticks for an ongoing trajectory.
    ///
    /// Edge identities must match the current edge table in order. Disabled,
    /// fixed and gate-only synapses keep their magnitudes. Offset maps replace
    /// the previous maps. Routing, noise stream, backend and connectivity
    /// stay fixed. Pending activity, traces and receptor state are discarded.
    /// Call [Self::refresh_edges] after mutable access to the graph.
    ///
    /// All input validation precedes mutation. Captured templates keep the
    /// original graph and edge table through copy-on-write.
    pub fn commit_continuous_batch(
        &mut self,
        ids: &[SynapseId],
        weights: &[Weight],
        params: ContinuousParams,
        bias_offsets: BTreeMap<NeuronId, f32>,
        memory_offsets: BTreeMap<NeuronId, f32>,
    ) -> Result<(), IterativeError> {
        if self.continuous.is_none() || self.network_edited || self.edges.has_quantized_amplitudes()
        {
            return Err(IterativeError::Config(
                "batch update needs current continuous FP32 edges",
            ));
        }
        if ids != self.edges.synapse_ids() || weights.len() != ids.len() {
            return Err(IterativeError::Config(
                "batch update requires matching synapse identities",
            ));
        }
        Self::validate_continuous(params)?;
        Self::validate_slow_retention_offsets(params, &self.slow_retention_offsets)?;
        for (offsets, shared) in [
            (&bias_offsets, params.bias),
            (&memory_offsets, params.memory),
        ] {
            for (&id, &offset) in offsets {
                if self.edges.row_of(id).is_none() {
                    return Err(IterativeError::UnknownNeuron(id));
                }
                if !(shared + offset).is_finite() {
                    return Err(IterativeError::Config(
                        "non-finite continuous parameter after offset",
                    ));
                }
            }
        }
        let controller = HaltingController::new(self.config.halting)?;
        let writable = |synapse: &crate::core::Synapse, channel: SignalChannel| {
            synapse.is_enabled() && synapse.is_plastic() && channel.carries_amplitude()
        };
        let channels = self.edges.channels();
        for ((synapse, &channel), &weight) in self.network.synapses().zip(channels).zip(weights) {
            if !writable(synapse, channel)
                && synapse.weight().get().to_bits() != weight.get().to_bits()
            {
                return Err(IterativeError::Config("batch would change a fixed synapse"));
            }
        }
        for ((synapse, &channel), &weight) in Arc::make_mut(&mut self.network)
            .synapses_mut()
            .zip(channels)
            .zip(weights)
        {
            if writable(synapse, channel) {
                synapse
                    .set_weight(weight)
                    .expect("validated nonnegative finite Weight");
            }
        }
        Arc::make_mut(&mut self.edges).replace_magnitudes(weights);
        self.continuous = Some(params);
        self.bias_offsets = Arc::new(bias_offsets);
        self.memory_offsets = Arc::new(memory_offsets);
        self.controller = controller;
        self.slow.clear();
        if params.slow.is_some() {
            self.slow.resize(self.edges.rows(), 0.);
        }
        self.clear_synaptic_trace();
        self.trace_read = false;
        if let Some(cfg) = self.transmission_dynamics() {
            self.transmission = Some(TransmissionState::zero(cfg, &self.edges));
        }
        let outputs = vec![0.; self.edges.rows()];
        let gates = self.edges.gates(&self.config.routing, &outputs);
        self.state.reset(self.config.start_time, outputs, gates);
        Ok(())
    }
}
