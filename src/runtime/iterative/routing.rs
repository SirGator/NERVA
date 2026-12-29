//! Connection roles and gate computation for iterative execution.
//!
//! Routing decides *how strongly* an existing connection contributes in one
//! step. It never changes the graph and never replaces the neuron physics: the
//! sign of a contribution still comes from the presynaptic polarity, and a gate
//! only scales an amplitude that the existing synapse would have delivered.
//!
//! Channels beyond excitation and inhibition are deliberately limited to
//! [`SignalChannel::Gate`]. Memory, reset and modulatory channels would require
//! new state variables in [`NeuronDynamicsState`](crate::core::NeuronDynamicsState)
//! and are therefore not introduced here.

use std::{collections::BTreeMap, error::Error, fmt, num::NonZeroUsize};

use crate::core::{Network, NetworkError, NeuronId, Polarity, SynapseId};

/// Role of one connection in an iterative step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SignalChannel {
    /// Contributes a positive amplitude to its target.
    Excitatory,
    /// Contributes a negative amplitude to its target.
    Inhibitory,
    /// Contributes no amplitude; it scales the gates of its target's edges.
    Gate,
}

impl SignalChannel {
    /// The channel implied by a presynaptic polarity.
    pub const fn from_polarity(polarity: Polarity) -> Self {
        match polarity {
            Polarity::Excitatory => Self::Excitatory,
            Polarity::Inhibitory => Self::Inhibitory,
        }
    }

    /// Whether the channel may be attached to a source of this polarity.
    ///
    /// Excitation and inhibition must agree with the source polarity, so a
    /// routing configuration can never flip the sign of a connection.
    pub const fn accepts(self, polarity: Polarity) -> bool {
        match self {
            Self::Gate => true,
            Self::Excitatory => matches!(polarity, Polarity::Excitatory),
            Self::Inhibitory => matches!(polarity, Polarity::Inhibitory),
        }
    }

    /// Whether the channel contributes an amplitude to its target.
    pub const fn carries_amplitude(self) -> bool {
        !matches!(self, Self::Gate)
    }
}

/// How strongly connections contribute in one step.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum RoutingMode {
    /// Every connection contributes with its full amplitude.
    #[default]
    Static,
    /// Continuous gates from the presynaptic output.
    Soft,
    /// Soft gates with contributions below a threshold removed.
    Sparse,
    /// Soft gates that also depend on the postsynaptic state.
    Adaptive,
}

/// Trainable routing parameters of one iterative execution.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct RoutingConfig {
    /// Gate determination mode.
    pub mode: RoutingMode,
    /// Constant offset of the gate score.
    pub gate_bias: f32,
    /// Weight of the presynaptic output in the gate score.
    pub gate_gain: f32,
    /// Weight of the postsynaptic output in the gate score.
    pub adaptive_gain: f32,
    /// Gates below this value contribute nothing in [`RoutingMode::Sparse`].
    pub sparsity_threshold: f32,
    /// Maximum number of amplitude edges selected per target in each step.
    pub incoming_budget: Option<NonZeroUsize>,
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Static,
            gate_bias: 0.0,
            gate_gain: 1.0,
            adaptive_gain: 0.0,
            sparsity_threshold: 0.0,
            incoming_budget: None,
        }
    }
}

/// One presynaptic sigmoid, optionally cut off below a fixed threshold.
/// This has no access to the target, other edges, or a trainable budget.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedSourceGate {
    bias: f32,
    gain: f32,
    threshold: f32,
}

impl FixedSourceGate {
    /// Bias, gain and lower gate threshold, in device parameter order.
    pub fn coefficients(self) -> [f32; 3] {
        [self.bias, self.gain, self.threshold]
    }

    /// Keep equality, matching [`EdgeTable::gates`]. The derivative for a
    /// fixed selection uses the retained branch at equality.
    pub fn gate(self, output: f32) -> f32 {
        let gate = logistic(self.bias + self.gain * output);
        if gate < self.threshold { 0.0 } else { gate }
    }
}

impl RoutingConfig {
    /// Continuous gates from the presynaptic output.
    pub fn soft(gate_bias: f32, gate_gain: f32) -> Self {
        Self {
            mode: RoutingMode::Soft,
            gate_bias,
            gate_gain,
            ..Self::default()
        }
    }

    /// Parameters for the plain presynaptic sigmoid, shared by fixed
    /// activity recorders. Excludes budgets, thresholds and post effects.
    pub fn soft_source_parameters(self) -> Option<(f32, f32)> {
        let (bias, gain) = (self.gate_bias, self.gate_gain);
        (bias.is_finite() && gain.is_finite() && self == Self::soft(bias, gain))
            .then_some((bias, gain))
    }

    /// Extract only the fixed source rule shared by continuous recording,
    /// its adjoint and local training. Callers must also exclude gate edges.
    pub fn fixed_source_gate(self) -> Option<FixedSourceGate> {
        let (bias, gain) = (self.gate_bias, self.gate_gain);
        let threshold = self.sparsity_threshold;
        if self.validate().is_err()
            || !(self == Self::soft(bias, gain) || self == Self::sparse(bias, gain, threshold))
        {
            return None;
        }
        Some(FixedSourceGate { bias, gain, threshold })
    }

    /// Soft gates with a hard contribution threshold.
    pub fn sparse(gate_bias: f32, gate_gain: f32, sparsity_threshold: f32) -> Self {
        Self {
            mode: RoutingMode::Sparse,
            gate_bias,
            gate_gain,
            sparsity_threshold,
            ..Self::default()
        }
    }

    /// Soft gates that additionally depend on the postsynaptic output.
    pub fn adaptive(gate_bias: f32, gate_gain: f32, adaptive_gain: f32) -> Self {
        Self {
            mode: RoutingMode::Adaptive,
            gate_bias,
            gate_gain,
            adaptive_gain,
            ..Self::default()
        }
    }

    /// Keeps the highest positive incoming gates per target after modulation
    /// and thresholding. Ties prefer the lowest synapse identity.
    #[must_use]
    pub fn with_incoming_budget(mut self, budget: NonZeroUsize) -> Self {
        self.incoming_budget = Some(budget);
        self
    }

    /// Rejects non-finite parameters and thresholds outside `0..=1`.
    pub fn validate(&self) -> Result<(), RoutingError> {
        for (field, value) in [
            ("gate_bias", self.gate_bias),
            ("gate_gain", self.gate_gain),
            ("adaptive_gain", self.adaptive_gain),
            ("sparsity_threshold", self.sparsity_threshold),
        ] {
            if !value.is_finite() {
                return Err(RoutingError::NonFiniteParameter { field, value });
            }
        }
        if !(0.0..=1.0).contains(&self.sparsity_threshold) {
            return Err(RoutingError::InvalidSparsityThreshold(
                self.sparsity_threshold,
            ));
        }
        Ok(())
    }
}

/// Immutable edge view of one graph, in ascending synapse order.
///
/// Row indices address [`Self::neuron_ids`]. The signed base amplitude already
/// contains weight and presynaptic polarity, so a step multiplies it only by a
/// gate and by the presynaptic output of the previous step.
#[derive(Clone, Debug)]
pub struct EdgeTable {
    // New for each topology build, shared by clones and magnitude-only
    // updates. Sources, targets, row order and sensitivities are immutable
    // for the lifetime of this identity. No optimizer or trajectory data.
    #[cfg(all(feature = "cuda", feature = "training", feature = "tensor"))]
    activity_layout: std::sync::Arc<()>,
    neuron_ids: Vec<NeuronId>,
    sources: Vec<u32>,
    targets: Vec<u32>,
    synapse_ids: Vec<SynapseId>,
    amplitudes: Vec<f32>,
    quantized_amplitudes: Option<QuantizedAmplitudes>,
    weight_sensitivities: Vec<f32>,
    channels: Vec<SignalChannel>,
    gate_edges: Vec<usize>,
    enabled: Vec<bool>,
    incoming_offsets: Vec<usize>,
    incoming_edges: Vec<usize>,
}

#[derive(Clone, Debug)]
struct QuantizedAmplitudes {
    codes: Vec<i8>,
    scales: Vec<f32>,
    attenuated: bool,
    expanded: std::sync::OnceLock<Vec<f32>>,
}

impl PartialEq for EdgeTable {
    fn eq(&self, other: &Self) -> bool {
        self.same_layout(other)
            && self.weight_sensitivities == other.weight_sensitivities
            && self.channels == other.channels
            && self.enabled == other.enabled
            && self.incoming_offsets == other.incoming_offsets
            && self.incoming_edges == other.incoming_edges
            && (0..self.len()).all(|edge| self.amplitude_at(edge) == other.amplitude_at(edge))
    }
}

impl EdgeTable {
    #[cfg(all(feature = "cuda", feature = "training", feature = "tensor"))]
    pub(crate) fn activity_layout(&self) -> &std::sync::Arc<()> {
        &self.activity_layout
    }

    pub(super) fn has_quantized_amplitudes(&self) -> bool {
        self.quantized_amplitudes.is_some()
    }

    /// The sensitivity already carries source polarity and distance decay.
    pub(super) fn replace_magnitudes(&mut self, weights: &[crate::primitives::Weight]) {
        debug_assert_eq!(weights.len(), self.len());
        debug_assert!(!self.has_quantized_amplitudes());
        for ((amplitude, &sensitivity), weight) in self.amplitudes.iter_mut()
            .zip(&self.weight_sensitivities).zip(weights)
        {
            *amplitude = sensitivity * weight.get();
        }
    }

    pub(super) fn same_layout(&self, other: &Self) -> bool {
        self.neuron_ids == other.neuron_ids
            && self.sources == other.sources
            && self.targets == other.targets
            && self.synapse_ids == other.synapse_ids
            && self.channels == other.channels
    }

    pub(super) fn remap_rows<T: Copy + Default>(&self, old: &Self, values: &[T]) -> Vec<T> {
        debug_assert_eq!(values.len(), old.rows());
        if self.neuron_ids == old.neuron_ids {
            return values.to_vec();
        }
        self.neuron_ids
            .iter()
            .map(|&id| old.row_of(id).map_or_else(T::default, |row| values[row]))
            .collect()
    }

    /// Merge the sorted ID lists. Preserve contact state only when the ordered
    /// endpoints and the signal role are compatible.
    pub(super) fn remap_contacts(&self, old: &Self, values: &[f32]) -> Vec<f32> {
        debug_assert_eq!(values.len(), old.len());
        let endpoints = |table: &Self, edge: usize| {
            (
                table.neuron_ids[table.sources[edge] as usize],
                table.neuron_ids[table.targets[edge] as usize],
            )
        };
        let mut result = vec![0.0; self.len()];
        let mut prior = 0;
        for (edge, id) in self.synapse_ids.iter().enumerate() {
            while prior < old.len() && old.synapse_ids[prior] < *id {
                prior += 1;
            }
            if old.synapse_ids.get(prior) == Some(id)
                && endpoints(self, edge) == endpoints(old, prior)
                && self.channels[edge] == old.channels[prior]
            {
                result[edge] = values[prior];
            }
        }
        result
    }

    /// Reads the current topology, amplitudes and channels of a graph.
    ///
    /// With `decay_length` the existing distance attenuation is applied;
    /// without it every connection contributes its full signed weight.
    pub fn from_network(
        network: &Network,
        decay_length: Option<f32>,
        channels: &BTreeMap<SynapseId, SignalChannel>,
    ) -> Result<Self, RoutingError> {
        let neuron_ids: Vec<NeuronId> = network.neuron_ids().collect();
        u32::try_from(neuron_ids.len()).map_err(|_| RoutingError::RowCountOverflow)?;

        let mut table = Self {
            #[cfg(all(feature = "cuda", feature = "training", feature = "tensor"))]
            activity_layout: std::sync::Arc::new(()),
            neuron_ids,
            sources: Vec::with_capacity(network.synapse_count()),
            targets: Vec::with_capacity(network.synapse_count()),
            synapse_ids: Vec::with_capacity(network.synapse_count()),
            amplitudes: Vec::with_capacity(network.synapse_count()),
            quantized_amplitudes: None,
            weight_sensitivities: Vec::with_capacity(network.synapse_count()),
            channels: Vec::with_capacity(network.synapse_count()),
            gate_edges: Vec::new(),
            enabled: Vec::with_capacity(network.synapse_count()),
            incoming_offsets: Vec::new(),
            incoming_edges: Vec::new(),
        };

        for synapse in network.synapses() {
            let id = synapse.id();
            let source_neuron = network.neuron(synapse.pre()).ok_or(RoutingError::Network(
                NetworkError::MissingPresynapticNeuron(synapse.pre()),
            ))?;
            let polarity = source_neuron.polarity();
            let channel = channels
                .get(&id)
                .copied()
                .unwrap_or_else(|| SignalChannel::from_polarity(polarity));
            if !channel.accepts(polarity) {
                return Err(RoutingError::ChannelPolarityMismatch {
                    synapse: id,
                    channel,
                    polarity,
                });
            }
            let attenuation = match decay_length {
                Some(decay) => network
                    .synaptic_attenuation(id, decay)
                    .map_err(RoutingError::Network)?,
                None => 1.0,
            };
            let amplitude = synapse
                .effective_amplitude(polarity, attenuation)
                .map_err(|error| RoutingError::Network(NetworkError::InvalidSynapse(error)))?
                .get();
            let sensitivity = polarity.sign() * attenuation;
            debug_assert!(
                (amplitude - sensitivity * synapse.weight().get()).abs()
                    <= 1e-6 * amplitude.abs().max(1.0),
                "amplitude must stay linear in the weight magnitude"
            );
            let source = table.row_of(synapse.pre()).ok_or(RoutingError::Network(
                NetworkError::MissingPresynapticNeuron(synapse.pre()),
            ))?;
            let target = table.row_of(synapse.post()).ok_or(RoutingError::Network(
                NetworkError::MissingPostsynapticNeuron(synapse.post()),
            ))?;

            table.sources.push(source as u32);
            table.targets.push(target as u32);
            table.synapse_ids.push(id);
            table.amplitudes.push(amplitude);
            table.weight_sensitivities.push(sensitivity);
            if channel == SignalChannel::Gate {
                table.gate_edges.push(table.channels.len());
            }
            table.channels.push(channel);
            table.enabled.push(synapse.is_enabled());
        }
        table.index_incoming_amplitudes();
        Ok(table)
    }

    fn index_incoming_amplitudes(&mut self) {
        let mut offsets = vec![0; self.rows() + 1];
        for (edge, (&target, &channel)) in self.targets.iter().zip(&self.channels).enumerate() {
            if self.enabled[edge] && channel.carries_amplitude() {
                offsets[target as usize + 1] += 1;
            }
        }
        for row in 0..self.rows() {
            offsets[row + 1] += offsets[row];
        }
        let mut incoming = vec![0; offsets[self.rows()]];
        let mut next = offsets[..self.rows()].to_vec();
        for (edge, (&target, &channel)) in self.targets.iter().zip(&self.channels).enumerate() {
            if self.enabled[edge] && channel.carries_amplitude() {
                let index = &mut next[target as usize];
                incoming[*index] = edge;
                *index += 1;
            }
        }
        self.incoming_offsets = offsets;
        self.incoming_edges = incoming;
    }

    /// Number of neuron rows.
    pub fn rows(&self) -> usize {
        self.neuron_ids.len()
    }

    /// Neuron identities in ascending order; row indices address this slice.
    pub fn neuron_ids(&self) -> &[NeuronId] {
        &self.neuron_ids
    }

    /// Row index of one neuron identity.
    pub fn row_of(&self, id: NeuronId) -> Option<usize> {
        self.neuron_ids.binary_search(&id).ok()
    }

    /// Number of edges.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    /// Whether the table holds no edges.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Indexes of gate-channel edges in the table's canonical edge order.
    pub(crate) fn gate_edges(&self) -> &[usize] {
        &self.gate_edges
    }

    /// Presynaptic row index of every edge.
    pub fn sources(&self) -> &[u32] {
        &self.sources
    }

    /// Postsynaptic row index of every edge.
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Stable synapse identity of every edge.
    pub fn synapse_ids(&self) -> &[SynapseId] {
        &self.synapse_ids
    }

    /// Signed base amplitude of every edge. This materializes a diagnostic
    /// FP32 cache for compact inference tables.
    pub fn amplitudes(&self) -> &[f32] {
        match &self.quantized_amplitudes {
            Some(quantized) => quantized.expanded.get_or_init(|| {
                (0..self.len())
                    .map(|edge| self.amplitude_at(edge))
                    .collect()
            }),
            None => &self.amplitudes,
        }
    }

    pub(crate) fn amplitude_at(&self, edge: usize) -> f32 {
        if let Some(quantized) = &self.quantized_amplitudes {
            let code = quantized.codes[edge];
            let scale = quantized.scales[self.targets[edge] as usize];
            let magnitude = f32::from(code) * scale;
            magnitude * self.weight_sensitivities[edge].abs()
        } else {
            self.amplitudes[edge]
        }
    }

    pub(super) fn for_each_gated_amplitude(
        &self,
        gates: &[f32],
        mut deliver: impl FnMut(usize, usize, usize, f32),
    ) {
        debug_assert_eq!(self.len(), gates.len());
        if let Some(quantized) = &self.quantized_amplitudes {
            if quantized.attenuated {
                self.for_each_quantized_amplitude::<true>(quantized, gates, deliver);
            } else {
                self.for_each_quantized_amplitude::<false>(quantized, gates, deliver);
            }
        } else {
            for (edge, ((((&gate, &channel), &source), &target), &amplitude)) in gates
                .iter()
                .zip(&self.channels)
                .zip(&self.sources)
                .zip(&self.targets)
                .zip(&self.amplitudes)
                .enumerate()
            {
                if !channel.carries_amplitude() || gate <= 0.0 {
                    continue;
                }
                deliver(edge, source as usize, target as usize, gate * amplitude);
            }
        }
    }

    fn for_each_quantized_amplitude<const ATTENUATED: bool>(
        &self,
        quantized: &QuantizedAmplitudes,
        gates: &[f32],
        mut deliver: impl FnMut(usize, usize, usize, f32),
    ) {
        for (target, offsets) in self.incoming_offsets.windows(2).enumerate() {
            let scale = quantized.scales[target];
            for &edge in &self.incoming_edges[offsets[0]..offsets[1]] {
                let gate = gates[edge];
                if gate <= 0.0 {
                    continue;
                }
                let magnitude = f32::from(quantized.codes[edge]) * scale;
                let amplitude = if ATTENUATED {
                    magnitude * self.weight_sensitivities[edge].abs()
                } else {
                    magnitude
                };
                deliver(edge, self.sources[edge] as usize, target, gate * amplitude);
            }
        }
    }

    #[cfg(all(feature = "cuda", feature = "tensor"))]
    pub(crate) fn compact_amplitude_layout(&self) -> Option<(&[i8], &[f32], &[usize], &[usize])> {
        self.quantized_amplitudes.as_ref().map(|packed| (
            packed.codes.as_slice(), packed.scales.as_slice(),
            self.incoming_offsets.as_slice(), self.incoming_edges.as_slice(),
        ))
    }

    /// Base amplitude bytes, including any expanded diagnostic cache.
    pub fn amplitude_storage_bytes(&self) -> usize {
        match &self.quantized_amplitudes {
            Some(quantized) => {
                quantized.codes.len()
                    + quantized.scales.len() * size_of::<f32>()
                    + quantized
                        .expanded
                        .get()
                        .map_or(0, |cache| cache.len() * size_of::<f32>())
            }
            None => self.amplitudes.len() * size_of::<f32>(),
        }
    }

    #[cfg(feature = "tensor")]
    pub(super) fn set_quantized_amplitudes(&mut self, mut codes: Vec<i8>, scales: Vec<f32>) {
        let mut attenuated = false;
        for (code, &sensitivity) in codes.iter_mut().zip(&self.weight_sensitivities) {
            if sensitivity.is_sign_negative() {
                *code = -*code;
            }
            attenuated |= sensitivity.abs() != 1.0;
        }
        self.amplitudes = Vec::new();
        self.quantized_amplitudes = Some(QuantizedAmplitudes {
            codes,
            scales,
            attenuated,
            expanded: std::sync::OnceLock::new(),
        });
    }

    /// Derivative of the signed base amplitude with respect to the weight
    /// magnitude of every edge.
    ///
    /// The base amplitude is `polarity sign * attenuation * weight`, so this is
    /// the presynaptic sign times the spatial attenuation. A backward pass needs
    /// it to turn delivered amplitudes into weight gradients without deriving
    /// the amplitude formula a second time.
    pub fn weight_sensitivities(&self) -> &[f32] {
        &self.weight_sensitivities
    }

    /// Channel of every edge.
    pub fn channels(&self) -> &[SignalChannel] {
        &self.channels
    }

    /// Gates for the next step, derived from the previous step's outputs.
    ///
    /// Gate-channel edges contribute no amplitude of their own; each one scales
    /// the gates of all amplitude-carrying edges into the same target by the
    /// logistic of its source output. Sparse mode removes gates below the
    /// configured threshold after that modulation.
    pub fn gates(&self, config: &RoutingConfig, outputs: &[f32]) -> Vec<f32> {
        let mut gates = self.raw_gates(config, outputs);
        if config.mode == RoutingMode::Sparse {
            for gate in &mut gates {
                if *gate < config.sparsity_threshold {
                    *gate = 0.0;
                }
            }
        }
        if let Some(budget) = config.incoming_budget {
            self.apply_incoming_budget(&mut gates, budget.get());
        }
        gates
    }

    pub(super) fn raw_gates(&self, config: &RoutingConfig, outputs: &[f32]) -> Vec<f32> {
        // Soft and sparse gates share the same score on all edges of a source.
        if matches!(config.mode, RoutingMode::Soft | RoutingMode::Sparse) && self.len() > self.rows() {
            let source_gates: Vec<_> = (0..self.rows())
                .map(|row| logistic(config.gate_bias
                    + config.gate_gain * outputs.get(row).copied().unwrap_or(0.0)))
                .collect();
            let mut gates = self.enabled.iter().zip(&self.sources)
                .map(|(&enabled, &source)| if enabled { source_gates[source as usize] } else { 0.0 })
                .collect::<Vec<_>>();
            self.apply_gate_channels(&mut gates, outputs);
            return gates;
        }
        let mut gates: Vec<f32> = (0..self.len())
            .map(|edge| {
                if !self.enabled[edge] {
                    return 0.0;
                }
                let source_output = self.output(outputs, self.sources[edge]);
                let target_output = self.output(outputs, self.targets[edge]);
                match config.mode {
                    RoutingMode::Static => 1.0,
                    RoutingMode::Soft | RoutingMode::Sparse => {
                        logistic(config.gate_bias + config.gate_gain * source_output)
                    }
                    RoutingMode::Adaptive => logistic(
                        config.gate_bias
                            + config.gate_gain * source_output
                            + config.adaptive_gain * target_output,
                    ),
                }
            })
            .collect();

        self.apply_gate_channels(&mut gates, outputs);

        gates
    }

    pub(super) fn incoming_amplitude_rows(&self) -> impl Iterator<Item = &[usize]> {
        self.incoming_offsets.windows(2)
            .map(|offsets| &self.incoming_edges[offsets[0]..offsets[1]])
    }

    fn apply_incoming_budget(&self, gates: &mut [f32], budget: usize) {
        if budget == 1 {
            for incoming in self.incoming_amplitude_rows().filter(|row| row.len() > 1) {
                keep_best_incoming(incoming, gates);
            }
            return;
        }
        if budget == 4 {
            for incoming in self.incoming_amplitude_rows().filter(|row| row.len() > 4) {
                keep_four_best_incoming(incoming, gates);
            }
            return;
        }
        let mut candidates = Vec::new();
        for incoming in self.incoming_amplitude_rows() {
            if incoming.len() <= budget {
                continue;
            }
            candidates.clear();
            candidates.extend(incoming.iter().copied().filter(|&edge| gates[edge] > 0.0));
            if candidates.len() > budget {
                let (_, first_omitted, remaining) =
                    candidates.select_nth_unstable_by(budget, |&left, &right| {
                        gates[right]
                            .total_cmp(&gates[left])
                            .then_with(|| left.cmp(&right))
                    });
                gates[*first_omitted] = 0.0;
                for &edge in remaining.iter() {
                    gates[edge] = 0.0;
                }
            }
        }
    }

    /// Whether this edge is enabled in the graph, indexed in synapse order.
    pub fn enabled(&self) -> &[bool] {
        &self.enabled
    }

    /// Number of edges whose gate is strictly positive.
    pub fn active_edges(&self, gates: &[f32]) -> usize {
        gates.iter().filter(|gate| **gate > 0.0).count()
    }

    fn output(&self, outputs: &[f32], row: u32) -> f32 {
        outputs.get(row as usize).copied().unwrap_or(0.0)
    }

    /// Control factor every row applies to the gates of its incoming edges.
    ///
    /// Each gate-channel edge into a row multiplies the factor by the logistic
    /// of its source output; rows without gate-channel input keep `1.0`. A
    /// backward pass reads the same factors to differentiate the modulation.
    pub fn gate_controls(&self, outputs: &[f32]) -> Vec<f32> {
        let mut control = vec![1.0_f32; self.rows()];
        for &edge in self.gate_edges() {
            if self.enabled[edge] {
                let source_output = self.output(outputs, self.sources[edge]);
                control[self.targets[edge] as usize] *= logistic(source_output);
            }
        }
        control
    }

    fn apply_gate_channels(&self, gates: &mut [f32], outputs: &[f32]) {
        if self.gate_edges.is_empty() {
            return;
        }
        let control = self.gate_controls(outputs);
        for edge in 0..self.len() {
            if self.channels[edge].carries_amplitude() {
                gates[edge] *= control[self.targets[edge] as usize];
            }
        }
    }
}

/// Why an edge table or routing configuration is invalid.
#[derive(Clone, Debug, PartialEq)]
pub enum RoutingError {
    /// The graph rejected an amplitude or lacks an endpoint.
    Network(NetworkError),
    /// An edge references a synapse that is absent from the graph.
    UnknownSynapse(SynapseId),
    /// A channel contradicts the polarity of its source neuron.
    ChannelPolarityMismatch {
        /// Offending synapse.
        synapse: SynapseId,
        /// Requested channel.
        channel: SignalChannel,
        /// Polarity of the presynaptic neuron.
        polarity: Polarity,
    },
    /// A routing parameter is NaN or infinite.
    NonFiniteParameter {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// The sparsity threshold is outside the inclusive range `0..=1`.
    InvalidSparsityThreshold(f32),
    /// The graph has more rows than edge indices can address.
    RowCountOverflow,
}

impl fmt::Display for RoutingError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Network(error) => write!(formatter, "routing graph error: {error}"),
            Self::UnknownSynapse(id) => {
                write!(formatter, "routing references unknown synapse {id}")
            }
            Self::ChannelPolarityMismatch {
                synapse,
                channel,
                polarity,
            } => write!(
                formatter,
                "synapse {synapse} cannot use channel {channel:?} with source polarity {polarity:?}"
            ),
            Self::NonFiniteParameter { field, value } => {
                write!(
                    formatter,
                    "routing parameter {field} must be finite, got {value}"
                )
            }
            Self::InvalidSparsityThreshold(value) => write!(
                formatter,
                "sparsity threshold must lie in 0..=1, got {value}"
            ),
            Self::RowCountOverflow => write!(formatter, "row count exceeds u32 edge indices"),
        }
    }
}

impl Error for RoutingError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Network(error) => Some(error),
            _ => None,
        }
    }
}

/// Logistic gate function; the only nonlinearity routing adds.
pub fn logistic(score: f32) -> f32 {
    1.0 / (1.0 + (-score).exp())
}

fn keep_four_best_incoming(incoming: &[usize], gates: &mut [f32]) {
    const EMPTY: (usize, f32) = (usize::MAX, 0.0);
    let mut best = [EMPTY; 4];
    for &edge in incoming {
        let gate = gates[edge];
        if gate <= 0.0 || gate.is_nan() {
            continue;
        }
        let outranks = |(index, score)| gate > score || (gate == score && edge < index);
        if !outranks(best[3]) {
            gates[edge] = 0.0;
            continue;
        }
        if best[3] != EMPTY {
            gates[best[3].0] = 0.0;
        }
        let mut position = 3;
        while position > 0 && outranks(best[position - 1]) {
            best[position] = best[position - 1];
            position -= 1;
        }
        best[position] = (edge, gate);
    }
}

fn keep_best_incoming(incoming: &[usize], gates: &mut [f32]) {
    let mut best: Option<(usize, f32)> = None;
    for &edge in incoming {
        let gate = gates[edge];
        if gate <= 0.0 || gate.is_nan() {
            continue;
        }
        match best {
            None => best = Some((edge, gate)),
            Some((winner, score)) if gate > score || (gate == score && edge < winner) => {
                gates[winner] = 0.0;
                best = Some((edge, gate));
            }
            Some(_) => gates[edge] = 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::NeuronConfig,
        core::{Neuron, SimTime, Synapse},
        math::Position3D,
        primitives::Weight,
    };

    fn network() -> Network {
        let mut network = Network::new();
        for (id, polarity) in [(1, Polarity::Excitatory), (2, Polarity::Inhibitory)] {
            network
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::ORIGIN,
                        polarity,
                        None,
                        NeuronConfig::default(),
                        SimTime::ZERO,
                    )
                    .expect("valid neuron"),
                )
                .expect("unique identity");
        }
        network
            .add_synapse(
                Synapse::new(
                    SynapseId(1),
                    NeuronId(1),
                    NeuronId(2),
                    Weight::new(0.5).expect("valid magnitude"),
                    1,
                    true,
                )
                .expect("valid synapse"),
            )
            .expect("endpoints exist");
        network
    }

    #[test]
    fn shared_source_gates_preserve_soft_and_sparse_edge_values() {
        let mut graph = network();
        for (id, source, target, enabled) in [(2, 1, 1, true), (3, 2, 1, false), (4, 2, 2, true)] {
            let mut synapse = Synapse::new(
                SynapseId(id), NeuronId(source), NeuronId(target),
                Weight::new(0.5).unwrap(), 1, true,
            ).unwrap();
            synapse.set_enabled(enabled);
            graph.add_synapse(synapse).unwrap();
        }
        let channels = BTreeMap::from([(SynapseId(4), SignalChannel::Gate)]);
        let table = EdgeTable::from_network(&graph, None, &channels).unwrap();
        assert!(table.len() > table.rows());
        for outputs in [&[-2.0, 3.0][..], &[-2.0][..]] {
            let second_output = outputs.get(1).copied().unwrap_or(0.0);
            let expected = [
                logistic(-1.0) * logistic(second_output),
                logistic(-1.0),
                0.0,
                logistic(0.5 * second_output),
            ];
            assert_eq!(table.gates(&RoutingConfig::soft(0.0, 0.5), outputs), expected);
            assert_eq!(
                table.gates(&RoutingConfig::sparse(0.0, 0.5, 0.25), outputs),
                expected.map(|gate| if gate < 0.25 { 0.0 } else { gate }),
            );
        }
    }

    #[test]
    fn static_gates_pass_the_full_signed_amplitude() {
        let table =
            EdgeTable::from_network(&network(), None, &BTreeMap::new()).expect("valid graph");

        assert_eq!(table.rows(), 2);
        assert_eq!(table.len(), 1);
        assert_eq!(table.amplitudes(), [0.5]);
        assert_eq!(table.channels(), [SignalChannel::Excitatory]);
        assert_eq!(table.gates(&RoutingConfig::default(), &[1.0, 1.0]), [1.0]);
    }

    #[test]
    fn inhibitory_sources_produce_negative_amplitudes() {
        let mut graph = network();
        graph
            .add_synapse(
                Synapse::new(
                    SynapseId(2),
                    NeuronId(2),
                    NeuronId(1),
                    Weight::new(0.25).expect("valid magnitude"),
                    1,
                    true,
                )
                .expect("valid synapse"),
            )
            .expect("endpoints exist");
        let table = EdgeTable::from_network(&graph, None, &BTreeMap::new()).expect("valid graph");

        assert_eq!(table.amplitudes(), [0.5, -0.25]);
        assert_eq!(
            table.channels(),
            [SignalChannel::Excitatory, SignalChannel::Inhibitory]
        );
    }

    #[test]
    fn four_incoming_edges_match_sorted_selection_with_ties_and_sparse_rows() {
        let incoming = [9, 8, 7, 2, 4, 6, 0, 3, 5, 1];
        for mut gates in [
            [0.1, 0.6, 0.6, 0.6, 0.6, 0.6, 0.9, 0.0, -0.0, 0.9],
            [0.0, 0.0, 0.6, 0.0, 0.6, 0.0, 0.0, 0.0, -0.0, 0.9],
        ] {
            let mut reference = gates;
            let mut ranked = incoming.iter().copied().filter(|&edge| reference[edge] > 0.0)
                .collect::<Vec<_>>();
            ranked.sort_by(|&left, &right| {
                f32::total_cmp(&reference[right], &reference[left]).then_with(|| left.cmp(&right))
            });
            for &edge in ranked.iter().skip(4) {
                reference[edge] = 0.0;
            }
            keep_four_best_incoming(&incoming, &mut gates);
            assert_eq!(gates.map(f32::to_bits), reference.map(f32::to_bits));
        }
    }

    #[test]
    fn one_incoming_edge_keeps_the_highest_gate_and_lowest_identity_on_ties() {
        let mut gates = [0.2, 0.7, 0.7, -0.0, 0.0, 0.9];
        keep_best_incoming(&[2, 3, 0, 1, 4], &mut gates);
        assert_eq!(gates, [0.0, 0.7, 0.0, -0.0, 0.0, 0.9]);
        assert_eq!(gates[3].to_bits(), (-0.0_f32).to_bits());
        keep_best_incoming(&[0, 3, 4], &mut gates);
        assert_eq!(gates[3].to_bits(), (-0.0_f32).to_bits());
    }

    #[test]
    fn soft_gates_follow_the_presynaptic_output() {
        let table =
            EdgeTable::from_network(&network(), None, &BTreeMap::new()).expect("valid graph");
        let config = RoutingConfig::soft(0.0, 1.0);

        let quiet = table.gates(&config, &[0.0, 0.0]);
        let loud = table.gates(&config, &[4.0, 0.0]);

        assert!((quiet[0] - 0.5).abs() < 1e-6);
        assert!(loud[0] > quiet[0]);
        assert!(loud[0] <= 1.0);
    }

    #[test]
    fn sparse_mode_removes_weak_contributions() {
        let table =
            EdgeTable::from_network(&network(), None, &BTreeMap::new()).expect("valid graph");
        let config = RoutingConfig::sparse(0.0, 1.0, 0.75);

        assert_eq!(table.gates(&config, &[0.0, 0.0]), [0.0]);
        assert_eq!(table.active_edges(&table.gates(&config, &[0.0, 0.0])), 0);
        assert_eq!(table.active_edges(&table.gates(&config, &[4.0, 0.0])), 1);
    }

    #[test]
    fn gate_channels_scale_the_target_without_contributing() {
        let mut graph = network();
        graph
            .add_synapse(
                Synapse::new(
                    SynapseId(2),
                    NeuronId(2),
                    NeuronId(2),
                    Weight::new(0.5).expect("valid magnitude"),
                    1,
                    true,
                )
                .expect("valid synapse"),
            )
            .expect("endpoints exist");
        let channels = BTreeMap::from([(SynapseId(2), SignalChannel::Gate)]);
        let table = EdgeTable::from_network(&graph, None, &channels).expect("valid channels");

        assert_eq!(table.channels()[1], SignalChannel::Gate);
        let gates = table.gates(&RoutingConfig::default(), &[0.0, 0.0]);
        assert!((gates[0] - 0.5).abs() < 1e-6);
        assert_eq!(gates[1], 1.0);
    }

    #[test]
    fn channels_must_agree_with_the_source_polarity() {
        let channels = BTreeMap::from([(SynapseId(1), SignalChannel::Inhibitory)]);

        assert!(matches!(
            EdgeTable::from_network(&network(), None, &channels),
            Err(RoutingError::ChannelPolarityMismatch { .. })
        ));
    }

    #[test]
    fn weight_sensitivity_scales_the_weight_into_the_amplitude() {
        let mut graph = Network::new();
        for (id, polarity, x) in [
            (1, Polarity::Excitatory, 0.0),
            (2, Polarity::Inhibitory, 3.0),
        ] {
            graph
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::new(x, 0.0, 0.0),
                        polarity,
                        None,
                        NeuronConfig::default(),
                        SimTime::ZERO,
                    )
                    .expect("valid neuron"),
                )
                .expect("unique identity");
        }
        for (id, pre, post, magnitude) in [(1, 1, 2, 0.5), (2, 2, 1, 0.25)] {
            graph
                .add_synapse(
                    Synapse::new(
                        SynapseId(id),
                        NeuronId(pre),
                        NeuronId(post),
                        Weight::new(magnitude).expect("valid magnitude"),
                        1,
                        true,
                    )
                    .expect("valid synapse"),
                )
                .expect("endpoints exist");
        }

        let plain = EdgeTable::from_network(&graph, None, &BTreeMap::new()).expect("valid graph");
        assert_eq!(plain.weight_sensitivities(), [1.0, -1.0]);

        let decayed =
            EdgeTable::from_network(&graph, Some(2.0), &BTreeMap::new()).expect("valid graph");
        for edge in 0..decayed.len() {
            let weight = graph
                .synapse(decayed.synapse_ids()[edge])
                .expect("synapse exists")
                .weight()
                .get();
            assert!(
                (decayed.amplitudes()[edge] - decayed.weight_sensitivities()[edge] * weight).abs()
                    < 1e-6,
                "amplitude stays linear in the weight magnitude"
            );
        }
        assert!(decayed.weight_sensitivities()[0] < 1.0);
        assert!(decayed.weight_sensitivities()[1] > -1.0);

        #[cfg(feature = "tensor")]
        {
            use crate::compute::tensor::quantization::{
                QuantizedSynapses, round_incoming_synapses_int8,
            };
            let encoded = QuantizedSynapses::from_network(&graph).unwrap();
            round_incoming_synapses_int8(&mut graph).unwrap();
            let (codes, scales) = encoded.runtime_rows(&graph).unwrap();
            for decay in [None, Some(2.0)] {
                let dense = EdgeTable::from_network(&graph, decay, &BTreeMap::new()).unwrap();
                let mut compact = dense.clone();
                compact.set_quantized_amplitudes(codes.to_vec(), scales.clone());
                assert_eq!(dense, compact);
                assert!(compact.quantized_amplitudes.as_ref().unwrap().codes[1] < 0);
                assert_eq!(
                    compact.quantized_amplitudes.as_ref().unwrap().attenuated,
                    decay.is_some()
                );
                let amplitudes = |table: &EdgeTable| {
                    let mut gated = vec![0.0; table.len()];
                    table.for_each_gated_amplitude(&[0.4, 0.7], |edge, _, _, amplitude| {
                        gated[edge] = amplitude;
                    });
                    gated
                };
                assert_eq!(amplitudes(&dense), amplitudes(&compact));
            }
        }
    }

    #[test]
    fn gate_controls_are_one_without_gate_channels() {
        let table =
            EdgeTable::from_network(&network(), None, &BTreeMap::new()).expect("valid graph");

        assert_eq!(table.gate_controls(&[1.0, 1.0]), [1.0, 1.0]);
    }

    #[test]
    fn gate_controls_multiply_every_gate_edge_into_a_target() {
        let mut graph = network();
        graph
            .add_neuron(
                Neuron::new(
                    NeuronId(3),
                    Position3D::ORIGIN,
                    Polarity::Excitatory,
                    None,
                    NeuronConfig::default(),
                    SimTime::ZERO,
                )
                .expect("valid neuron"),
            )
            .expect("unique identity");
        for (id, pre) in [(2, 1), (3, 3)] {
            graph
                .add_synapse(
                    Synapse::new(
                        SynapseId(id),
                        NeuronId(pre),
                        NeuronId(2),
                        Weight::new(0.5).expect("valid magnitude"),
                        1,
                        true,
                    )
                    .expect("valid synapse"),
                )
                .expect("endpoints exist");
        }
        let channels = BTreeMap::from([
            (SynapseId(2), SignalChannel::Gate),
            (SynapseId(3), SignalChannel::Gate),
        ]);
        let table = EdgeTable::from_network(&graph, None, &channels).expect("valid channels");

        let controls = table.gate_controls(&[0.0, 0.0, 2.0]);

        assert!((controls[0] - 1.0).abs() < 1e-6);
        assert!((controls[1] - 0.5 * logistic(2.0)).abs() < 1e-6);
    }

    #[test]
    fn plain_source_parameters_exclude_other_routing_modes_and_limits() {
        let r = RoutingConfig::soft(-0.2, 6.);
        assert_eq!(r.soft_source_parameters(), Some((-0.2, 6.)));
        for other in [
            RoutingConfig::default(),
            RoutingConfig::soft(0., f32::INFINITY),
            RoutingConfig::adaptive(0., 0.5, 0.),
            RoutingConfig::sparse(0., 0.5, 0.),
            r.with_incoming_budget(std::num::NonZeroUsize::new(1).unwrap()),
        ] {
            assert!(other.soft_source_parameters().is_none());
        }
    }

    #[test]
    fn fixed_source_cutoff_retains_equality_and_rejects_contextual_routing() {
        let r = RoutingConfig::sparse(0., 0.5, 0.5);
        let gate = r.fixed_source_gate().unwrap();
        assert_eq!(gate.coefficients(), [0., 0.5, 0.5]);
        assert_eq!(gate.gate(0.), 0.5);
        assert_eq!(gate.gate(-0.2), 0.);
        assert_eq!(gate.gate(0.2), logistic(0.1));
        let soft = RoutingConfig::soft(0., 0.5).fixed_source_gate().unwrap();
        assert_eq!(soft.gate(-0.2), logistic(-0.1));
        for other in [
            RoutingConfig::default(),
            RoutingConfig::adaptive(0., 0.5, 0.),
            RoutingConfig::sparse(0., 0.5, f32::NAN),
            RoutingConfig::sparse(0., 0.5, 1.5),
            RoutingConfig::soft(0., f32::INFINITY),
            r.with_incoming_budget(std::num::NonZeroUsize::new(1).unwrap()),
            RoutingConfig { adaptive_gain: 1., ..r },
        ] {
            assert!(other.fixed_source_gate().is_none());
        }
    }

    #[test]
    fn invalid_configurations_are_rejected() {
        assert!(matches!(
            RoutingConfig::soft(f32::NAN, 1.0).validate(),
            Err(RoutingError::NonFiniteParameter { .. })
        ));
        assert!(matches!(
            RoutingConfig::sparse(0.0, 1.0, 1.5).validate(),
            Err(RoutingError::InvalidSparsityThreshold(_))
        ));
        assert!(RoutingConfig::adaptive(0.0, 1.0, 0.5).validate().is_ok());
    }
}
