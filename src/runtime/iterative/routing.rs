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

use std::{collections::BTreeMap, error::Error, fmt};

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
}

impl Default for RoutingConfig {
    fn default() -> Self {
        Self {
            mode: RoutingMode::Static,
            gate_bias: 0.0,
            gate_gain: 1.0,
            adaptive_gain: 0.0,
            sparsity_threshold: 0.0,
        }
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
#[derive(Clone, Debug, PartialEq)]
pub struct EdgeTable {
    neuron_ids: Vec<NeuronId>,
    sources: Vec<u32>,
    targets: Vec<u32>,
    synapse_ids: Vec<SynapseId>,
    amplitudes: Vec<f32>,
    weight_sensitivities: Vec<f32>,
    channels: Vec<SignalChannel>,
}

impl EdgeTable {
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
            neuron_ids,
            sources: Vec::with_capacity(network.synapse_count()),
            targets: Vec::with_capacity(network.synapse_count()),
            synapse_ids: Vec::with_capacity(network.synapse_count()),
            amplitudes: Vec::with_capacity(network.synapse_count()),
            weight_sensitivities: Vec::with_capacity(network.synapse_count()),
            channels: Vec::with_capacity(network.synapse_count()),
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
            table.channels.push(channel);
        }
        Ok(table)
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

    /// Signed base amplitude of every edge.
    pub fn amplitudes(&self) -> &[f32] {
        &self.amplitudes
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
        let mut gates: Vec<f32> = (0..self.len())
            .map(|edge| {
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

        if config.mode == RoutingMode::Sparse {
            for gate in &mut gates {
                if *gate < config.sparsity_threshold {
                    *gate = 0.0;
                }
            }
        }
        gates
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
        for edge in 0..self.len() {
            if self.channels[edge] == SignalChannel::Gate {
                let source_output = self.output(outputs, self.sources[edge]);
                control[self.targets[edge] as usize] *= logistic(source_output);
            }
        }
        control
    }

    fn apply_gate_channels(&self, gates: &mut [f32], outputs: &[f32]) {
        if !self.channels.contains(&SignalChannel::Gate) {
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
