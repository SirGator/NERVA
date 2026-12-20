//! Layered construction over the existing sparse graph.
//!
//! Layers are a construction convenience, not a new neuron or synapse model:
//! [`LayeredPlan::build`] fills a [`Network`] with the same [`Neuron`] and
//! [`Synapse`] types the event-driven runtime uses. Forward, lateral, backward,
//! self-recurrent and skip connections are ordinary directed edges, so an
//! iterative execution can route through them without a parallel graph.
//!
//! The builder is deliberately domain-free. It knows widths, connection kinds
//! and geometry, never tokens, words or images.

use std::{error::Error, fmt};

use crate::{
    config::NeuronConfig,
    core::{
        Network, NetworkError, Neuron, NeuronError, NeuronId, NeuronRole, Polarity, SimTime,
        Synapse, SynapseError, SynapseId,
    },
    math::Position3D,
    primitives::Weight,
};

/// One layer of identically configured neurons.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    /// Number of neurons in this layer.
    pub width: usize,
    /// Shared cell parameters; validated by [`Neuron::new`].
    pub config: NeuronConfig,
    /// Polarity of every neuron in this layer. It alone fixes the sign of
    /// outgoing contributions, as in the event-driven model.
    pub polarity: Polarity,
    /// Optional role marker, carried through unchanged.
    pub role: Option<NeuronRole>,
}

impl LayerSpec {
    /// A layer of `width` excitatory neurons with the given parameters.
    pub fn new(width: usize, config: NeuronConfig) -> Self {
        Self {
            width,
            config,
            polarity: Polarity::Excitatory,
            role: None,
        }
    }

    /// Returns the layer with a fixed polarity.
    #[must_use]
    pub fn with_polarity(mut self, polarity: Polarity) -> Self {
        self.polarity = polarity;
        self
    }

    /// Returns the layer with a role marker.
    #[must_use]
    pub fn with_role(mut self, role: NeuronRole) -> Self {
        self.role = Some(role);
        self
    }
}

/// Which connection kinds a layered plan creates.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ConnectionPlan {
    /// Layer `i` to layer `i + 1`.
    pub forward: bool,
    /// Within one layer, excluding the diagonal.
    pub lateral: bool,
    /// Layer `i + 1` back to layer `i`.
    pub backward: bool,
    /// Every neuron onto itself.
    pub self_recurrent: bool,
    /// Layer `i` to layer `i + 2`.
    pub skip: bool,
    /// Outgoing connections per source, or all targets when `None`.
    pub fan_out: Option<usize>,
    /// Weight magnitude of every created synapse.
    pub weight: Weight,
    /// Synaptic delay in microseconds; must be at least one.
    pub delay_us: u64,
    /// Whether the created synapses may be modified by a learning rule.
    pub plastic: bool,
}

impl Default for ConnectionPlan {
    fn default() -> Self {
        Self {
            forward: true,
            lateral: false,
            backward: false,
            self_recurrent: false,
            skip: false,
            fan_out: None,
            weight: Weight::new(0.5).expect("0.5 is a valid magnitude"),
            delay_us: 1,
            plastic: true,
        }
    }
}

/// Deterministic description of a layered network.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredPlan {
    layers: Vec<LayerSpec>,
    connections: ConnectionPlan,
    layer_spacing: f32,
    neuron_spacing: f32,
    start_time: SimTime,
    first_neuron_id: u64,
    first_synapse_id: u64,
}

impl LayeredPlan {
    /// A plan with default geometry, start time and identities.
    pub fn new(layers: Vec<LayerSpec>, connections: ConnectionPlan) -> Self {
        Self {
            layers,
            connections,
            layer_spacing: 1.0,
            neuron_spacing: 1.0,
            start_time: SimTime::ZERO,
            first_neuron_id: 1,
            first_synapse_id: 1,
        }
    }

    /// Sets the distance between layers and between neurons inside a layer.
    #[must_use]
    pub fn with_geometry(mut self, layer_spacing: f32, neuron_spacing: f32) -> Self {
        self.layer_spacing = layer_spacing;
        self.neuron_spacing = neuron_spacing;
        self
    }

    /// Sets the timestamp every created neuron starts at.
    #[must_use]
    pub fn with_start_time(mut self, start_time: SimTime) -> Self {
        self.start_time = start_time;
        self
    }

    /// Sets the first neuron and synapse identity to hand out.
    #[must_use]
    pub fn with_first_ids(mut self, first_neuron_id: u64, first_synapse_id: u64) -> Self {
        self.first_neuron_id = first_neuron_id;
        self.first_synapse_id = first_synapse_id;
        self
    }

    /// The layer specifications in order.
    pub fn layers(&self) -> &[LayerSpec] {
        &self.layers
    }

    /// The connection specification.
    pub fn connections(&self) -> &ConnectionPlan {
        &self.connections
    }

    /// Builds the graph, handing out identities in layer order.
    pub fn build(&self) -> Result<LayeredNetwork, LayeredError> {
        if self.layers.is_empty() {
            return Err(LayeredError::EmptyPlan);
        }
        for (field, value) in [
            ("layer_spacing", self.layer_spacing),
            ("neuron_spacing", self.neuron_spacing),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(LayeredError::InvalidGeometry { field, value });
            }
        }

        let mut network = Network::new();
        let mut layers = Vec::with_capacity(self.layers.len());
        let mut next_neuron = self.first_neuron_id;
        let mut next_synapse = self.first_synapse_id;

        for (layer_index, spec) in self.layers.iter().enumerate() {
            if spec.width == 0 {
                return Err(LayeredError::ZeroWidth { layer: layer_index });
            }
            let mut ids = Vec::with_capacity(spec.width);
            for index in 0..spec.width {
                let id = NeuronId::new(next_neuron);
                next_neuron = next_neuron
                    .checked_add(1)
                    .ok_or(LayeredError::IdentityOverflow)?;
                let neuron = Neuron::new(
                    id,
                    Position3D::new(
                        layer_index as f32 * self.layer_spacing,
                        index as f32 * self.neuron_spacing,
                        0.0,
                    ),
                    spec.polarity,
                    spec.role,
                    spec.config,
                    self.start_time,
                )
                .map_err(|error| LayeredError::Neuron {
                    layer: layer_index,
                    error,
                })?;
                network
                    .add_neuron(neuron)
                    .map_err(|error| LayeredError::Network {
                        layer: layer_index,
                        error,
                    })?;
                ids.push(id);
            }
            layers.push(ids);
        }

        for layer_index in 0..layers.len() {
            if self.connections.self_recurrent {
                for &id in &layers[layer_index] {
                    self.connect(&mut network, id, id, &mut next_synapse, layer_index)?;
                }
            }
            if self.connections.lateral {
                let width = layers[layer_index].len();
                for (source_index, &source) in layers[layer_index].iter().enumerate() {
                    for target_index in
                        select_targets(source_index, width, self.connections.fan_out)
                    {
                        let target = layers[layer_index][target_index];
                        if target != source {
                            self.connect(
                                &mut network,
                                source,
                                target,
                                &mut next_synapse,
                                layer_index,
                            )?;
                        }
                    }
                }
            }
            for (offset, enabled) in [
                (1_usize, self.connections.forward),
                (2_usize, self.connections.skip),
            ] {
                if !enabled {
                    continue;
                }
                let Some(next) = layer_index
                    .checked_add(offset)
                    .and_then(|index| layers.get(index))
                else {
                    continue;
                };
                let width = next.len();
                for (source_index, &source) in layers[layer_index].iter().enumerate() {
                    for target_index in
                        select_targets(source_index, width, self.connections.fan_out)
                    {
                        self.connect(
                            &mut network,
                            source,
                            next[target_index],
                            &mut next_synapse,
                            layer_index,
                        )?;
                    }
                }
            }
            if self.connections.backward && layer_index > 0 {
                let previous = &layers[layer_index - 1];
                let width = previous.len();
                for (source_index, &source) in layers[layer_index].iter().enumerate() {
                    for target_index in
                        select_targets(source_index, width, self.connections.fan_out)
                    {
                        self.connect(
                            &mut network,
                            source,
                            previous[target_index],
                            &mut next_synapse,
                            layer_index,
                        )?;
                    }
                }
            }
        }

        Ok(LayeredNetwork { network, layers })
    }

    fn connect(
        &self,
        network: &mut Network,
        pre: NeuronId,
        post: NeuronId,
        next_synapse: &mut u64,
        layer: usize,
    ) -> Result<(), LayeredError> {
        let id = SynapseId::new(*next_synapse);
        *next_synapse = next_synapse
            .checked_add(1)
            .ok_or(LayeredError::IdentityOverflow)?;
        let synapse = Synapse::new(
            id,
            pre,
            post,
            self.connections.weight,
            self.connections.delay_us,
            self.connections.plastic,
        )
        .map_err(|error| LayeredError::Synapse { layer, error })?;
        network
            .add_synapse(synapse)
            .map_err(|error| LayeredError::Network { layer, error })
    }
}

/// A built layered graph together with its layer membership.
#[derive(Clone, Debug, PartialEq)]
pub struct LayeredNetwork {
    network: Network,
    layers: Vec<Vec<NeuronId>>,
}

impl LayeredNetwork {
    /// Number of layers.
    pub fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// Identities of one layer, in construction order.
    pub fn layer_neuron_ids(&self, layer: usize) -> Option<&[NeuronId]> {
        self.layers.get(layer).map(Vec::as_slice)
    }

    /// The authoritative graph.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The authoritative graph, for hosts that extend the topology.
    pub fn network_mut(&mut self) -> &mut Network {
        &mut self.network
    }

    /// Consumes the wrapper and returns the graph.
    pub fn into_network(self) -> Network {
        self.network
    }
}

/// Why a layered plan cannot be built.
#[derive(Clone, Debug, PartialEq)]
pub enum LayeredError {
    /// The plan declares no layer.
    EmptyPlan,
    /// A layer declares zero neurons.
    ZeroWidth {
        /// Index of the offending layer.
        layer: usize,
    },
    /// A spacing value is negative or not finite.
    InvalidGeometry {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// The identity space of neurons or synapses is exhausted.
    IdentityOverflow,
    /// A neuron rejected its parameters or geometry.
    Neuron {
        /// Layer being built.
        layer: usize,
        /// Rejecting error.
        error: NeuronError,
    },
    /// The graph rejected a neuron or synapse.
    Network {
        /// Layer being built.
        layer: usize,
        /// Rejecting error.
        error: NetworkError,
    },
    /// A synapse rejected its weight or delay.
    Synapse {
        /// Layer being built.
        layer: usize,
        /// Rejecting error.
        error: SynapseError,
    },
}

impl fmt::Display for LayeredError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyPlan => write!(formatter, "layered plan declares no layer"),
            Self::ZeroWidth { layer } => write!(formatter, "layer {layer} has zero neurons"),
            Self::InvalidGeometry { field, value } => {
                write!(
                    formatter,
                    "layered geometry {field} must be finite and non-negative, got {value}"
                )
            }
            Self::IdentityOverflow => write!(formatter, "layered identities exhausted u64"),
            Self::Neuron { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Network { layer, error } => write!(formatter, "layer {layer}: {error}"),
            Self::Synapse { layer, error } => write!(formatter, "layer {layer}: {error}"),
        }
    }
}

impl Error for LayeredError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Neuron { error, .. } => Some(error),
            Self::Network { error, .. } => Some(error),
            Self::Synapse { error, .. } => Some(error),
            _ => None,
        }
    }
}

/// Deterministic target selection for one source inside a layer of `width`.
///
/// `fan_out` bounds the outgoing degree of a source; `None` selects every
/// target. The stride keeps the selection spread over the layer, so the
/// incoming degree stays close to `fan_out` as well. Callers that add their own
/// connections on top of a plan can reuse it instead of copying the rule.
pub fn select_targets(source_index: usize, width: usize, fan_out: Option<usize>) -> Vec<usize> {
    let requested = fan_out.unwrap_or(width).min(width);
    if requested == 0 {
        return Vec::new();
    }
    let stride = (width / requested).max(1);
    let mut targets: Vec<usize> = (0..requested)
        .map(|step| (source_index + step * stride) % width)
        .collect();
    targets.sort_unstable();
    targets.dedup();
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layers(widths: &[usize]) -> Vec<LayerSpec> {
        widths
            .iter()
            .map(|&width| LayerSpec::new(width, NeuronConfig::default()))
            .collect()
    }

    #[test]
    fn forward_connections_are_complete_by_default() {
        let plan = LayeredPlan::new(layers(&[3, 2]), ConnectionPlan::default());
        let built = plan.build().expect("valid plan");

        assert_eq!(built.layer_count(), 2);
        assert_eq!(built.network().neuron_count(), 5);
        assert_eq!(built.network().synapse_count(), 6);
        assert_eq!(
            built.layer_neuron_ids(0),
            Some(&[NeuronId(1), NeuronId(2), NeuronId(3)][..])
        );
        assert_eq!(
            built.layer_neuron_ids(1),
            Some(&[NeuronId(4), NeuronId(5)][..])
        );
    }

    #[test]
    fn every_connection_kind_creates_ordinary_edges() {
        let connections = ConnectionPlan {
            forward: true,
            lateral: true,
            backward: true,
            self_recurrent: true,
            skip: true,
            ..ConnectionPlan::default()
        };
        let built = LayeredPlan::new(layers(&[2, 2, 2]), connections)
            .build()
            .expect("valid plan");
        let network = built.network();

        // forward 2·2·2 = 8, skip 2·2 = 4, backward 2·2·2 = 8,
        // lateral 2·(2−1)·3 = 6, self 2·3 = 6.
        assert_eq!(network.synapse_count(), 8 + 4 + 8 + 6 + 6);
        assert_eq!(
            network
                .synapses()
                .filter(|synapse| synapse.pre() == synapse.post())
                .count(),
            6
        );
    }

    #[test]
    fn fan_out_bounds_the_outgoing_degree() {
        let connections = ConnectionPlan {
            fan_out: Some(2),
            ..ConnectionPlan::default()
        };
        let built = LayeredPlan::new(layers(&[4, 4]), connections)
            .build()
            .expect("valid plan");

        assert_eq!(built.network().synapse_count(), 8);
        for id in built.layer_neuron_ids(0).expect("layer exists") {
            assert_eq!(built.network().outgoing_synapse_ids(*id).len(), 2);
        }
    }

    #[test]
    fn invalid_plans_are_rejected_before_any_identity_is_spent() {
        assert_eq!(
            LayeredPlan::new(Vec::new(), ConnectionPlan::default()).build(),
            Err(LayeredError::EmptyPlan)
        );
        assert_eq!(
            LayeredPlan::new(layers(&[2, 0]), ConnectionPlan::default()).build(),
            Err(LayeredError::ZeroWidth { layer: 1 })
        );
        assert!(matches!(
            LayeredPlan::new(layers(&[2]), ConnectionPlan::default())
                .with_geometry(f32::NAN, 1.0)
                .build(),
            Err(LayeredError::InvalidGeometry { .. })
        ));
        assert!(matches!(
            LayeredPlan::new(
                layers(&[2, 2]),
                ConnectionPlan {
                    delay_us: 0,
                    ..ConnectionPlan::default()
                }
            )
            .build(),
            Err(LayeredError::Synapse { .. })
        ));
    }

    #[test]
    fn target_selection_is_deterministic_and_distinct() {
        assert_eq!(select_targets(0, 4, None), vec![0, 1, 2, 3]);
        assert_eq!(select_targets(1, 4, Some(2)), vec![1, 3]);
        assert_eq!(select_targets(3, 4, Some(2)), vec![1, 3]);
        assert_eq!(select_targets(0, 4, Some(0)), Vec::<usize>::new());
    }
}
