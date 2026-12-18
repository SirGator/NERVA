//! Parameter buffers and optimizers for iterative execution.
//!
//! Training never touches a connection's sign: weights are non-negative
//! magnitudes and the polarity of the source neuron stays authoritative, so an
//! update can only move a magnitude inside its bounds.

use std::{error::Error, fmt};

use crate::{
    core::{Network, SynapseError, SynapseId},
    primitives::{Weight, WeightError},
    runtime::iterative::{EdgeTable, RoutingConfig, RoutingError},
};

use super::gradients::{GradientError, Gradients};

/// Flat view of the trainable parameters of one iterative execution.
///
/// The first [`Self::edges`] values are weight magnitudes in edge order; the
/// last three are the routing scalars bias, gain and adaptive gain.
#[derive(Clone, Debug, PartialEq)]
pub struct ParameterBuffers {
    values: Vec<f32>,
    edges: usize,
}

impl ParameterBuffers {
    /// Reads the current parameters of a graph and its routing configuration.
    pub fn from_execution(
        network: &Network,
        edges: &EdgeTable,
        routing: &RoutingConfig,
    ) -> Result<Self, OptimizerError> {
        let mut values = Vec::with_capacity(edges.len() + 3);
        for id in edges.synapse_ids() {
            let synapse = network
                .synapse(*id)
                .ok_or(OptimizerError::UnknownSynapse(*id))?;
            values.push(synapse.weight().get());
        }
        values.extend_from_slice(&[routing.gate_bias, routing.gate_gain, routing.adaptive_gain]);
        Ok(Self {
            values,
            edges: edges.len(),
        })
    }

    /// Builds buffers from already captured values.
    ///
    /// `values` must hold `edges` weight magnitudes followed by the three
    /// routing scalars; callers that cannot guarantee the shape validate it
    /// before writing back.
    pub fn from_values(values: Vec<f32>, edges: usize) -> Self {
        Self { values, edges }
    }

    /// Number of edges, and therefore of weight parameters.
    pub fn edges(&self) -> usize {
        self.edges
    }

    /// Number of trainable values.
    pub fn len(&self) -> usize {
        self.values.len()
    }

    /// Whether there is nothing to train.
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Weight magnitudes in edge order.
    pub fn weights(&self) -> &[f32] {
        &self.values[..self.edges]
    }

    /// Mutable weight magnitudes in edge order.
    pub fn weights_mut(&mut self) -> &mut [f32] {
        &mut self.values[..self.edges]
    }

    /// Routing scalars: bias, gain, adaptive gain.
    pub fn scalars(&self) -> [f32; 3] {
        [
            self.values[self.edges],
            self.values[self.edges + 1],
            self.values[self.edges + 2],
        ]
    }

    /// All values in one contiguous buffer.
    pub fn values(&self) -> &[f32] {
        &self.values
    }

    /// Mutable values in one contiguous buffer.
    pub fn values_mut(&mut self) -> &mut [f32] {
        &mut self.values
    }

    /// Writes the parameters back into the graph and routing configuration.
    ///
    /// Weight candidates are clamped into `min..=max` before they are stored,
    /// so training can never produce a negative magnitude or flip a polarity.
    pub fn write_back(
        &self,
        network: &mut Network,
        edges: &EdgeTable,
        routing: &mut RoutingConfig,
        min: Weight,
        max: Weight,
    ) -> Result<(), OptimizerError> {
        if self.edges != edges.len() {
            return Err(OptimizerError::Shape {
                expected: edges.len(),
                found: self.edges,
            });
        }
        for (index, id) in edges.synapse_ids().iter().enumerate() {
            let candidate = self.values[index].clamp(min.get(), max.get());
            let proposed = Weight::new(candidate).map_err(OptimizerError::Weight)?;
            network
                .synapse_mut(*id)
                .ok_or(OptimizerError::UnknownSynapse(*id))?
                .set_weight_clamped(proposed, min, max)?;
        }

        let [bias, gain, adaptive] = self.scalars();
        for (field, value) in [
            ("gate_bias", bias),
            ("gate_gain", gain),
            ("adaptive_gain", adaptive),
        ] {
            if !value.is_finite() {
                return Err(OptimizerError::NonFiniteParameter { field, value });
            }
        }
        routing.gate_bias = bias;
        routing.gate_gain = gain;
        routing.adaptive_gain = adaptive;
        routing.validate()?;
        Ok(())
    }
}

/// One parameter update rule.
pub trait Optimizer {
    /// Applies `gradients` to `parameters` in place.
    fn step(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
    ) -> Result<(), OptimizerError>;
}

/// Plain stochastic gradient descent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sgd {
    /// Step size applied to every gradient entry.
    pub learning_rate: f32,
}

impl Sgd {
    /// Creates a validated optimizer.
    pub fn new(learning_rate: f32) -> Result<Self, OptimizerError> {
        validate_hyperparameter("learning_rate", learning_rate, true)?;
        Ok(Self { learning_rate })
    }
}

impl Optimizer for Sgd {
    fn step(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
    ) -> Result<(), OptimizerError> {
        check_shape(parameters, gradients)?;
        if !gradients.is_finite() {
            return Err(OptimizerError::Gradient(GradientError::NonFinite));
        }
        for (value, gradient) in parameters.values_mut().iter_mut().zip(gradient_values(gradients))
        {
            *value -= self.learning_rate * gradient;
        }
        Ok(())
    }
}

/// Adam with decoupled weight decay.
#[derive(Clone, Debug, PartialEq)]
pub struct AdamW {
    /// Step size.
    pub learning_rate: f32,
    /// First moment decay.
    pub beta1: f32,
    /// Second moment decay.
    pub beta2: f32,
    /// Numerical stability term.
    pub epsilon: f32,
    /// Decoupled weight decay.
    pub weight_decay: f32,
    steps: u64,
    first_moments: Vec<f32>,
    second_moments: Vec<f32>,
}

impl AdamW {
    /// Creates a validated optimizer with empty moment buffers.
    pub fn new(
        learning_rate: f32,
        beta1: f32,
        beta2: f32,
        epsilon: f32,
        weight_decay: f32,
    ) -> Result<Self, OptimizerError> {
        validate_hyperparameter("learning_rate", learning_rate, true)?;
        validate_hyperparameter("beta1", beta1, false)?;
        validate_hyperparameter("beta2", beta2, false)?;
        validate_hyperparameter("epsilon", epsilon, true)?;
        validate_hyperparameter("weight_decay", weight_decay, false)?;
        if !(0.0..1.0).contains(&beta1) || !(0.0..1.0).contains(&beta2) {
            return Err(OptimizerError::InvalidHyperparameter {
                field: "beta",
                value: beta1.max(beta2),
            });
        }
        Ok(Self {
            learning_rate,
            beta1,
            beta2,
            epsilon,
            weight_decay,
            steps: 0,
            first_moments: Vec::new(),
            second_moments: Vec::new(),
        })
    }

    /// Number of applied updates.
    pub fn steps(&self) -> u64 {
        self.steps
    }

    /// First moment buffer in parameter order.
    pub fn first_moments(&self) -> &[f32] {
        &self.first_moments
    }

    /// Second moment buffer in parameter order.
    pub fn second_moments(&self) -> &[f32] {
        &self.second_moments
    }

    /// Replaces the optimizer state, for example from a checkpoint.
    pub fn restore_state(
        &mut self,
        steps: u64,
        first_moments: Vec<f32>,
        second_moments: Vec<f32>,
    ) -> Result<(), OptimizerError> {
        if first_moments.len() != second_moments.len() {
            return Err(OptimizerError::Shape {
                expected: first_moments.len(),
                found: second_moments.len(),
            });
        }
        if first_moments.iter().any(|value| !value.is_finite())
            || second_moments.iter().any(|value| !value.is_finite())
        {
            return Err(OptimizerError::Gradient(GradientError::NonFinite));
        }
        self.steps = steps;
        self.first_moments = first_moments;
        self.second_moments = second_moments;
        Ok(())
    }
}

impl Optimizer for AdamW {
    fn step(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
    ) -> Result<(), OptimizerError> {
        check_shape(parameters, gradients)?;
        if !gradients.is_finite() {
            return Err(OptimizerError::Gradient(GradientError::NonFinite));
        }
        if self.first_moments.len() != parameters.len() {
            self.first_moments = vec![0.0; parameters.len()];
            self.second_moments = vec![0.0; parameters.len()];
        }
        self.steps += 1;
        let bias_correction = 1.0 - self.beta1.powi(self.steps as i32);
        let second_correction = 1.0 - self.beta2.powi(self.steps as i32);

        for (index, gradient) in gradient_values(gradients).enumerate() {
            let first = self.beta1 * self.first_moments[index] + (1.0 - self.beta1) * gradient;
            let second = self.beta2 * self.second_moments[index]
                + (1.0 - self.beta2) * gradient * gradient;
            self.first_moments[index] = first;
            self.second_moments[index] = second;

            let corrected_first = first / bias_correction;
            let corrected_second = second / second_correction;
            let value = parameters.values_mut()[index];
            parameters.values_mut()[index] = value
                - self.learning_rate
                    * (corrected_first / (corrected_second.sqrt() + self.epsilon)
                        + self.weight_decay * value);
        }
        Ok(())
    }
}

fn gradient_values(gradients: &Gradients) -> impl Iterator<Item = f32> + '_ {
    gradients
        .edge_weights()
        .iter()
        .copied()
        .chain(gradients.scalars())
}

fn check_shape(
    parameters: &ParameterBuffers,
    gradients: &Gradients,
) -> Result<(), OptimizerError> {
    if gradients.edges() != parameters.edges() {
        return Err(OptimizerError::Shape {
            expected: parameters.edges(),
            found: gradients.edges(),
        });
    }
    Ok(())
}

fn validate_hyperparameter(
    field: &'static str,
    value: f32,
    strictly_positive: bool,
) -> Result<(), OptimizerError> {
    if !value.is_finite() || (strictly_positive && value <= 0.0) || value < 0.0 {
        return Err(OptimizerError::InvalidHyperparameter { field, value });
    }
    Ok(())
}

/// Why a parameter update failed.
#[derive(Clone, Debug, PartialEq)]
pub enum OptimizerError {
    /// A gradient buffer was unusable.
    Gradient(GradientError),
    /// Parameters and gradients describe different shapes.
    Shape {
        /// Expected number of edges.
        expected: usize,
        /// Provided number of edges.
        found: usize,
    },
    /// A parameter value is NaN or infinite.
    NonFiniteParameter {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// A hyperparameter is outside its valid range.
    InvalidHyperparameter {
        /// Name of the offending field.
        field: &'static str,
        /// Rejected value.
        value: f32,
    },
    /// A weight candidate was rejected.
    Weight(WeightError),
    /// A synapse rejected the update.
    Synapse(SynapseError),
    /// An edge references a synapse that is absent from the graph.
    UnknownSynapse(SynapseId),
    /// The routing configuration became invalid.
    Routing(RoutingError),
}

impl fmt::Display for OptimizerError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Gradient(error) => write!(formatter, "{error}"),
            Self::Shape { expected, found } => write!(
                formatter,
                "parameter shape mismatch: expected {expected} edges, found {found}"
            ),
            Self::NonFiniteParameter { field, value } => {
                write!(formatter, "parameter {field} must be finite, got {value}")
            }
            Self::InvalidHyperparameter { field, value } => {
                write!(formatter, "invalid hyperparameter {field}: {value}")
            }
            Self::Weight(error) => write!(formatter, "{error}"),
            Self::Synapse(error) => write!(formatter, "{error}"),
            Self::UnknownSynapse(id) => write!(formatter, "unknown synapse {id}"),
            Self::Routing(error) => write!(formatter, "{error}"),
        }
    }
}

impl From<GradientError> for OptimizerError {
    fn from(error: GradientError) -> Self {
        Self::Gradient(error)
    }
}

impl From<WeightError> for OptimizerError {
    fn from(error: WeightError) -> Self {
        Self::Weight(error)
    }
}

impl From<SynapseError> for OptimizerError {
    fn from(error: SynapseError) -> Self {
        Self::Synapse(error)
    }
}

impl From<RoutingError> for OptimizerError {
    fn from(error: RoutingError) -> Self {
        Self::Routing(error)
    }
}

impl Error for OptimizerError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Gradient(error) => Some(error),
            Self::Weight(error) => Some(error),
            Self::Synapse(error) => Some(error),
            Self::Routing(error) => Some(error),
            _ => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        config::NeuronConfig,
        core::{Neuron, NeuronId, Polarity, SimTime, Synapse},
        math::Position3D,
        runtime::iterative::RoutingConfig,
    };

    fn graph() -> (Network, EdgeTable) {
        let mut network = Network::new();
        for id in 1..=2 {
            network
                .add_neuron(
                    Neuron::new(
                        NeuronId(id),
                        Position3D::ORIGIN,
                        Polarity::Excitatory,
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
        let edges =
            EdgeTable::from_network(&network, None, &Default::default()).expect("valid graph");
        (network, edges)
    }

    #[test]
    fn buffers_round_trip_parameters() {
        let (mut network, edges) = graph();
        let mut routing = RoutingConfig::soft(0.25, 2.0);
        let mut parameters =
            ParameterBuffers::from_execution(&network, &edges, &routing).expect("readable");

        assert_eq!(parameters.weights(), [0.5]);
        assert_eq!(parameters.scalars(), [0.25, 2.0, 0.0]);

        parameters.weights_mut()[0] = 0.75;
        parameters.values_mut()[1] = -1.0;
        parameters
            .write_back(
                &mut network,
                &edges,
                &mut routing,
                Weight::new(0.0).expect("valid"),
                Weight::new(1.0).expect("valid"),
            )
            .expect("writable");

        assert_eq!(network.synapse(SynapseId(1)).expect("exists").weight().get(), 0.75);
        assert_eq!(routing.gate_bias, -1.0);
        assert_eq!(routing.gate_gain, 2.0);
    }

    #[test]
    fn write_back_clamps_magnitudes_and_keeps_polarity() {
        let (mut network, edges) = graph();
        let mut routing = RoutingConfig::default();
        let mut parameters =
            ParameterBuffers::from_execution(&network, &edges, &routing).expect("readable");

        parameters.weights_mut()[0] = -3.0;
        parameters
            .write_back(
                &mut network,
                &edges,
                &mut routing,
                Weight::new(0.1).expect("valid"),
                Weight::new(1.0).expect("valid"),
            )
            .expect("writable");

        let synapse = network.synapse(SynapseId(1)).expect("exists");
        assert_eq!(synapse.weight().get(), 0.1);
        assert!(synapse.signed_amplitude(Polarity::Excitatory).get() > 0.0);
    }

    #[test]
    fn sgd_moves_parameters_against_the_gradient() {
        let (_, edges) = graph();
        let mut parameters = ParameterBuffers {
            values: vec![0.5, 0.0, 1.0, 0.0],
            edges: edges.len(),
        };
        let mut gradients = Gradients::zeros(edges.len());
        gradients.edge_weights_mut()[0] = 1.0;

        Sgd::new(0.1)
            .expect("valid rate")
            .step(&mut parameters, &gradients)
            .expect("matching shapes");

        assert!((parameters.weights()[0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn adamw_tracks_moments_and_step_count() {
        let (_, edges) = graph();
        let mut parameters = ParameterBuffers {
            values: vec![0.5, 0.0, 1.0, 0.0],
            edges: edges.len(),
        };
        let mut gradients = Gradients::zeros(edges.len());
        gradients.edge_weights_mut()[0] = 0.5;
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");

        optimizer
            .step(&mut parameters, &gradients)
            .expect("matching shapes");
        optimizer
            .step(&mut parameters, &gradients)
            .expect("matching shapes");

        assert_eq!(optimizer.steps(), 2);
        assert_eq!(optimizer.first_moments().len(), parameters.len());
        assert!(parameters.weights()[0] < 0.5);
    }

    #[test]
    fn invalid_updates_are_rejected() {
        let (_, edges) = graph();
        let mut parameters = ParameterBuffers {
            values: vec![0.5, 0.0, 1.0, 0.0],
            edges: edges.len(),
        };

        assert!(matches!(
            Sgd::new(0.0),
            Err(OptimizerError::InvalidHyperparameter { .. })
        ));
        assert!(matches!(
            Sgd::new(0.1)
                .expect("valid rate")
                .step(&mut parameters, &Gradients::zeros(3)),
            Err(OptimizerError::Shape { .. })
        ));

        let mut broken = Gradients::zeros(edges.len());
        broken.edge_weights_mut()[0] = f32::NAN;
        assert!(matches!(
            Sgd::new(0.1)
                .expect("valid rate")
                .step(&mut parameters, &broken),
            Err(OptimizerError::Gradient(GradientError::NonFinite))
        ));
    }
}
