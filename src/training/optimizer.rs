//! Parameter buffers and optimizers for iterative execution.
//!
//! Training never touches a connection's sign: weights are non-negative
//! magnitudes and the polarity of the source neuron stays authoritative, so an
//! update can only move a magnitude inside its bounds.

use std::{collections::BTreeMap, error::Error, fmt};

use crate::{
    core::{Network, SynapseError, SynapseId, continuous::ContinuousParams},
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
    synapse_ids: Vec<SynapseId>,
}

impl ParameterBuffers {
    /// Reads the current parameters of a graph and its routing configuration.
    pub fn from_execution(
        network: &Network,
        edges: &EdgeTable,
        routing: &RoutingConfig,
    ) -> Result<Self, OptimizerError> {
        let mut values = Vec::with_capacity(edges.len() + 3);
        let synapse_ids = edges.synapse_ids().to_vec();
        // Both views normally have the same stable-ID order. Keep the
        // indexed lookup for callers supplying a subset or a stale view.
        let mut ordered = network.synapses();
        for &id in &synapse_ids {
            let synapse = ordered.next().filter(|s| s.id() == id)
                .or_else(|| network.synapse(id))
                .ok_or(OptimizerError::UnknownSynapse(id))?;
            values.push(synapse.weight().get());
        }
        values.extend_from_slice(&[routing.gate_bias, routing.gate_gain, routing.adaptive_gain]);
        Ok(Self {
            values,
            edges: edges.len(),
            synapse_ids,
        })
    }

    /// Builds buffers from already captured values.
    ///
    /// `values` must hold `edges` weight magnitudes followed by the three
    /// routing scalars; callers that cannot guarantee the shape validate it
    /// before writing back.
    pub fn from_values(values: Vec<f32>, edges: usize) -> Self {
        Self {
            values,
            edges,
            synapse_ids: Vec::new(),
        }
    }

    /// Builds identified buffers from already captured values.
    ///
    /// `values` must hold one weight magnitude per synapse identity, followed
    /// by the three routing scalars. The identities are what lets an optimizer
    /// keep its state across a topology change.
    pub fn from_values_with_synapses(
        values: Vec<f32>,
        synapse_ids: Vec<SynapseId>,
    ) -> Result<Self, OptimizerError> {
        if values.len() != synapse_ids.len() + 3 {
            return Err(OptimizerError::ValueShape {
                expected: synapse_ids.len() + 3,
                found: values.len(),
            });
        }
        Ok(Self {
            values,
            edges: synapse_ids.len(),
            synapse_ids,
        })
    }

    /// Synapse identities of the edge part, in edge order.
    ///
    /// Empty for buffers built from bare values, which are therefore
    /// positional.
    pub fn synapse_ids(&self) -> &[SynapseId] {
        &self.synapse_ids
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
        self.write_back_impl(network, edges, routing, min, max, false)
    }

    /// Writes candidate weights only to enabled plastic synapses.
    pub fn write_back_plastic(
        &self,
        network: &mut Network,
        edges: &EdgeTable,
        routing: &mut RoutingConfig,
        min: Weight,
        max: Weight,
    ) -> Result<(), OptimizerError> {
        self.write_back_impl(network, edges, routing, min, max, true)
    }

    fn write_back_impl(
        &self,
        network: &mut Network,
        edges: &EdgeTable,
        routing: &mut RoutingConfig,
        min: Weight,
        max: Weight,
        plastic_only: bool,
    ) -> Result<(), OptimizerError> {
        if self.edges != edges.len() {
            return Err(OptimizerError::Shape {
                expected: edges.len(),
                found: self.edges,
            });
        }
        for (index, id) in edges.synapse_ids().iter().enumerate() {
            let synapse = network.synapse_mut(*id).ok_or(OptimizerError::UnknownSynapse(*id))?;
            if plastic_only
                && (!synapse.is_plastic() || !synapse.is_enabled() || !edges.channels()[index].carries_amplitude())
            {
                continue;
            }
            let candidate = self.values[index].clamp(min.get(), max.get());
            let proposed = Weight::new(candidate).map_err(OptimizerError::Weight)?;
            synapse.set_weight_clamped(proposed, min, max)?;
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

    pub(super) fn step_retention(self, value: f32, gradient: f32) -> Result<f32, OptimizerError> {
        self.step_projected("retention", value, gradient, 0.0, 1.0)
    }

    pub(super) fn step_projected(
        self,
        field: &'static str,
        value: f32,
        gradient: f32,
        minimum: f32,
        maximum: f32,
    ) -> Result<f32, OptimizerError> {
        validate_hyperparameter("learning_rate", self.learning_rate, true)?;
        if !gradient.is_finite() {
            return Err(GradientError::NonFinite.into());
        }
        Ok(self.checked_update(field, value, gradient)?.clamp(minimum, maximum))
    }

    fn checked_update(
        self,
        field: &'static str,
        value: f32,
        gradient: f32,
    ) -> Result<f32, OptimizerError> {
        let value = value - self.learning_rate * gradient;
        if value.is_finite() {
            Ok(value)
        } else {
            Err(OptimizerError::NonFiniteParameter { field, value })
        }
    }

    /// Updates the shared continuous-cell parameters from one gradient pair.
    pub fn step_continuous(
        self,
        params: ContinuousParams,
        memory_gradient: f32,
        bias_gradient: f32,
    ) -> Result<ContinuousParams, OptimizerError> {
        self.step_gated(params, memory_gradient, bias_gradient, [0.0; 3])
    }

    /// Updates the cell and its optional gate. Gate derivatives are ordered
    /// as recurrent coefficient, input coefficient and bias.
    pub fn step_gated(
        self,
        params: ContinuousParams,
        memory_gradient: f32,
        bias_gradient: f32,
        gate_gradient: [f32; 3],
    ) -> Result<ContinuousParams, OptimizerError> {
        self.step_multistate(
            params,
            memory_gradient,
            bias_gradient,
            gate_gradient,
            [0.0; 3],
        )
    }

    /// Updates both states' parameters and any gate coefficients.
    /// The slow derivatives are ordered as retention, input gain and coupling.
    pub fn step_multistate(
        self,
        params: ContinuousParams,
        memory_gradient: f32,
        bias_gradient: f32,
        gate_gradient: [f32; 3],
        slow_gradient: [f32; 3],
    ) -> Result<ContinuousParams, OptimizerError> {
        self.step_stochastic(
            params,
            memory_gradient,
            bias_gradient,
            gate_gradient,
            slow_gradient,
            0.0,
        )
    }

    /// Updates the cell, gate, slow state and nonnegative noise deviation.
    pub fn step_stochastic(
        self,
        mut params: ContinuousParams,
        memory_gradient: f32,
        bias_gradient: f32,
        gate_gradient: [f32; 3],
        slow_gradient: [f32; 3],
        noise_gradient: f32,
    ) -> Result<ContinuousParams, OptimizerError> {
        validate_hyperparameter("learning_rate", self.learning_rate, true)?;
        if !memory_gradient.is_finite()
            || !bias_gradient.is_finite()
            || !noise_gradient.is_finite()
            || !gate_gradient
                .iter()
                .chain(&slow_gradient)
                .all(|value| value.is_finite())
        {
            return Err(GradientError::NonFinite.into());
        }

        let update = |field, value, gradient| self.checked_update(field, value, gradient);
        params.memory = update("memory", params.memory, memory_gradient)?;
        params.bias = update("bias", params.bias, bias_gradient)?;
        if let Some(gate) = &mut params.gate {
            gate.recurrent = update("gate.recurrent", gate.recurrent, gate_gradient[0])?;
            gate.input = update("gate.input", gate.input, gate_gradient[1])?;
            gate.bias = update("gate.bias", gate.bias, gate_gradient[2])?;
        }
        if let Some(slow) = &mut params.slow {
            slow.retention = update("slow.retention", slow.retention, slow_gradient[0])?;
            slow.input_gain = update("slow.input_gain", slow.input_gain, slow_gradient[1])?;
            slow.coupling = update("slow.coupling", slow.coupling, slow_gradient[2])?;
        }
        if let Some(noise) = &mut params.noise {
            noise.deviation = update("noise.deviation", noise.deviation, noise_gradient)?.max(0.0);
        }
        Ok(params)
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
        for (value, gradient) in parameters
            .values_mut()
            .iter_mut()
            .zip(gradient_values(gradients))
        {
            *value -= self.learning_rate * gradient;
        }
        Ok(())
    }
}

/// Adam with decoupled weight decay.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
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
    updates: Vec<u64>,
    synapse_ids: Vec<SynapseId>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub(super) struct AdamMoments {
    pub(super) first: f32,
    pub(super) second: f32,
    /// Number of updates including the step being calculated.
    pub(super) count: u64,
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
            updates: Vec::new(),
            synapse_ids: Vec::new(),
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

    /// Updates applied to each parameter, in parameter order.
    pub fn parameter_updates(&self) -> &[u64] {
        &self.updates
    }

    /// Synapse identities the stored moments belong to, in edge order.
    ///
    /// Empty for buffers without identities, whose state is positional.
    pub fn moment_synapse_ids(&self) -> &[SynapseId] {
        &self.synapse_ids
    }

    /// Replaces the optimizer state, for example from a checkpoint.
    ///
    /// `synapse_ids` identifies the edge part of the stored moments and may be
    /// empty for positional state. An empty `parameter_updates` means every
    /// parameter has seen `steps` updates, which is what snapshots written
    /// before per-parameter counts existed describe.
    pub fn restore_state(
        &mut self,
        steps: u64,
        first_moments: Vec<f32>,
        second_moments: Vec<f32>,
        parameter_updates: Vec<u64>,
        synapse_ids: Vec<SynapseId>,
    ) -> Result<(), OptimizerError> {
        if first_moments.len() != second_moments.len() {
            return Err(OptimizerError::Shape {
                expected: first_moments.len(),
                found: second_moments.len(),
            });
        }
        if !parameter_updates.is_empty() && parameter_updates.len() != first_moments.len() {
            return Err(OptimizerError::Shape {
                expected: first_moments.len(),
                found: parameter_updates.len(),
            });
        }
        // Empty moments describe no state at all, whatever identities came with them.
        if !synapse_ids.is_empty()
            && !first_moments.is_empty()
            && synapse_ids.len() + 3 != first_moments.len()
        {
            return Err(OptimizerError::Shape {
                expected: synapse_ids.len() + 3,
                found: first_moments.len(),
            });
        }
        if first_moments.iter().any(|value| !value.is_finite())
            || second_moments.iter().any(|value| !value.is_finite())
        {
            return Err(OptimizerError::Gradient(GradientError::NonFinite));
        }
        if second_moments.iter().any(|value| *value < 0.0) {
            return Err(OptimizerError::InvalidHyperparameter {
                field: "second_moment",
                value: second_moments.iter().copied().fold(0.0, f32::min),
            });
        }
        self.steps = steps;
        self.first_moments = first_moments;
        self.second_moments = second_moments;
        self.updates = if parameter_updates.is_empty() {
            vec![steps; self.first_moments.len()]
        } else {
            parameter_updates
        };
        self.synapse_ids = if self.first_moments.is_empty() {
            Vec::new()
        } else {
            synapse_ids
        };
        Ok(())
    }

    /// Aligns the stored state with the parameters of the current step.
    ///
    /// Moments and update counts follow the synapse identities of the edge
    /// part: a synapse that survives a topology change keeps both at its new
    /// position, a new synapse starts at zero, and a removed synapse is
    /// dropped. Positional buffers reset when their length changes, because
    /// nothing ties an old slot to a new parameter.
    pub fn align(&mut self, parameters: &ParameterBuffers) {
        let ids = parameters.synapse_ids();
        let total = parameters.len();
        if self.first_moments.len() == total && self.synapse_ids == ids {
            return;
        }

        let mut first = vec![0.0_f32; total];
        let mut second = vec![0.0_f32; total];
        let mut updates = vec![0_u64; total];
        let stored_total = self.first_moments.len();
        let stored_counts = self.updates.len() == stored_total;

        if !ids.is_empty()
            && !self.synapse_ids.is_empty()
            && stored_total == self.synapse_ids.len() + 3
        {
            let stored: BTreeMap<SynapseId, usize> = self
                .synapse_ids
                .iter()
                .enumerate()
                .map(|(index, id)| (*id, index))
                .collect();
            for (index, id) in ids.iter().enumerate() {
                if let Some(previous) = stored.get(id) {
                    first[index] = self.first_moments[*previous];
                    second[index] = self.second_moments[*previous];
                    if stored_counts {
                        updates[index] = self.updates[*previous];
                    }
                }
            }
        }

        // The three routing scalars keep their slots across a topology change.
        if !ids.is_empty() && stored_total >= 3 && total >= 3 {
            let from = stored_total - 3;
            let to = total - 3;
            first[to..].copy_from_slice(&self.first_moments[from..]);
            second[to..].copy_from_slice(&self.second_moments[from..]);
            if stored_counts {
                updates[to..].copy_from_slice(&self.updates[from..]);
            }
        }

        self.first_moments = first;
        self.second_moments = second;
        self.updates = updates;
        self.synapse_ids = ids.to_vec();
    }
}

impl Optimizer for AdamW {
    fn step(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
    ) -> Result<(), OptimizerError> {
        self.step_with_mask(parameters, gradients, None)
    }
}

impl AdamW {
    /// Applies AdamW while preserving masked weights and their optimizer history.
    /// The mask is indexed by the edge order of the parameter buffer.
    pub fn step_masked(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
        plastic: &[bool],
    ) -> Result<(), OptimizerError> {
        if plastic.len() != parameters.edges() {
            return Err(OptimizerError::Shape {
                expected: parameters.edges(),
                found: plastic.len(),
            });
        }
        self.step_with_mask(parameters, gradients, Some(plastic))
    }

    fn step_with_mask(
        &mut self,
        parameters: &mut ParameterBuffers,
        gradients: &Gradients,
        plastic: Option<&[bool]>,
    ) -> Result<(), OptimizerError> {
        check_shape(parameters, gradients)?;
        if !gradients.is_finite() {
            return Err(OptimizerError::Gradient(GradientError::NonFinite));
        }
        self.align(parameters);
        self.steps += 1;

        for (index, gradient) in gradient_values(gradients).enumerate() {
            if plastic.and_then(|mask| mask.get(index)) == Some(&false) {
                continue;
            }
            // A parameter that joined later corrects against its own update
            // count, not against the global step count.
            let count = self.updates[index] + 1;
            self.updates[index] = count;
            let (value, moments) = self.scalar_update(
                parameters.values()[index],
                gradient,
                AdamMoments {
                    first: self.first_moments[index],
                    second: self.second_moments[index],
                    count,
                },
            );
            self.first_moments[index] = moments.first;
            self.second_moments[index] = moments.second;
            parameters.values_mut()[index] = value;
        }
        Ok(())
    }

    pub(super) fn scalar_update(
        &self,
        value: f32,
        gradient: f32,
        mut moments: AdamMoments,
    ) -> (f32, AdamMoments) {
        let exponent = i32::try_from(moments.count).unwrap_or(i32::MAX);
        let bias_correction = 1.0 - self.beta1.powi(exponent);
        let second_correction = 1.0 - self.beta2.powi(exponent);
        moments.first = self.beta1 * moments.first + (1.0 - self.beta1) * gradient;
        moments.second = self.beta2 * moments.second + (1.0 - self.beta2) * gradient * gradient;
        let corrected_first = moments.first / bias_correction;
        let corrected_second = moments.second / second_correction;
        let next = value
            - self.learning_rate
                * (corrected_first / (corrected_second.sqrt() + self.epsilon)
                    + self.weight_decay * value);
        (next, moments)
    }
}

fn gradient_values(gradients: &Gradients) -> impl Iterator<Item = f32> + '_ {
    gradients
        .edge_weights()
        .iter()
        .copied()
        .chain(gradients.scalars())
}

fn check_shape(parameters: &ParameterBuffers, gradients: &Gradients) -> Result<(), OptimizerError> {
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
    /// A buffer was built from values that do not match its identities.
    ValueShape {
        /// Expected number of values.
        expected: usize,
        /// Provided number of values.
        found: usize,
    },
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
            Self::ValueShape { expected, found } => write!(
                formatter,
                "parameter value shape mismatch: expected {expected} values, found {found}"
            ),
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

        assert_eq!(
            network
                .synapse(SynapseId(1))
                .expect("exists")
                .weight()
                .get(),
            0.75
        );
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
        let mut parameters = ParameterBuffers::from_values(vec![0.5, 0.0, 1.0, 0.0], edges.len());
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
        let mut parameters = ParameterBuffers::from_values(vec![0.5, 0.0, 1.0, 0.0], edges.len());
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
        let mut parameters = ParameterBuffers::from_values(vec![0.5, 0.0, 1.0, 0.0], edges.len());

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

    fn identified(ids: &[u64]) -> ParameterBuffers {
        ParameterBuffers::from_values_with_synapses(
            vec![0.5; ids.len() + 3],
            ids.iter().map(|id| SynapseId(*id)).collect(),
        )
        .expect("values match identities")
    }

    #[test]
    fn moments_follow_synapses_across_a_topology_change() {
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
        let mut gradients = Gradients::zeros(2);
        gradients.edge_weights_mut().copy_from_slice(&[1.0, 1.0]);

        let mut before = identified(&[1, 2]);
        optimizer
            .step(&mut before, &gradients)
            .expect("matching shapes");
        optimizer
            .step(&mut before, &gradients)
            .expect("matching shapes");

        // Synapse 1 is pruned, synapse 3 is formed, and the edge order changes.
        let mut after = identified(&[3, 2]);
        optimizer
            .step(&mut after, &gradients)
            .expect("matching shapes");

        assert_eq!(optimizer.parameter_updates()[..2], [1, 3]);
        assert_eq!(optimizer.parameter_updates()[2..], [3, 3, 3]);
        assert!(
            (optimizer.first_moments()[0] - 0.1).abs() < 1e-6,
            "a new synapse starts from zero: {:?}",
            optimizer.first_moments()
        );
        assert!(
            optimizer.first_moments()[1] > optimizer.first_moments()[0],
            "the surviving synapse keeps its accumulated moment: {:?}",
            optimizer.first_moments()
        );
        assert_eq!(optimizer.moment_synapse_ids(), [SynapseId(3), SynapseId(2)]);
        assert_eq!(optimizer.steps(), 3);
    }

    #[test]
    fn a_removed_synapse_drops_its_state() {
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
        let mut gradients = Gradients::zeros(2);
        gradients.edge_weights_mut().copy_from_slice(&[1.0, 1.0]);

        let mut before = identified(&[1, 2]);
        optimizer
            .step(&mut before, &gradients)
            .expect("matching shapes");

        let mut after = identified(&[2]);
        let mut smaller = Gradients::zeros(1);
        smaller.edge_weights_mut()[0] = 1.0;
        optimizer
            .step(&mut after, &smaller)
            .expect("matching shapes");

        assert_eq!(optimizer.first_moments().len(), after.len());
        assert_eq!(optimizer.parameter_updates()[0], 2);
        assert_eq!(optimizer.moment_synapse_ids(), [SynapseId(2)]);
    }

    #[test]
    fn the_routing_scalars_keep_their_state_across_a_topology_change() {
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
        let mut gradients = Gradients::zeros(1);
        gradients.scalars_mut()[0] = 1.0;

        let mut before = identified(&[1]);
        optimizer
            .step(&mut before, &gradients)
            .expect("matching shapes");

        let mut after = identified(&[1, 2]);
        let mut wider = Gradients::zeros(2);
        wider.scalars_mut()[0] = 1.0;
        optimizer.step(&mut after, &wider).expect("matching shapes");

        assert_eq!(optimizer.parameter_updates()[2], 2);
        assert!(optimizer.first_moments()[2] > 0.0);
    }

    #[test]
    fn positional_buffers_reset_when_their_shape_changes() {
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");
        let mut gradients = Gradients::zeros(1);
        gradients.edge_weights_mut()[0] = 1.0;

        let mut before = ParameterBuffers::from_values(vec![0.5, 0.0, 1.0, 0.0], 1);
        optimizer
            .step(&mut before, &gradients)
            .expect("matching shapes");
        assert!(optimizer.first_moments()[0] > 0.0);

        let mut after = ParameterBuffers::from_values(vec![0.5, 0.5, 0.0, 1.0, 0.0], 2);
        let mut wider = Gradients::zeros(2);
        wider.edge_weights_mut().copy_from_slice(&[1.0, 1.0]);
        optimizer.step(&mut after, &wider).expect("matching shapes");

        assert_eq!(optimizer.parameter_updates(), [1, 1, 1, 1, 1]);
    }

    #[test]
    fn identified_buffers_reject_mismatched_values() {
        assert!(matches!(
            ParameterBuffers::from_values_with_synapses(vec![0.5, 0.0, 1.0], vec![SynapseId(1)]),
            Err(OptimizerError::ValueShape {
                expected: 4,
                found: 3
            })
        ));
    }

    #[test]
    fn restore_state_validates_its_shapes() {
        let mut optimizer = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.0).expect("valid optimizer");

        assert!(matches!(
            optimizer.restore_state(1, vec![0.0; 4], vec![0.0; 3], Vec::new(), Vec::new()),
            Err(OptimizerError::Shape { .. })
        ));
        assert!(matches!(
            optimizer.restore_state(1, vec![0.0; 4], vec![0.0; 4], vec![1, 1], Vec::new(),),
            Err(OptimizerError::Shape { .. })
        ));
        assert!(matches!(
            optimizer.restore_state(
                1,
                vec![0.0; 4],
                vec![0.0; 4],
                Vec::new(),
                vec![SynapseId(1), SynapseId(2)],
            ),
            Err(OptimizerError::Shape { .. })
        ));

        optimizer
            .restore_state(2, vec![0.5; 4], vec![0.25; 4], Vec::new(), Vec::new())
            .expect("consistent state");
        assert_eq!(optimizer.parameter_updates(), [2, 2, 2, 2]);

        // A snapshot without moments carries no state, identities or not.
        optimizer
            .restore_state(0, Vec::new(), Vec::new(), Vec::new(), vec![SynapseId(1)])
            .expect("empty state");
        assert!(optimizer.first_moments().is_empty());
        assert!(optimizer.moment_synapse_ids().is_empty());
    }
}

#[cfg(test)]
mod masked_step_tests {
    use super::*;

    #[test]
    fn masked_adamw_keeps_values_moments_and_update_counts() {
        let mut parameters = ParameterBuffers::from_values(vec![0.4, 0.6, 0.0, 0.0, 0.0], 2);
        let mut gradients = Gradients::zeros(2);
        gradients.edge_weights_mut().fill(0.5);
        let mut adam = AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.1).unwrap();
        adam.step(&mut parameters, &gradients).unwrap();
        let fixed = parameters.weights()[0];
        let first = adam.first_moments()[0];
        let second = adam.second_moments()[0];
        adam.step_masked(&mut parameters, &gradients, &[false, true]).unwrap();
        assert_eq!(parameters.weights()[0], fixed);
        assert_eq!(adam.first_moments()[0], first);
        assert_eq!(adam.second_moments()[0], second);
        assert_eq!(adam.parameter_updates()[..2], [1, 2]);
        assert!(parameters.weights()[1] < 0.6);
    }
}
