//! Gradient-driven births at batch boundaries.

use std::{error::Error, fmt};

use crate::{
    config::NeuronConfig,
    core::{Neuron, NeuronId, Polarity, Synapse, SynapseId},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{IterativeExecution, StructuralPlan},
};

use super::Gradients;

/// Adds at most one relay per call alongside an existing directed pathway.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientGrowth {
    /// Minimum predicted decrease per unit increase in synapse magnitude.
    pub minimum_descent: f32,
    /// Absolute neuron count at which growth stops.
    pub max_neurons: usize,
    /// Initial magnitude of each connection to the new relay.
    pub initial_weight: Weight,
}

/// Why a gradient-driven birth could not be planned.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GrowthError {
    Configuration,
    Gradients,
    IdentityExhausted,
    InvalidGraph,
    InvalidBirth,
}

impl fmt::Display for GrowthError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Configuration => {
                "growth requires a finite nonnegative threshold and positive starting weight"
            }
            Self::Gradients => "growth requires finite gradients in current edge order",
            Self::IdentityExhausted => "no append-only identity is available for growth",
            Self::InvalidGraph => "growth path is missing from the graph",
            Self::InvalidBirth => "relay or its new connections failed validation",
        })
    }
}

impl Error for GrowthError {}

impl GradientGrowth {
    /// Selects the edge with the strongest negative weight gradient and
    /// proposes a parallel two-hop route. Self and gate-only edges are excluded.
    /// The original synapse remains intact. Ties use ascending synapse identity.
    ///
    /// The input must describe the graph used to compute the gradients. New
    /// identities are appended above both current identity maxima.
    pub fn plan(
        self,
        execution: &IterativeExecution,
        gradients: &Gradients,
        cell: NeuronConfig,
    ) -> Result<StructuralPlan, GrowthError> {
        self.plan_after(execution, gradients, cell, NeuronId(0), SynapseId(0))
    }

    /// Preserves historical identity maxima when previous batches pruned the
    /// highest identities from the live graph.
    pub fn plan_after(
        self,
        execution: &IterativeExecution,
        gradients: &Gradients,
        cell: NeuronConfig,
        last_neuron_id: NeuronId,
        last_synapse_id: SynapseId,
    ) -> Result<StructuralPlan, GrowthError> {
        self.plan_after_recording(
            execution,
            gradients,
            cell,
            last_neuron_id,
            last_synapse_id,
            0,
        )
    }

    /// Account for an external recording that did not advance the host lane.
    /// The timestamp follows the same logical step order as sequential replay.
    /// For independent examples count every recorded transition, excluding
    /// resets and the initial state. The live execution remains untouched.
    pub fn plan_after_recording(
        self,
        execution: &IterativeExecution,
        gradients: &Gradients,
        cell: NeuronConfig,
        last_neuron_id: NeuronId,
        last_synapse_id: SynapseId,
        recorded_steps: u64,
    ) -> Result<StructuralPlan, GrowthError> {
        if !self.minimum_descent.is_finite()
            || self.minimum_descent < 0.0
            || self.initial_weight.get() <= 0.0
        {
            return Err(GrowthError::Configuration);
        }
        let edges = execution.edges();
        if gradients.edges() != edges.len() || !gradients.is_finite() {
            return Err(GrowthError::Gradients);
        }
        let network = execution.network();
        if network.neuron_count() >= self.max_neurons {
            return Ok(StructuralPlan::default());
        }

        let mut candidate = None;
        let mut best = self.minimum_descent;
        for (index, &gradient) in gradients.edge_weights().iter().enumerate() {
            let descent = -gradient;
            if descent > best
                && edges.enabled()[index]
                && edges.channels()[index].carries_amplitude()
                && edges.sources()[index] != edges.targets()[index]
            {
                candidate = Some(edges.synapse_ids()[index]);
                best = descent;
            }
        }
        let Some(id) = candidate else {
            return Ok(StructuralPlan::default());
        };
        let original = network.synapse(id).ok_or(GrowthError::InvalidGraph)?;
        let from = network
            .neuron(original.pre())
            .ok_or(GrowthError::InvalidGraph)?;
        let to = network
            .neuron(original.post())
            .ok_or(GrowthError::InvalidGraph)?;
        let relay_id = edges
            .neuron_ids()
            .last()
            .copied()
            .unwrap_or(last_neuron_id)
            .max(last_neuron_id)
            .get()
            .checked_add(1)
            .map(NeuronId)
            .ok_or(GrowthError::IdentityExhausted)?;
        let first = edges
            .synapse_ids()
            .last()
            .copied()
            .unwrap_or(last_synapse_id)
            .max(last_synapse_id)
            .get()
            .checked_add(1)
            .ok_or(GrowthError::IdentityExhausted)?;
        let second = first.checked_add(1).ok_or(GrowthError::IdentityExhausted)?;
        let midpoint = |left, right| (f64::from(left) * 0.5 + f64::from(right) * 0.5) as f32;
        let a = from.position();
        let b = to.position();
        let birth = recorded_steps
            .checked_mul(execution.config().step_us)
            .and_then(|elapsed| execution.state().time().checked_add_us(elapsed))
            .ok_or(GrowthError::InvalidBirth)?;
        let relay = Neuron::new(
            relay_id,
            Position3D::new(midpoint(a.x, b.x), midpoint(a.y, b.y), midpoint(a.z, b.z)),
            Polarity::Excitatory,
            None,
            cell,
            birth,
        )
        .map_err(|_| GrowthError::InvalidBirth)?;

        let connect = |id, source, target| {
            Synapse::new(
                SynapseId(id),
                source,
                target,
                self.initial_weight,
                original.delay_us(),
                true,
            )
            .map_err(|_| GrowthError::InvalidBirth)
        };
        Ok(StructuralPlan {
            neurons: vec![relay],
            synapses: vec![
                connect(first, from.id(), relay_id)?,
                connect(second, relay_id, to.id())?,
            ],
            ..StructuralPlan::default()
        })
    }
}
