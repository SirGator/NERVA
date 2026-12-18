//! Reference backward kernel over a recorded tape.
//!
//! The framework keeps one neuron implementation, so it cannot differentiate
//! the cell here. This kernel fills the gap in a documented way: it
//! differentiates exactly what the framework itself adds — edge aggregation and
//! gate routing — and transports the loss seed through the neuron cell
//! unchanged (straight-through). A model that needs the true gradient through
//! the cell supplies its own [`BackwardKernel`] with the cell Jacobian and
//! reuses the same tape.
//!
//! With `seed[t]` as `dL/d(input row t)` of one step, the kernel accumulates
//! over every recorded step:
//!
//! ```text
//! dL/d(weight_e)  += seed[target_e] * gate_e * out_before[source_e] * sensitivity_e
//! dL/d(scalar)    += seed[target_e] * amplitude_e * out_before[source_e] * d(gate_e)/d(scalar)
//! ```
//!
//! `sensitivity_e` is the derivative of the signed base amplitude with respect
//! to the weight magnitude, and `d(gate_e)/d(scalar)` is the logistic slope of
//! the unmodulated gate times the gate-channel control of the target row.
//!
//! Two documented approximations keep the reference small:
//!
//! - The cell Jacobian is the identity, so the seed of every step is the seed of
//!   the last step. Gradients of earlier steps are therefore weighted as if the
//!   cell passed its input through unchanged.
//! - A recorded gate of zero contributes nothing. The sparsity threshold acts as
//!   a hard cut-off, not as a straight-through gate.

use crate::runtime::iterative::{logistic, EdgeTable, RoutingConfig, RoutingError, RoutingMode};

use super::gradients::{GradientError, Gradients};
use super::unrolling::{BackwardKernel, OutputGradient, Tape, UnrolledStep};

/// Reference kernel: exact in aggregation and routing, straight-through in the cell.
#[derive(Clone, Debug, PartialEq)]
pub struct StraightThroughBackward {
    edges: EdgeTable,
    routing: RoutingConfig,
}

impl StraightThroughBackward {
    /// Captures the edge table and routing configuration of one execution.
    ///
    /// The kernel must see the routing values the forward pass used, because it
    /// recomputes the unmodulated gate slope from them. Recorded gates stay
    /// authoritative for which connections contributed at all.
    pub fn new(edges: &EdgeTable, routing: &RoutingConfig) -> Result<Self, RoutingError> {
        routing.validate()?;
        Ok(Self {
            edges: edges.clone(),
            routing: *routing,
        })
    }

    /// The edge table the kernel differentiates.
    pub fn edges(&self) -> &EdgeTable {
        &self.edges
    }

    /// The routing configuration the kernel differentiates.
    pub fn routing(&self) -> &RoutingConfig {
        &self.routing
    }

    /// Derivative of the unmodulated gate with respect to the gate score.
    fn score_slope(&self, source_output: f32, target_output: f32) -> f32 {
        match self.routing.mode {
            RoutingMode::Static => 0.0,
            RoutingMode::Soft | RoutingMode::Sparse => {
                let raw = logistic(self.routing.gate_bias + self.routing.gate_gain * source_output);
                raw * (1.0 - raw)
            }
            RoutingMode::Adaptive => {
                let raw = logistic(
                    self.routing.gate_bias
                        + self.routing.gate_gain * source_output
                        + self.routing.adaptive_gain * target_output,
                );
                raw * (1.0 - raw)
            }
        }
    }

    fn check_step(&self, step: &UnrolledStep) -> Result<(), GradientError> {
        let rows = self.edges.rows();
        for found in [step.outputs_before.len(), step.outputs_after.len()] {
            if found != rows {
                return Err(GradientError::RowMismatch {
                    expected: rows,
                    found,
                });
            }
        }
        let edges = self.edges.len();
        for found in [step.gates.len(), step.delivered.len()] {
            if found != edges {
                return Err(GradientError::LengthMismatch {
                    expected: edges,
                    found,
                });
            }
        }
        Ok(())
    }
}

impl BackwardKernel for StraightThroughBackward {
    fn backward(&self, tape: &Tape, seed: &OutputGradient) -> Result<Gradients, GradientError> {
        let rows = self.edges.rows();
        if seed.rows.len() != rows {
            return Err(GradientError::RowMismatch {
                expected: rows,
                found: seed.rows.len(),
            });
        }

        let channels = self.edges.channels();
        let sources = self.edges.sources();
        let targets = self.edges.targets();
        let amplitudes = self.edges.amplitudes();
        let sensitivities = self.edges.weight_sensitivities();

        let mut gradients = Gradients::zeros(self.edges.len());
        let mut scalars = [0.0_f32; 3];
        for step in tape.steps() {
            self.check_step(step)?;
            let controls = self.edges.gate_controls(&step.outputs_before);

            for (edge, (((channel, gate), (source, target)), (amplitude, sensitivity))) in channels
                .iter()
                .zip(&step.gates)
                .zip(sources.iter().zip(targets))
                .zip(amplitudes.iter().zip(sensitivities))
                .enumerate()
            {
                if !channel.carries_amplitude() || *gate <= 0.0 {
                    continue;
                }
                let source_output = step.outputs_before[*source as usize];
                let target_output = step.outputs_before[*target as usize];
                let row_seed = seed.rows[*target as usize];

                gradients.edge_weights_mut()[edge] += row_seed * gate * source_output * sensitivity;

                let slope = self.score_slope(source_output, target_output) * controls[*target as usize];
                if slope == 0.0 {
                    continue;
                }
                let shared = row_seed * amplitude * source_output * slope;
                scalars[0] += shared;
                scalars[1] += shared * source_output;
                if self.routing.mode == RoutingMode::Adaptive {
                    scalars[2] += shared * target_output;
                }
            }
        }

        for (target, value) in gradients.scalars_mut().iter_mut().zip(scalars) {
            *target += value;
        }
        if !gradients.is_finite() {
            return Err(GradientError::NonFinite);
        }
        Ok(gradients)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;
    use crate::{
        config::NeuronConfig,
        core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
        math::Position3D,
        primitives::Weight,
        runtime::iterative::SignalChannel,
    };

    fn neuron(id: u64) -> Neuron {
        Neuron::new(
            NeuronId(id),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )
        .expect("valid neuron")
    }

    fn synapse(id: u64, pre: u64, post: u64) -> Synapse {
        Synapse::new(
            SynapseId(id),
            NeuronId(pre),
            NeuronId(post),
            Weight::new(0.5).expect("valid magnitude"),
            1,
            true,
        )
        .expect("valid synapse")
    }

    /// Two rows and one amplitude-carrying edge `1 -> 2`.
    fn edges() -> EdgeTable {
        let mut network = Network::new();
        for id in 1..=2 {
            network.add_neuron(neuron(id)).expect("unique identity");
        }
        network
            .add_synapse(synapse(1, 1, 2))
            .expect("endpoints exist");
        EdgeTable::from_network(&network, None, &BTreeMap::new()).expect("valid graph")
    }

    /// Three rows, one amplitude edge `1 -> 2` and one gate edge `3 -> 2`.
    fn gated_edges() -> EdgeTable {
        let mut network = Network::new();
        for id in 1..=3 {
            network.add_neuron(neuron(id)).expect("unique identity");
        }
        network
            .add_synapse(synapse(1, 1, 2))
            .expect("endpoints exist");
        network
            .add_synapse(synapse(2, 3, 2))
            .expect("endpoints exist");
        let channels = BTreeMap::from([(SynapseId(2), SignalChannel::Gate)]);
        EdgeTable::from_network(&network, None, &channels).expect("valid channels")
    }

    fn step(outputs_before: Vec<f32>, gates: Vec<f32>) -> UnrolledStep {
        UnrolledStep {
            step: 1,
            time: SimTime::from_micros(1_000),
            outputs_after: vec![0.0; outputs_before.len()],
            delivered: vec![0.0; gates.len()],
            outputs_before,
            gates,
        }
    }

    fn tape(steps: Vec<UnrolledStep>) -> Tape {
        let mut tape = Tape::new();
        for recorded in steps {
            tape.push(recorded);
        }
        tape
    }

    fn kernel(table: &EdgeTable, routing: RoutingConfig) -> StraightThroughBackward {
        StraightThroughBackward::new(table, &routing).expect("valid routing")
    }

    #[test]
    fn weight_gradient_matches_the_recorded_step() {
        let table = edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let outputs_before = vec![2.0, 0.0];
        let gates = table.gates(&routing, &outputs_before);
        let recorded = tape(vec![step(outputs_before.clone(), gates.clone())]);

        let gradients = kernel(&table, routing)
            .backward(&recorded, &OutputGradient::new(vec![1.0, 3.0]))
            .expect("matching shapes");

        let slope = gates[0] * (1.0 - gates[0]);
        let shared = 3.0 * 0.5 * 2.0 * slope;
        assert!((gradients.edge_weights()[0] - 3.0 * gates[0] * 2.0).abs() < 1e-5);
        assert!((gradients.scalars()[0] - shared).abs() < 1e-5);
        assert!((gradients.scalars()[1] - shared * 2.0).abs() < 1e-5);
        assert_eq!(gradients.scalars()[2], 0.0);
    }

    #[test]
    fn recorded_gates_decide_which_edges_train() {
        let table = edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let outputs_before = vec![2.0, 0.0];
        let recorded = tape(vec![step(outputs_before, vec![0.25])]);

        let gradients = kernel(&table, routing)
            .backward(&recorded, &OutputGradient::new(vec![1.0, 3.0]))
            .expect("matching shapes");

        assert!(
            (gradients.edge_weights()[0] - 3.0 * 0.25 * 2.0).abs() < 1e-6,
            "the recorded gate is authoritative, not a recomputed one"
        );
    }

    #[test]
    fn zero_gates_and_gate_channels_contribute_nothing() {
        let table = gated_edges();
        let routing = RoutingConfig::sparse(0.0, 1.0, 0.75);
        let outputs_before = vec![0.0, 0.0, 0.0];
        let gates = table.gates(&routing, &outputs_before);
        assert_eq!(gates[0], 0.0, "the amplitude edge is below the threshold");

        let gradients = kernel(&table, routing)
            .backward(&tape(vec![step(outputs_before, gates)]), &OutputGradient::ones(3))
            .expect("matching shapes");

        assert_eq!(gradients.edge_weights(), [0.0, 0.0]);
        assert_eq!(gradients.scalars(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn static_routing_trains_weights_only() {
        let table = edges();
        let routing = RoutingConfig::default();
        let outputs_before = vec![2.0, 0.0];
        let gates = table.gates(&routing, &outputs_before);

        let gradients = kernel(&table, routing)
            .backward(
                &tape(vec![step(outputs_before, gates)]),
                &OutputGradient::new(vec![1.0, 3.0]),
            )
            .expect("matching shapes");

        assert!((gradients.edge_weights()[0] - 6.0).abs() < 1e-6);
        assert_eq!(gradients.scalars(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn adaptive_gain_is_only_trained_in_adaptive_mode() {
        let table = edges();
        let routing = RoutingConfig::adaptive(0.0, 1.0, 0.5);
        let outputs_before = vec![2.0, -1.0];
        let gates = table.gates(&routing, &outputs_before);

        let gradients = kernel(&table, routing)
            .backward(
                &tape(vec![step(outputs_before, gates.clone())]),
                &OutputGradient::new(vec![1.0, 3.0]),
            )
            .expect("matching shapes");

        let slope = gates[0] * (1.0 - gates[0]);
        let shared = 3.0 * 0.5 * 2.0 * slope;
        assert!((gradients.scalars()[0] - shared).abs() < 1e-5);
        assert!((gradients.scalars()[1] - shared * 2.0).abs() < 1e-5);
        assert!((gradients.scalars()[2] + shared).abs() < 1e-5);
    }

    #[test]
    fn gate_channel_control_scales_the_routing_gradient() {
        let table = gated_edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let outputs_before = vec![1.5, 0.0, 2.0];
        let gates = table.gates(&routing, &outputs_before);
        let controls = table.gate_controls(&outputs_before);

        let gradients = kernel(&table, routing)
            .backward(
                &tape(vec![step(outputs_before, gates)]),
                &OutputGradient::new(vec![0.0, 4.0, 0.0]),
            )
            .expect("matching shapes");

        let raw = logistic(1.5);
        let expected = 4.0 * 0.5 * 1.5 * raw * (1.0 - raw) * controls[1];
        assert!((gradients.scalars()[0] - expected).abs() < 1e-5);
        assert_eq!(
            gradients.edge_weights()[1],
            0.0,
            "a gate channel carries no amplitude and trains no weight"
        );
    }

    #[test]
    fn gradients_accumulate_over_every_recorded_step() {
        let table = edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let outputs_before = vec![2.0, 0.0];
        let gates = table.gates(&routing, &outputs_before);
        let seed = OutputGradient::new(vec![1.0, 3.0]);

        let single = kernel(&table, routing)
            .backward(&tape(vec![step(outputs_before.clone(), gates.clone())]), &seed)
            .expect("matching shapes");
        let double = kernel(&table, routing)
            .backward(
                &tape(vec![
                    step(outputs_before.clone(), gates.clone()),
                    step(outputs_before, gates),
                ]),
                &seed,
            )
            .expect("matching shapes");

        assert!((double.edge_weights()[0] - 2.0 * single.edge_weights()[0]).abs() < 1e-5);
        assert!((double.scalars()[0] - 2.0 * single.scalars()[0]).abs() < 1e-5);
    }

    #[test]
    fn mismatched_shapes_are_rejected() {
        let table = edges();
        let kernel = kernel(&table, RoutingConfig::soft(0.0, 1.0));
        let recorded = tape(vec![step(vec![1.0, 0.0], vec![1.0])]);

        assert_eq!(
            kernel.backward(&recorded, &OutputGradient::ones(3)),
            Err(GradientError::RowMismatch {
                expected: 2,
                found: 3
            })
        );

        let broken = tape(vec![step(vec![1.0, 0.0], vec![1.0, 1.0])]);
        assert_eq!(
            kernel.backward(&broken, &OutputGradient::ones(2)),
            Err(GradientError::LengthMismatch {
                expected: 1,
                found: 2
            })
        );
    }

    #[test]
    fn non_finite_seeds_are_rejected() {
        let table = edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let outputs_before = vec![2.0, 0.0];
        let gates = table.gates(&routing, &outputs_before);

        assert_eq!(
            kernel(&table, routing).backward(
                &tape(vec![step(outputs_before, gates)]),
                &OutputGradient::new(vec![0.0, f32::NAN])
            ),
            Err(GradientError::NonFinite)
        );
    }

    #[test]
    fn invalid_routing_is_rejected() {
        let table = edges();

        assert!(StraightThroughBackward::new(&table, &RoutingConfig::soft(f32::NAN, 1.0)).is_err());
        assert!(StraightThroughBackward::new(&table, &RoutingConfig::default()).is_ok());
    }
}
