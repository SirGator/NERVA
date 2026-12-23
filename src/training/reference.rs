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
//! With `rows[t]` as `dL/d(input row t)` of one step, the kernel accumulates
//! over every recorded step:
//!
//! ```text
//! dL/d(weight_e)  += rows[target_e] * gate_e * out_before[source_e] * sensitivity_e
//! dL/d(scalar)    += rows[target_e] * amplitude_e * out_before[source_e] * d(gate_e)/d(scalar)
//! ```
//!
//! `sensitivity_e` is the derivative of the signed base amplitude with respect
//! to the weight magnitude, and `d(gate_e)/d(scalar)` is the logistic slope of
//! the unmodulated gate times the gate-channel control of the target row.
//!
//! The row seeds of earlier steps follow from the recorded steps themselves:
//! the cell contributes the identity, and the aggregation and routing of the
//! next step contribute their exact derivative with respect to the outputs it
//! read. That is what lets edges into hidden rows train at all.
//!
//! Two documented approximations keep the reference small:
//!
//! - The cell Jacobian is the identity, so a step's contribution to an earlier
//!   step passes through the neuron as if it were a plain sum.
//! - A recorded gate of zero contributes nothing. Hard threshold and budget
//!   selections are fixed during differentiation.

use std::sync::Arc;

use crate::runtime::iterative::{
    EdgeTable, IterativeExecution, RoutingConfig, RoutingError, RoutingMode, logistic,
};

use super::gradients::{GradientError, Gradients};
use super::unrolling::{BackwardKernel, OutputGradient, Tape, UnrolledStep};

/// Reference kernel: exact in aggregation and routing, straight-through in the cell.
#[derive(Clone, Debug, PartialEq)]
pub struct StraightThroughBackward {
    edges: Arc<EdgeTable>,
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
            edges: Arc::new(edges.clone()),
            routing: *routing,
        })
    }

    /// Reuses the immutable edge view of a validated execution.
    pub fn from_execution(execution: &IterativeExecution) -> Self {
        Self {
            edges: execution.shared_edge_table(),
            routing: execution.config().routing,
        }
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

    /// Soft and sparse gates share the same unmodulated slope across all
    /// outgoing edges of a source. The recorded gates still decide which
    /// edges participate, and the target's gate-channel control stays separate.
    fn source_slopes(&self, outputs: &[f32]) -> Option<Vec<f32>> {
        if matches!(self.routing.mode, RoutingMode::Soft | RoutingMode::Sparse)
            && self.edges.len() > outputs.len()
        {
            Some(
                outputs
                    .iter()
                    .map(|&output| self.score_slope(output, 0.0))
                    .collect(),
            )
        } else {
            None
        }
    }

    #[inline]
    fn edge_slope(
        &self,
        outputs: &[f32],
        source: usize,
        target: usize,
        source_slopes: Option<&[f32]>,
    ) -> f32 {
        match source_slopes {
            Some(slopes) => slopes[source],
            None => self.score_slope(outputs[source], outputs[target]),
        }
    }

    /// Row seeds of every recorded step, in step order.
    ///
    /// `rows[k]` is `dL/d(input rows)` of step `k`. The last step inherits the
    /// given seed through the identity cell Jacobian; every earlier step gets
    /// the exact derivative of the next step's aggregation and routing with
    /// respect to the outputs that step read.
    pub fn row_seeds(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
    ) -> Result<Vec<Vec<f32>>, GradientError> {
        let rows = self.edges.rows();
        if seed.rows.len() != rows {
            return Err(GradientError::RowMismatch {
                expected: rows,
                found: seed.rows.len(),
            });
        }

        let mut seeds = vec![Vec::new(); tape.len()];
        let mut current = seed.rows.clone();
        let mut transport = vec![0.0; rows];
        for (index, step) in tape.steps().iter().enumerate().rev() {
            self.check_step(step, false)?;
            seeds[index] = current.clone();
            self.step_transport(step, &current, &mut transport);
            std::mem::swap(&mut current, &mut transport);
        }
        Ok(seeds)
    }

    /// Differentiates the recorded continuous cells and the routed graph.
    ///
    /// The kernel must be built from the edge table and routing used by the
    /// forward pass. Halting, threshold and budget selections are held fixed.
    pub fn backward_continuous(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
    ) -> Result<ContinuousBackward, GradientError> {
        self.backward_continuous_with_state(tape, seed, &vec![0.0; self.edges.rows()])
    }

    /// Propagates an activity seed and a slow-state seed at the end of the tape.
    /// The returned initial seeds can be supplied to the preceding window of
    /// the same uninterrupted continuous trajectory.
    pub fn backward_continuous_with_state(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
        final_slow_seed: &[f32],
    ) -> Result<ContinuousBackward, GradientError> {
        self.backward_continuous_impl::<true>(tape, seed, final_slow_seed, None)
    }

    /// Propagates through the recorded gates and differentiates synapse weights.
    /// The routing scalars are fixed parameters and their gradients are zero.
    pub fn backward_continuous_with_fixed_routing(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
        final_slow_seed: &[f32],
    ) -> Result<ContinuousBackward, GradientError> {
        self.backward_continuous_impl::<false>(tape, seed, final_slow_seed, None)
    }

    /// Reuse an edge-gradient buffer for another continuous backward pass.
    /// The buffer is cleared and returned as the graph gradient of this pass.
    pub fn backward_continuous_reusing_graph(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
        final_slow_seed: &[f32],
        graph: Gradients,
        train_routing: bool,
    ) -> Result<ContinuousBackward, GradientError> {
        if train_routing {
            self.backward_continuous_impl::<true>(tape, seed, final_slow_seed, Some(graph))
        } else {
            self.backward_continuous_impl::<false>(tape, seed, final_slow_seed, Some(graph))
        }
    }

    fn backward_continuous_impl<const ROUTING_GRADIENTS: bool>(
        &self,
        tape: &Tape,
        seed: &OutputGradient,
        final_slow_seed: &[f32],
        graph: Option<Gradients>,
    ) -> Result<ContinuousBackward, GradientError> {
        let rows = self.edges.rows();
        for found in [seed.rows.len(), final_slow_seed.len()] {
            if found != rows {
                return Err(GradientError::RowMismatch {
                    expected: rows,
                    found,
                });
            }
        }
        if !seed
            .rows
            .iter()
            .chain(final_slow_seed)
            .all(|value| value.is_finite())
        {
            return Err(GradientError::NonFinite);
        }

        let mut input_seeds = vec![Vec::new(); tape.len()];
        let mut current = seed.rows.clone();
        let mut transport = vec![0.0; rows];
        let mut memory = 0.0;
        let mut memory_rows = vec![0.0_f32; rows];
        let mut bias = 0.0;
        let mut bias_rows = vec![0.0_f32; rows];
        let mut gate = [0.0_f32; 3];
        let mut slow = [0.0_f32; 3];
        let mut slow_retention_rows = Vec::new();
        let mut noise = 0.0_f32;
        let mut slow_seed = final_slow_seed.to_vec();
        for (index, step) in tape.steps().iter().enumerate().rev() {
            self.check_step(step, true)?;
            let (params, transitions) = tape
                .continuous_step(index)
                .ok_or(GradientError::MissingContinuousStep)?;
            if transitions.len() != rows {
                return Err(GradientError::RowMismatch {
                    expected: rows,
                    found: transitions.len(),
                });
            }
            let mut input = Vec::with_capacity(rows);
            if params.slow.is_some() && slow_retention_rows.is_empty() {
                slow_retention_rows.resize(rows, 0.0);
            }
            for (row, ((((&transition, output_seed), ds), row_bias), row_memory)) in
                transitions.iter().zip(&mut current).zip(&mut slow_seed).zip(&mut bias_rows).zip(&mut memory_rows).enumerate()
            {
                let gradient = params.backward_state(transition, *output_seed, *ds);
                *ds = gradient.previous_slow;
                *output_seed = gradient.previous;
                input.push(gradient.input);
                memory += gradient.memory;
                *row_memory += gradient.memory;
                bias += gradient.bias;
                *row_bias += gradient.bias;
                noise += gradient.noise;
                for (total, value) in gate.iter_mut().zip(gradient.gate) {
                    *total += value;
                }
                for (total, value) in slow.iter_mut().zip(gradient.slow) {
                    *total += value;
                }
                if let Some(retention) = slow_retention_rows.get_mut(row) {
                    *retention += gradient.slow[0];
                }
            }
            self.step_transport(step, &input, &mut transport);
            for (seed, direct) in transport.iter_mut().zip(&current) {
                *seed += *direct;
            }
            std::mem::swap(&mut current, &mut transport);
            input_seeds[index] = input;
        }

        if !memory.is_finite()
            || !bias.is_finite()
            || !noise.is_finite()
            || !gate
                .iter()
                .chain(&slow)
                .chain(&slow_seed)
                .chain(&bias_rows)
                .chain(&memory_rows)
                .chain(&slow_retention_rows)
                .all(|value| value.is_finite())
            || !current
                .iter()
                .chain(input_seeds.iter().flatten())
                .all(|value| value.is_finite())
        {
            return Err(GradientError::NonFinite);
        }
        let graph = self.parameter_gradients::<ROUTING_GRADIENTS>(tape, &input_seeds, graph)?;
        Ok(ContinuousBackward {
            graph,
            input_seeds,
            initial_seed: current,
            memory,
            memory_rows,
            bias,
            bias_rows,
            gate,
            slow,
            slow_retention_rows,
            noise,
            initial_slow_seed: slow_seed,
        })
    }

    /// Derivative of one step's seeded aggregation with respect to the outputs
    /// it read, which becomes the row seed of the preceding step.
    fn step_transport(&self, step: &UnrolledStep, rows_seed: &[f32], transport: &mut [f32]) {
        let channels = self.edges.channels();
        let sources = self.edges.sources();
        let targets = self.edges.targets();
        let amplitudes = self.edges.amplitudes();

        let gate_edges = self.edges.gate_edges();
        let outputs = &step.outputs_before;
        transport.fill(0.0);
        if gate_edges.is_empty() && self.routing.mode == RoutingMode::Static {
            for (((&gate, &source), &target), &amplitude) in
                step.gates.iter().zip(sources).zip(targets).zip(amplitudes)
            {
                if gate <= 0.0 {
                    continue;
                }
                transport[source as usize] += rows_seed[target as usize] * gate * amplitude;
            }
            return;
        }

        let source_slopes = self.source_slopes(outputs);
        if gate_edges.is_empty()
            && let Some(slopes) = &source_slopes
        {
            // Every edge carries amplitude here. Soft and sparse routing
            // use one slope per source without target control or an adaptive term.
            for ((gate, (source, target)), amplitude) in step.gates
                .iter()
                .zip(sources.iter().zip(targets))
                .zip(amplitudes)
            {
                if *gate <= 0.0 {
                    continue;
                }
                let source = *source as usize;
                let seed = rows_seed[*target as usize];
                transport[source] += seed * gate * amplitude;
                let slope = slopes[source];
                if slope != 0.0 {
                    let gate_seed = seed * amplitude * outputs[source] * slope;
                    transport[source] += gate_seed * self.routing.gate_gain;
                }
            }
            return;
        }
        let gated_rows = if gate_edges.is_empty() {
            0
        } else {
            self.edges.rows()
        };
        let mut gated_sums = vec![0.0_f32; gated_rows];
        let controls = self.edges.gate_controls(outputs);

        for (((channel, gate), (source, target)), amplitude) in channels
            .iter()
            .zip(&step.gates)
            .zip(sources.iter().zip(targets))
            .zip(amplitudes)
        {
            if !channel.carries_amplitude() || *gate <= 0.0 {
                continue;
            }
            let source_row = *source as usize;
            let target_row = *target as usize;
            let source_output = outputs[source_row];
            let row_seed = rows_seed[target_row];

            transport[source_row] += row_seed * gate * amplitude;
            if !gate_edges.is_empty() {
                gated_sums[target_row] += row_seed * amplitude * source_output * gate;
            }

            let slope = self.edge_slope(outputs, source_row, target_row, source_slopes.as_deref())
                * controls[target_row];
            if slope == 0.0 {
                continue;
            }
            let gate_seed = row_seed * amplitude * source_output * slope;
            transport[source_row] += gate_seed * self.routing.gate_gain;
            if self.routing.mode == RoutingMode::Adaptive {
                transport[target_row] += gate_seed * self.routing.adaptive_gain;
            }
        }

        for &edge in gate_edges {
            if !self.edges.enabled()[edge] {
                continue;
            }
            let source_row = sources[edge] as usize;
            let target_row = targets[edge] as usize;
            let modulation = logistic(step.outputs_before[source_row]);
            transport[source_row] += gated_sums[target_row] * (1.0 - modulation);
        }
    }

    fn check_step(&self, step: &UnrolledStep, allow_omitted_deliveries: bool) -> Result<(), GradientError> {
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
        let deliveries = if allow_omitted_deliveries && step.delivered.is_empty() {
            edges
        } else {
            step.delivered.len()
        };
        for found in [step.gates.len(), deliveries] {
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

/// Derivatives of a loss through an unrolled continuous execution.
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousBackward {
    /// Synapse and routing parameter gradients.
    pub graph: Gradients,
    /// External input gradients in step and neuron row order.
    pub input_seeds: Vec<Vec<f32>>,
    /// Gradient with respect to the activity at the start of the tape.
    pub initial_seed: Vec<f32>,
    /// Gradient of the shared memory factor.
    pub memory: f32,
    /// Gradients of the additive state factors in neuron row order.
    pub memory_rows: Vec<f32>,
    /// Gradient of the shared cell bias.
    pub bias: f32,
    /// Gradients of the additive offsets, in neuron row order.
    pub bias_rows: Vec<f32>,
    /// Gradients of the update gate's recurrent coefficient, input coefficient and bias.
    pub gate: [f32; 3],
    /// Gradients of slow retention, input gain and coupling.
    pub slow: [f32; 3],
    /// Gradients of the additive slow retention offsets in neuron order.
    /// Empty when no recorded step used slow dynamics.
    pub slow_retention_rows: Vec<f32>,
    /// Gradient of the noise standard deviation under the recorded samples.
    pub noise: f32,
    /// Gradient with respect to the slow state at the start of the tape.
    pub initial_slow_seed: Vec<f32>,
}

impl BackwardKernel for StraightThroughBackward {
    fn backward(&self, tape: &Tape, seed: &OutputGradient) -> Result<Gradients, GradientError> {
        let row_seeds = self.row_seeds(tape, seed)?;
        self.parameter_gradients::<true>(tape, &row_seeds, None)
    }
}

impl StraightThroughBackward {
    fn parameter_gradients<const ROUTING_GRADIENTS: bool>(
        &self,
        tape: &Tape,
        row_seeds: &[Vec<f32>],
        graph: Option<Gradients>,
    ) -> Result<Gradients, GradientError> {
        let channels = self.edges.channels();
        let sources = self.edges.sources();
        let targets = self.edges.targets();
        let amplitudes = self.edges.amplitudes();
        let sensitivities = self.edges.weight_sensitivities();
        let train_routing = ROUTING_GRADIENTS && self.routing.mode != RoutingMode::Static;
        let has_gate_channels = !self.edges.gate_edges().is_empty();

        let mut gradients = if let Some(mut graph) = graph {
            if graph.edges() != self.edges.len() {
                return Err(GradientError::LengthMismatch {
                    expected: self.edges.len(),
                    found: graph.edges(),
                });
            }
            graph.zero();
            graph
        } else {
            Gradients::zeros(self.edges.len())
        };
        let mut scalars = [0.0_f32; 3];
        for (step, rows_seed) in tape.steps().iter().zip(row_seeds) {
            let outputs = &step.outputs_before;
            if !train_routing && !has_gate_channels {
                for ((((&gate, &source), &target), &sensitivity), gradient) in step
                    .gates
                    .iter()
                    .zip(sources)
                    .zip(targets)
                    .zip(sensitivities)
                    .zip(gradients.edge_weights_mut())
                {
                    if gate <= 0.0 {
                        continue;
                    }
                    *gradient += rows_seed[target as usize] * gate * outputs[source as usize]
                        * sensitivity;
                }
                continue;
            }

            let controls =
                (train_routing && has_gate_channels).then(|| self.edges.gate_controls(outputs));
            let source_slopes = train_routing.then(|| self.source_slopes(outputs)).flatten();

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
                let source_row = *source as usize;
                let target_row = *target as usize;
                let source_output = outputs[source_row];
                let row_seed = rows_seed[target_row];

                gradients.edge_weights_mut()[edge] += row_seed * gate * source_output * sensitivity;

                if !train_routing {
                    continue;
                }
                let mut slope =
                    self.edge_slope(outputs, source_row, target_row, source_slopes.as_deref());
                if let Some(controls) = &controls {
                    slope *= controls[target_row];
                }
                if slope == 0.0 {
                    continue;
                }
                let shared = row_seed * amplitude * source_output * slope;
                scalars[0] += shared;
                scalars[1] += shared * source_output;
                if self.routing.mode == RoutingMode::Adaptive {
                    scalars[2] += shared * outputs[target_row];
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
            .backward(
                &tape(vec![step(outputs_before, gates)]),
                &OutputGradient::ones(3),
            )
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
    fn seed_transports_back_through_the_aggregation() {
        let table = edges();
        let routing = RoutingConfig::soft(0.0, 1.0);
        let first_before = vec![1.0, 0.0];
        let second_before = vec![2.0, 0.5];
        let recorded = tape(vec![
            step(first_before.clone(), table.gates(&routing, &first_before)),
            step(second_before.clone(), table.gates(&routing, &second_before)),
        ]);
        let seed = OutputGradient::new(vec![0.0, 3.0]);

        let seeds = kernel(&table, routing)
            .row_seeds(&recorded, &seed)
            .expect("matching shapes");

        assert_eq!(seeds[1], vec![0.0, 3.0], "the last step inherits the seed");
        let gate = table.gates(&routing, &second_before)[0];
        let slope = gate * (1.0 - gate);
        let expected = 3.0 * gate * 0.5 + 3.0 * 0.5 * 2.0 * slope * routing.gate_gain;
        assert!((seeds[0][0] - expected).abs() < 1e-5);
        assert_eq!(seeds[0][1], 0.0);
    }

    #[test]
    fn source_slopes_match_per_edge_evaluation_with_shared_sources() {
        let mut network = Network::new();
        for id in 1..=4 {
            network.add_neuron(neuron(id)).expect("unique identity");
        }
        let mut edge_id = 0;
        for source in 1..=4 {
            for target in 1..=4 {
                if source != target {
                    edge_id += 1;
                    network
                        .add_synapse(synapse(edge_id, source, target))
                        .expect("endpoints exist");
                }
            }
        }
        let table = EdgeTable::from_network(&network, None, &BTreeMap::new())
            .expect("valid graph");
        let outputs = [-2.0, -0.5, 0.25, 2.0];

        for routing in [
            RoutingConfig::soft(0.25, 1.5),
            RoutingConfig::sparse(0.25, 1.5, 0.5),
        ] {
            let kernel = kernel(&table, routing);
            let slopes = kernel.source_slopes(&outputs).expect("shared slopes");
            for (&source, &target) in table.sources().iter().zip(table.targets()) {
                let (source, target) = (source as usize, target as usize);
                assert_eq!(
                    kernel
                        .edge_slope(&outputs, source, target, Some(&slopes))
                        .to_bits(),
                    kernel.score_slope(outputs[source], outputs[target]).to_bits(),
                );
            }
        }
        let adaptive = kernel(&table, RoutingConfig::adaptive(0.25, 1.5, 0.75));
        assert!(adaptive.source_slopes(&outputs).is_none());
        assert_ne!(
            adaptive.edge_slope(&outputs, 0, 1, None),
            adaptive.edge_slope(&outputs, 0, 3, None),
        );
    }

    #[test]
    fn transport_matches_finite_differences_of_the_step_aggregation() {
        let table = gated_edges();
        let routing = RoutingConfig::adaptive(0.25, 1.5, 0.75);
        let outputs_before = vec![1.5, -0.5, 2.0];
        let gates = table.gates(&routing, &outputs_before);
        let recorded = tape(vec![
            step(outputs_before.clone(), gates.clone()),
            step(outputs_before.clone(), gates),
        ]);
        let seed = OutputGradient::new(vec![0.5, 4.0, -1.0]);

        let kernel = kernel(&table, routing);
        let seeds = kernel.row_seeds(&recorded, &seed).expect("matching shapes");
        let transport = &seeds[0];

        let loss = |outputs: &[f32]| -> f64 {
            let gates = table.gates(&routing, outputs);
            let mut total = 0.0_f64;
            for (edge, channel) in table.channels().iter().enumerate() {
                if !channel.carries_amplitude() {
                    continue;
                }
                let gate = gates[edge];
                if gate <= 0.0 {
                    continue;
                }
                total += f64::from(
                    seed.rows[table.targets()[edge] as usize]
                        * gate
                        * table.amplitudes()[edge]
                        * outputs[table.sources()[edge] as usize],
                );
            }
            total
        };

        let epsilon = 1e-3_f32;
        for row in 0..table.rows() {
            let mut plus = outputs_before.clone();
            let mut minus = outputs_before.clone();
            plus[row] += epsilon;
            minus[row] -= epsilon;
            let numeric = (loss(&plus) - loss(&minus)) / (2.0 * f64::from(epsilon));
            let analytic = f64::from(transport[row]);
            assert!(
                (numeric - analytic).abs() <= 1e-2 * (1.0 + analytic.abs()),
                "row {row}: numeric {numeric}, analytic {analytic}"
            );
        }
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
