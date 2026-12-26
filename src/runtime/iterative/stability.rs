//! Real-arithmetic stability bounds of the continuous iterative step.

use std::{error::Error, fmt};

use crate::core::{
    NeuronId,
    continuous::{Activation, ContinuousParams},
};

use super::{EdgeTable, HaltingMode, IterativeError, IterativeExecution, RoutingConfig, RoutingMode, SignalChannel};

/// Bounds on the Tanh execution under a per-neuron external input limit.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StabilityBounds {
    /// Largest possible absolute aggregate, including external input.
    pub input_bound: f64,
    /// Invariant radius of the slow state. None if retention is at least one.
    pub slow_bound: Option<f64>,
    /// Upper bound on the state transition gain in the max norm. None for
    /// hard routing switches.
    pub contraction_factor: Option<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StabilityError {
    UnsupportedDynamics,
    IncompatibleTransition,
    InvalidExternalBound,
    InvalidTarget,
    InvalidSlowScale,
    UnavailableGain,
    IntrinsicGainAboveTarget,
    FixedGainAboveTarget,
}

impl fmt::Display for StabilityError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::UnsupportedDynamics => "stability bounds require continuous Tanh cells without transmission dynamics",
            Self::IncompatibleTransition => {
                "weight perturbation requires matching continuous transitions and topology"
            }
            Self::InvalidExternalBound => "external input bound must be finite and nonnegative",
            Self::InvalidSlowScale => "slow-state distance scale must be finite and positive",
            Self::InvalidTarget => "contraction target must be strictly between zero and one",
            Self::UnavailableGain => "hard routing does not have a global gain bound",
            Self::FixedGainAboveTarget => {
                "the gain bound exceeds the target even with zero plastic weights"
            }
            Self::IntrinsicGainAboveTarget => {
                "intrinsic gain exceeds the target even with zero synaptic weights"
            }
        })
    }
}

impl Error for StabilityError {}

/// Bounds the synchronous transition after a zero-state reset in real arithmetic.
/// The external limit applies to the absolute sum of inputs on each neuron.
///
/// Observable activity remains in `[-1, 1]` even when gates switch, under
/// additive noise and convex update gating. The contraction bound compares
/// executions with the same external input and noise realization. A factor
/// below one is sufficient for decay of state differences.
pub fn continuous_bounds(
    execution: &IterativeExecution,
    external_bound: f32,
) -> Result<StabilityBounds, StabilityError> {
    continuous_weighted_bounds(execution, external_bound, 1.0)
}

/// Uses the distance `max(||Δactivity||∞, ||Δslow||∞ / slow_scale)`.
/// The external input and noise assumptions are those of [`continuous_bounds`].
pub fn continuous_weighted_bounds(
    execution: &IterativeExecution,
    external_bound: f32,
    slow_scale: f32,
) -> Result<StabilityBounds, StabilityError> {
    let slow_scale = validate_slow_scale(slow_scale)?;
    let gains = continuous_gains(execution, external_bound, false)?;
    Ok(gains.bounds(1.0, f64::from(external_bound), slow_scale))
}

/// Real-arithmetic error budget for two executions differing in magnitudes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WeightPerturbationBounds {
    /// Maximum sum of absolute amplitude changes over enabled incoming rows.
    pub input_difference: f64,
    /// Reference transition gain in the weighted maximum norm.
    pub gain: f64,
    /// Largest same-state discrepancy in that norm per synchronous step.
    pub step_difference: f64,
}

impl WeightPerturbationBounds {
    /// Composes the affine error recurrence for a fixed number of steps.
    pub fn error_after(self, mut initial: f64, mut steps: u64) -> f64 {
        let mut gain = self.gain;
        let mut delta = self.step_difference;
        while steps > 0 {
            if steps & 1 == 1 {
                initial = if initial == 0.0 {
                    delta
                } else {
                    gain * initial + delta
                };
            }
            steps >>= 1;
            if steps > 0 {
                delta = if delta == 0.0 {
                    0.0
                } else {
                    gain * delta + delta
                };
                gain *= gain;
            }
        }
        initial
    }
}

#[derive(Clone, Debug)]
struct ChangedAmplitude {
    edge: usize,
    source: usize,
    target: usize,
    difference: f64,
}

#[derive(Clone, Debug)]
struct RoutedAmplitude {
    edge: usize,
    source: usize,
    target: usize,
    magnitude: f64,
}

/// Coordinate bounds at the boundary of a synchronous step.
#[derive(Clone, Debug)]
pub struct CoordinatePerturbation {
    activity: Vec<f64>,
    slow: Vec<f64>,
}

impl CoordinatePerturbation {
    pub fn activity(&self) -> &[f64] {
        &self.activity
    }
}

/// A trajectory-dependent budget using the reference run's pre-step activity
/// and gates. Its transition gain comes from the perturbed model.
#[derive(Clone, Debug)]
pub struct WeightPerturbationProbe {
    changes: Vec<ChangedAmplitude>,
    rows: usize,
    edges: usize,
    gain: Option<f64>,
    sparsity_threshold: f64,
    budgeted_routing: Option<(EdgeTable, RoutingConfig)>,
    input_gain: f64,
    amplitudes: Vec<RoutedAmplitude>,
    gate_sources: Vec<(usize, usize)>,
    source_gate_gain: f64,
    target_gate_gain: f64,
    memory: Vec<f64>,
    params: ContinuousParams,
}

impl WeightPerturbationProbe {
    /// Starts both trajectories at the same activity and slow state.
    pub fn equal_initial_coordinates(&self) -> CoordinatePerturbation {
        CoordinatePerturbation {
            activity: vec![0.0; self.rows],
            slow: vec![0.0; self.rows],
        }
    }

    /// Advances separate neuron radii on the reference run. Contributions
    /// retain source and destination indices throughout the recurrence.
    pub fn advance_coordinates<'a>(
        &self,
        budget: &mut CoordinatePerturbation,
        mut previous: &'a [f32],
        report: &'a super::execution::IterativeReport,
    ) -> Result<(), StabilityError> {
        if budget.activity.len() != self.rows {
            return Err(StabilityError::IncompatibleTransition);
        }
        let mut residuals = vec![0.0; self.rows];
        let mut gate_changes = vec![0.0; self.rows];
        let mut input_errors = vec![0.0; self.rows];
        for step in &report.step_reports {
            if previous.len() != self.rows || step.gates.len() != self.edges {
                return Err(StabilityError::IncompatibleTransition);
            }
            residuals.fill(0.0);
            gate_changes.fill(0.0);
            for change in &self.changes {
                residuals[change.target] += change.difference
                    * f64::from(step.gates[change.edge])
                    * f64::from(previous[change.source]);
            }
            for &(source, target) in &self.gate_sources {
                gate_changes[target] += 0.25 * budget.activity[source];
            }
            for (input, residual) in input_errors.iter_mut().zip(&residuals) {
                *input = residual.abs();
            }
            let budgeted_bounds = self.budgeted_routing.as_ref().map(|(table, routing)| {
                self.budgeted_gate_bounds(
                    table, routing, previous, &step.gates, &budget.activity, &gate_changes, &residuals,
                )
            });
            for edge in &self.amplitudes {
                let source_error = budget.activity[edge.source];
                let target_error = budget.activity[edge.target];
                let raw_gate_error = (self.source_gate_gain * source_error
                    + self.target_gate_gain * target_error
                    + gate_changes[edge.target])
                    .min(1.0);
                // Bound the perturbed gate using the gate recorded on the
                // reference trajectory and the allowed change from it.
                let reference_gate = f64::from(step.gates[edge.edge]);
                let (gate_error, perturbed_gate_bound) = if let Some((bounds, _)) = &budgeted_bounds {
                    bounds[edge.edge]
                } else if self.sparsity_threshold > 0.0
                    && reference_gate == 0.0
                {
                    let upper = if raw_gate_error == 0.0 {
                        0.0
                    } else {
                        (self.sparsity_threshold + raw_gate_error).min(1.0)
                    };
                    (upper, upper)
                } else {
                    let gate_error = if reference_gate - raw_gate_error < self.sparsity_threshold {
                        raw_gate_error.max(reference_gate)
                    } else {
                        raw_gate_error
                    };
                    (gate_error, (reference_gate + raw_gate_error).min(1.0))
                };
                input_errors[edge.target] += edge.magnitude
                    * (perturbed_gate_bound * source_error
                        + f64::from(previous[edge.source]).abs() * gate_error);
            }
            if let Some((_, row_bounds)) = &budgeted_bounds {
                for (error, &row_bound) in input_errors.iter_mut().zip(row_bounds) {
                    *error = error.min(row_bound);
                }
            }
            for (row, &input_error) in input_errors.iter().enumerate() {
                let activity_error = budget.activity[row];
                let mut candidate = self.memory[row] * activity_error + input_error;
                if let Some(slow) = self.params.slow {
                    let beta = f64::from(slow.input_gain);
                    let retention = f64::from(slow.retention);
                    let coupling = f64::from(slow.coupling);
                    candidate = self.memory[row] * activity_error
                        + (1.0 + coupling * beta).abs() * input_error
                        + (coupling * retention).abs() * budget.slow[row];
                    budget.slow[row] =
                        retention.abs() * budget.slow[row] + beta.abs() * input_error;
                }
                if let Some(gate) = self.params.gate {
                    let gate_error = (f64::from(gate.recurrent).abs() * activity_error
                        + f64::from(gate.input).abs() * input_error)
                        * 0.25;
                    candidate = candidate.max(activity_error) + 2.0 * gate_error.min(1.0);
                }
                budget.activity[row] = candidate.min(2.0);
            }
            previous = &step.outputs;
        }
        Ok(())
    }

    fn budgeted_gate_bounds(
        &self,
        table: &EdgeTable,
        routing: &RoutingConfig,
        previous: &[f32],
        selected: &[f32],
        activity_errors: &[f64],
        gate_changes: &[f64],
        residuals: &[f64],
    ) -> (Vec<(f64, f64)>, Vec<f64>) {
        let raw = table.raw_gates(routing, previous);
        let mut bounds = vec![(0.0_f64, 0.0_f64); self.edges];
        let mut lower_ranks = Vec::new();
        let mut upper_ranks = Vec::new();
        let mut row_bounds = vec![0.0; self.rows];
        let mut optional_lower = Vec::new();
        let mut optional_upper = Vec::new();
        let limit = routing.incoming_budget.expect("budgeted routing").get();
        for (target, incoming) in table.incoming_amplitude_rows().enumerate() {
            lower_ranks.clear();
            upper_ranks.clear();
            optional_lower.clear();
            optional_upper.clear();
            for &edge in incoming {
                let source = table.sources()[edge] as usize;
                let error = self.source_gate_gain * activity_errors[source]
                    + self.target_gate_gain * activity_errors[target] + gate_changes[target];
                // Near a tie, FP32 evaluation can change a discrete rank
                // even though the raw gate differs by only a few ULPs.
                let error = if error > 0.0 {
                    error + 8.0 * f64::from(f32::EPSILON)
                } else {
                    0.0
                };
                let raw = f64::from(raw[edge]);
                let lower = (raw - error).max(0.0);
                let upper = (raw + error).min(1.0);
                let lower = if lower < self.sparsity_threshold { 0.0 } else { lower };
                let upper = if upper < self.sparsity_threshold { 0.0 } else { upper };
                bounds[edge] = (lower, upper);
                if lower > 0.0 {
                    lower_ranks.push((lower, edge));
                }
                if upper > 0.0 {
                    upper_ranks.push((upper, edge));
                }
            }
            lower_ranks.sort_unstable_by(compare_gate_rank);
            upper_ranks.sort_unstable_by(compare_gate_rank);
            let mut reference_input = residuals[target];
            let mut minimum = 0.0;
            let mut maximum = 0.0;
            let mut required = 0;
            for &edge in incoming {
                let source = table.sources()[edge] as usize;
                let activity = f64::from(previous[source]);
                let amplitude = f64::from(table.amplitude_at(edge));
                let gate = f64::from(selected[edge]);
                reference_input += gate * amplitude * activity;
                let (lower, upper) = &mut bounds[edge];
                // Compare the candidate only with other edges. Lower bounds
                // can rule it out, and upper bounds can guarantee its slot.
                if *upper == 0.0 || !fits_gate_budget((*upper, edge), *lower, &lower_ranks, limit) {
                    *lower = gate;
                    *upper = 0.0;
                    continue;
                }
                let required_edge = *lower > 0.0
                    && fits_gate_budget((*lower, edge), *upper, &upper_ranks, limit);
                let a = amplitude * (activity - activity_errors[source]).max(-1.0);
                let b = amplitude * (activity + activity_errors[source]).min(1.0);
                let low = a.min(b);
                let high = a.max(b);
                let delivered_low = (low * *lower).min(low * *upper);
                let delivered_high = (high * *lower).max(high * *upper);
                if required_edge {
                    required += 1;
                    minimum += delivered_low;
                    maximum += delivered_high;
                } else {
                    optional_lower.push(delivered_low);
                    optional_upper.push(delivered_high);
                    *lower = 0.0;
                }
                *lower = (gate - *lower).abs().max((gate - *upper).abs());
            }
            // Every strictly positive lower endpoint supplies an active
            // candidate. The runtime fills that many slots up to the limit.
            let min_slots = lower_ranks.len().min(limit).saturating_sub(required);
            let max_slots = limit.saturating_sub(required);
            if required > limit || min_slots > optional_lower.len() {
                row_bounds[target] = f64::INFINITY;
                continue;
            }
            optional_lower.sort_unstable_by(f64::total_cmp);
            optional_upper.sort_unstable_by(|a, b| b.total_cmp(a));
            minimum += optional_lower.iter().take(max_slots).enumerate()
                .map(|(index, &value)| if index < min_slots { value } else { value.min(0.0) })
                .sum::<f64>();
            maximum += optional_upper.iter().take(max_slots).enumerate()
                .map(|(index, &value)| if index < min_slots { value } else { value.max(0.0) })
                .sum::<f64>();
            row_bounds[target] = (reference_input - minimum).abs()
                .max((reference_input - maximum).abs());
        }
        (bounds, row_bounds)
    }

    /// Advances a weighted-state error budget without using perturbed activity.
    pub fn after_run<'a>(
        &self,
        mut error: f64,
        mut previous: &'a [f32],
        report: &'a super::execution::IterativeReport,
    ) -> Result<f64, StabilityError> {
        let gain = self.gain.ok_or(StabilityError::UnavailableGain)?;
        let mut residuals = vec![0.0_f64; self.rows];
        for step in &report.step_reports {
            if previous.len() != self.rows || step.gates.len() != self.edges {
                return Err(StabilityError::IncompatibleTransition);
            }
            residuals.fill(0.0);
            for change in &self.changes {
                residuals[change.target] += change.difference
                    * f64::from(step.gates[change.edge])
                    * f64::from(previous[change.source]);
            }
            let input_difference = residuals
                .iter()
                .map(|value| value.abs())
                .fold(0.0, f64::max);
            error = gain * error + self.input_gain * input_difference;
            previous = &step.outputs;
        }
        Ok(error)
    }
}

/// Creates a probe from two compatible executions before comparing trajectories.
pub fn continuous_weight_perturbation_probe(
    reference: &IterativeExecution,
    perturbed: &IterativeExecution,
    external_bound: f32,
    slow_scale: f32,
) -> Result<WeightPerturbationProbe, StabilityError> {
    let probe = continuous_coordinate_perturbation_probe(
        reference, perturbed, external_bound, slow_scale,
    )?;
    probe.gain.ok_or(StabilityError::UnavailableGain)?;
    Ok(probe)
}

/// Creates a coordinate probe for continuous, thresholded and budgeted routing.
/// Hard selection supports the coordinate recurrence without a global gain.
pub fn continuous_coordinate_perturbation_probe(
    reference: &IterativeExecution,
    perturbed: &IterativeExecution,
    external_bound: f32,
    slow_scale: f32,
) -> Result<WeightPerturbationProbe, StabilityError> {
    validate_perturbation_pair(reference, perturbed)?;
    let routing = perturbed.config().routing;
    let gain = continuous_weighted_bounds(perturbed, external_bound, slow_scale)?
        .contraction_factor;
    let params = continuous_bound_params(reference)?;
    let a = perturbed.edges();
    let mut amplitudes = Vec::new();
    let mut gate_sources = Vec::new();
    for (edge, (&source, &target)) in a.sources().iter().zip(a.targets()).enumerate() {
        if !a.enabled()[edge] {
            continue;
        }
        if a.channels()[edge] == SignalChannel::Gate {
            gate_sources.push((source as usize, target as usize));
        } else if a.channels()[edge].carries_amplitude() {
            amplitudes.push(RoutedAmplitude {
                edge,
                source: source as usize,
                target: target as usize,
                magnitude: f64::from(a.amplitude_at(edge)).abs(),
            });
        }
    }
    let memory = a
        .neuron_ids()
        .iter()
        .map(|id| {
            let offset = perturbed
                .continuous_memory_offsets()
                .get(id)
                .copied()
                .unwrap_or_default();
            f64::from(params.memory + offset).abs()
        })
        .collect();
    Ok(WeightPerturbationProbe {
        changes: changed_amplitudes(reference, perturbed).collect(),
        rows: a.rows(),
        edges: a.len(),
        gain,
        sparsity_threshold: if routing.mode == RoutingMode::Sparse {
            f64::from(routing.sparsity_threshold)
        } else {
            0.0
        },
        budgeted_routing: routing.incoming_budget.map(|_| (a.clone(), routing)),
        input_gain: same_state_input_gain(params, slow_scale),
        amplitudes,
        gate_sources,
        source_gate_gain: if routing.mode == RoutingMode::Static {
            0.0
        } else {
            f64::from(routing.gate_gain).abs() / 4.0
        },
        target_gate_gain: if routing.mode == RoutingMode::Adaptive {
            f64::from(routing.adaptive_gain).abs() / 4.0
        } else {
            0.0
        },
        memory,
        params,
    })
}

fn compare_gate_rank(a: &(f64, usize), b: &(f64, usize)) -> std::cmp::Ordering {
    b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1))
}

fn fits_gate_budget(
    candidate: (f64, usize),
    own_endpoint: f64,
    ranks: &[(f64, usize)],
    limit: usize,
) -> bool {
    let own_rank = (own_endpoint, candidate.1);
    let Some(cutoff) = ranks.get(limit - 1) else {
        return true;
    };
    // If the candidate's endpoint occupies one of the first k positions,
    // the next position is the kth competitor after removing that endpoint.
    let cutoff = if compare_gate_rank(&own_rank, cutoff).is_le() {
        ranks.get(limit)
    } else {
        Some(cutoff)
    };
    cutoff.is_none_or(|cutoff| compare_gate_rank(&candidate, cutoff).is_lt())
}

fn validate_perturbation_pair(
    reference: &IterativeExecution,
    perturbed: &IterativeExecution,
) -> Result<(), StabilityError> {
    let a = reference.edges();
    let b = perturbed.edges();
    if reference.continuous_params() != perturbed.continuous_params()
        || reference.transmission_dynamics() != perturbed.transmission_dynamics()
        || reference.config() != perturbed.config()
        || reference.continuous_bias_offsets() != perturbed.continuous_bias_offsets()
        || reference.continuous_memory_offsets() != perturbed.continuous_memory_offsets()
        || reference.continuous_slow_retention_offsets() != perturbed.continuous_slow_retention_offsets()
        || a.neuron_ids() != b.neuron_ids()
        || a.synapse_ids() != b.synapse_ids()
        || a.sources() != b.sources()
        || a.targets() != b.targets()
        || a.channels() != b.channels()
        || a.enabled() != b.enabled()
        || a.weight_sensitivities() != b.weight_sensitivities()
    {
        return Err(StabilityError::IncompatibleTransition);
    }
    Ok(())
}

// The gain equations use the magnitude of slow retention. Use the largest
// effective magnitude when different rows have different time constants.
fn continuous_bound_params(execution: &IterativeExecution) -> Result<ContinuousParams, StabilityError> {
    if execution.transmission_dynamics().is_some() {
        return Err(StabilityError::UnsupportedDynamics);
    }
    let mut params = execution.continuous_params().ok_or(StabilityError::UnsupportedDynamics)?;
    let offsets = execution.continuous_slow_retention_offsets();
    if let Some(slow) = &mut params.slow
        && !offsets.is_empty()
    {
        slow.retention = execution.edges().neuron_ids().iter().map(|id| {
            (slow.retention + offsets.get(id).copied().unwrap_or_default()).abs()
        }).fold(0.0, f32::max);
    }
    Ok(params)
}

fn changed_amplitudes<'a>(
    reference: &'a IterativeExecution,
    perturbed: &'a IterativeExecution,
) -> impl Iterator<Item = ChangedAmplitude> + 'a {
    let a = reference.edges();
    let b = perturbed.edges();
    a.targets()
        .iter()
        .enumerate()
        .filter_map(move |(edge, &row)| {
            if !a.enabled()[edge] || !a.channels()[edge].carries_amplitude() {
                return None;
            }
            let difference = f64::from(a.amplitude_at(edge)) - f64::from(b.amplitude_at(edge));
            (difference != 0.0).then(|| ChangedAmplitude {
                edge,
                source: a.sources()[edge] as usize,
                target: row as usize,
                difference,
            })
        })
}

fn same_state_input_gain(params: ContinuousParams, slow_scale: f32) -> f64 {
    let mut activity_gain = 1.0;
    let mut slow_gain = 0.0;
    if let Some(slow) = params.slow {
        activity_gain = (1.0 + f64::from(slow.coupling) * f64::from(slow.input_gain)).abs();
        slow_gain = f64::from(slow.input_gain).abs() / f64::from(slow_scale);
    }
    if let Some(gate) = params.gate {
        activity_gain += f64::from(gate.input).abs() / 2.0;
    }
    activity_gain.max(slow_gain)
}

/// Compares the same Tanh transition with two synaptic magnitude sets.
/// Use equal inputs and noise and advance both sides for the same number
/// of steps. A zero-state reset supplies the activity bound of one.
pub fn continuous_weight_perturbation(
    reference: &IterativeExecution,
    perturbed: &IterativeExecution,
    external_bound: f32,
    slow_scale: f32,
) -> Result<WeightPerturbationBounds, StabilityError> {
    validate_perturbation_pair(reference, perturbed)?;
    let gain = continuous_weighted_bounds(reference, external_bound, slow_scale)?
        .contraction_factor
        .ok_or(StabilityError::UnavailableGain)?;
    let params = reference
        .continuous_params()
        .ok_or(StabilityError::UnsupportedDynamics)?;
    let mut incoming = vec![0.0_f64; reference.edges().rows()];
    for change in changed_amplitudes(reference, perturbed) {
        incoming[change.target] += change.difference.abs();
    }
    let input_difference = incoming.into_iter().fold(0.0, f64::max);
    Ok(WeightPerturbationBounds {
        input_difference,
        gain,
        step_difference: input_difference * same_state_input_gain(params, slow_scale),
    })
}

/// Largest uniform weight multiplier in `[0, 1]` found by bisection of the
/// nondecreasing analytical gain bound. Callers should recheck the realized
/// graph after quantizing or rounding the scaled synapse weights.
pub fn continuous_weight_scale(
    execution: &IterativeExecution,
    external_bound: f32,
    target: f64,
) -> Result<f64, StabilityError> {
    continuous_weight_scale_in_weighted_norm(execution, external_bound, target, 1.0)
}

/// Uniform weight calibration in the norm of [`continuous_weighted_bounds`].
pub fn continuous_weight_scale_in_weighted_norm(
    execution: &IterativeExecution,
    external_bound: f32,
    target: f64,
    slow_scale: f32,
) -> Result<f64, StabilityError> {
    calibration_scale(execution, external_bound, target, Some(slow_scale), false)
        .map(|(multiplier, _)| multiplier)
}

/// Finds a uniform weight multiplier and a positive slow-state scale that
/// satisfy the target together.
pub fn continuous_auto_weight_scale(
    execution: &IterativeExecution,
    external_bound: f32,
    target: f64,
) -> Result<(f64, f32), StabilityError> {
    calibration_scale(execution, external_bound, target, None, false)
}

/// Calibrates only plastic synapses. Fixed synapses remain part of the bound.
/// An absent slow scale is derived from the target.
pub fn continuous_plastic_weight_scale(
    execution: &IterativeExecution,
    external_bound: f32,
    target: f64,
    slow_scale: Option<f32>,
) -> Result<(f64, f32), StabilityError> {
    calibration_scale(execution, external_bound, target, slow_scale, true)
}

fn calibration_scale(
    execution: &IterativeExecution,
    external_bound: f32,
    target: f64,
    supplied_scale: Option<f32>,
    plastic_only: bool,
) -> Result<(f64, f32), StabilityError> {
    if let Some(scale) = supplied_scale {
        validate_slow_scale(scale)?;
    }
    if !(target > 0.0 && target < 1.0) {
        return Err(StabilityError::InvalidTarget);
    }
    let gains = continuous_gains(execution, external_bound, plastic_only)?;
    if gains.routing_gain.is_none() {
        return Err(StabilityError::UnavailableGain);
    }
    let external = f64::from(external_bound);
    let infeasible = if !gains.has_fixed_weights {
        StabilityError::IntrinsicGainAboveTarget
    } else {
        StabilityError::FixedGainAboveTarget
    };
    largest_feasible_scale(
        |weight_scale| {
            // At fixed weights, larger slow scales relax the slow row and
            // increase the activity row. Check the smallest feasible scale.
            let slow_scale = if let Some(slow_scale) = supplied_scale {
                slow_scale
            } else if let Some(slow) = gains.params.slow {
                let retention = f64::from(slow.retention).abs();
                let input_gain =
                    f64::from(slow.input_gain).abs() * gains.weights_at(weight_scale).1?;
                let margin = target - retention;
                if margin < 0.0 || (margin == 0.0 && input_gain > 0.0) {
                    return None;
                }
                if input_gain == 0.0 {
                    f32::MIN_POSITIVE
                } else {
                    let required = input_gain / margin;
                    let rounded = required as f32;
                    let scale = if f64::from(rounded) <= required {
                        rounded.next_up()
                    } else {
                        rounded
                    };
                    if !scale.is_finite() {
                        return None;
                    }
                    scale
                }
            } else {
                1.0
            };
            let factor = gains
                .bounds(weight_scale, external, f64::from(slow_scale))
                .contraction_factor?;
            (factor <= target).then_some(slow_scale)
        },
        infeasible,
    )
}

fn largest_feasible_scale<T>(
    feasible: impl Fn(f64) -> Option<T>,
    infeasible: StabilityError,
) -> Result<(f64, T), StabilityError> {
    if let Some(value) = feasible(1.0) {
        return Ok((1.0, value));
    }
    let mut best = (0.0, feasible(0.0).ok_or(infeasible)?);
    let mut high = 1.0;
    for _ in 0..52 {
        let middle = (best.0 + high) * 0.5;
        if let Some(value) = feasible(middle) {
            best = (middle, value);
        } else {
            high = middle;
        }
    }
    Ok(best)
}

fn validate_slow_scale(slow_scale: f32) -> Result<f64, StabilityError> {
    if !slow_scale.is_finite() || slow_scale <= 0.0 {
        return Err(StabilityError::InvalidSlowScale);
    }
    Ok(f64::from(slow_scale))
}

struct ContinuousGains {
    params: ContinuousParams,
    memory_gain: f64,
    incoming_weight: f64,
    routing_gain: Option<f64>,
    rows: Vec<RowGain>,
    has_fixed_weights: bool,
    has_memory_offsets: bool,
}

struct RowGain {
    fixed_weight: f64,
    plastic_weight: f64,
    routing_multiplier: f64,
    memory: f64,
}

impl RowGain {
    fn weight_at(&self, scale: f64) -> f64 {
        self.fixed_weight + scale * self.plastic_weight
    }
}

fn continuous_gains(
    execution: &IterativeExecution,
    external_bound: f32,
    plastic_only: bool,
) -> Result<ContinuousGains, StabilityError> {
    let params = continuous_bound_params(execution)?;
    if params.activation != Activation::Tanh {
        return Err(StabilityError::UnsupportedDynamics);
    }
    if !external_bound.is_finite() || external_bound < 0.0 {
        return Err(StabilityError::InvalidExternalBound);
    }

    let edges = execution.edges();
    let routing = execution.config().routing;
    let mut weight_sums = vec![0.0_f64; edges.rows()];
    let mut fixed = vec![0.0_f64; edges.rows()];
    let mut gate_counts = vec![0_usize; edges.rows()];
    for (index, (&row, &channel)) in edges.targets().iter().zip(edges.channels()).enumerate() {
        let amplitude = edges.amplitude_at(index);
        if !edges.enabled()[index] {
            continue;
        }
        let row = row as usize;
        if channel == SignalChannel::Gate {
            gate_counts[row] += 1;
        } else if plastic_only
            && execution
                .network()
                .synapse(edges.synapse_ids()[index])
                .is_none_or(|synapse| !synapse.is_plastic())
        {
            fixed[row] += f64::from(amplitude).abs();
        } else {
            weight_sums[row] += f64::from(amplitude).abs();
        }
    }

    let largest_weight_sum = weight_sums
        .iter()
        .zip(&fixed)
        .map(|(weight, fixed)| weight + fixed)
        .fold(0.0, f64::max);
    let memory_offsets = execution.continuous_memory_offsets();
    let has_fixed_weights = fixed.iter().any(|&weight| weight > 0.0);
    let mut rows = Vec::new();
    let hard_routing = routing.incoming_budget.is_some()
        || (routing.mode == RoutingMode::Sparse && routing.sparsity_threshold > 0.0);
    let routing_gain = if hard_routing {
        None
    } else {
        let source_gain = match routing.mode {
            RoutingMode::Static => 0.0,
            _ => f64::from(routing.gate_gain).abs(),
        };
        let target_gain = if routing.mode == RoutingMode::Adaptive {
            f64::from(routing.adaptive_gain).abs()
        } else {
            0.0
        };
        // Each logistic is 1/4-Lipschitz. Multiplying factors in [0, 1]
        // adds their Lipschitz bounds, including the gate-only channels.
        let split = has_fixed_weights || !memory_offsets.is_empty();
        let mut row_gain = 0.0_f64;
        for (index, ((weight, fixed), gates)) in weight_sums
            .into_iter()
            .zip(fixed)
            .zip(gate_counts)
            .enumerate()
        {
            let gain = 1.0 + 0.25 * (source_gain + target_gain + gates as f64);
            row_gain = row_gain.max((fixed + weight) * gain);
            if split {
                let offset = memory_offsets
                    .get(&edges.neuron_ids()[index])
                    .copied()
                    .unwrap_or_default();
                rows.push(RowGain {
                    fixed_weight: fixed,
                    plastic_weight: weight,
                    routing_multiplier: gain,
                    memory: f64::from(params.memory + offset).abs(),
                });
            }
        }
        Some(row_gain)
    };
    Ok(ContinuousGains {
        params,
        memory_gain: f64::from(params.memory).abs(),
        incoming_weight: largest_weight_sum,
        routing_gain,
        rows,
        has_fixed_weights,
        has_memory_offsets: !memory_offsets.is_empty(),
    })
}

impl ContinuousGains {
    fn weights_at(&self, scale: f64) -> (f64, Option<f64>) {
        if self.rows.is_empty() {
            return (
                self.incoming_weight * scale,
                self.routing_gain.map(|gain| gain * scale),
            );
        }
        let (weight, gain) = self.rows.iter().fold((0.0_f64, 0.0_f64), |max, row| {
            let weight = row.weight_at(scale);
            (
                max.0.max(weight),
                max.1.max(weight * row.routing_multiplier),
            )
        });
        (weight, Some(gain))
    }

    fn bounds(&self, scale: f64, external_bound: f64, slow_scale: f64) -> StabilityBounds {
        let (weight, routing_gain) = self.weights_at(scale);
        let input_bound = weight + external_bound;
        let slow_bound = match self.params.slow {
            Some(slow) if slow.retention.abs() < 1.0 => Some(
                f64::from(slow.input_gain).abs() * input_bound
                    / (1.0 - f64::from(slow.retention).abs()),
            ),
            Some(_) => None,
            None => Some(0.0),
        };

        let contraction_factor = routing_gain.map(|gain| {
            if !self.has_memory_offsets {
                self.row_factor(self.memory_gain, gain, input_bound, slow_scale)
            } else {
                self.rows
                    .iter()
                    .map(|row| {
                        let weight = row.weight_at(scale);
                        self.row_factor(
                            row.memory,
                            weight * row.routing_multiplier,
                            weight + external_bound,
                            slow_scale,
                        )
                    })
                    .fold(0.0, f64::max)
            }
        });
        StabilityBounds {
            input_bound,
            slow_bound,
            contraction_factor,
        }
    }

    fn row_factor(
        &self,
        memory_gain: f64,
        row_gain: f64,
        input_bound: f64,
        slow_scale: f64,
    ) -> f64 {
        let params = self.params;
        let mut activity_gain = memory_gain + row_gain;
        let mut slow_gain = 0.0;
        if let Some(slow) = params.slow {
            let retention = f64::from(slow.retention).abs();
            let input_gain = f64::from(slow.input_gain).abs() * row_gain;
            slow_gain = retention + input_gain / slow_scale;
            activity_gain += f64::from(slow.coupling).abs() * (retention * slow_scale + input_gain);
        }
        if let Some(gate) = params.gate {
            let recurrent = f64::from(gate.recurrent).abs();
            let input = f64::from(gate.input).abs();
            let lower_score = f64::from(gate.bias) - recurrent - input * input_bound;
            let min_update = if lower_score >= 0.0 {
                1.0 / (1.0 + (-lower_score).exp())
            } else {
                let score_exp = lower_score.exp();
                score_exp / (1.0 + score_exp)
            };
            let gate_gain = 0.25 * (recurrent + input * row_gain);
            activity_gain =
                activity_gain.max(1.0 - min_update + min_update * activity_gain) + 2.0 * gate_gain;
        }
        activity_gain.max(slow_gain)
    }
}

/// Result of a deterministic solve under a constant external input.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FixedPointReport {
    pub steps: u32,
    pub target_reached: bool,
    /// Real-arithmetic a posteriori bound in the weighted state norm.
    pub estimated_error_bound: f64,
}

#[derive(Debug)]
pub enum FixedPointError {
    UnsupportedExecution,
    InvalidTolerance,
    Uncertified,
    Stability(StabilityError),
    Execution(IterativeError),
}

impl fmt::Display for FixedPointError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedExecution => formatter.write_str(
                "fixed-point iteration requires deterministic continuous dynamics and fixed halting",
            ),
            Self::InvalidTolerance => formatter.write_str("fixed-point tolerance must be finite and positive"),
            Self::Uncertified => formatter.write_str("no contraction bound below one is available"),
            Self::Stability(error) => error.fmt(formatter),
            Self::Execution(error) => error.fmt(formatter),
        }
    }
}

impl Error for FixedPointError {}

/// Repeats a constant input up to the configured step limit. Stops earlier
/// when `q / (1 - q)` times the last weighted state change reaches the
/// tolerance. The estimate uses the real-arithmetic model and excludes
/// floating-point execution error.
pub fn run_to_fixed_point(
    execution: &mut IterativeExecution,
    external: &[(NeuronId, f32)],
    tolerance: f64,
    slow_scale: f32,
) -> Result<FixedPointReport, FixedPointError> {
    if !tolerance.is_finite() || tolerance <= 0.0 {
        return Err(FixedPointError::InvalidTolerance);
    }
    if execution.config().halting.mode != HaltingMode::Fixed
        || !execution
            .continuous_params()
            .is_some_and(|params| params.noise.is_none())
    {
        return Err(FixedPointError::UnsupportedExecution);
    }

    let mut row_totals = vec![0.0_f64; execution.edges().rows()];
    for &(id, value) in external {
        let row = execution
            .edges()
            .row_of(id)
            .ok_or(FixedPointError::Execution(IterativeError::UnknownNeuron(
                id,
            )))?;
        if !value.is_finite() {
            return Err(FixedPointError::Stability(
                StabilityError::InvalidExternalBound,
            ));
        }
        row_totals[row] += f64::from(value).abs();
    }
    let exact_bound = row_totals.into_iter().fold(0.0, f64::max);
    let mut external_bound = exact_bound as f32;
    if f64::from(external_bound) < exact_bound {
        external_bound = external_bound.next_up();
    }
    let bounds = continuous_weighted_bounds(execution, external_bound, slow_scale)
        .map_err(FixedPointError::Stability)?;
    let factor = bounds
        .contraction_factor
        .filter(|&value| value < 1.0)
        .ok_or(FixedPointError::Uncertified)?;
    let multiplier = factor / (1.0 - factor);

    let limit = execution.config().halting.max_steps;
    execution
        .prepare_run()
        .map_err(FixedPointError::Execution)?;
    let mut previous_slow = execution.slow_states().to_vec();
    loop {
        let step = execution
            .step_impl(external, false)
            .map_err(FixedPointError::Execution)?;
        let slow_delta = execution
            .slow_states()
            .iter()
            .zip(&mut previous_slow)
            .map(|(&current, previous)| {
                let delta = (f64::from(current) - f64::from(*previous)).abs();
                *previous = current;
                delta
            })
            .fold(0.0, f64::max);
        let delta = f64::from(step.max_output_delta).max(slow_delta / f64::from(slow_scale));
        let estimated_error_bound = multiplier * delta;
        let target_reached = estimated_error_bound <= tolerance;
        if target_reached || step.step == limit {
            return Ok(FixedPointReport {
                steps: step.step,
                target_reached,
                estimated_error_bound,
            });
        }
    }
}

#[cfg(test)]
mod perturbation_tests {
    use super::{WeightPerturbationBounds, compare_gate_rank, fits_gate_budget};

    #[test]
    fn gate_ranks_match_candidate_removal_and_identity_ties() {
        let intervals = [(0.0, 0.5), (0.25, 0.5), (0.5, 0.75), (0.5, 0.5)];
        for use_upper in [false, true] {
            let mut ranks: Vec<_> = intervals.iter().enumerate()
                .map(|(edge, &(lower, upper))| (if use_upper { upper } else { lower }, edge))
                .filter(|&(value, _)| value > 0.0)
                .collect();
            ranks.sort_unstable_by(compare_gate_rank);
            for (edge, &(lower, upper)) in intervals.iter().enumerate() {
                let (endpoint, test) = if use_upper { (upper, lower) } else { (lower, upper) };
                let candidate = (test, edge);
                let outranking = ranks.iter().filter(|rank| {
                    rank.1 != edge && compare_gate_rank(rank, &candidate).is_lt()
                }).count();
                for limit in 1..=intervals.len() + 1 {
                    assert_eq!(
                        fits_gate_budget(candidate, endpoint, &ranks, limit),
                        outranking < limit,
                    );
                }
            }
        }
    }

    #[test]
    fn composed_error_budget_matches_stepwise_recurrence() {
        for gain in [0.0, 0.8, 1.0, 1.2] {
            let bounds = WeightPerturbationBounds {
                input_difference: 0.04,
                gain,
                step_difference: 0.05,
            };
            let mut expected = 0.1;
            for steps in 0..21 {
                assert!((bounds.error_after(0.1, steps) - expected).abs() < 1e-12);
                expected = gain * expected + 0.05;
            }
        }
        let no_error = WeightPerturbationBounds {
            input_difference: 0.0,
            gain: 2.0,
            step_difference: 0.0,
        };
        assert_eq!(no_error.error_after(0.0, 100_000), 0.0);
    }
}
