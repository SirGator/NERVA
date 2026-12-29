//! Synchronous iterative execution over the existing graph.
//!
//! One step advances every neuron analytically to the next timestamp,
//! aggregates the *previous* step's outputs through the existing synapses and
//! integrates them. Because every connection reads the previous step, cycles
//! need no special case: a backward edge re-activates an earlier layer one step
//! later, and the changed internal state can produce a different response.
//!
//! The event-driven [`Simulation`](crate::runtime::Simulation) is untouched.
//! Both modes share the graph, the neuron records and the numerical backend;
//! they differ only in how time and signals are organised.

mod fixed;

use std::{collections::BTreeMap, error::Error, fmt, num::NonZeroUsize, sync::Arc};

use crate::{
    compute::{ComputeBackend, ComputeError, CpuCompute, DenseNeuronBatch, FlatNeuronInputs},
    core::{
        Network, NetworkError, NeuronDynamicsState, NeuronError, NeuronId, SimTime, Spike,
        SynapseId,
        continuous::{ContinuousInput, ContinuousParams, ContinuousStep},
    },
    rng::DeterministicRng,
};

use super::{
    halting::{
        HaltReason, HaltScorer, HaltingConfig, HaltingController, HaltingDecision, HaltingError,
    },
    routing::{EdgeTable, RoutingConfig, RoutingError, SignalChannel, logistic},
    state::{OutputReadout, StepState},
    transmission::{TransmissionDynamics, TransmissionState},
};

/// Configuration of one iterative execution.
#[derive(Clone, Debug, PartialEq)]
pub struct IterativeConfig {
    /// Duration of one internal step in microseconds; must be at least one.
    pub step_us: u64,
    /// Termination control, including the hard step limit.
    pub halting: HaltingConfig,
    /// Gate computation for the next step.
    pub routing: RoutingConfig,
    /// Which state field is read as continuous output.
    pub readout: OutputReadout,
    /// Distance decay length for amplitudes, or `None` for full weights.
    pub decay_length: Option<f32>,
    /// Whether dynamical state carries over between two
    /// [`IterativeExecution::run`] calls. Timestamps always keep advancing.
    pub persistent_state: bool,
    /// Timestamp the first step starts from.
    pub start_time: SimTime,
}

impl Default for IterativeConfig {
    fn default() -> Self {
        Self {
            step_us: 1_000,
            halting: HaltingConfig::default(),
            routing: RoutingConfig::default(),
            readout: OutputReadout::default(),
            decay_length: None,
            persistent_state: true,
            start_time: SimTime::ZERO,
        }
    }
}

impl IterativeConfig {
    /// Rejects configurations that could never execute a step.
    pub fn validate(&self) -> Result<(), IterativeError> {
        if self.step_us == 0 {
            return Err(IterativeError::Config("step_us must be at least one"));
        }
        if let Some(decay) = self.decay_length
            && (!decay.is_finite() || decay <= 0.0)
        {
            return Err(IterativeError::Config(
                "decay_length must be finite and positive",
            ));
        }
        self.halting.validate().map_err(IterativeError::Halting)?;
        self.routing.validate().map_err(IterativeError::Routing)?;
        Ok(())
    }
}

/// Observation of one executed step.
#[derive(Clone, Debug, PartialEq)]
pub struct StepReport {
    /// Continuous cell parameters and transitions in neuron row order.
    pub continuous: Option<(ContinuousParams, Vec<ContinuousStep>)>,
    /// Number of steps executed so far, including this one.
    pub step: u32,
    /// Timestamp this step integrated at.
    pub time: SimTime,
    /// Largest absolute output change of this step.
    pub max_output_delta: f32,
    /// Spikes emitted during this step.
    pub spikes: Vec<Spike>,
    /// Whether the run continues.
    pub decision: HaltingDecision,
    /// Number of connections with a positive gate during this step.
    pub active_edges: usize,
    /// Number of connections whose amplitude was aggregated during this step.
    ///
    /// Gate channels and connections with a zero gate are skipped, so this is
    /// the number of edges that actually cost work in this step.
    pub aggregated_edges: usize,
    /// Neuron updates spent so far.
    pub updates: u64,
    /// Gates this step used, in edge order.
    ///
    /// A backward pass needs them to turn delivered amplitudes into weight and
    /// routing gradients; they are recorded instead of recomputed.
    pub gates: Vec<f32>,
    /// Amplitude every edge delivered during this step, in edge order.
    ///
    /// Gate channels and skipped connections deliver zero. The vector keeps
    /// full edge order. Continuous backward-only recording leaves it empty.
    pub delivered: Vec<f32>,
    /// Outputs after this step, in row order.
    pub outputs: Vec<f32>,
}

/// Result of one complete run.
#[derive(Clone, Debug, PartialEq)]
pub struct IterativeReport {
    /// Number of executed steps.
    pub steps: u32,
    /// Why the run stopped.
    pub halt: HaltReason,
    /// Per-step observations in execution order.
    pub step_reports: Vec<StepReport>,
    /// Outputs after the last step, in row order.
    pub outputs: Vec<f32>,
    /// Neuron updates spent by the whole run.
    pub updates: u64,
}

/// Summary of an iterative run without per-step observations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InferenceReport {
    pub steps: u32,
    pub halt: HaltReason,
    pub spikes: usize,
    pub updates: u64,
}

struct EdgeObservations {
    delivered: Vec<f32>,
    aggregated_edges: usize,
    active_edges: usize,
    transmission: Option<Box<TransmissionState>>,
}

#[derive(Clone, Copy, Default)]
struct StepOptions {
    record: bool,
    record_deliveries: bool,
    channel_scales: Option<[f32; 2]>,
}

impl StepOptions {
    fn recording(record: bool, record_deliveries: bool) -> Self {
        Self { record, record_deliveries, channel_scales: None }
    }
}

/// Coactivity opens the gate. Agreement with the stored trace reduces
/// redundant writes. Conflicting coactivity can revise the trace.
fn intrinsic_write(evidence: f32, trace: f32) -> f32 {
    let coactivity = ((evidence.abs() - 0.05) / 0.95).clamp(0.0, 1.0);
    let mismatch = (evidence - trace / 0.9).abs().min(1.0);
    coactivity * mismatch
}

fn bounded_trace_activity(row: &[f32]) -> Vec<f32> {
    row.iter().map(|x| x.clamp(-1.0, 1.0)).collect()
}

/// Optional local attenuation of the additive write, before trace clipping.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum WriteDamping {
    /// Keep the full gated write.
    #[default]
    Off,
    /// Halve every gated write.
    Half,
    /// Scale reinforcing writes by `1 / (1 + |trace| / 0.01)`.
    Agreement,
    /// Multiply a raw write `u` by `1 - d`, then update the edge state
    /// `d = 15/16 * (d + (1 - d) * |u| / (0.01 + |u|))`. The initial
    /// state is zero, including after a change of write coefficients.
    Depression,
}

/// Shared parameters for a local logistic write decision on each edge.
/// For signed coactivity `e` and prior trace `s`, set `z = s / (0.001 + |s|)`.
/// The features, in coefficient order, are `[1, |e|, |z|, e * z]`.
#[derive(Clone, Copy, Debug)]
pub struct SynapticWriteGate {
    coefficients: [f32; 4],
    damping: WriteDamping,
}

impl SynapticWriteGate {
    /// Accepts only finite coefficients in the inclusive range [-64, 64].
    pub fn new(coefficients: [f32; 4]) -> Result<Self, IterativeError> {
        if coefficients.iter().any(|c| !(-64.0..=64.0).contains(c)) {
            return Err(IterativeError::Config("invalid synaptic write gate coefficients"));
        }
        Ok(Self {
            coefficients,
            damping: WriteDamping::Off,
        })
    }

    /// Returns the parameters in feature order.
    pub fn coefficients(self) -> [f32; 4] {
        self.coefficients
    }

    /// Selects an optional damping rule without changing the logistic gate.
    pub fn with_damping(mut self, rule: WriteDamping) -> Self {
        self.damping = rule;
        self
    }

    /// Returns the damping rule, initially [`WriteDamping::Off`].
    pub fn damping(self) -> WriteDamping {
        self.damping
    }

    fn strength(self, evidence: f32, trace: f32) -> f32 {
        let [bias, activity, magnitude, agreement] = self.coefficients;
        let z = trace / (0.001 + trace.abs());
        logistic(bias + activity * evidence.abs() + magnitude * z.abs() + agreement * evidence * z)
    }
}

#[derive(Clone, Copy)]
enum WriteScale<'a> {
    Uniform(f32),
    PerSource(&'a [f32]),
}

impl WriteScale<'_> {
    fn valid(self, rows: usize) -> bool {
        let valid = |scale: &f32| (0.0..=1.0).contains(scale);
        match self {
            Self::Uniform(scale) => valid(&scale),
            Self::PerSource(scales) => scales.len() == rows && scales.iter().all(valid),
        }
    }

    fn for_source(self, source: usize) -> f32 {
        match self {
            Self::Uniform(scale) => scale,
            Self::PerSource(scales) => scales[source],
        }
    }
}

#[derive(Clone, Copy)]
enum TraceWrite {
    Explicit(f32),
    Intrinsic,
    Gated(SynapticWriteGate),
}

impl TraceWrite {
    fn strength(self, evidence: f32, trace: f32) -> f32 {
        match self {
            Self::Explicit(write) => write,
            Self::Intrinsic => intrinsic_write(evidence, trace),
            Self::Gated(gate) => gate.strength(evidence, trace),
        }
    }

    fn prepare(
        self,
        history: &mut Option<WriteDepression>,
        edges: usize,
    ) -> (WriteDamping, &mut [f32]) {
        let Self::Gated(gate) = self else {
            *history = None;
            return (WriteDamping::Off, &mut []);
        };
        if gate.damping() != WriteDamping::Depression {
            *history = None;
            return (gate.damping(), &mut []);
        }
        let state = history.get_or_insert_with(|| WriteDepression {
            coefficients: gate.coefficients(),
            values: vec![0.0; edges],
        });
        if state.coefficients != gate.coefficients() {
            state.coefficients = gate.coefficients();
            state.values.fill(0.0);
        }
        (WriteDamping::Depression, &mut state.values)
    }
}

#[derive(Clone)]
struct WriteDepression {
    coefficients: [f32; 4],
    values: Vec<f32>,
}

/// Shared local read parameters for transient synaptic gains. At every
/// internal step, the features are `[1, |x|, |y|, |t|, p*x*y*t]` with
/// previous source and target activities clamped to [-1, 1], trace
/// `t = s / 0.9`, and signed channel polarity `p`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SynapticReadGate {
    coefficients: [f32; 5],
}

impl SynapticReadGate {
    /// Accepts only finite coefficients in the inclusive range [-64, 64].
    pub fn new(coefficients: [f32; 5]) -> Result<Self, IterativeError> {
        if coefficients.iter().any(|c| !(-64.0..=64.0).contains(c)) {
            return Err(IterativeError::Config("invalid synaptic read gate coefficients"));
        }
        Ok(Self { coefficients })
    }

    /// Returns the parameters in feature order.
    pub fn coefficients(self) -> [f32; 5] {
        self.coefficients
    }

    fn strength(self, pre: f32, post: f32, trace: f32, channel: SignalChannel) -> f32 {
        let [bias, source, target, magnitude, agreement] = self.coefficients;
        let x = pre.clamp(-1.0, 1.0);
        let y = post.clamp(-1.0, 1.0);
        let t = trace / 0.9;
        let p = match channel {
            SignalChannel::Excitatory => 1.0,
            SignalChannel::Inhibitory => -1.0,
            SignalChannel::Gate => 0.0,
        };
        logistic(bias + source * x.abs() + target * y.abs() + magnitude * t.abs()
            + agreement * p * x * y * t)
    }
}

#[cfg(test)]
mod intrinsic_trace_tests {
    use super::{SignalChannel, SynapticReadGate, SynapticWriteGate, intrinsic_write, logistic};

    #[test]
    fn local_gate_distinguishes_silence_agreement_and_conflict() {
        assert_eq!(intrinsic_write(0.0, 0.8), 0.0);
        assert_eq!(intrinsic_write(0.8, 0.9 * 0.8), 0.0);
        assert!(intrinsic_write(0.8, -0.72) > intrinsic_write(0.8, 0.0));
    }

    #[test]
    fn parameterized_gate_respects_feature_order_and_polarity() {
        let neutral = SynapticWriteGate::new([0.0; 4]).unwrap();
        let gate = SynapticWriteGate::new([1.0, -2.0, 3.0, -4.0]).unwrap();
        // |e| = 1/4, |z| = 1/2. Agreement reduces the write strength here.
        for sign in [-1.0, 1.0] {
            assert_eq!(neutral.strength(0.25, sign * 0.001), 0.5);
            assert_eq!(gate.strength(0.25, 0.0), logistic(0.5));
            assert_eq!(gate.strength(sign * 0.25, sign * 0.001), logistic(1.5));
            assert_eq!(gate.strength(sign * 0.25, -sign * 0.001), logistic(2.5));
        }
    }

    #[test]
    fn parameterized_gate_checks_every_coefficient_and_stays_bounded() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -64.01, 64.01] {
            for index in 0..4 {
                let mut coefficients = [0.0; 4];
                coefficients[index] = invalid;
                assert!(SynapticWriteGate::new(coefficients).is_err());
            }
        }
        for limit in [-64.0, 64.0] {
            let gate = SynapticWriteGate::new([limit; 4]).unwrap();
            assert_eq!(gate.coefficients(), [limit; 4]);
            assert!((0.0..=1.0).contains(&gate.strength(1.0, 0.9)));
        }
    }

    #[test]
    fn read_gate_uses_bounded_pre_and_post_activity_and_signed_trace() {
        use SignalChannel::{Excitatory, Gate, Inhibitory};
        let coefficients = [1.0, 2.0, -3.0, 4.0, 8.0];
        let gate = SynapticReadGate::new(coefficients).unwrap();
        assert_eq!(gate.coefficients(), coefficients);
        assert_eq!(gate.strength(0.25, -2.0, 0.45, Excitatory), logistic(-0.5));
        assert_eq!(gate.strength(0.25, -2.0, 0.45, Inhibitory), logistic(1.5));
        assert_eq!(gate.strength(0.25, -2.0, -0.45, Excitatory), logistic(1.5));
        assert_eq!(gate.strength(0.25, -2.0, 0.45, Gate), logistic(0.5));
        assert_eq!(gate.strength(-2.0, 0.0, 0.0, Excitatory), logistic(3.0));
    }

    #[test]
    fn read_gate_validates_all_five_coefficients() {
        for invalid in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -64.01, 64.01] {
            for index in 0..5 {
                let mut coefficients = [0.0; 5];
                coefficients[index] = invalid;
                assert!(SynapticReadGate::new(coefficients).is_err());
            }
        }
        for limit in [-64.0, 64.0] {
            let gate = SynapticReadGate::new([limit; 5]).unwrap();
            let r = gate.strength(1.0, 1.0, 0.9, SignalChannel::Excitatory);
            assert!((0.0..=1.0).contains(&r));
        }
    }
}

/// Second execution mode over one authoritative graph.
pub struct IterativeExecution {
    network: Arc<Network>,
    network_edited: bool,
    continuous: Option<ContinuousParams>,
    bias_offsets: Arc<BTreeMap<NeuronId, f32>>,
    memory_offsets: Arc<BTreeMap<NeuronId, f32>>,
    slow_retention_offsets: Arc<BTreeMap<NeuronId, f32>>,
    slow: Vec<f32>,
    synaptic_trace: Vec<f32>,
    depression: Option<WriteDepression>,
    trace_read: bool,
    read_gate: Option<SynapticReadGate>,
    transmission: Option<Box<TransmissionState>>,
    noise_rng: DeterministicRng,
    config: IterativeConfig,
    edges: Arc<EdgeTable>,
    channels: BTreeMap<SynapseId, SignalChannel>,
    controller: HaltingController,
    backend: Box<dyn ComputeBackend>,
    state: StepState,
    snapshot: BTreeMap<NeuronId, NeuronDynamicsState>,
    scorer: Option<Box<dyn HaltScorer>>,
}

/// Compact state at the boundary before a continuous run. It stores one
/// activity row and, when present, one slow-state row per neuron. Static
/// topology and parameter offsets are shared with the originating execution.
pub struct ContinuousReplayPoint {
    edges: Arc<EdgeTable>,
    config: IterativeConfig,
    params: ContinuousParams,
    bias_offsets: Arc<BTreeMap<NeuronId, f32>>,
    memory_offsets: Arc<BTreeMap<NeuronId, f32>>,
    slow_retention_offsets: Arc<BTreeMap<NeuronId, f32>>,
    time: SimTime,
    outputs: Vec<f32>,
    slow: Vec<f32>,
    synaptic_trace: Vec<f32>,
    depression: Option<WriteDepression>,
    trace_read: bool,
    read_gate: Option<SynapticReadGate>,
    transmission: Option<Box<TransmissionState>>,
    noise_rng: DeterministicRng,
}

/// Complete boundary inside an uninterrupted continuous trajectory.
/// A run boundary alone would restart step accounting and lose the
/// previous observation. The topology remains shared by reference.
pub struct ContinuousTickPoint {
    point: ContinuousReplayPoint,
    step: u32,
    previous: Vec<f32>,
}

impl ContinuousTickPoint {
    /// Diagnostic intervention on a saved branch. Copy both adjacent
    /// activity rows and the optional slow state for each selected cell.
    /// The mask follows `IterativeExecution::neuron_ids`. Both points must
    /// come from the same immutable graph at the same clock and step.
    ///
    /// The recipient retains all edge state, transmission and random stream.
    /// Restoring the point reconstructs routing from the mixed outputs.
    /// Pulse buffers and release detectors managed by callers are untouched.
    /// A failed check leaves both points unchanged.
    pub fn copy_cells_from(
        &mut self,
        donor: &Self,
        selected: &[bool],
    ) -> Result<(), IterativeError> {
        let dst = &mut self.point;
        let src = &donor.point;
        src.validate_for(
            &dst.edges,
            &dst.config,
            Some(dst.params),
            &dst.bias_offsets,
            &dst.memory_offsets,
            &dst.slow_retention_offsets,
        )?;
        if dst.time != src.time || self.step != donor.step || selected.len() != dst.outputs.len() {
            return Err(IterativeError::Config(
                "cell transfer needs aligned continuous points and one selection per neuron",
            ));
        }
        for (i, &copy) in selected.iter().enumerate() {
            if copy {
                dst.outputs[i] = src.outputs[i];
                self.previous[i] = donor.previous[i];
                if !dst.slow.is_empty() {
                    dst.slow[i] = src.slow[i];
                }
            }
        }
        Ok(())
    }
}

impl ContinuousReplayPoint {
    fn validate_for(
        &self,
        edges: &Arc<EdgeTable>,
        config: &IterativeConfig,
        params: Option<ContinuousParams>,
        bias_offsets: &Arc<BTreeMap<NeuronId, f32>>,
        memory_offsets: &Arc<BTreeMap<NeuronId, f32>>,
        slow_retention_offsets: &Arc<BTreeMap<NeuronId, f32>>,
    ) -> Result<(), IterativeError> {
        if !Arc::ptr_eq(edges, &self.edges)
            || *config != self.config
            || params != Some(self.params)
            || !Arc::ptr_eq(bias_offsets, &self.bias_offsets)
            || !Arc::ptr_eq(memory_offsets, &self.memory_offsets)
            || !Arc::ptr_eq(slow_retention_offsets, &self.slow_retention_offsets)
        {
            return Err(IterativeError::Config(
                "replay point does not match the continuous execution",
            ));
        }
        Ok(())
    }

    fn run_start(&self) -> StepState {
        let gates = self.edges.gates(&self.config.routing, &self.outputs);
        StepState::at_run_start(self.time, self.outputs.clone(), gates)
    }
}

/// Shared continuous topology and configuration for independent zero-state lanes.
pub struct ContinuousExecutionTemplate {
    network: Arc<Network>,
    network_edited: bool,
    edges: Arc<EdgeTable>,
    config: IterativeConfig,
    params: ContinuousParams,
    channels: BTreeMap<SynapseId, SignalChannel>,
    bias_offsets: Arc<BTreeMap<NeuronId, f32>>,
    memory_offsets: Arc<BTreeMap<NeuronId, f32>>,
    slow_retention_offsets: Arc<BTreeMap<NeuronId, f32>>,
    initial_gates: Vec<f32>,
    read_gate: Option<SynapticReadGate>,
    transmission: Option<TransmissionDynamics>,
}

impl ContinuousExecutionTemplate {
    /// Starts an independent lane. Mutating a lane's graph detaches its copy.
    pub fn spawn(&self, noise_seed: u64) -> Result<IterativeExecution, IterativeError> {
        let state = StepState::at_run_start(
            self.config.start_time,
            vec![0.0; self.edges.rows()],
            self.initial_gates.clone(),
        );
        let slow = if self.params.slow.is_some() {
            vec![0.0; self.edges.rows()]
        } else {
            Vec::new()
        };
        let transmission = self.transmission.map(|cfg| TransmissionState::zero(cfg, &self.edges));
        self.spawn_lane(state, slow, DeterministicRng::new(noise_seed), transmission)
    }

    /// Starts a CPU lane from a compatible boundary without allocating a
    /// separate zero-state lane first.
    pub fn spawn_from_replay(
        &self,
        point: &ContinuousReplayPoint,
    ) -> Result<IterativeExecution, IterativeError> {
        point.validate_for(
            &self.edges,
            &self.config,
            Some(self.params),
            &self.bias_offsets,
            &self.memory_offsets,
            &self.slow_retention_offsets,
        )?;
        let mut lane = self.spawn_lane(
            point.run_start(), point.slow.clone(), point.noise_rng, point.transmission.clone(),
        )?;
        lane.synaptic_trace.clone_from(&point.synaptic_trace);
        lane.depression.clone_from(&point.depression);
        lane.trace_read = point.trace_read;
        lane.read_gate = point.read_gate;
        Ok(lane)
    }

    fn spawn_lane(
        &self,
        state: StepState,
        slow: Vec<f32>,
        noise_rng: DeterministicRng,
        transmission: Option<Box<TransmissionState>>,
    ) -> Result<IterativeExecution, IterativeError> {
        let config = self.config.clone();
        let controller = HaltingController::new(config.halting)?;
        Ok(IterativeExecution {
            network: Arc::clone(&self.network),
            network_edited: self.network_edited,
            continuous: Some(self.params),
            bias_offsets: self.bias_offsets.clone(),
            memory_offsets: self.memory_offsets.clone(),
            slow_retention_offsets: self.slow_retention_offsets.clone(),
            slow,
            synaptic_trace: Vec::new(),
            depression: None,
            trace_read: false,
            read_gate: self.read_gate,
            transmission,
            noise_rng,
            config,
            edges: Arc::clone(&self.edges),
            channels: self.channels.clone(),
            controller,
            backend: Box::new(CpuCompute),
            state,
            snapshot: BTreeMap::new(),
            scorer: None,
        })
    }
}

impl IterativeExecution {
    /// Builds an execution from a graph and a validated configuration.
    pub fn new(network: Network, config: IterativeConfig) -> Result<Self, IterativeError> {
        Self::build(network, config, None)
    }

    /// Builds a continuous execution over the same graph with zero initial activity.
    pub fn new_continuous(
        network: Network,
        config: IterativeConfig,
        params: ContinuousParams,
    ) -> Result<Self, IterativeError> {
        Self::build(network, config, Some(params))
    }

    fn build(
        network: Network,
        config: IterativeConfig,
        continuous: Option<ContinuousParams>,
    ) -> Result<Self, IterativeError> {
        config.validate()?;
        let channels = BTreeMap::new();
        let edges = EdgeTable::from_network(&network, config.decay_length, &channels)?;
        let controller = HaltingController::new(config.halting)?;
        // Continuous cells reset from their parameterization and never restore
        // the spiking membrane snapshot. Keep only the relevant initial state.
        let (snapshot, outputs, slow) = if let Some(params) = continuous {
            Self::validate_continuous(params)?;
            let slow = if params.slow.is_some() { vec![0.0; edges.rows()] } else { Vec::new() };
            (BTreeMap::new(), vec![0.0; edges.rows()], slow)
        } else {
            let snapshot = network.neurons()
                .map(|neuron| (neuron.id(), neuron.numerical_state()))
                .collect();
            (snapshot, read_outputs(&network, &edges, config.readout), Vec::new())
        };
        let gates = edges.gates(&config.routing, &outputs);
        let state = StepState::at_run_start(config.start_time, outputs, gates);

        Ok(Self {
            network: Arc::new(network),
            network_edited: false,
            continuous,
            bias_offsets: Arc::default(),
            memory_offsets: Arc::default(),
            slow_retention_offsets: Arc::default(),
            slow,
            synaptic_trace: Vec::new(),
            depression: None,
            trace_read: false,
            read_gate: None,
            transmission: None,
            noise_rng: DeterministicRng::new(0),
            config,
            edges: Arc::new(edges),
            channels,
            controller,
            backend: Box::new(CpuCompute),
            state,
            snapshot,
            scorer: None,
        })
    }

    /// Captures the current immutable graph for reuse by independent lanes.
    /// A learned halting scorer belongs to its execution and must be
    /// configured separately on each spawned lane.
    pub fn continuous_template(&self) -> Result<ContinuousExecutionTemplate, IterativeError> {
        let params = self.continuous.ok_or(IterativeError::Config(
            "continuous template requires continuous dynamics",
        ))?;
        let initial_gates = self.edges.gates(&self.config.routing, &vec![0.0; self.edges.rows()]);
        Ok(ContinuousExecutionTemplate {
            network: Arc::clone(&self.network),
            network_edited: self.network_edited,
            edges: Arc::clone(&self.edges),
            config: self.config.clone(),
            params,
            channels: self.channels.clone(),
            bias_offsets: self.bias_offsets.clone(),
            memory_offsets: self.memory_offsets.clone(),
            slow_retention_offsets: self.slow_retention_offsets.clone(),
            initial_gates,
            read_gate: self.read_gate,
            transmission: self.transmission_dynamics(),
        })
    }

    /// Captures the state needed to replay the next continuous run.
    pub fn continuous_replay_point(&self) -> Result<ContinuousReplayPoint, IterativeError> {
        let params = self.continuous.ok_or(IterativeError::Config(
            "replay point requires continuous dynamics",
        ))?;
        if self.config.halting.mode == super::HaltingMode::Learned {
            return Err(IterativeError::Config("replay point does not capture a learned halting scorer"));
        }
        Ok(ContinuousReplayPoint {
            edges: Arc::clone(&self.edges),
            config: self.config.clone(),
            params,
            bias_offsets: Arc::clone(&self.bias_offsets),
            memory_offsets: Arc::clone(&self.memory_offsets),
            slow_retention_offsets: Arc::clone(&self.slow_retention_offsets),
            time: self.state.time(),
            outputs: self.state.outputs().to_vec(),
            slow: self.slow.clone(),
            synaptic_trace: self.synaptic_trace.clone(),
            depression: self.depression.clone(),
            trace_read: self.trace_read,
            read_gate: self.read_gate,
            transmission: self.transmission.clone(),
            noise_rng: self.noise_rng,
        })
    }

    /// Capture the current continuous state without starting another run.
    pub fn continuous_tick_point(&self) -> Result<ContinuousTickPoint, IterativeError> {
        Ok(ContinuousTickPoint {
            point: self.continuous_replay_point()?,
            step: self.state.step(),
            previous: self.state.previous_outputs().to_vec(),
        })
    }

    /// Rewind a diagnostic branch, including absolute time and both
    /// adjacent activity rows. The caller must also restore any external
    /// pulse line and local release history before taking another step.
    pub fn restore_continuous_tick_point(
        &mut self,
        point: &ContinuousTickPoint,
    ) -> Result<(), IterativeError> {
        self.restore_continuous_replay_point(&point.point)?;
        self.state.restore_history(point.step, &point.previous);
        Ok(())
    }

    /// Restores a boundary for the next run. Gates are reconstructed from
    /// activity and the step counter restarts. Replay requires the same
    /// numerical backend and immutable execution configuration.
    pub fn restore_continuous_replay_point(
        &mut self,
        point: &ContinuousReplayPoint,
    ) -> Result<(), IterativeError> {
        point.validate_for(
            &self.edges,
            &self.config,
            self.continuous,
            &self.bias_offsets,
            &self.memory_offsets,
            &self.slow_retention_offsets,
        )?;
        self.state = point.run_start();
        self.slow.clone_from(&point.slow);
        self.synaptic_trace.clone_from(&point.synaptic_trace);
        self.depression.clone_from(&point.depression);
        self.trace_read = point.trace_read;
        self.read_gate = point.read_gate;
        self.transmission.clone_from(&point.transmission);
        self.noise_rng = point.noise_rng;
        Ok(())
    }

    /// Install a bounded transient gain per edge in edge-table order.
    /// This state belongs to the lane and is separate from network weights.
    pub fn set_synaptic_trace(&mut self, trace: Vec<f32>) -> Result<(), IterativeError> {
        if self.continuous.is_none() || trace.len() != self.edges.len()
            || trace.iter().any(|value| !(-0.9..=0.9).contains(value))
        {
            return Err(IterativeError::Config("invalid continuous synaptic trace"));
        }
        self.synaptic_trace = trace;
        Ok(())
    }

    /// Test the causal contribution of the transient edge gains. Only the
    /// trace buffers trade places. Both live graphs keep their own weights,
    /// dynamics, write depression, routing and read settings. Identical
    /// layouts are necessary for the elementwise correspondence. Callers
    /// control the preceding stimuli and any other experimental differences.
    pub fn exchange_synaptic_traces(&mut self, other: &mut Self) -> Result<(), IterativeError> {
        if self.continuous.is_none() || other.continuous.is_none()
            || self.state.time() != other.state.time()
            || !self.matches_trace_layout(other)
        {
            return Err(IterativeError::Config("trace exchange needs aligned continuous lanes"));
        }
        std::mem::swap(&mut self.synaptic_trace, &mut other.synaptic_trace);
        Ok(())
    }

    pub(crate) fn matches_trace_layout(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.edges, &other.edges) || self.edges.same_layout(&other.edges)
    }

    /// Enable trace modulation during reads, independently of trace writes.
    pub fn set_synaptic_trace_read(&mut self, enabled: bool) {
        self.trace_read = enabled;
    }

    /// Whether reads currently use the transient edge state.
    pub fn synaptic_trace_read(&self) -> bool {
        self.trace_read
    }

    /// Configures the gain `1 + r * trace` during enabled reads. With
    /// `None` the full trace is read. This leaves the read flag, stored
    /// traces and write rule unchanged.
    pub fn set_synaptic_read_gate(&mut self, gate: Option<SynapticReadGate>) {
        self.read_gate = gate;
    }

    /// Returns the local read configuration, independent of the read flag.
    pub fn synaptic_read_gate(&self) -> Option<SynapticReadGate> {
        self.read_gate
    }

    /// Install local transmission dynamics for continuous inference and
    /// clear their history. Zero strengths select the original path.
    pub fn set_transmission_dynamics(
        &mut self,
        config: Option<TransmissionDynamics>,
    ) -> Result<(), IterativeError> {
        if self.continuous.is_none() {
            return Err(IterativeError::Config("transmission dynamics require continuous cells"));
        }
        self.transmission = config
            .filter(|cfg| cfg.coefficients() != [0.0; 4])
            .map(|cfg| TransmissionState::zero(cfg, &self.edges));
        Ok(())
    }

    /// Returns the active transmission rule, or None for ordinary aggregation.
    pub fn transmission_dynamics(&self) -> Option<TransmissionDynamics> {
        self.transmission.as_ref().map(|state| state.config)
    }

    /// Access the transient edge state in edge-table order.
    pub fn synaptic_trace(&self) -> &[f32] {
        &self.synaptic_trace
    }

    /// Per-edge depression after the last depressed write. Empty before
    /// the first such write, after clearing or after any other write rule.
    /// Pure reads and neuronal resets preserve this state.
    pub fn write_depression(&self) -> &[f32] {
        self.depression.as_ref().map_or(&[], |state| &state.values)
    }

    /// Clear edge memory independently of the neuron reset.
    pub fn clear_synaptic_trace(&mut self) {
        self.synaptic_trace.clear();
        self.depression = None;
    }

    /// Apply a bounded local write at a token boundary. Inputs are
    /// normalized activity rows for consecutive token boundaries.
    pub fn advance_synaptic_trace(
        &mut self, previous: &[f32], current: &[f32], retention: f32, write: f32,
    ) -> Result<(), IterativeError> {
        if !(0.0..=1.0).contains(&write) {
            return Err(IterativeError::Config("invalid synaptic trace write strength"));
        }
        self.update_synaptic_trace(
            [previous, current], retention, TraceWrite::Explicit(write),
            WriteScale::Uniform(1.0), None, |_, _, _, _| {},
        )
    }

    /// Write once between saved raw outputs and the lane's current outputs.
    /// Both activity rows are clamped to [-1, 1] as in [`Self::run_gated_trace`].
    /// No inference step is taken and the trace read flag is unchanged.
    ///
    /// Retention and depression advance once per **write call**, independently
    /// of the number of intervening ticks. Depression uses the raw gated write
    /// even at scale zero. The scale in [0, 1] multiplies only the damped
    /// additive change. The observer receives the edge index, old trace,
    /// raw gated write and scaled change before trace clipping.
    pub fn advance_gated_trace_observed(
        &mut self,
        previous: &[f32],
        retention: f32,
        gate: SynapticWriteGate,
        scale: f32,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<(), IterativeError> {
        self.advance_gated_rows(previous, retention, gate, WriteScale::Uniform(scale), None, observe)
    }

    /// Write only edges whose source neuron is selected in output row order.
    /// This is [`Self::advance_gated_trace_observed`] with retention one and
    /// damping off. Existing depression is incompatible with a partial write.
    /// Unselected edges keep their exact bits and produce no observation.
    /// With no selected source, even an unallocated trace stays untouched.
    pub fn advance_gated_sources_observed(
        &mut self,
        previous: &[f32],
        selected: &[bool],
        gate: SynapticWriteGate,
        scale: f32,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<(), IterativeError> {
        self.advance_gated_rows(
            previous, 1.0, gate, WriteScale::Uniform(scale), Some(selected), observe,
        )
    }

    /// Like [`Self::advance_gated_sources_observed`] with a separate additive
    /// scale per source neuron in output row order. All scales must be finite
    /// and in [0, 1], including those of unselected sources. A selected edge
    /// with scale zero still reports its raw write and zero scaled change.
    pub fn advance_modulated_sources_observed(
        &mut self,
        previous: &[f32],
        selected: &[bool],
        gate: SynapticWriteGate,
        scales: &[f32],
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<(), IterativeError> {
        self.advance_gated_rows(
            previous, 1.0, gate, WriteScale::PerSource(scales), Some(selected), observe,
        )
    }

    fn advance_gated_rows(
        &mut self,
        previous: &[f32],
        retention: f32,
        gate: SynapticWriteGate,
        scale: WriteScale<'_>,
        selected: Option<&[bool]>,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<(), IterativeError> {
        if let Some(mask) = selected
            && (mask.len() != self.edges.rows()
                || gate.damping() != WriteDamping::Off
                || self.depression.is_some())
        {
            return Err(IterativeError::Config("invalid source-selective synaptic write"));
        }
        if previous.len() != self.edges.rows() || previous.iter().any(|x| !x.is_finite()) {
            return Err(IterativeError::Config("invalid previous activity for synaptic write"));
        }
        self.update_synaptic_trace(
            [&bounded_trace_activity(previous), &bounded_trace_activity(self.state.outputs())],
            retention,
            TraceWrite::Gated(gate),
            scale,
            selected,
            observe,
        )
    }

    /// Run one input boundary and let each edge decide its own write strength.
    /// Reads use the prior trace. A write becomes visible at the next boundary.
    pub fn run_intrinsic_trace(
        &mut self,
        external: &[(NeuronId, f32)],
        retention: f32,
    ) -> Result<InferenceReport, IterativeError> {
        self.run_local_trace(external, retention, TraceWrite::Intrinsic, |_, _, _, _| {})
    }

    /// Read the prior trace throughout this run, then write once per edge
    /// using the shared parameters and local boundary activities.
    pub fn run_gated_trace(
        &mut self,
        external: &[(NeuronId, f32)],
        retention: f32,
        gate: SynapticWriteGate,
    ) -> Result<InferenceReport, IterativeError> {
        self.run_gated_trace_observed(external, retention, gate, |_, _, _, _| {})
    }

    /// As [`Self::run_gated_trace`], reporting each edge index, prior trace,
    /// raw gated write and effective additive write before trace clipping.
    pub fn run_gated_trace_observed(
        &mut self,
        external: &[(NeuronId, f32)],
        retention: f32,
        gate: SynapticWriteGate,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<InferenceReport, IterativeError> {
        self.run_local_trace(external, retention, TraceWrite::Gated(gate), observe)
    }

    fn run_local_trace(
        &mut self,
        external: &[(NeuronId, f32)],
        retention: f32,
        rule: TraceWrite,
        observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<InferenceReport, IterativeError> {
        if self.continuous.is_none() || !(0.0..=1.0).contains(&retention) {
            return Err(IterativeError::Config("invalid intrinsic synaptic trace run"));
        }
        let previous = if self.config.persistent_state {
            bounded_trace_activity(self.state.outputs())
        } else {
            vec![0.0; self.edges.rows()]
        };
        let old_read = std::mem::replace(&mut self.trace_read, true);
        let report = self.run_inference(external);
        self.trace_read = old_read;
        let report = report?;
        let current = bounded_trace_activity(self.state.outputs());
        self.update_synaptic_trace(
            [&previous, &current], retention, rule, WriteScale::Uniform(1.0), None, observe,
        )?;
        Ok(report)
    }

    fn update_synaptic_trace(
        &mut self,
        [previous, current]: [&[f32]; 2],
        retention: f32,
        rule: TraceWrite,
        scale: WriteScale<'_>,
        selected: Option<&[bool]>,
        mut observe: impl FnMut(usize, f32, f32, f32),
    ) -> Result<(), IterativeError> {
        if self.continuous.is_none() || !(0.0..=1.0).contains(&retention)
            || !scale.valid(self.edges.rows())
            || [previous, current].into_iter().any(|row| row.len() != self.edges.rows()
                || row.iter().any(|x| !(-1.0..=1.0).contains(x)))
        {
            return Err(IterativeError::Config("invalid synaptic trace update"));
        }
        if let Some(mask) = selected
            && (!mask.contains(&true) || (self.synaptic_trace.is_empty()
                && !self.edges.sources().iter().any(|&i| mask[i as usize])))
        {
            return Ok(());
        }
        self.synaptic_trace.resize(self.edges.len(), 0.0);
        let (damping, depression) = rule.prepare(&mut self.depression, self.edges.len());
        for (edge, trace) in self.synaptic_trace.iter_mut().enumerate() {
            let source = self.edges.sources()[edge] as usize;
            if selected.is_some_and(|mask| !mask[source]) {
                continue;
            }
            let channel = self.edges.channels()[edge];
            let raw = if !self.edges.enabled()[edge] {
                0.0
            } else {
                let sign = match channel {
                    SignalChannel::Excitatory => 1.0,
                    SignalChannel::Inhibitory => -1.0,
                    SignalChannel::Gate => 0.0,
                };
                let pre = previous[source];
                let post = current[self.edges.targets()[edge] as usize];
                let evidence = sign * pre * post;
                rule.strength(evidence, *trace) * (0.225 * sign * pre * post)
            };
            let change = match damping {
                WriteDamping::Off => raw,
                WriteDamping::Half => raw / 2.0,
                WriteDamping::Agreement if raw * *trace > 0.0 => raw / (1.0 + trace.abs() / 0.01),
                WriteDamping::Agreement => raw,
                WriteDamping::Depression => {
                    let d = &mut depression[edge];
                    let available = 1.0 - *d;
                    let q = raw.abs() / (0.01 + raw.abs());
                    *d = (15.0 / 16.0) * (*d + available * q);
                    available * raw
                }
            };
            let change = change * scale.for_source(source);
            observe(edge, *trace, raw, change);
            *trace = (retention * *trace + change).clamp(-0.9, 0.9);
        }
        Ok(())
    }

    /// Returns the parameters shared by the continuous cells.
    pub fn continuous_params(&self) -> Option<ContinuousParams> {
        self.continuous
    }

    /// Updates the shared parameters without resetting activity.
    pub fn set_continuous_params(
        &mut self,
        params: ContinuousParams,
    ) -> Result<(), IterativeError> {
        if self.continuous.is_none() {
            return Err(IterativeError::Config("execution has no continuous cells"));
        }
        Self::validate_continuous(params)?;
        Self::validate_slow_retention_offsets(params, &self.slow_retention_offsets)?;
        if self.bias_offsets.values().any(|offset| !(params.bias + offset).is_finite())
            || self.memory_offsets.values().any(|offset| !(params.memory + offset).is_finite())
        {
            return Err(IterativeError::Config("non-finite continuous parameter after offset"));
        }
        if params.slow.is_some() {
            self.slow.resize(self.edges.rows(), 0.0);
        } else {
            self.slow.clear();
        }
        self.continuous = Some(params);
        Ok(())
    }

    /// Slow states in the same row order as the observable activities.
    pub fn slow_states(&self) -> &[f32] {
        &self.slow
    }

    /// State of the noise stream for seeding and exact replay.
    pub fn noise_stream_state(&self) -> u64 {
        self.noise_rng.state()
    }

    /// Seeds the noise stream or resumes a previously captured stream state.
    /// Resetting neuronal activity leaves this stream at its current position.
    pub fn set_noise_stream_state(&mut self, state: u64) {
        self.noise_rng = DeterministicRng::new(state);
    }

    fn validate_continuous(params: ContinuousParams) -> Result<(), IterativeError> {
        if !params.is_finite() {
            return Err(IterativeError::Config(
                "continuous parameters must be finite",
            ));
        }
        if !params.is_valid() {
            return Err(IterativeError::Config(
                "noise deviation must be nonnegative",
            ));
        }
        Ok(())
    }

    /// Replaces the additional continuous bias per neuron. Unlisted rows
    /// retain just the shared bias. The change leaves runtime activity intact.
    pub fn set_continuous_bias_offsets(
        &mut self,
        offsets: BTreeMap<NeuronId, f32>,
    ) -> Result<(), IterativeError> {
        let params = self.continuous.ok_or(IterativeError::Config(
            "bias offsets require continuous dynamics",
        ))?;
        for (&id, &offset) in &offsets {
            if self.edges.row_of(id).is_none() {
                return Err(IterativeError::UnknownNeuron(id));
            }
            if !(params.bias + offset).is_finite() {
                return Err(IterativeError::Config("non-finite continuous bias"));
            }
        }
        self.bias_offsets = Arc::new(offsets);
        Ok(())
    }

    /// Additional continuous biases indexed by stable neuron identity.
    pub fn continuous_bias_offsets(&self) -> &BTreeMap<NeuronId, f32> {
        &self.bias_offsets
    }

    /// Replaces the additive offsets on the shared continuous state factor.
    pub fn set_continuous_memory_offsets(
        &mut self,
        offsets: BTreeMap<NeuronId, f32>,
    ) -> Result<(), IterativeError> {
        let params = self.continuous.ok_or(IterativeError::Config(
            "memory offsets require continuous dynamics",
        ))?;
        for (&id, &offset) in &offsets {
            if self.edges.row_of(id).is_none() {
                return Err(IterativeError::UnknownNeuron(id));
            }
            if !(params.memory + offset).is_finite() {
                return Err(IterativeError::Config("non-finite continuous state factor"));
            }
        }
        self.memory_offsets = Arc::new(offsets);
        Ok(())
    }

    /// Additional state factors indexed by stable neuron identity.
    pub fn continuous_memory_offsets(&self) -> &BTreeMap<NeuronId, f32> {
        &self.memory_offsets
    }

    /// Replaces the additive offsets on the shared slow retention.
    /// The shared retention and all effective retentions must be in `[0, 1]`
    /// when offsets are configured. Existing activity and slow state persist.
    pub fn set_continuous_slow_retention_offsets(
        &mut self,
        offsets: BTreeMap<NeuronId, f32>,
    ) -> Result<(), IterativeError> {
        let params = self.continuous.ok_or(IterativeError::Config(
            "slow retention offsets require continuous dynamics",
        ))?;
        for &id in offsets.keys() {
            if self.edges.row_of(id).is_none() {
                return Err(IterativeError::UnknownNeuron(id));
            }
        }
        Self::validate_slow_retention_offsets(params, &offsets)?;
        self.slow_retention_offsets = Arc::new(offsets);
        Ok(())
    }

    /// Additional slow retentions indexed by stable neuron identity.
    pub fn continuous_slow_retention_offsets(&self) -> &BTreeMap<NeuronId, f32> {
        &self.slow_retention_offsets
    }

    fn validate_slow_retention_offsets(
        params: ContinuousParams,
        offsets: &BTreeMap<NeuronId, f32>,
    ) -> Result<(), IterativeError> {
        if offsets.is_empty() || params.slow.is_some_and(|slow| {
            (0.0..=1.0).contains(&slow.retention)
                && offsets.values().all(|offset| (0.0..=1.0).contains(&(slow.retention + offset)))
        }) {
            return Ok(());
        }
        Err(IterativeError::Config("invalid slow retention offsets"))
    }

    fn append_offsets(&self, offsets: &BTreeMap<NeuronId, f32>, output: &mut Vec<f32>) {
        output.extend(self.edges.neuron_ids().iter().map(|id| {
            offsets.get(id).copied().unwrap_or_default()
        }));
    }

    /// Replaces the numerical backend, for example with a device prototype.
    #[must_use]
    pub fn with_backend(mut self, backend: Box<dyn ComputeBackend>) -> Self {
        self.set_backend(backend);
        self
    }

    /// Replaces the numerical backend without resetting the execution.
    pub fn set_backend(&mut self, backend: Box<dyn ComputeBackend>) {
        self.backend = backend;
    }

    /// Replaces the halting policy without resetting graph activity.
    pub fn set_halting(&mut self, config: HaltingConfig) -> Result<(), IterativeError> {
        self.controller = HaltingController::new(config)?;
        self.config.halting = config;
        Ok(())
    }

    /// Recompute gates with a different incoming-edge budget at the current state.
    pub fn set_incoming_budget(&mut self, budget: Option<NonZeroUsize>) {
        self.config.routing.incoming_budget = budget;
        self.state.set_gates(self.edges.gates(&self.config.routing, self.state.outputs()));
    }

    /// Installs or removes the early-stopping scorer of learned halting.
    pub fn set_scorer(&mut self, scorer: Option<Box<dyn HaltScorer>>) {
        self.scorer = scorer;
    }

    /// Assigns channels to individual synapses and re-reads the edge table.
    ///
    /// Unlisted synapses keep the channel implied by their source polarity.
    pub fn set_channels(
        &mut self,
        channels: BTreeMap<SynapseId, SignalChannel>,
    ) -> Result<(), IterativeError> {
        let previous = std::mem::replace(&mut self.channels, channels);
        if let Err(error) = self.refresh_edges() {
            self.channels = previous;
            return Err(error);
        }
        Ok(())
    }

    /// Explicit roles indexed by synapse identity.
    pub fn channel_overrides(&self) -> &BTreeMap<SynapseId, SignalChannel> {
        &self.channels
    }

    /// Keeps the rounded synaptic magnitudes in a compact aggregation buffer.
    /// The encoded magnitudes must match the authoritative graph.
    #[cfg(feature = "tensor")]
    pub fn use_quantized_synaptic_magnitudes(
        &mut self,
        weights: &crate::compute::tensor::quantization::QuantizedSynapses,
    ) -> Result<(), IterativeError> {
        let (codes, scales) = weights.runtime_rows(&self.network)
            .map_err(|_| IterativeError::Config("quantized magnitudes do not match the graph"))?;
        if self.edges.synapse_ids().iter().copied().ne(self.network.synapses().map(|synapse| synapse.id()))
            || self.edges.neuron_ids().iter().copied().ne(self.network.neuron_ids())
        {
            return Err(IterativeError::Config("quantized magnitudes require a current edge table"));
        }
        if codes.len() + scales.len() * size_of::<f32>() < codes.len() * size_of::<f32>() {
            Arc::make_mut(&mut self.edges).set_quantized_amplitudes(codes.to_vec(), scales);
        }
        Ok(())
    }

    /// Re-reads topology, amplitudes and observation after a graph change.
    ///
    /// In spiking mode new neurons join the reset snapshot with their current
    /// state and removed neurons leave it. The step counter restarts because
    /// row indices may have changed.
    ///
    /// Continuous cell and transmission state follow neuron IDs. Traces,
    /// write depression and receptors survive only for the same synapse ID
    /// and ordered endpoint IDs with the same signal role. New contacts start
    /// at zero. An unused trace remains unallocated. To discard history, use
    /// [`Self::clear_synaptic_trace`] and [`Self::set_transmission_dynamics`].
    pub fn refresh_edges(&mut self) -> Result<(), IterativeError> {
        let edges =
            EdgeTable::from_network(&self.network, self.config.decay_length, &self.channels)?;
        let outputs = if self.continuous.is_some() {
            edges.remap_rows(&self.edges, self.state.outputs())
        } else {
            read_outputs(&self.network, &edges, self.config.readout)
        };
        if self.continuous.is_some_and(|params| params.slow.is_some()) {
            self.slow = edges.remap_rows(&self.edges, &self.slow);
        }
        if !edges.same_layout(&self.edges) {
            if !self.synaptic_trace.is_empty() {
                self.synaptic_trace = edges.remap_contacts(&self.edges, &self.synaptic_trace);
            }
            if let Some(state) = &mut self.depression {
                state.values = edges.remap_contacts(&self.edges, &state.values);
            }
            if let Some(state) = &mut self.transmission {
                state.remap(&self.edges, &edges);
            }
        }
        self.edges = Arc::new(edges);
        self.network_edited = false;
        if self.bias_offsets.keys().any(|id| self.network.neuron(*id).is_none()) {
            Arc::make_mut(&mut self.bias_offsets).retain(|id, _| self.network.neuron(*id).is_some());
        }
        if self.memory_offsets.keys().any(|id| self.network.neuron(*id).is_none()) {
            Arc::make_mut(&mut self.memory_offsets).retain(|id, _| self.network.neuron(*id).is_some());
        }
        if self.slow_retention_offsets.keys().any(|id| self.network.neuron(*id).is_none()) {
            Arc::make_mut(&mut self.slow_retention_offsets).retain(|id, _| self.network.neuron(*id).is_some());
        }
        if self.continuous.is_none() {
            self.snapshot
                .retain(|id, _| self.network.neuron(*id).is_some());
            for neuron in self.network.neurons() {
                let id = neuron.id();
                self.snapshot
                    .entry(id)
                    .or_insert_with(|| neuron.numerical_state());
            }
        }
        let gates = self.edges.gates(&self.config.routing, &outputs);
        self.state.reset(self.state.time(), outputs, gates);
        Ok(())
    }

    /// Replaces the graph, preserving contact state as in [`Self::refresh_edges`].
    ///
    /// Surviving neurons keep their dynamical state, new neurons join with
    /// their current state, and the step counter restarts because row indices
    /// may have changed.
    pub fn replace_network(&mut self, network: Network) -> Result<(), IterativeError> {
        let previous = std::mem::replace(&mut self.network, Arc::new(network));
        if let Err(error) = self.refresh_edges() {
            self.network = previous;
            return Err(error);
        }
        Ok(())
    }

    /// Restores the initial dynamical state of every neuron.
    ///
    /// Simulation time never runs backwards, so each restored record is
    /// re-anchored to the current step timestamp instead of the construction
    /// time. Potentials, traces, drives, thresholds and spike counters return
    /// to their initial values; timestamps keep advancing monotonically.
    pub fn reset(&mut self) -> Result<(), IterativeError> {
        let now = self.state.time();
        if let Some(params) = self.continuous {
            if let Some(cfg) = self.transmission_dynamics() {
                self.transmission = Some(TransmissionState::zero(cfg, &self.edges));
            }
            if params.slow.is_some() {
                self.slow.resize(self.edges.rows(), 0.0);
                self.slow.fill(0.0);
            }
            let outputs = vec![0.0; self.edges.rows()];
            let gates = self.edges.gates(&self.config.routing, &outputs);
            self.state.reset(now, outputs, gates);
            return Ok(());
        }
        for (id, state) in &self.snapshot {
            let neuron = Arc::make_mut(&mut self.network)
                .neuron_mut(*id)
                .ok_or(IterativeError::UnknownNeuron(*id))?;
            let anchor = now.max(neuron.last_update());
            let mut restored = *state;
            restored.last_update = anchor;
            restored.last_homeostasis_update = anchor;
            neuron.apply_numerical_state(restored)?;
        }
        let outputs = read_outputs(&self.network, &self.edges, self.config.readout);
        let gates = self.edges.gates(&self.config.routing, &outputs);
        self.state.reset(now, outputs, gates);
        Ok(())
    }

    /// Executes one synchronous step.
    ///
    /// `external` holds additional amplitudes per neuron identity; they are
    /// appended to the aggregated synaptic rows and are not gated. Every
    /// synaptic contribution uses the previous step's outputs and gates.
    /// Connections whose gate is zero are skipped instead of being aggregated
    /// as zeros, which is what makes sparse routing cheaper.
    pub fn step(&mut self, external: &[(NeuronId, f32)]) -> Result<StepReport, IterativeError> {
        self.step_with_options(external, StepOptions::recording(true, true))
    }

    /// Advance one persistent continuous step without starting a new run,
    /// recording a tape, changing the trace read flag or writing a trace.
    /// The halting decision is advisory and never prevents a later tick.
    /// As in inference, the report omits edge observations and activation
    /// rows. Read the resulting activation through [`Self::outputs`].
    pub fn tick_inference(
        &mut self,
        external: &[(NeuronId, f32)],
    ) -> Result<StepReport, IterativeError> {
        self.tick_inference_with_channel_scales(external, 1.0, 1.0)
    }

    /// Advance like [`Self::tick_inference`] and return the input to each
    /// continuous cell in row order, including the external drive, before
    /// bias, intrinsic memory or activation. This skips the per-edge tape.
    /// The caller owns the row. No such history is kept during generation.
    pub fn tick_with_currents(
        &mut self,
        external: &[(NeuronId, f32)],
    ) -> Result<Vec<f32>, IterativeError> {
        if self.continuous.is_none() || !self.config.persistent_state {
            return Err(IterativeError::Config("tick requires persistent continuous dynamics"));
        }
        let mut currents = Vec::new();
        self.step_capturing_currents(external, StepOptions::default(), Some(&mut currents))?;
        Ok(currents)
    }

    /// Like [`Self::tick_inference`], scaling incoming synaptic amplitudes for
    /// this tick only. Factors in [0, 1] apply by channel, even when a negative
    /// source output reverses the sign of a contribution. External inputs,
    /// cell memory, routing and the stored synaptic traces are not scaled.
    pub fn tick_inference_with_channel_scales(
        &mut self,
        external: &[(NeuronId, f32)],
        excitatory: f32,
        inhibitory: f32,
    ) -> Result<StepReport, IterativeError> {
        if self.continuous.is_none() || !self.config.persistent_state {
            return Err(IterativeError::Config("tick requires persistent continuous dynamics"));
        }
        let scales = [excitatory, inhibitory];
        if scales.iter().any(|s| !(0.0..=1.0).contains(s)) {
            return Err(IterativeError::Config("channel scales must be in [0, 1]"));
        }
        self.step_with_options(external, StepOptions {
            channel_scales: (scales != [1.0; 2]).then_some(scales),
            ..StepOptions::default()
        })
    }

    pub(super) fn step_impl(
        &mut self,
        external: &[(NeuronId, f32)],
        record: bool,
    ) -> Result<StepReport, IterativeError> {
        self.step_with_options(external, StepOptions::recording(record, record))
    }

    fn step_with_options(
        &mut self,
        external: &[(NeuronId, f32)],
        options: StepOptions,
    ) -> Result<StepReport, IterativeError> {
        self.step_capturing_currents(external, options, None)
    }

    fn step_capturing_currents(
        &mut self,
        external: &[(NeuronId, f32)],
        options: StepOptions,
        currents: Option<&mut Vec<f32>>,
    ) -> Result<StepReport, IterativeError> {
        let record = options.record;
        let time = self
            .state
            .time()
            .checked_add_us(self.config.step_us)
            .ok_or(IterativeError::TimeOverflow)?;
        let mut slow_delta = 0.0_f32;
        let mut noise_rng = self.noise_rng;
        let (outputs, spikes, continuous, observations) = if let Some(params) = self.continuous {
            let mut offsets = Vec::new();
            if !self.bias_offsets.is_empty() {
                self.append_offsets(&self.bias_offsets, &mut offsets);
            }
            let mut memories = Vec::new();
            if !self.memory_offsets.is_empty() {
                self.append_offsets(&self.memory_offsets, &mut memories);
            }
            let mut retentions = Vec::new();
            if !self.slow_retention_offsets.is_empty() {
                self.append_offsets(&self.slow_retention_offsets, &mut retentions);
            }
            #[cfg(all(feature = "cuda", feature = "tensor"))]
            let fused = if !record && currents.is_none() && options.channel_scales.is_none() && self.transmission.is_none()
                && !(self.trace_read && !self.synaptic_trace.is_empty())
                && self.backend.supports_compact_continuous_inference()
                && self.edges.compact_amplitude_layout().is_some()
                && retentions.is_empty()
            {
                let external = external.iter().map(|&(id, amplitude)| {
                    self.edges.row_of(id).map(|row| (row, amplitude)).ok_or(IterativeError::UnknownNeuron(id))
                }).collect::<Result<Vec<_>, _>>()?;
                let mut inputs = Vec::with_capacity(self.edges.rows());
                let zeros = std::iter::repeat_n(0.0, self.edges.rows());
                noise_rng = self.append_continuous_inputs(params, zeros, &mut inputs);
                self.backend.compact_continuous_step(
                    &self.edges, params, &inputs, self.state.gates(), &external, &offsets, &memories,
                )?
            } else {
                None
            };
            #[cfg(not(all(feature = "cuda", feature = "tensor")))]
            let fused: Option<(Vec<ContinuousStep>, usize)> = None;
            let (transitions, observations) = if let Some((transitions, aggregated_edges)) = fused {
                (transitions, EdgeObservations {
                    delivered: Vec::new(), aggregated_edges, active_edges: 0,
                    transmission: None,
                })
            } else {
                let (sums, observations) = self.aggregate_continuous(external, options)?;
                let mut inputs = Vec::with_capacity(self.edges.rows());
                noise_rng = self.append_continuous_inputs(params, sums.iter().copied(), &mut inputs);
                if let Some(row) = currents {
                    *row = sums;
                }
                let transitions = self.backend.continuous_step_with_slow_offsets(
                    params, &inputs, &offsets, &memories, &retentions,
                )?;
                (transitions, observations)
            };
            if transitions.len() != self.edges.rows() {
                return Err(ComputeError::InvalidBatch {
                    reason: "continuous backend returned the wrong number of rows",
                }
                .into());
            }
            if transitions.iter().any(|step| !step.is_finite()) {
                return Err(IterativeError::Config("non-finite continuous neuron state"));
            }

            let outputs = transitions.iter().map(|step| step.output).collect();
            for (slow, step) in self.slow.iter_mut().zip(&transitions) {
                slow_delta = slow_delta.max((step.slow - *slow).abs());
                *slow = step.slow;
            }
            (
                outputs,
                Vec::new(),
                record.then_some((params, transitions)),
                observations,
            )
        } else {
            let (rows, observations) =
                self.aggregate_step(external, options, Vec::new, Vec::push, |_, _| {})?;
            let mut batch = DenseNeuronBatch::from_network(&self.network, self.edges.neuron_ids())?;

            let mut inputs =
                FlatNeuronInputs::from_rows(self.edges.neuron_ids().iter().copied().zip(rows))?;

            self.backend.advance_neurons(&mut batch, time)?;

            let spikes = self
                .backend
                .integrate_neurons(&mut batch, &mut inputs, time)?;

            batch.write_back(Arc::make_mut(&mut self.network))?;

            let outputs = read_outputs(&self.network, &self.edges, self.config.readout);

            (outputs, spikes, None, observations)
        };

        let (decision, updates, recorded_gates) =
            self.publish_step(time, outputs, noise_rng, slow_delta, record)?;
        self.transmission = observations.transmission;

        Ok(StepReport {
            continuous,
            step: self.state.step(),
            time,
            max_output_delta: self.state.max_output_delta(),
            spikes,
            decision,
            active_edges: observations.active_edges,
            aggregated_edges: observations.aggregated_edges,
            updates,
            gates: recorded_gates,
            delivered: observations.delivered,
            outputs: if record {
                self.state.outputs().to_vec()
            } else {
                Vec::new()
            },
        })
    }

    fn aggregate_continuous(
        &self,
        external: &[(NeuronId, f32)],
        options: StepOptions,
    ) -> Result<(Vec<f32>, EdgeObservations), IterativeError> {
        // Match the starting value and ordered addition of f32::sum.
        self.aggregate_step(external, options, || -0.0,
            |sum, value| *sum += value, TransmissionState::compete)
    }

    fn aggregate_step<Row>(
        &self,
        external: &[(NeuronId, f32)],
        options: StepOptions,
        empty: impl FnMut() -> Row,
        mut add: impl FnMut(&mut Row, f32),
        compete: impl FnOnce(&TransmissionState, &mut [Row]),
    ) -> Result<(Vec<Row>, EdgeObservations), IterativeError> {
        let StepOptions { record, record_deliveries, channel_scales } = options;
        let outputs_before = self.state.outputs();
        let used_gates = self.state.gates();
        let active_edges = if record {
            self.edges.active_edges(used_gates)
        } else {
            0
        };

        let mut rows: Vec<Row> = std::iter::repeat_with(empty)
            .take(self.edges.rows())
            .collect();
        let mut delivered = if record_deliveries {
            vec![0.0_f32; self.edges.len()]
        } else {
            Vec::new()
        };
        let mut aggregated_edges = 0_usize;
        let transmission = self.transmission.as_ref().map(|s| s.next(&self.edges, outputs_before));
        self.edges.for_each_gated_amplitude(used_gates, |edge, source, target, gated| {
            let gated = if self.trace_read && let Some(&trace) = self.synaptic_trace.get(edge) {
                let effective = self.read_gate.map_or(trace, |gate| {
                    gate.strength(outputs_before[source], outputs_before[target], trace,
                        self.edges.channels()[edge]) * trace
                });
                gated * (1.0 + effective)
            } else {
                gated
            };
            let amplitude = gated * outputs_before[source];
            let amplitude = transmission.as_ref().map_or(amplitude, |state| {
                amplitude * state.gain(edge, source, target)
            });
            let amplitude = channel_scales.map_or(amplitude, |[excitatory, inhibitory]| {
                amplitude * match self.edges.channels()[edge] {
                    SignalChannel::Excitatory => excitatory,
                    SignalChannel::Inhibitory => inhibitory,
                    SignalChannel::Gate => unreachable!("gate channels carry no amplitude"),
                }
            });
            if record_deliveries {
                delivered[edge] = amplitude;
            }
            add(&mut rows[target], amplitude);
            aggregated_edges += 1;
        });
        if let Some(state) = &transmission {
            compete(state, &mut rows);
        }
        for (id, amplitude) in external {
            let row = self
                .edges
                .row_of(*id)
                .ok_or(IterativeError::UnknownNeuron(*id))?;
            add(&mut rows[row], *amplitude);
        }

        Ok((
            rows,
            EdgeObservations {
                delivered,
                aggregated_edges,
                active_edges,
                transmission,
            },
        ))
    }

    fn append_continuous_inputs(
        &self,
        params: ContinuousParams,
        sums: impl IntoIterator<Item = f32>,
        inputs: &mut Vec<ContinuousInput>,
    ) -> DeterministicRng {
        let mut rng = self.noise_rng;
        inputs.extend(sums.into_iter().enumerate().map(|(row, input)| {
            ContinuousInput {
                previous: self.state.outputs()[row],
                previous_slow: self.slow.get(row).copied().unwrap_or(0.0),
                input,
                noise_sample: params
                    .noise
                    .map_or(0.0, |noise| noise.sample(|| rng.unit_f64())),
            }
        }));
        rng
    }

    fn publish_step(
        &mut self,
        time: SimTime,
        outputs: Vec<f32>,
        noise_rng: DeterministicRng,
        slow_delta: f32,
        record: bool,
    ) -> Result<(HaltingDecision, u64, Vec<f32>), IterativeError> {
        let next_gates = self.edges.gates(&self.config.routing, &outputs);
        let previous_gates = self.state.advance(time, outputs, next_gates);
        let recorded_gates = if record { previous_gates } else { Vec::new() };
        self.noise_rng = noise_rng;

        let updates = u64::from(self.state.step())
            * u64::try_from(self.edges.rows()).map_err(|_| IterativeError::RowCountOverflow)?;
        let max_state_delta = self.state.max_output_delta().max(slow_delta);
        let decision = self.controller.decide(
            self.state.step(),
            max_state_delta,
            updates,
            self.state.outputs(),
            self.scorer.as_deref(),
        );

        Ok((decision, updates, recorded_gates))
    }

    /// Executes steps until the halting controller stops the run.
    ///
    /// Without [`IterativeConfig::persistent_state`] the dynamical state is
    /// restored first, so consecutive runs are independent. Timestamps keep
    /// advancing, which is why two isolated runs share their outputs and step
    /// counts but not their absolute times.
    pub fn run(&mut self, external: &[(NeuronId, f32)]) -> Result<IterativeReport, IterativeError> {
        self.run_recording(external, true)
    }

    /// Records gates and cell transitions for the continuous reference
    /// backward kernel. Its reports omit the per-edge delivered amplitudes.
    pub fn run_continuous_for_backward(
        &mut self,
        external: &[(NeuronId, f32)],
    ) -> Result<IterativeReport, IterativeError> {
        if self.continuous.is_none() {
            return Err(IterativeError::Config("compact backward recording requires continuous dynamics"));
        }
        if self.transmission.is_some() {
            return Err(IterativeError::Config("transmission dynamics have no backward kernel"));
        }
        self.run_recording(external, false)
    }

    fn run_recording(
        &mut self,
        external: &[(NeuronId, f32)],
        record_deliveries: bool,
    ) -> Result<IterativeReport, IterativeError> {
        self.prepare_run()?;
        let mut step_reports = Vec::new();
        let halt = loop {
            let report = self.step_with_options(external, StepOptions::recording(true, record_deliveries))?;
            let decision = report.decision;
            step_reports.push(report);
            match decision {
                HaltingDecision::Continue => continue,
                HaltingDecision::Halt(reason) => break reason,
            }
        };
        let updates = step_reports
            .last()
            .map(|report| report.updates)
            .unwrap_or_default();

        Ok(IterativeReport {
            steps: self.state.step(),
            halt,
            step_reports,
            outputs: self.state.outputs().to_vec(),
            updates,
        })
    }

    /// Runs the same transition and halting policy without recording a tape.
    /// Final activations are available through [`Self::outputs`].
    pub fn run_inference(
        &mut self,
        external: &[(NeuronId, f32)],
    ) -> Result<InferenceReport, IterativeError> {
        self.prepare_run()?;
        let mut spikes = 0;
        loop {
            let step = self.step_impl(external, false)?;
            spikes += step.spikes.len();
            if let HaltingDecision::Halt(halt) = step.decision {
                return Ok(InferenceReport {
                    steps: step.step,
                    halt,
                    spikes,
                    updates: step.updates,
                });
            }
        }
    }

    /// Runs independent continuous executions with shared cell parameters.
    /// Each wave sends all active rows to the provided backend in one call.
    /// Lanes can differ in topology, inputs, RNG state and halting policy.
    pub fn run_inference_batch(
        executions: &mut [Self],
        external: &[Vec<(NeuronId, f32)>],
        backend: &mut dyn ComputeBackend,
    ) -> Result<Vec<InferenceReport>, IterativeError> {
        Self::run_packed(executions, external, backend, None)
    }

    /// Runs packed continuous lanes and collects the per-lane training tape.
    pub fn run_recorded_batch(
        executions: &mut [Self],
        external: &[Vec<(NeuronId, f32)>],
        backend: &mut dyn ComputeBackend,
    ) -> Result<Vec<IterativeReport>, IterativeError> {
        let mut traces = vec![Vec::new(); executions.len()];
        let summaries = Self::run_packed(executions, external, backend, Some(&mut traces))?;
        Ok(summaries
            .into_iter()
            .zip(traces)
            .zip(executions)
            .map(|((summary, trace), execution)| IterativeReport {
                steps: summary.steps,
                halt: summary.halt,
                step_reports: trace,
                outputs: execution.outputs().to_vec(),
                updates: summary.updates,
            })
            .collect())
    }

    fn run_packed(
        executions: &mut [Self],
        external: &[Vec<(NeuronId, f32)>],
        backend: &mut dyn ComputeBackend,
        mut traces: Option<&mut [Vec<StepReport>]>,
    ) -> Result<Vec<InferenceReport>, IterativeError> {
        let record = traces.is_some();
        if executions.len() != external.len() {
            return Err(IterativeError::Config(
                "batch inputs must match execution count",
            ));
        }
        let Some(first) = executions.first() else {
            return Ok(Vec::new());
        };
        let params = first.continuous.ok_or(IterativeError::Config(
            "packed batches require continuous cells",
        ))?;
        for (execution, inputs) in executions.iter().zip(external) {
            if execution.continuous != Some(params) {
                return Err(IterativeError::Config(
                    "packed lanes must share continuous parameters",
                ));
            }
            for &(id, _) in inputs {
                if execution.edges.row_of(id).is_none() {
                    return Err(IterativeError::UnknownNeuron(id));
                }
            }
        }
        for execution in executions.iter_mut() {
            execution.prepare_run()?;
        }

        let mut reports = vec![None; executions.len()];
        let mut pending = executions.len();
        let mut inputs = Vec::new();
        let mut staged = Vec::new();
        let use_biases = executions.iter().any(|execution| !execution.bias_offsets.is_empty());
        let use_memories = executions.iter().any(|execution| !execution.memory_offsets.is_empty());
        let use_retentions = executions.iter().any(|execution| !execution.slow_retention_offsets.is_empty());
        let mut offsets = Vec::new();
        let mut memories = Vec::new();
        let mut retentions = Vec::new();
        while pending > 0 {
            inputs.clear();
            staged.clear();
            offsets.clear();
            memories.clear();
            retentions.clear();
            for (index, (execution, external)) in executions.iter().zip(external).enumerate() {
                if reports[index].is_some() {
                    continue;
                }
                let time = execution
                    .state
                    .time()
                    .checked_add_us(execution.config.step_us)
                    .ok_or(IterativeError::TimeOverflow)?;
                let (sums, observations) = execution.aggregate_continuous(external, StepOptions::recording(record, record))?;
                let start = inputs.len();
                let rng = execution.append_continuous_inputs(params, sums, &mut inputs);
                if use_biases {
                    execution.append_offsets(&execution.bias_offsets, &mut offsets);
                }
                if use_memories {
                    execution.append_offsets(&execution.memory_offsets, &mut memories);
                }
                if use_retentions {
                    execution.append_offsets(&execution.slow_retention_offsets, &mut retentions);
                }
                staged.push((index, start..inputs.len(), time, rng, observations));
            }
            let transitions = backend.continuous_step_with_slow_offsets(
                params, &inputs, &offsets, &memories, &retentions,
            )?;
            if transitions.len() != inputs.len() || transitions.iter().any(|step| !step.is_finite())
            {
                return Err(IterativeError::Config(
                    "invalid continuous backend batch result",
                ));
            }
            for (index, range, time, rng, observations) in staged.drain(..) {
                let execution = &mut executions[index];
                let transitions = &transitions[range];
                let outputs = transitions.iter().map(|step| step.output).collect();
                let mut slow_delta = 0.0_f32;
                for (slow, step) in execution.slow.iter_mut().zip(transitions) {
                    slow_delta = slow_delta.max((step.slow - *slow).abs());
                    *slow = step.slow;
                }
                let (decision, updates, gates) =
                    execution.publish_step(time, outputs, rng, slow_delta, record)?;
                execution.transmission = observations.transmission;
                if let Some(traces) = traces.as_deref_mut() {
                    traces[index].push(StepReport {
                        continuous: Some((params, transitions.to_vec())),
                        step: execution.state.step(),
                        time,
                        max_output_delta: execution.state.max_output_delta(),
                        spikes: Vec::new(),
                        decision,
                        active_edges: observations.active_edges,
                        aggregated_edges: observations.aggregated_edges,
                        updates,
                        gates,
                        delivered: observations.delivered,
                        outputs: execution.outputs().to_vec(),
                    });
                }
                if let HaltingDecision::Halt(halt) = decision {
                    reports[index] = Some(InferenceReport {
                        steps: execution.state.step(),
                        halt,
                        spikes: 0,
                        updates,
                    });
                    pending -= 1;
                }
            }
        }
        Ok(reports.into_iter().flatten().collect())
    }

    pub(super) fn prepare_run(&mut self) -> Result<(), IterativeError> {
        if !self.config.persistent_state {
            self.reset()?;
        }
        // Keep recurrent activity while starting a new halting budget.
        if self.continuous.is_some() {
            self.state.restart_run();
        }
        Ok(())
    }

    /// The authoritative graph.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The authoritative graph; call [`Self::refresh_edges`] after topology changes.
    pub fn network_mut(&mut self) -> &mut Network {
        self.network_edited = true;
        Arc::make_mut(&mut self.network)
    }

    /// The current edge view.
    pub fn edges(&self) -> &EdgeTable {
        &self.edges
    }

    #[cfg(feature = "training")]
    pub(crate) fn shared_edge_table(&self) -> Arc<EdgeTable> {
        Arc::clone(&self.edges)
    }

    /// The validated configuration.
    pub fn config(&self) -> &IterativeConfig {
        &self.config
    }

    /// The observation carried between steps.
    pub fn state(&self) -> &StepState {
        &self.state
    }

    /// Outputs of the last executed step, in row order.
    pub fn outputs(&self) -> &[f32] {
        self.state.outputs()
    }

    /// Gates the next step will use, in edge order.
    pub fn gates(&self) -> &[f32] {
        self.state.gates()
    }

    /// Neuron identities in row order.
    pub fn neuron_ids(&self) -> &[NeuronId] {
        self.edges.neuron_ids()
    }
}

fn read_outputs(network: &Network, edges: &EdgeTable, readout: OutputReadout) -> Vec<f32> {
    edges
        .neuron_ids()
        .iter()
        .map(|id| {
            network
                .neuron(*id)
                .map(|neuron| readout.read(&neuron.numerical_state(), &neuron.numerical_params()))
                .unwrap_or_default()
        })
        .collect()
}

/// Why an iterative execution could not be built or advanced.
#[derive(Clone, Debug, PartialEq)]
pub enum IterativeError {
    /// A configuration field can never execute a step.
    Config(&'static str),
    /// The edge table or routing configuration is invalid.
    Routing(RoutingError),
    /// The halting configuration is invalid.
    Halting(HaltingError),
    /// The numerical backend rejected a phase.
    Compute(ComputeError),
    /// The graph rejected an operation.
    Network(NetworkError),
    /// A neuron rejected a state transition.
    Neuron(NeuronError),
    /// An identity is absent from the current edge table.
    UnknownNeuron(NeuronId),
    /// The step timestamp overflowed exact simulation time.
    TimeOverflow,
    /// The graph has more rows than the update counter can address.
    RowCountOverflow,
}

impl fmt::Display for IterativeError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Config(detail) => write!(formatter, "invalid iterative configuration: {detail}"),
            Self::Routing(error) => write!(formatter, "{error}"),
            Self::Halting(error) => write!(formatter, "{error}"),
            Self::Compute(error) => write!(formatter, "{error}"),
            Self::Network(error) => write!(formatter, "{error}"),
            Self::Neuron(error) => write!(formatter, "{error}"),
            Self::UnknownNeuron(id) => {
                write!(formatter, "iterative execution does not know neuron {id}")
            }
            Self::TimeOverflow => write!(formatter, "iterative step overflowed simulation time"),
            Self::RowCountOverflow => write!(formatter, "row count exceeds the update counter"),
        }
    }
}

impl From<ComputeError> for IterativeError {
    fn from(error: ComputeError) -> Self {
        Self::Compute(error)
    }
}

impl From<RoutingError> for IterativeError {
    fn from(error: RoutingError) -> Self {
        Self::Routing(error)
    }
}

impl From<HaltingError> for IterativeError {
    fn from(error: HaltingError) -> Self {
        Self::Halting(error)
    }
}

impl From<NetworkError> for IterativeError {
    fn from(error: NetworkError) -> Self {
        Self::Network(error)
    }
}

impl From<NeuronError> for IterativeError {
    fn from(error: NeuronError) -> Self {
        Self::Neuron(error)
    }
}

impl Error for IterativeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::Routing(error) => Some(error),
            Self::Halting(error) => Some(error),
            Self::Compute(error) => Some(error),
            Self::Network(error) => Some(error),
            Self::Neuron(error) => Some(error),
            _ => None,
        }
    }
}
