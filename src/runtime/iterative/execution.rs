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

use std::{collections::BTreeMap, error::Error, fmt};

use crate::{
    compute::{ComputeBackend, ComputeError, CpuCompute, DenseNeuronBatch, FlatNeuronInputs},
    core::{
        Network, NetworkError, NeuronDynamicsState, NeuronError, NeuronId, SimTime, Spike,
        SynapseId,
    },
};

use super::{
    halting::{
        HaltReason, HaltScorer, HaltingConfig, HaltingController, HaltingDecision, HaltingError,
    },
    routing::{EdgeTable, RoutingConfig, RoutingError, SignalChannel},
    state::{OutputReadout, StepState},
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
    /// full edge order; it is empty only for a graph without edges.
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

/// Second execution mode over one authoritative graph.
pub struct IterativeExecution {
    network: Network,
    config: IterativeConfig,
    edges: EdgeTable,
    channels: BTreeMap<SynapseId, SignalChannel>,
    controller: HaltingController,
    backend: Box<dyn ComputeBackend>,
    state: StepState,
    snapshot: BTreeMap<NeuronId, NeuronDynamicsState>,
    scorer: Option<Box<dyn HaltScorer>>,
}

impl IterativeExecution {
    /// Builds an execution from a graph and a validated configuration.
    pub fn new(network: Network, config: IterativeConfig) -> Result<Self, IterativeError> {
        config.validate()?;
        let channels = BTreeMap::new();
        let edges = EdgeTable::from_network(&network, config.decay_length, &channels)?;
        let controller = HaltingController::new(config.halting)?;
        let snapshot = network
            .neurons()
            .map(|neuron| (neuron.id(), neuron.numerical_state()))
            .collect();
        let outputs = read_outputs(&network, &edges, config.readout);
        let gates = edges.gates(&config.routing, &outputs);
        let mut state = StepState::new(config.start_time, edges.rows(), edges.len());
        state.reset(config.start_time, outputs, gates);

        Ok(Self {
            network,
            config,
            edges,
            channels,
            controller,
            backend: Box::new(CpuCompute),
            state,
            snapshot,
            scorer: None,
        })
    }

    /// Replaces the numerical backend, for example with a device prototype.
    #[must_use]
    pub fn with_backend(mut self, backend: Box<dyn ComputeBackend>) -> Self {
        self.backend = backend;
        self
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
        self.channels = channels;
        self.refresh_edges()
    }

    /// Re-reads topology, amplitudes and observation after a graph change.
    ///
    /// New neurons join the reset snapshot with their current state; removed
    /// neurons leave it. The step counter restarts because row indices may have
    /// changed.
    pub fn refresh_edges(&mut self) -> Result<(), IterativeError> {
        self.edges =
            EdgeTable::from_network(&self.network, self.config.decay_length, &self.channels)?;
        let present: Vec<NeuronId> = self.edges.neuron_ids().to_vec();
        self.snapshot.retain(|id, _| present.contains(id));
        for &id in &present {
            let neuron = self
                .network
                .neuron(id)
                .ok_or(IterativeError::UnknownNeuron(id))?;
            self.snapshot
                .entry(id)
                .or_insert_with(|| neuron.numerical_state());
        }
        let outputs = read_outputs(&self.network, &self.edges, self.config.readout);
        let gates = self.edges.gates(&self.config.routing, &outputs);
        self.state.reset(self.state.time(), outputs, gates);
        Ok(())
    }

    /// Replaces the graph and re-reads the edge table.
    ///
    /// Surviving neurons keep their dynamical state, new neurons join with
    /// their current state, and the step counter restarts because row indices
    /// may have changed.
    pub fn replace_network(&mut self, network: Network) -> Result<(), IterativeError> {
        self.network = network;
        self.refresh_edges()
    }

    /// Restores the initial dynamical state of every neuron.
    ///
    /// Simulation time never runs backwards, so each restored record is
    /// re-anchored to the current step timestamp instead of the construction
    /// time. Potentials, traces, drives, thresholds and spike counters return
    /// to their initial values; timestamps keep advancing monotonically.
    pub fn reset(&mut self) -> Result<(), IterativeError> {
        let now = self.state.time();
        for (id, state) in &self.snapshot {
            let neuron = self
                .network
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
        let time = self
            .state
            .time()
            .checked_add_us(self.config.step_us)
            .ok_or(IterativeError::TimeOverflow)?;
        let outputs_before = self.state.outputs().to_vec();
        let used_gates = self.state.gates().to_vec();
        let active_edges = self.edges.active_edges(&used_gates);

        let mut rows: Vec<Vec<f32>> = vec![Vec::new(); self.edges.rows()];
        let mut delivered = vec![0.0_f32; self.edges.len()];
        let mut aggregated_edges = 0_usize;
        let channels = self.edges.channels();
        let gates = &used_gates;
        let amplitudes = self.edges.amplitudes();
        let sources = self.edges.sources();
        let targets = self.edges.targets();
        debug_assert_eq!(channels.len(), gates.len());
        debug_assert_eq!(channels.len(), amplitudes.len());
        debug_assert_eq!(channels.len(), sources.len());
        debug_assert_eq!(channels.len(), targets.len());
        for (edge, ((((channel, gate), weight), source), target)) in channels
            .iter()
            .zip(gates)
            .zip(amplitudes)
            .zip(sources)
            .zip(targets)
            .enumerate()
        {
            if !channel.carries_amplitude() || *gate <= 0.0 {
                continue;
            }
            let amplitude = gate * weight * outputs_before[*source as usize];
            delivered[edge] = amplitude;
            rows[*target as usize].push(amplitude);
            aggregated_edges += 1;
        }
        for (id, amplitude) in external {
            let row = self
                .edges
                .row_of(*id)
                .ok_or(IterativeError::UnknownNeuron(*id))?;
            rows[row].push(*amplitude);
        }


        let (outputs, spikes) = if let Some(params) = self.continuous {
            let mut outputs = Vec::with_capacity(rows.len());

            for (row, inputs) in rows.iter().enumerate() {
                let input: f32 = inputs.iter().copied().sum();

                let step = params.forward(
                    outputs_before[row],
                    input,
                );

                if !input.is_finite() || !step.output.is_finite()
                    || !step.pre_activation.is_finite()
                {
                    return Err(IterativeError::Config(
                        "non-finite continuous neuron state",
                    ));
                }

                outputs.push(step.output);
            }

            (outputs, Vec::<Spike>::new())
        } else {
            let mut batch = DenseNeuronBatch::from_network(
                &self.network,
                self.edges.neuron_ids(),
            )?;

            let mut inputs = FlatNeuronInputs::from_rows(
                self.edges.neuron_ids().iter().copied().zip(rows),
            )?;

            self.backend.advance_neurons(&mut batch, time)?;

            let spikes = self.backend.integrate_neurons(
                &mut batch,
                &mut inputs,
                time,
            )?;

            batch.write_back(&mut self.network)?;

            let outputs = read_outputs(
                &self.network,
                &self.edges,
                self.config.readout,
            );

            (outputs, spikes)
        };


        let outputs = read_outputs(&self.network, &self.edges, self.config.readout);

        let next_gates = self.edges.gates(&self.config.routing, &outputs);
        self.state.advance(time, outputs, next_gates);

        let updates = u64::from(self.state.step())
            * u64::try_from(self.edges.rows()).map_err(|_| IterativeError::RowCountOverflow)?;
        let decision = self.controller.decide(
            self.state.step(),
            self.state.max_output_delta(),
            updates,
            self.state.outputs(),
            self.scorer.as_deref(),
        );

        Ok(StepReport {
            step: self.state.step(),
            time,
            max_output_delta: self.state.max_output_delta(),
            spikes,
            decision,
            active_edges,
            aggregated_edges,
            updates,
            gates: used_gates,
            delivered,
            outputs: self.state.outputs().to_vec(),
        })
    }

    /// Executes steps until the halting controller stops the run.
    ///
    /// Without [`IterativeConfig::persistent_state`] the dynamical state is
    /// restored first, so consecutive runs are independent. Timestamps keep
    /// advancing, which is why two isolated runs share their outputs and step
    /// counts but not their absolute times.
    pub fn run(&mut self, external: &[(NeuronId, f32)]) -> Result<IterativeReport, IterativeError> {
        if !self.config.persistent_state {
            self.reset()?;
        }
        let mut step_reports = Vec::new();
        let halt = loop {
            let report = self.step(external)?;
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

    /// The authoritative graph.
    pub fn network(&self) -> &Network {
        &self.network
    }

    /// The authoritative graph; call [`Self::refresh_edges`] after topology changes.
    pub fn network_mut(&mut self) -> &mut Network {
        &mut self.network
    }

    /// The current edge view.
    pub fn edges(&self) -> &EdgeTable {
        &self.edges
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
