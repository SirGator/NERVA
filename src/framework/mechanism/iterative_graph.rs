use super::{Effects, Mechanism};
use crate::{
    core::NeuronId,
    runtime::iterative::{
        ContinuousExecutionTemplate, ContinuousReplayPoint, HaltingMode, IterativeError,
        IterativeExecution,
    },
};

#[cfg(feature = "training")]
use super::{
    CallCotangents, CotangentError, MapMechanismError, PortCotangent, PortGradient, PortRegistry,
    PortRunError, RegisteredBackwardError, RegisteredCall, RegisteredCallGradients,
    RegistrationError,
};
#[cfg(feature = "training")]
use crate::training::{
    GradientError, NamedGradient, NamedGradients, OutputGradient, StraightThroughBackward, Tape,
};
#[cfg(feature = "training")]
use std::collections::{BTreeMap, BTreeSet};

#[cfg(feature = "training")]
use crate::{
    core::{NetworkError, SynapseId},
    primitives::Weight,
};

#[cfg(feature = "training")]
pub(crate) struct ContinuousGraphParameters {
    pub biases: BTreeSet<NeuronId>,
    pub weights: BTreeSet<SynapseId>,
}

/// A bounded inference transition over the shared continuous graph.
/// Output rows follow the originating execution's neuron order. Each plan
/// session owns its activity, slow state, simulation time and RNG boundary.
pub struct ContinuousGraph {
    template: ContinuousExecutionTemplate,
    noise_seed: u64,
    #[cfg(feature = "cuda")]
    cuda: Option<crate::compute::CudaCompute>,
}

impl ContinuousGraph {
    /// Capture the graph and configuration of a continuous execution.
    /// Sessions start at the template's zero state with the given noise seed.
    /// Learned halting requires a separate scorer and cannot be replayed here.
    pub fn new(execution: &IterativeExecution, noise_seed: u64) -> Result<Self, IterativeError> {
        if execution.config().halting.mode == HaltingMode::Learned {
            return Err(IterativeError::Config(
                "continuous graph mechanism cannot capture a learned halting scorer",
            ));
        }
        Ok(Self {
            template: execution.continuous_template()?,
            noise_seed,
            #[cfg(feature = "cuda")]
            cuda: None,
        })
    }

    /// Reuse a CUDA backend and its scratch buffers across graph calls.
    #[cfg(feature = "cuda")]
    pub fn with_cuda_backend(mut self, backend: crate::compute::CudaCompute) -> Self {
        self.cuda = Some(backend);
        self
    }

    fn restore(&self, state: &ContinuousReplayPoint) -> Result<IterativeExecution, IterativeError> {
        let lane = self.template.spawn_from_replay(state)?;
        #[cfg(feature = "cuda")]
        if let Some(backend) = &self.cuda {
            return Ok(lane.with_backend(Box::new(backend.clone())));
        }
        Ok(lane)
    }

    /// Register the input and state pullback for this frozen graph.
    /// Input gradients follow the order of amplitudes in the input carrier.
    /// Decisions that change routing or iteration count are held fixed.
    #[cfg(feature = "training")]
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, IterativeError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        self.register_mapped(registry, name)
    }

    /// Register the same pullback in a plan with a shared operation error.
    #[cfg(feature = "training")]
    pub fn register_mapped<'a, E: From<IterativeError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<Vec<(NeuronId, f32)>, _>(
            name,
            MapMechanismError::new(self, E::from),
            |mapped, call| mapped.inner().pullback(call, None),
        )
    }

    #[cfg(feature = "training")]
    pub(crate) fn with_parameter_overrides(
        &self,
        bias_overrides: BTreeMap<NeuronId, f32>,
        weight_overrides: BTreeMap<SynapseId, f32>,
    ) -> Result<Self, IterativeError> {
        let mut execution = self.template.spawn(self.noise_seed)?;
        let mut offsets = execution.continuous_bias_offsets().clone();
        offsets.extend(bias_overrides);
        execution.set_continuous_bias_offsets(offsets)?;
        if !weight_overrides.is_empty() {
            let network = execution.network_mut();
            for (id, value) in weight_overrides {
                let weight = Weight::new(value).map_err(|_| {
                    IterativeError::Config("synaptic magnitude must be finite and non-negative")
                })?;
                network
                    .synapse_mut(id)
                    .ok_or(NetworkError::MissingSynapse(id))?
                    .set_weight(weight)
                    .map_err(NetworkError::InvalidSynapse)?;
            }
            execution.refresh_edges()?;
        }
        let graph = Self::new(&execution, self.noise_seed)?;
        #[cfg(feature = "cuda")]
        if let Some(backend) = &self.cuda {
            return Ok(graph.with_cuda_backend(backend.clone()));
        }
        Ok(graph)
    }

    #[cfg(feature = "training")]
    pub(crate) fn pullback<E: From<IterativeError>>(
        &self,
        call: RegisteredCall<'_, [(NeuronId, f32)], ContinuousReplayPoint, Vec<f32>>,
        trainable: Option<&ContinuousGraphParameters>,
    ) -> Result<RegisteredCallGradients, RegisteredBackwardError<E>> {
        let runtime_error =
            |error| RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(error)));
        let mut execution = self.restore(call.previous_state).map_err(runtime_error)?;
        let rows = call.output.len();
        let mut seed = ContinuousGraphCotangent {
            activity: vec![0.0; rows],
            slow: vec![0.0; rows],
        };
        if let Some(output) = call.output_cotangent {
            seed.activity.accumulate(output.get::<Vec<f32>>()?)?;
        }
        if let Some(next) = call.next_state_cotangent {
            seed.accumulate(next.get::<ContinuousGraphCotangent>()?)?;
        }

        let tape = Tape::from_run(execution.run(call.input).map_err(runtime_error)?, &[]);
        let kernel = StraightThroughBackward::from_execution(&execution);
        let gradients = kernel
            .backward_continuous_with_state(&tape, &OutputGradient::new(seed.activity), &seed.slow)
            .map_err(|error| match error {
                GradientError::NonFinite => {
                    RegisteredBackwardError::Cotangent(CotangentError::NonFinite)
                }
                GradientError::LengthMismatch { .. } | GradientError::RowMismatch { .. } => {
                    RegisteredBackwardError::Cotangent(CotangentError::Shape)
                }
                GradientError::MissingContinuousStep => {
                    RegisteredBackwardError::ForwardValue(PortRunError::InvalidType)
                }
            })?;

        let input = call
            .input
            .iter()
            .map(|(id, _)| {
                let row = execution
                    .edges()
                    .row_of(*id)
                    .ok_or_else(|| runtime_error(IterativeError::UnknownNeuron(*id)))?;
                let derivative: f32 = gradients.input_seeds.iter().map(|step| step[row]).sum();
                if !derivative.is_finite() {
                    return Err(CotangentError::NonFinite.into());
                }
                Ok(derivative)
            })
            .collect::<Result<Vec<_>, RegisteredBackwardError<E>>>()?;
        let previous_state = execution.config().persistent_state.then(|| {
            PortCotangent::new(ContinuousGraphCotangent {
                activity: gradients.initial_seed,
                slow: gradients.initial_slow_seed,
            })
        });
        let parameters = trainable.map(|selection| {
            let offsets = execution.continuous_bias_offsets();
            let biases = execution
                .neuron_ids()
                .iter()
                .zip(gradients.bias_rows)
                .filter(|(id, _)| selection.biases.contains(id))
                .map(|(id, derivative)| {
                    (
                        bias_parameter_name(*id),
                        NamedGradient {
                            value: offsets[id],
                            derivative,
                        },
                    )
                });
            let weights = execution
                .edges()
                .synapse_ids()
                .iter()
                .zip(gradients.graph.edge_weights())
                .filter(|(id, _)| selection.weights.contains(id))
                .map(|(&id, &derivative)| {
                    let value = execution
                        .network()
                        .synapse(id)
                        .expect("execution edge table matches its network")
                        .weight()
                        .get();
                    (
                        weight_parameter_name(id),
                        NamedGradient { value, derivative },
                    )
                });
            let named: NamedGradients = biases.chain(weights).collect();
            Box::new(named) as Box<dyn std::any::Any>
        });
        Ok(CallCotangents {
            input: Some(PortCotangent::new(input)),
            previous_state,
            parameters,
        })
    }
}

#[cfg(feature = "training")]
pub(crate) fn bias_parameter_name(id: NeuronId) -> String {
    format!("bias_offset.{}", id.0)
}

#[cfg(feature = "training")]
pub(crate) fn weight_parameter_name(id: SynapseId) -> String {
    format!("synapse_weight.{}", id.0)
}

impl Mechanism for ContinuousGraph {
    type Input = [(NeuronId, f32)];
    type Output = Vec<f32>;
    type State = ContinuousReplayPoint;
    type Error = IterativeError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        self.template
            .spawn(self.noise_seed)?
            .continuous_replay_point()
    }

    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        let mut execution = self.restore(state)?;
        execution.run_inference(input)?;
        Ok((
            execution.outputs().to_vec(),
            execution.continuous_replay_point()?,
        ))
    }
}

/// Cotangent of the differentiable activity and slow-state rows at a call boundary.
/// The slow row has the neuron width, including when its dynamics are disabled.
#[cfg(feature = "training")]
#[derive(Clone, Debug, PartialEq)]
pub struct ContinuousGraphCotangent {
    pub activity: Vec<f32>,
    pub slow: Vec<f32>,
}

#[cfg(feature = "training")]
impl PortGradient for ContinuousGraphCotangent {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        let mut combined = self.clone();
        combined.activity.accumulate(&contribution.activity)?;
        combined.slow.accumulate(&contribution.slow)?;
        *self = combined;
        Ok(())
    }
}
