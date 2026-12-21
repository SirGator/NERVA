use super::{Effects, Mechanism};
use crate::{
    core::NeuronId,
    runtime::iterative::{
        ContinuousExecutionTemplate, ContinuousReplayPoint, HaltingMode, IterativeError,
        IterativeExecution,
    },
};

/// A bounded CPU inference transition over the shared continuous graph.
/// Output rows follow the originating execution's neuron order. Each plan
/// session owns its activity, slow state, simulation time and RNG boundary.
pub struct ContinuousGraph {
    template: ContinuousExecutionTemplate,
    noise_seed: u64,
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
        })
    }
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
        let mut execution = self.template.spawn(self.noise_seed)?;
        execution.restore_continuous_replay_point(state)?;
        execution.run_inference(input)?;
        Ok((
            execution.outputs().to_vec(),
            execution.continuous_replay_point()?,
        ))
    }
}
