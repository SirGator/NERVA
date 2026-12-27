//! Read-only observation of one iterative step.
//!
//! The step state holds what routing and halting need between steps: the
//! outputs of the previous step, the gates derived from them and the current
//! timestamp. It never owns neuron state; the authoritative records stay in the
//! graph.

use crate::core::{NeuronDynamicsParams, NeuronDynamicsState, SimTime};

/// Which existing state quantity is read as the continuous output of a neuron.
///
/// Every variant reads an existing field of the numerical record; none of them
/// changes the neuron physics. The default is the deviation from the resting
/// potential, so a resting network transmits zeros instead of its absolute
/// membrane potential.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum OutputReadout {
    /// Membrane potential relative to the resting potential.
    #[default]
    RestingDeviation,
    /// The absolute membrane potential.
    MembranePotential,
    /// The exponentially decaying spike trace.
    ActivityTrace,
    /// The exponentially decaying absolute-input trace.
    InputTrace,
}

impl OutputReadout {
    /// Reads the configured quantity from a record and its parameters.
    pub fn read(self, state: &NeuronDynamicsState, params: &NeuronDynamicsParams) -> f32 {
        match self {
            Self::RestingDeviation => state.membrane_potential - params.resting_potential,
            Self::MembranePotential => state.membrane_potential,
            Self::ActivityTrace => state.activity_trace,
            Self::InputTrace => state.input_trace,
        }
    }
}

/// Observation carried from one step into the next.
#[derive(Clone, Debug, PartialEq)]
pub struct StepState {
    time: SimTime,
    step: u32,
    outputs: Vec<f32>,
    previous_outputs: Vec<f32>,
    gates: Vec<f32>,
}

impl StepState {
    /// An empty observation at `time`.
    pub fn new(time: SimTime, rows: usize, edges: usize) -> Self {
        Self::at_run_start(time, vec![0.0; rows], vec![1.0; edges])
    }

    pub(super) fn at_run_start(time: SimTime, outputs: Vec<f32>, gates: Vec<f32>) -> Self {
        Self {
            time,
            step: 0,
            previous_outputs: outputs.clone(),
            outputs,
            gates,
        }
    }

    pub(super) fn restore_history(&mut self, step: u32, previous: &[f32]) {
        self.previous_outputs.copy_from_slice(previous);
        self.step = step;
    }

    pub(super) fn restart_run(&mut self) {
        if self.step != 0 {
            self.previous_outputs.copy_from_slice(&self.outputs);
            self.step = 0;
        }
    }

    /// Timestamp of the last executed step.
    pub fn time(&self) -> SimTime {
        self.time
    }

    /// Number of executed steps.
    pub fn step(&self) -> u32 {
        self.step
    }

    /// Outputs of the last executed step, in row order.
    pub fn outputs(&self) -> &[f32] {
        &self.outputs
    }

    /// Outputs of the step before the last one, in row order.
    pub fn previous_outputs(&self) -> &[f32] {
        &self.previous_outputs
    }

    /// Gates used by the next step, in edge order.
    pub fn gates(&self) -> &[f32] {
        &self.gates
    }

    pub(super) fn set_gates(&mut self, gates: Vec<f32>) {
        self.gates = gates;
    }

    /// Largest absolute output change of the last executed step.
    pub fn max_output_delta(&self) -> f32 {
        self.outputs
            .iter()
            .zip(&self.previous_outputs)
            .map(|(current, previous)| (current - previous).abs())
            .fold(0.0_f32, f32::max)
    }

    /// Replaces the observation after one executed step.
    pub(crate) fn advance(&mut self, time: SimTime, outputs: Vec<f32>, gates: Vec<f32>) -> Vec<f32> {
        self.previous_outputs = std::mem::replace(&mut self.outputs, outputs);
        let previous_gates = std::mem::replace(&mut self.gates, gates);
        self.time = time;
        self.step = self.step.saturating_add(1);
        previous_gates
    }

    /// Restores the observation to a fresh run at `time`.
    pub(crate) fn reset(&mut self, time: SimTime, outputs: Vec<f32>, gates: Vec<f32>) {
        self.previous_outputs = outputs.clone();
        self.outputs = outputs;
        self.gates = gates;
        self.time = time;
        self.step = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delta_reports_the_largest_change() {
        let mut state = StepState::new(SimTime::ZERO, 3, 2);
        state.advance(
            SimTime::from_micros(1),
            vec![1.0, -2.0, 0.5],
            vec![1.0, 1.0],
        );
        state.advance(
            SimTime::from_micros(2),
            vec![1.5, -2.0, 0.5],
            vec![1.0, 1.0],
        );

        assert_eq!(state.step(), 2);
        assert_eq!(state.time(), SimTime::from_micros(2));
        assert_eq!(state.previous_outputs(), [1.0, -2.0, 0.5]);
        assert!((state.max_output_delta() - 0.5).abs() < 1e-6);
    }

    #[test]
    fn reset_restores_a_fresh_run() {
        let mut state = StepState::new(SimTime::ZERO, 2, 1);
        state.advance(SimTime::from_micros(1), vec![3.0, 4.0], vec![0.5]);
        state.reset(SimTime::ZERO, vec![0.0, 0.0], vec![1.0]);

        assert_eq!(state.step(), 0);
        assert_eq!(state.time(), SimTime::ZERO);
        assert_eq!(state.outputs(), [0.0, 0.0]);
        assert_eq!(state.max_output_delta(), 0.0);
    }

    #[test]
    fn readout_selects_an_existing_field() {
        let neuron = crate::core::Neuron::new(
            crate::core::NeuronId(1),
            crate::math::Position3D::ORIGIN,
            crate::core::Polarity::Excitatory,
            None,
            crate::config::NeuronConfig::default(),
            SimTime::ZERO,
        )
        .expect("valid neuron");
        let params = neuron.numerical_params();
        let mut state = neuron.numerical_state();
        state.membrane_potential = -60.0;
        state.activity_trace = 2.0;
        state.input_trace = 3.0;

        assert_eq!(
            OutputReadout::RestingDeviation.read(&state, &params),
            -60.0 - params.resting_potential
        );
        assert_eq!(
            OutputReadout::MembranePotential.read(&state, &params),
            -60.0
        );
        assert_eq!(OutputReadout::ActivityTrace.read(&state, &params), 2.0);
        assert_eq!(OutputReadout::InputTrace.read(&state, &params), 3.0);
    }
}
