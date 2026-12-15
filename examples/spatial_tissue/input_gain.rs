//! Opt-in amplification from a cell's pre-batch voltage or last spike.

use nerva::{
    compute::{ComputeBackend, ComputeError, CpuCompute, DenseNeuronBatch, FlatNeuronInputs},
    core::{NeuronId, SimTime, Spike},
};
use std::{cell::Cell, collections::BTreeSet, rc::Rc};

#[derive(Clone, Copy, Debug)]
pub(super) enum Gain {
    Constant(f32),
    Voltage { onset: f32, maximum: f32 },
    Recovered { quiet_us: u64, maximum: f32 },
}

impl Gain {
    pub(super) fn validate(self) -> Result<(), &'static str> {
        let maximum = match self {
            Self::Constant(maximum) => maximum,
            Self::Recovered { quiet_us, maximum } => {
                if quiet_us == 0 {
                    return Err("Missing recovery interval");
                }
                maximum
            }
            Self::Voltage { onset, maximum } => {
                if !(0. ..1.).contains(&onset) {
                    return Err("Input-gain onset must be in [0, 1)");
                }
                maximum
            }
        };
        if !maximum.is_finite() || maximum < 0. {
            return Err("Input gain must be finite and nonnegative");
        }
        Ok(())
    }

    fn extra(self, level: f64, elapsed: Option<u64>) -> f64 {
        match self {
            Self::Constant(maximum) => f64::from(maximum),
            Self::Recovered { quiet_us, maximum } => {
                if elapsed.is_none_or(|age| age >= quiet_us) {
                    f64::from(maximum)
                } else {
                    0.
                }
            }
            Self::Voltage { onset, maximum } => {
                let onset = f64::from(onset);
                f64::from(maximum) * ((level - onset) / (1. - onset)).clamp(0., 1.)
            }
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct GainStats {
    pub positive_batches: u64,
    pub amplified_batches: u64,
    pub positive_input: f64,
    pub extra_input: f64,
}

pub(super) struct InputGain {
    targets: BTreeSet<NeuronId>,
    gain: Gain,
    stats: Rc<Cell<GainStats>>,
}

impl InputGain {
    pub(super) fn new(
        targets: impl IntoIterator<Item = NeuronId>,
        gain: Gain,
        stats: Rc<Cell<GainStats>>,
    ) -> Self {
        Self {
            targets: targets.into_iter().collect(),
            gain,
            stats,
        }
    }
}

impl ComputeBackend for InputGain {
    fn diagnostic_fork(&self) -> Option<Box<dyn ComputeBackend>> {
        Some(Box::new(Self {
            targets: self.targets.clone(),
            gain: self.gain,
            stats: Rc::new(Cell::new(self.stats.get())),
        }))
    }

    fn advance_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        time: SimTime,
    ) -> Result<(), ComputeError> {
        CpuCompute.advance_neurons(neurons, time)
    }

    fn integrate_neurons(
        &mut self,
        neurons: &mut DenseNeuronBatch,
        inputs: &mut FlatNeuronInputs,
        time: SimTime,
    ) -> Result<Vec<Spike>, ComputeError> {
        if neurons.neuron_ids() != inputs.neuron_ids() {
            return Err(ComputeError::InvalidBatch {
                reason: "input IDs differ from dense state IDs",
            });
        }
        let mut stats = self.stats.get();
        for (row, ((id, params), state)) in neurons
            .neuron_ids()
            .iter()
            .zip(neurons.params())
            .zip(neurons.states())
            .enumerate()
        {
            if time < state.refractory_until || !self.targets.contains(id) {
                continue;
            }
            let rest = f64::from(params.resting_potential);
            let threshold = f64::from(
                state.threshold + state.threshold_modulation + state.threshold_adaptation,
            );
            let level = (f64::from(state.membrane_potential) - rest) / (threshold - rest);
            let elapsed =
                (state.last_spike_valid != 0).then(|| time.0.saturating_sub(state.last_spike_time));
            let factor = 1. + self.gain.extra(level, elapsed);
            let mut positive = 0.;
            let mut extra = 0.;
            for value in inputs.row_mut(row).expect("validated input layout") {
                if *value > 0. && value.is_finite() {
                    let original = f64::from(*value);
                    let amplified = (original * factor).min(f64::from(f32::MAX)) as f32;
                    positive += original;
                    extra += f64::from(amplified) - original;
                    *value = amplified;
                }
            }
            stats.positive_batches += u64::from(positive > 0.);
            stats.amplified_batches += u64::from(extra > 0.);
            stats.positive_input += positive;
            stats.extra_input += extra;
        }
        self.stats.set(stats);
        CpuCompute.integrate_neurons(neurons, inputs, time)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nerva::{
        config::{NeuronConfig, RuntimeConfig},
        core::{Network, Neuron, Polarity},
        learning::NoPlasticity,
        math::Position3D,
        runtime::Simulation,
    };

    #[test]
    fn recovery_gates_only_the_surplus_and_includes_first_input() {
        let rule = Gain::Recovered {
            maximum: 1.,
            quiet_us: 12_000,
        };
        assert_eq!(rule.extra(0., None), 1.);
        assert_eq!(rule.extra(1., Some(11_999)), 0.);
        assert_eq!(rule.extra(0., Some(12_000)), 1.);
    }

    #[test]
    fn gain_uses_the_voltage_before_the_simultaneous_input_batch() {
        let primed = NeuronId(0);
        let coincident = NeuronId(1);
        let control = NeuronId(2);
        let mut network = Network::new();
        for id in [primed, coincident, control] {
            network
                .add_neuron(
                    Neuron::new(
                        id,
                        Position3D::ORIGIN,
                        Polarity::Excitatory,
                        None,
                        NeuronConfig {
                            resting_potential: 0.,
                            reset_potential: 0.,
                            threshold: 1.,
                            membrane_tau_us: 10_000.,
                            ..Default::default()
                        },
                        SimTime::ZERO,
                    )
                    .unwrap(),
                )
                .unwrap();
        }
        let stats = Rc::new(Cell::new(GainStats::default()));
        let backend = InputGain::new(
            [primed, coincident],
            Gain::Voltage {
                onset: 0.2,
                maximum: 1.5,
            },
            Rc::clone(&stats),
        );
        let mut simulation = Simulation::new(network, NoPlasticity, RuntimeConfig::default(), 1.)
            .unwrap()
            .with_compute_backend(backend);
        for id in [primed, control] {
            simulation
                .schedule_external_input(SimTime::ZERO, id, 0.4)
                .unwrap();
        }
        let arrival = SimTime(500);
        simulation
            .schedule_external_input(arrival, coincident, 0.4)
            .unwrap();
        for id in [primed, coincident, control] {
            simulation
                .schedule_external_input(arrival, id, 0.5)
                .unwrap();
            simulation
                .schedule_external_input(arrival, id, -0.01)
                .unwrap();
        }
        simulation.run_until(arrival).unwrap();
        assert_eq!(
            simulation.network().neuron(primed).unwrap().spike_count(),
            1
        );
        for id in [coincident, control] {
            assert_eq!(simulation.network().neuron(id).unwrap().spike_count(), 0);
        }
        assert_eq!(stats.get().positive_batches, 3);
        assert_eq!(stats.get().amplified_batches, 1);
        assert!(stats.get().extra_input > 0.);
    }
}
