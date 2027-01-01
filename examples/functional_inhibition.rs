//! E-22: recognition with matched output counts in the native event kernel.
use std::error::Error;

use nerva::{
    config::{NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::NoPlasticity,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const A: NeuronId = NeuronId(1);
const B: NeuronId = NeuronId(2);
const BACKGROUND: NeuronId = NeuronId(3);
const OUT_A: NeuronId = NeuronId(4);
const OUT_B: NeuronId = NeuronId(5);
const INHIBIT_A: NeuronId = NeuronId(6);
const INHIBIT_B: NeuronId = NeuronId(7);
const INHIBIT_BACKGROUND: NeuronId = NeuronId(8);
const UNIFORM: NeuronId = NeuronId(9);
const READOUT: SimTime = SimTime(3);

#[derive(Clone, Copy)]
enum Mode {
    Open,
    Uniform,
    Targeted(f32),
}

fn panel(mode: Mode, a: bool, b: bool, background: bool) -> Result<[bool; 2]> {
    let mut network = Network::new();
    for id in [
        A,
        B,
        BACKGROUND,
        OUT_A,
        OUT_B,
        INHIBIT_A,
        INHIBIT_B,
        INHIBIT_BACKGROUND,
        UNIFORM,
    ] {
        let polarity = if [INHIBIT_A, INHIBIT_B, INHIBIT_BACKGROUND, UNIFORM].contains(&id) {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        network.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            polarity,
            None,
            NeuronConfig {
                resting_potential: 0.0,
                reset_potential: 0.0,
                threshold: 1.0,
                refractory_period_us: 0,
                ..NeuronConfig::default()
            },
            SimTime::ZERO,
        )?)?;
    }
    let excitatory = [
        (A, OUT_A, 1.0, 2),
        (A, OUT_B, 0.5, 2),
        (B, OUT_A, 0.5, 2),
        (B, OUT_B, 1.0, 2),
        (BACKGROUND, OUT_A, 1.25, 2),
        (BACKGROUND, OUT_B, 1.25, 2),
        (A, INHIBIT_A, 1.0, 1),
        (B, INHIBIT_B, 1.0, 1),
        (BACKGROUND, INHIBIT_BACKGROUND, 1.0, 1),
    ];
    let targeted;
    let inhibitory: &[_] = match mode {
        Mode::Open => &[],
        Mode::Uniform => &[(UNIFORM, OUT_A, 0.5, 1), (UNIFORM, OUT_B, 0.5, 1)],
        Mode::Targeted(background_gain) => {
            targeted = [
                (INHIBIT_A, OUT_B, 0.5, 1),
                (INHIBIT_B, OUT_A, 0.5, 1),
                (INHIBIT_BACKGROUND, OUT_A, background_gain, 1),
                (INHIBIT_BACKGROUND, OUT_B, background_gain, 1),
            ];
            &targeted
        }
    };
    for (index, &(source, target, amplitude, delay)) in
        excitatory.iter().chain(inhibitory).enumerate()
    {
        network.add_synapse(Synapse::new(
            SynapseId(index as u64 + 1),
            source,
            target,
            Weight::new(amplitude)?,
            delay,
            false,
        )?)?;
    }

    let mut runtime = Simulation::new(network, NoPlasticity, RuntimeConfig::default(), 1.0)?;
    for (source, enabled) in [(A, a), (B, b), (BACKGROUND, background)] {
        if enabled {
            runtime.schedule_external_input(SimTime(1), source, 1.0)?;
        }
    }
    runtime.schedule_external_input(SimTime(2), UNIFORM, 1.0)?;
    runtime.run_until(READOUT)?;
    let mut output = [false; 2];
    for event in runtime.event_log() {
        if let ObservationEvent::SpikeEmitted(spike) = event
            && let Some(index) = [OUT_A, OUT_B].iter().position(|&id| id == spike.neuron_id)
        {
            assert_eq!(spike.time, READOUT);
            assert!(!output[index]);
            output[index] = true;
        }
    }
    Ok(output)
}

fn main() -> Result<()> {
    let mut report = serde_json::Map::new();
    for (label, mode, wanted) in [
        ("open", Mode::Open, (5, 12, 4, 0)),
        ("uniform", Mode::Uniform, (4, 8, 2, 2)),
        ("targeted", Mode::Targeted(1.25), (8, 8, 0, 0)),
        ("targeted_minus", Mode::Targeted(19.0 / 16.0), (8, 8, 0, 0)),
        ("targeted_plus", Mode::Targeted(21.0 / 16.0), (5, 4, 0, 4)),
    ] {
        let mut counts = (0, 0, 0, 0);
        for background in [false, true] {
            for a in [false, true] {
                for b in [false, true] {
                    let output = panel(mode, a, b, background)?;
                    counts.0 += usize::from(output == [a, b]);
                    for (actual, expected) in output.into_iter().zip([a, b]) {
                        counts.1 += usize::from(actual);
                        counts.2 += usize::from(actual && !expected);
                        counts.3 += usize::from(!actual && expected);
                    }
                }
            }
        }
        assert_eq!(counts, wanted, "{label}");
        report.insert(
            label.into(),
            json!({
                "exact_masks": counts.0, "output_spikes": counts.1,
                "false_positives": counts.2, "false_negatives": counts.3,
            }),
        );
    }
    println!("{}", json!(report));
    Ok(())
}
