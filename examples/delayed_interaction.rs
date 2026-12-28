//! A fixed witness for representability, outside training and generation.
//! No activation is read or changed by the host between the two stimuli.
use nerva::{
    config::NeuronConfig,
    core::{
        Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId,
        continuous::{Activation, ContinuousParams},
    },
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{IterativeConfig, IterativeExecution, RoutingConfig},
};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const INPUT: NeuronId = NeuronId(7);
const EXCITATORY: NeuronId = NeuronId(12);
const INHIBITORY: NeuronId = NeuronId(18);
const SINGLE: NeuronId = NeuronId(21);
const EQUAL: NeuronId = NeuronId(31);

fn build(m: f32, inhibitory: bool) -> Result<IterativeExecution> {
    let mut net = Network::new();
    for id in [INPUT, EXCITATORY, INHIBITORY, SINGLE, EQUAL] {
        let polarity = if id == INHIBITORY {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            polarity,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    for (index, (src, dst, weight)) in [
        (INPUT, EXCITATORY, 1.),
        (INPUT, INHIBITORY, 1.),
        (EXCITATORY, SINGLE, 1.),
        (INHIBITORY, SINGLE, if inhibitory { 2. } else { 0. }),
    ]
    .into_iter()
    .enumerate()
    {
        net.add_synapse(Synapse::new(
            SynapseId(index as u64 + 1),
            src,
            dst,
            Weight::new(weight)?,
            1,
            false,
        )?)?;
    }
    let mut lane = IterativeExecution::new_continuous(
        net,
        IterativeConfig {
            routing: RoutingConfig::default(),
            persistent_state: true,
            ..Default::default()
        },
        ContinuousParams {
            activation: Activation::Relu,
            ..Default::default()
        },
    )?;
    lane.set_continuous_memory_offsets(BTreeMap::from([(INPUT, m)]))?;
    lane.set_continuous_bias_offsets(BTreeMap::from([(INHIBITORY, -0.65), (EQUAL, 0.165)]))?;
    Ok(lane)
}

fn response(lane: &mut IterativeExecution, lag: u32, a: f32, b: f32) -> Result<f32> {
    lane.reset()?;
    if lag == 0 {
        lane.tick_inference(&[(INPUT, a + b)])?;
    } else {
        lane.tick_inference(&[(INPUT, a)])?;
        for _ in 1..lag {
            lane.tick_inference(&[])?;
        }
        lane.tick_inference(&[(INPUT, b)])?;
    }
    for _ in 0..2 {
        lane.tick_inference(&[])?;
    }
    let output = |id| lane.outputs()[lane.edges().row_of(id).unwrap()];
    assert_eq!(output(EQUAL), 0.165);
    Ok(output(SINGLE))
}

fn main() -> Result<()> {
    println!(
        "inhibition\tmemory\tlag\tretained\tmin_single\tmax_equal\tgap\tmin_margin\tcorrect\tobservations\tmax_error"
    );
    for inhibit in [false, true] {
        for m in [0., 0.3, 0.85, 0.98, 1.] {
            let mut lane = build(m, inhibit)?;
            for d in [0, 1, 2, 4, 8, 16] {
                let w = f64::from(m).powi(d as i32);
                let mut min_single = f32::INFINITY;
                let mut max_equal = f32::NEG_INFINITY;
                let mut worst = 0f64;
                let mut correct = 0;
                let mut count = 0;
                // Deduplicate absent inputs. Each distinct current pair has
                // a single vote, including silence and both single groups.
                let levels = || std::iter::once(0.).chain((90..=110).map(|i| i as f32 / 100.));
                for a in levels() {
                    for b in levels() {
                        let y = response(&mut lane, d, a, b)?;
                        let x = w * f64::from(a) + f64::from(b);
                        let expected = if inhibit { x.min(1.3 - x).max(0.) } else { x };
                        worst = worst.max((f64::from(y) - expected).abs());
                        let single = (a == 0.) != (b == 0.);
                        if single {
                            min_single = min_single.min(y);
                        } else {
                            max_equal = max_equal.max(y);
                        }
                        correct += usize::from(if single { y > 0.165 } else { y < 0.165 });
                        count += 1;
                    }
                }
                let gap = min_single - max_equal;
                let margin = (min_single - 0.165).min(0.165 - max_equal);
                assert!(worst < 2e-6);
                if inhibit && w >= 0.3 {
                    assert!(gap >= 0.07 - 2e-6 && margin >= 0.035 - 2e-6 && correct == count);
                }
                if !inhibit {
                    assert!(gap <= 0.);
                }
                println!(
                    "{inhibit}\t{m}\t{d}\t{w:.10}\t{min_single:.9}\t{max_equal:.9}\t{gap:.9}\t{margin:.9}\t{correct}\t{count}\t{worst:.10}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn decision_changes_only_after_two_graph_steps() -> Result<()> {
    let mut lane = build(0.3, true)?;
    let row = lane.edges().row_of(SINGLE).unwrap();
    lane.tick_inference(&[(INPUT, 1.)])?;
    assert_eq!(lane.outputs()[row], 0.);
    lane.tick_inference(&[])?;
    assert_eq!(lane.outputs()[row], 0.);
    lane.tick_inference(&[])?;
    assert!((lane.outputs()[row] - 0.3).abs() < 1e-6);
    Ok(())
}

#[test]
fn interaction_requires_the_signed_path_and_retention() -> Result<()> {
    for (m, inhibit, success) in [(0.3, true, true), (0., true, false), (0.3, false, false)] {
        let mut lane = build(m, inhibit)?;
        let mut solved = true;
        for (a, b) in [(0., 0.), (1., 0.), (0., 1.), (1., 1.)] {
            let y = response(&mut lane, 1, a, b)?;
            solved &= (y > 0.165) == ((a == 0.) != (b == 0.));
        }
        assert_eq!(solved, success);
    }
    Ok(())
}
