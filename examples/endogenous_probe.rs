//! E-35. Ten cells, four plastic contacts, no externally scheduled probes.
//! The simulator runs to the end before the experiment reads a single event.
use std::error::Error;

use nerva::{
    config::{IntrinsicDynamicsConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::PlasticityRule,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const CUES: [NeuronId; 2] = [NeuronId(0), NeuronId(1)];
const OUTCOMES: [NeuronId; 2] = [NeuronId(2), NeuronId(3)];
const VETO: NeuronId = NeuronId(4);
const CONFLICT: NeuronId = NeuronId(5);
const MOTORS: [NeuronId; 2] = [NeuronId(6), NeuronId(7)];
const ECHO: NeuronId = NeuronId(8);
const COPY: NeuronId = NeuronId(9);
const VISITS: usize = 12;
const PERIOD: u64 = 64;
const X: u8 = 1;
const Y: u8 = 2;
const BOTH: u8 = X | Y;

// Only the four cue afferents are plastic. No cell IDs, motor choices,
// experiment outcomes or global training phases enter these hooks.
struct LocalConfirmation;

impl PlasticityRule for LocalConfirmation {
    fn accepts(&self, edge: &Synapse, polarity: Polarity) -> bool {
        edge.is_plastic() && polarity == Polarity::Excitatory
    }

    fn on_pre_arrival(&mut self, edge: &mut Synapse, _: &Neuron, time: SimTime) {
        // Only the pre-trace's local timestamp is needed. The event runtime
        // already recorded the transmission. Do not increment it a second time.
        edge.advance_pre_trace_to(time, 1.)
            .expect("monotone local arrival");
    }

    fn on_post_spike(&mut self, _: &Neuron, incoming: &mut [Synapse], time: SimTime) {
        for edge in incoming {
            let age = edge
                .pre_trace_updated_at()
                .and_then(|pre| time.duration_since(pre));
            if age == Some(4) {
                let w = (edge.weight().get() + 0.5).min(1.25);
                edge.set_weight(Weight::new(w).unwrap()).unwrap();
            }
        }
    }
}

// Bit masks are used only to construct a static world and to audit the run.
// Bit 0 denotes an edge to X and bit 1 an edge to Y.
#[derive(Clone, Copy, Default)]
struct Control {
    // Number of previous confirmations on each cue-to-outcome contact.
    prior: [[u8; 2]; 2],
    no_clock: bool,
    frozen: bool,
    no_veto: bool,
    no_conflict: bool,
    no_copy: bool,
    late_copy: bool,
    no_echo: bool,
}

fn circuit(world: [u8; 2], control: Control) -> Result<Network> {
    let mut net = Network::new();
    for index in 0..10 {
        let id = NeuronId(index);
        let clock = id == CUES[0];
        let config = NeuronConfig {
            resting_potential: 0.,
            reset_potential: 0.,
            threshold: 1.,
            membrane_tau_us: if clock { 64. } else { 1. },
            refractory_period_us: 0,
            intrinsic: IntrinsicDynamicsConfig {
                intrinsic_drive: if clock && !control.no_clock {
                    24_800.
                } else {
                    0.
                },
                ..Default::default()
            },
            ..Default::default()
        };
        let polarity = if id == VETO || id == COPY {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        net.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            polarity,
            None,
            config,
            SimTime::ZERO,
        )?)?;
    }
    let mut connect = |source, target, amplitude, delay, plastic| -> Result<()> {
        let id = SynapseId(net.synapse_count() as u64);
        net.add_synapse(Synapse::new(
            id,
            source,
            target,
            Weight::new(amplitude)?,
            delay,
            plastic,
        )?)?;
        Ok(())
    };
    connect(CUES[0], CUES[1], 1.25, PERIOD / 2, false)?;
    for (j, out) in OUTCOMES.into_iter().enumerate() {
        for (i, cue) in CUES.into_iter().enumerate() {
            let confirmations = control.prior[i][j];
            assert!(confirmations <= 2);
            connect(cue, out, 0.25 + 0.5 * f32::from(confirmations), 1, true)?;
        }
        // A single early spike excites the veto. Both together also cancel it.
        connect(out, VETO, 1.25, 1, false)?;
        connect(out, CONFLICT, 0.625, 1, false)?;
    }
    for (i, motor) in MOTORS.into_iter().enumerate() {
        connect(CUES[i], motor, 1.25, 3, false)?;
        if !control.no_veto {
            connect(VETO, motor, 0.75, 1, false)?;
        }
        if !control.no_conflict {
            connect(CONFLICT, motor, 0.75, 1, false)?;
        }
        // A one-edge sensory return and two two-edge internal paths have
        // equal total latency. The learner cannot separate them by latency.
        for (j, out) in OUTCOMES.into_iter().enumerate() {
            if world[i] & (1 << j) != 0 {
                connect(motor, out, 1.25, 2, false)?;
            }
        }
        connect(motor, ECHO, 1.25, 1, false)?;
        connect(motor, COPY, 1.25, 1, false)?;
    }
    if !control.no_echo {
        connect(ECHO, OUTCOMES[0], 1.25, 1, false)?;
    }
    if !control.no_copy {
        connect(
            COPY,
            OUTCOMES[0],
            1.25,
            1 + u64::from(control.late_copy),
            false,
        )?;
    }
    Ok(net)
}

#[derive(Default, Debug)]
struct Audit {
    predictions: [Vec<u8>; 2],
    probes: [Vec<bool>; 2],
    responses: [Vec<u8>; 2],
    weights: [[f32; 2]; 2],
    updates: usize,
    spikes: usize,
    edges: usize,
}

impl Audit {
    fn counts(&self) -> [usize; 2] {
        self.probes
            .each_ref()
            .map(|visits| visits.iter().filter(|&&p| p).count())
    }

    fn report(&self) -> Value {
        json!({
            "probes": self.counts(), "motor_by_visit": self.probes,
            "early_prediction_masks": self.predictions, "late_response_masks": self.responses,
            "weights": self.weights, "updates": self.updates, "spikes": self.spikes, "edges": self.edges,
        })
    }
}

fn run(world: [u8; 2], control: Control) -> Result<Audit> {
    let mut sim = Simulation::new(
        circuit(world, control)?,
        LocalConfirmation,
        RuntimeConfig::default(),
        1.,
    )?;
    if control.frozen {
        sim.freeze_learning();
    }
    let end = PERIOD * VISITS as u64 + PERIOD / 2 + 12;
    let report = sim.run_until(SimTime(end))?;

    // Offline audit. All predictions, learning and motor spikes have happened.
    let mut audit = Audit {
        spikes: report.spikes_emitted,
        edges: sim.network().synapse_count(),
        ..Audit::default()
    };
    let mut emitted = std::collections::BTreeSet::new();
    let mut motors = 0;
    for event in sim.event_log().iter() {
        match event {
            ObservationEvent::ExternalInput { .. } => panic!("unexpected external stimulus"),
            ObservationEvent::SpikeEmitted(spike) => {
                assert!(emitted.insert((spike.time.0, spike.neuron_id)));
                motors += usize::from(MOTORS.contains(&spike.neuron_id));
            }
            ObservationEvent::WeightChanged {
                time,
                old_weight,
                new_weight,
                ..
            } => {
                assert_eq!(time.0 % (PERIOD / 2), 5, "only late confirmation can learn");
                assert_eq!(new_weight.get() - old_weight.get(), 0.5);
                audit.updates += 1;
            }
            _ => {}
        }
    }
    assert_eq!(audit.spikes, emitted.len());
    for edge in sim.network().synapses().filter(|edge| edge.is_plastic()) {
        let i = CUES.iter().position(|&n| n == edge.pre()).unwrap();
        let j = OUTCOMES.iter().position(|&n| n == edge.post()).unwrap();
        audit.weights[i][j] = edge.weight().get();
    }
    if control.no_clock {
        assert_eq!(audit.spikes, 0);
        return Ok(audit);
    }
    let mask = |t| {
        u8::from(emitted.contains(&(t, OUTCOMES[0])))
            + 2 * u8::from(emitted.contains(&(t, OUTCOMES[1])))
    };
    for visit in 1..=VISITS as u64 {
        for i in 0..2 {
            let t = PERIOD * visit + PERIOD / 2 * i as u64;
            assert!(emitted.contains(&(t, CUES[i])), "missing context at {t}");
            audit.predictions[i].push(mask(t + 1));
            audit.probes[i].push(emitted.contains(&(t + 3, MOTORS[i])));
            audit.responses[i].push(mask(t + 5));
        }
    }
    assert_eq!(
        motors,
        audit.counts().iter().sum::<usize>(),
        "unexpected motor activity"
    );
    Ok(audit)
}

fn check_world(world: [u8; 2]) -> Result<Audit> {
    let audit = run(world, Control::default())?;
    for (i, &reply) in world.iter().enumerate() {
        for n in 0..VISITS {
            let probe = n < 2 || reply == 0 || reply == BOTH;
            assert_eq!(audit.probes[i][n], probe);
            assert_eq!(audit.predictions[i][n], if n < 2 { 0 } else { reply });
            assert_eq!(audit.responses[i][n], if probe { reply } else { 0 });
        }
        for j in 0..2 {
            let expected = if reply & (1 << j) == 0 { 0.25 } else { 1.25 };
            assert_eq!(audit.weights[i][j], expected);
        }
    }
    assert_eq!(
        audit.updates,
        2 * (world[0].count_ones() + world[1].count_ones()) as usize
    );
    Ok(audit)
}

fn controls() -> Result<Value> {
    let mut rows = serde_json::Map::new();
    let mut check = |name: &str, world, control, expected| -> Result<Audit> {
        let audit = run(world, control)?;
        assert_eq!(audit.counts(), expected, "{name}");
        rows.insert(
            name.to_owned(),
            json!({"world":world, "audit":audit.report()}),
        );
        Ok(audit)
    };
    for (name, prior, expected) in [
        ("known_a", [[2, 0], [0, 0]], [0, 2]),
        ("known_b", [[0, 0], [0, 2]], [2, 0]),
        ("both_known", [[2, 0], [0, 2]], [0, 0]),
        ("wrong_a", [[0, 2], [0, 2]], [0, 0]),
    ] {
        let audit = check(
            name,
            [X, Y],
            Control {
                prior,
                ..Default::default()
            },
            expected,
        )?;
        if prior[0] == [0, 2] {
            assert!(audit.predictions[0].iter().all(|&reply| reply == Y));
        }
    }
    check(
        "no_clock",
        [X, Y],
        Control {
            no_clock: true,
            ..Default::default()
        },
        [0, 0],
    )?;
    let frozen = check(
        "frozen",
        [X, Y],
        Control {
            frozen: true,
            ..Default::default()
        },
        [VISITS; 2],
    )?;
    assert_eq!(frozen.updates, 0);
    check(
        "no_veto",
        [X, Y],
        Control {
            no_veto: true,
            ..Default::default()
        },
        [VISITS; 2],
    )?;
    check(
        "no_conflict",
        [BOTH, BOTH],
        Control {
            no_conflict: true,
            ..Default::default()
        },
        [2, 2],
    )?;
    for (name, control) in [
        (
            "no_copy",
            Control {
                no_copy: true,
                ..Default::default()
            },
        ),
        (
            "late_copy",
            Control {
                late_copy: true,
                ..Default::default()
            },
        ),
    ] {
        let wrong = check(name, [0, 0], control, [2, 2])?;
        assert_eq!(wrong.weights, [[1.25, 0.25]; 2]);
    }
    let clean = check(
        "no_echo_or_copy",
        [X, Y],
        Control {
            no_echo: true,
            no_copy: true,
            ..Default::default()
        },
        [2, 2],
    )?;
    assert_eq!(clean.weights, [[1.25, 0.25], [0.25, 1.25]]);
    Ok(Value::Object(rows))
}

// Compare the continuous event run to the discrete Lean recurrence, strictly
// after the run. Enumerate all 3^4 starting states, including wrong beliefs.
fn audit_priors() -> Result<Value> {
    let mut cases = 0;
    let mut correct = 0;
    let mut wrong = 0;
    let mut conflict = 0;
    for code in 0..81_u8 {
        let prior = [[code % 3, code / 3 % 3], [code / 9 % 3, code / 27]];
        for a in 0..=BOTH {
            for b in 0..=BOTH {
                let world = [a, b];
                let audit = run(
                    world,
                    Control {
                        prior,
                        ..Default::default()
                    },
                )?;
                cases += 1;
                for (i, &reply) in world.iter().enumerate() {
                    let mut state = prior[i];
                    for n in 0..VISITS {
                        let early = u8::from(state[0] == 2) + 2 * u8::from(state[1] == 2);
                        let expects_probe = early == 0 || early == BOTH;
                        let late = if expects_probe { reply } else { 0 };
                        assert_eq!(audit.predictions[i][n], early);
                        assert_eq!(audit.probes[i][n], expects_probe);
                        assert_eq!(audit.responses[i][n], late);
                        for (j, weight) in state.iter_mut().enumerate() {
                            *weight = (*weight + ((late >> j) & 1)).min(2);
                        }
                    }
                    assert_eq!(audit.weights[i], state.map(|w| 0.25 + f32::from(w) * 0.5));
                    if reply == X || reply == Y {
                        match audit.predictions[i][VISITS - 1] {
                            p if p == reply => correct += 1,
                            BOTH => conflict += 1,
                            X | Y => wrong += 1,
                            _ => panic!("a unique response should have registered"),
                        }
                    }
                }
            }
        }
    }
    Ok(json!({
        "initial_states":81, "cases":cases, "visits":cases * VISITS * 2,
        "contexts_with_unique_answer":{
            "correct":correct, "wrong":wrong, "conflict":conflict,
        }
    }))
}

fn main() -> Result<()> {
    let mut worlds = Vec::new();
    for a in 0..=BOTH {
        for b in 0..=BOTH {
            let audit = check_world([a, b])?;
            worlds.push(json!({"world":[a,b], "audit":audit.report()}));
        }
    }
    let result = json!({
        "neurons":10, "plastic_edges":4, "visits_per_context":VISITS,
        "mask_key":["none", "X", "Y", "X+Y"], "worlds":worlds, "controls":controls()?,
        "prior_audit":audit_priors()?,
    });
    println!("{}", serde_json::to_string_pretty(&result)?);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn all_sixteen_worlds_match_the_predicted_dynamics() -> Result<()> {
        for a in 0..=BOTH {
            for b in 0..=BOTH {
                check_world([a, b])?;
            }
        }
        Ok(())
    }

    #[test]
    fn target_swap_exchanges_early_predictions_without_changing_probe_counts() -> Result<()> {
        let a = check_world([X, Y])?;
        let b = check_world([Y, X])?;
        assert_eq!(a.probes, b.probes);
        assert_eq!(a.predictions[0], b.predictions[1]);
        assert_eq!(a.predictions[1], b.predictions[0]);
        assert_ne!(a.predictions[0], b.predictions[0]);
        Ok(())
    }

    #[test]
    fn motor_drive_needs_open_context_and_matched_echo_cancellation() -> Result<()> {
        controls()?;
        Ok(())
    }

    #[test]
    fn wrong_prior_and_double_confirmation_are_distinct_failure_modes() -> Result<()> {
        let results = audit_priors()?;
        // For each unique response, 6 of 9 local starting pairs recover,
        // 2 falsely suppress the probe and 1 continues to signal a conflict.
        assert_eq!(
            results["contexts_with_unique_answer"],
            json!({
                "correct":864, "wrong":288, "conflict":144,
            })
        );
        Ok(())
    }
}
