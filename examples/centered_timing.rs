//! Two-neuron temporal discrimination and exact centered-update checks.
//! cargo run --release --offline --example centered_timing
use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::{
        DecayingTrace, PairStdp,
        centered::{CenteredDynamics, Contact, VoltageMean},
    },
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Sim = Simulation<PairStdp>;
const PRE: NeuronId = NeuronId(0);
const POST: NeuronId = NeuronId(1);
const LINK: SynapseId = SynapseId(0);
const STEP: u64 = 5_000;
const DELAY: u64 = 200;
const PERIOD: u64 = 32;
const REPEATS: u64 = 64;
const CAP: f32 = 0.95;
const INITIAL: [f32; 5] = [0.28, 0.38, 0.48, 0.58, 0.68];
const BIASES: [f32; 5] = [0.25, 0.35, 0.45, 0.55, 0.65];

/// Check the exact rational cases of CheckCenteredPlasticity.lean. In
/// addition to the signed weight change, check the trace at gate opening.
fn lean_checks() -> Result<f32> {
    let mut max_error = 0.0_f32;
    for (alpha, pre, post, open, e, positive, negative) in [
        (0.25_f32, 0, 0, 0, 0.25, 9. / 16., 7. / 16.),
        (0.25, 0, 1, 1, -0.125, 15. / 32., 17. / 32.),
        (0.25, 1, 0, 1, -0.125, 15. / 32., 17. / 32.),
        (0.25, 0, 2, 2, -0.0625, 31. / 64., 33. / 64.),
        (0.875, 0, 1, 1, -7. / 16., 25. / 64., 39. / 64.),
        (0.875, 0, 1, 2, 7. / 128., 263. / 512., 249. / 512.),
    ] {
        let dynamics = CenteredDynamics::new(
            1.,
            1. / 2_f32.ln(),
            Some(-1. / (-alpha).ln_1p()),
            0.5,
            Weight::new(1.)?,
        )?;
        for (p, expected) in [
            (Polarity::Excitatory, positive),
            (Polarity::Inhibitory, negative),
        ] {
            let mut contact = Contact::new(0.)?;
            let mut mean = VoltageMean::new(0.)?;
            let mut w = Weight::new(0.5)?;
            for i in 0..3 {
                w = dynamics.advance(
                    &mut contact,
                    f32::from(i == pre),
                    mean.observe(&dynamics, f32::from(i == post))?,
                    p,
                    f32::from(i == open),
                    w,
                )?;
                if i == open {
                    max_error = max_error.max((contact.evidence() - e).abs());
                }
            }
            max_error = max_error.max((w.get() - expected).abs());
        }
    }
    assert!(max_error < 1e-6);
    Ok(max_error)
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    A,
    B,
    C,
    D,
    E,
    Epre,
    Epost,
}

#[derive(Clone, Copy, Debug)]
enum Readout {
    Voltage,
    Peak,
    Spike,
    Sensory,
}

fn build(arm: Arm, start: f32) -> Result<Sim> {
    let mut net = Network::new();
    for id in [PRE, POST] {
        net.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig {
                resting_potential: 0.,
                reset_potential: 0.,
                threshold: 1.,
                membrane_tau_us: 500.,
                ..Default::default()
            },
            SimTime::ZERO,
        )?)?;
    }
    net.add_synapse(Synapse::new(
        LINK,
        PRE,
        POST,
        Weight::new(start)?,
        DELAY,
        true,
    )?)?;
    let mut pair = PairStdp::try_from_config(&LearningConfig {
        max_weight: CAP,
        ..Default::default()
    })?;
    if arm == Arm::B {
        pair.set_rate_correction(Some(2_000_000.))?;
    }
    let mut sim = Simulation::new(net, pair, RuntimeConfig::default(), 10.)?;
    sim.set_pair_rule_enabled(matches!(arm, Arm::A | Arm::B));
    if arm == Arm::C {
        sim.freeze_learning();
    }
    Ok(sim)
}

fn weight(sim: &Sim) -> Weight {
    sim.network().synapse(LINK).unwrap().weight()
}

/// A repeated causal filter of a single signal. No access to lag,
/// training labels, the other channel or a spike-pair lookup.
fn filtered(trace: &mut DecayingTrace, now: SimTime, value: f32) -> f32 {
    trace.add_impulse(now, 10_000., value).unwrap().min(1.)
}

#[derive(Clone, Copy)]
enum Pattern {
    Lag(i32),
    PreOnly,
    PostOnly,
    Alternating(i32),
}

/// Every bin is checked against emitted spikes and actual arrivals.
/// The local rule receives measured data, never the scheduled order.
fn present(sim: &mut Sim, t: u64, pre: bool, post: bool) -> Result<(Option<f32>, bool)> {
    if pre {
        sim.schedule_external_input(SimTime(t - DELAY), PRE, 1.1)?;
    }
    if post {
        sim.schedule_external_input(SimTime(t), POST, 1.1)?;
    }
    sim.run_until(SimTime(t))?;
    let mut arrival = None;
    let mut fired = false;
    for ev in sim.drain_event_log().into_events() {
        match ev {
            ObservationEvent::SynapticArrival {
                time,
                synapse_id: LINK,
                amplitude,
                ..
            } => {
                assert_eq!(time, SimTime(t));
                assert!(arrival.replace(amplitude).is_none());
            }
            ObservationEvent::SpikeEmitted(spike) if spike.neuron_id == POST => {
                assert_eq!(spike.time, SimTime(t));
                assert!(!fired);
                fired = true;
            }
            _ => {}
        }
    }
    assert_eq!((arrival.is_some(), fired), (pre, post));
    Ok((arrival, fired))
}

fn train(arm: Arm, readout: Readout, start: f32, pattern: Pattern) -> Result<Sim> {
    let mut sim = build(arm, start)?;
    let sensory = matches!(readout, Readout::Sensory);
    let rule = CenteredDynamics::new(
        STEP as f32,
        200_000.,
        (arm != Arm::D).then_some(20_000.),
        if sensory { 0.01 } else { 0.04 },
        Weight::new(CAP)?,
    )?;
    let mut mean = VoltageMean::new(if sensory { 0.5 } else { 0. })?;
    let mut contact = Contact::new(0.)?;
    let mut filter = DecayingTrace::new(SimTime::ZERO);
    let mut counts = (0, 0);
    for epoch in 0..REPEATS {
        let lag = match pattern {
            Pattern::Lag(l) => l,
            Pattern::Alternating(l) => {
                if epoch % 2 == 0 {
                    l
                } else {
                    -l
                }
            }
            _ => 0,
        };
        // Same absolute pair of bins for either order. The clock refers
        // to the arrival on POST, not the source neuron's emission.
        for bin in 0..PERIOD {
            let t = (1 + epoch * PERIOD + bin) * STEP;
            let pre = bin == 8 + (-lag).max(0) as u64 && !matches!(pattern, Pattern::PostOnly);
            let post = bin == 8 + lag.max(0) as u64 && !matches!(pattern, Pattern::PreOnly);
            let (arrival, fired) = present(&mut sim, t, pre, post)?;
            counts.0 += u64::from(arrival.is_some());
            counts.1 += u64::from(fired);
            if matches!(arm, Arm::A | Arm::B | Arm::C) {
                continue;
            }
            let mut x = if sensory {
                let amount = arrival.unwrap_or_default().abs();
                amount / (1. + amount)
            } else {
                f32::from(arrival.is_some())
            };
            let mut u = match readout {
                Readout::Spike => f32::from(fired),
                // With threshold 1 and no refractory overlap, this
                // reconstructs the potential just before reset clipped to 1.
                Readout::Peak if fired => 1.,
                Readout::Peak | Readout::Voltage | Readout::Sensory => {
                    // Advance a copy so silent bins observe the same clock
                    // without injecting artificial zero-current batches.
                    let mut cell = sim.network().neuron(POST).unwrap().clone();
                    cell.advance_to(SimTime(t))?;
                    cell.membrane_potential()
                }
            };
            match arm {
                Arm::Epre => x = filtered(&mut filter, SimTime(t), x),
                Arm::Epost => u = filtered(&mut filter, SimTime(t), u),
                _ => {}
            }
            if sensory {
                u = (0.5 + 0.5 * u).clamp(0., 1.);
            }
            let du = mean.observe(&rule, u)?;
            let w = rule.advance(&mut contact, x, du, Polarity::Excitatory, 1., weight(&sim))?;
            if w != weight(&sim) {
                sim.set_synapse_weights(&[(LINK, w)])?;
            }
        }
    }
    assert_eq!(
        counts,
        match pattern {
            Pattern::PreOnly => (REPEATS, 0),
            Pattern::PostOnly => (0, REPEATS),
            _ => (REPEATS, REPEATS),
        }
    );
    sim.freeze_learning();
    assert_eq!(sim.pending_event_count(), 0);
    Ok(sim)
}

fn recall(sim: &Sim, bias: f32, blocked: bool) -> Result<bool> {
    let mut copy = sim.diagnostic_fork()?;
    assert!(!copy.learning_enabled());
    if blocked {
        assert_eq!(copy.disable_synapses_and_cancel_arrivals(&[LINK])?, 0);
    }
    let t = (PERIOD * REPEATS + 32) * STEP;
    copy.schedule_external_input(SimTime(t - DELAY), PRE, 1.1)?;
    copy.schedule_external_input(SimTime(t), POST, bias)?;
    copy.run_until(SimTime(t))?;
    assert_eq!(weight(&copy), weight(sim));
    Ok(copy.event_log().iter().any(|ev| {
        matches!(ev, ObservationEvent::SpikeEmitted(s)
            if s.neuron_id == POST && s.time == SimTime(t))
    }))
}

fn summary(arm: Arm, readout: Readout, lag: i32) -> Result<()> {
    let mut totals = [0.; 6];
    let mut positive_only = 0;
    let mut negative_only = 0;
    let mut both = 0;
    let mut neither = 0;
    for start in INITIAL {
        let lead = train(arm, readout, start, Pattern::Lag(lag))?;
        let trail = train(arm, readout, start, Pattern::Lag(-lag))?;
        let pre = train(arm, readout, start, Pattern::PreOnly)?;
        let post = train(arm, readout, start, Pattern::PostOnly)?;
        let alt = train(arm, readout, start, Pattern::Alternating(lag))?;
        let rev = train(arm, readout, start, Pattern::Alternating(-lag))?;
        for (total, sim) in totals
            .iter_mut()
            .zip([&lead, &trail, &pre, &post, &alt, &rev])
        {
            *total += weight(sim).get() / INITIAL.len() as f32;
            assert!(weight(sim).get() <= CAP);
            if arm == Arm::C {
                assert_eq!(weight(sim).get(), start);
            }
        }
        for bias in BIASES {
            let pos = recall(&lead, bias, false)?;
            let neg = recall(&trail, bias, false)?;
            assert!(!recall(&lead, bias, true)? && !recall(&trail, bias, true)?);
            positive_only += usize::from(pos && !neg);
            negative_only += usize::from(!pos && neg);
            both += usize::from(pos && neg);
            neither += usize::from(!pos && !neg);
        }
    }
    let [lead, trail, pre, post, alt, rev] = totals;
    println!(
        "{arm:?},{readout:?},{},{lead:.6},{trail:.6},{:.6},{pre:.6},{post:.6},{alt:.6},{rev:.6},{positive_only},{negative_only},{both},{neither}",
        lag * (STEP / 1_000) as i32,
        lead - trail
    );
    Ok(())
}

fn main() -> Result<()> {
    eprintln!("Lean cases: max abs error = {:.9}", lean_checks()?);
    println!(
        "arm,readout,abs_lag_ms,lead,trail,delta,pre_only,post_only,alternating,reverse_alternating,lead_only_spikes,trail_only_spikes,both,neither"
    );
    for lag in [1, 3] {
        for arm in [
            Arm::A,
            Arm::B,
            Arm::C,
            Arm::D,
            Arm::E,
            Arm::Epre,
            Arm::Epost,
        ] {
            for mode in [
                Readout::Spike,
                Readout::Voltage,
                Readout::Peak,
                Readout::Sensory,
            ] {
                if matches!(arm, Arm::A | Arm::B | Arm::C) && !matches!(mode, Readout::Spike) {
                    continue;
                }
                summary(arm, mode, lag)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_cases_agree_with_real_arithmetic() -> Result<()> {
        lean_checks()?;
        Ok(())
    }

    #[test]
    fn reversing_the_filter_reverses_the_binary_timing_preference() -> Result<()> {
        for lag in [1, 3] {
            let at = |arm, offset| -> Result<f32> {
                Ok(weight(&train(arm, Readout::Spike, 0.48, Pattern::Lag(offset))?).get())
            };
            for arm in [Arm::C, Arm::D, Arm::E] {
                assert_eq!(at(arm, lag)?, at(arm, -lag)?);
            }
            assert!(at(Arm::Epre, lag)? > at(Arm::Epre, -lag)?);
            for offset in [lag, -lag] {
                assert_eq!(at(Arm::Epre, offset)?, at(Arm::Epost, -offset)?);
            }
        }
        Ok(())
    }

    #[test]
    fn frozen_recall_depends_on_the_trained_contact() -> Result<()> {
        for arm in [Arm::A, Arm::B, Arm::Epre] {
            let lead = train(arm, Readout::Spike, 0.48, Pattern::Lag(1))?;
            let trail = train(arm, Readout::Spike, 0.48, Pattern::Lag(-1))?;
            assert!(recall(&lead, 0.45, false)?);
            assert!(!recall(&lead, 0.45, true)?);
            assert!(!recall(&trail, 0.45, false)?);
        }
        Ok(())
    }

    #[test]
    fn local_voltage_can_amplify_a_contact_without_postsynaptic_spikes() -> Result<()> {
        let w = 0.48;
        let pre = train(Arm::E, Readout::Sensory, w, Pattern::PreOnly)?;
        let post = train(Arm::E, Readout::Sensory, w, Pattern::PostOnly)?;
        assert!(weight(&pre).get() > w);
        assert_eq!(weight(&post).get(), w);
        Ok(())
    }
}
