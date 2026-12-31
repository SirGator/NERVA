//! Probe the Epre evidence immediately after the second of two binary pulses.
//! cargo run --release --offline --example centered_lag
use nerva::{
    config::NeuronConfig,
    core::{Neuron, NeuronId, Polarity, SimTime},
    learning::{
        DecayingTrace,
        centered::{CenteredDynamics, Contact, VoltageMean},
    },
    math::Position3D,
    primitives::Weight,
};
use std::error::Error;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const STEP_US: u64 = 5_000;
const FILTER_US: f32 = 10_000.;
const MEAN_US: f32 = 200_000.;
const EVIDENCE_US: f32 = 20_000.;
const PERIOD: u64 = 32;
const PAIRS: u64 = 64;
const LAGS: [u64; 7] = [1, 2, 3, 4, 5, 6, 7];
const INITIAL: [f32; 5] = [0.28, 0.38, 0.48, 0.58, 0.68];

/// Closed forms in CheckCenteredTiming.lean, with d = k + 1 bins.
/// These constants have 1 - β ≠ ρ. The general recurrence has no division.
fn predicted(d: u64) -> (f64, f64) {
    let n = d as i32;
    let dt = STEP_US as f64;
    let rho = (-dt / f64::from(FILTER_US)).exp();
    let beta = -(-dt / f64::from(MEAN_US)).exp_m1();
    let alpha = -(-dt / f64::from(EVIDENCE_US)).exp_m1();
    let r = 1. - beta;
    let lag = ((1. - rho) * rho.powi(n) - beta * r.powi(n)) / (r - rho);
    (alpha * lag, -alpha * beta * r.powi(n - 1))
}

#[derive(Default)]
struct Response {
    first_input: f32,
    first_mean: f32,
    first: f32,
    last: f32,
    positive: u64,
    weight: f32,
    second_only: f32,
    changes: [f64; 3],
}

/// Forced binary events match the two-cell training schedule of centered_timing.
/// No spike-pair learning. Sampling the second event never gates the update.
fn train(d: u64, lead: bool, initial: f32, filter: bool) -> Result<Response> {
    let rule = CenteredDynamics::new(
        STEP_US as f32,
        MEAN_US,
        Some(EVIDENCE_US),
        0.04,
        Weight::new(0.95)?,
    )?;
    let mut trace = DecayingTrace::new(SimTime::ZERO);
    let mut mean = VoltageMean::new(0.)?;
    let mut input_audit = VoltageMean::new(0.)?;
    let mut contact = Contact::new(0.)?;
    let mut w = Weight::new(initial)?;
    // A diagnostic branch updates its weight on second-pulse bins alone.
    // It still records every input and has exactly the same evidence.
    let mut gated = contact;
    let mut gated_w = w;
    let mut response = Response::default();
    let (pre, post) = if lead { (8, 8 + d) } else { (8 + d, 8) };
    for epoch in 0..PAIRS {
        for bin in 0..PERIOD {
            let time = SimTime((1 + epoch * PERIOD + bin) * STEP_US);
            let impulse = f32::from(bin == pre);
            let x = if filter {
                trace.add_impulse(time, FILTER_US, impulse).unwrap().min(1.)
            } else {
                impulse
            };
            // Observe a separate copy of the input mean for reporting only.
            let dx = input_audit.observe(&rule, x)?;
            let du = mean.observe(&rule, f32::from(bin == post))?;
            let is_second = bin == 8 + d;
            let old = w;
            w = rule.advance(&mut contact, x, du, Polarity::Excitatory, 1., w)?;
            let slot = if bin == 8 {
                0
            } else if is_second {
                1
            } else {
                2
            };
            response.changes[slot] += f64::from(w.get()) - f64::from(old.get());
            gated_w = rule.advance(
                &mut gated,
                x,
                du,
                Polarity::Excitatory,
                f32::from(is_second),
                gated_w,
            )?;
            assert_eq!(contact, gated);
            if is_second {
                let evidence = contact.evidence();
                if epoch == 0 {
                    assert_eq!(evidence.signum(), (dx * du).signum());
                    response.first_input = x;
                    response.first_mean = x - dx;
                    response.first = evidence;
                }
                response.last = evidence;
                response.positive += u64::from(evidence > 0.);
            }
        }
    }
    response.weight = w.get();
    response.second_only = gated_w.get();
    assert_eq!(
        response.changes.iter().sum::<f64>(),
        f64::from(w.get()) - f64::from(initial)
    );
    Ok(response)
}

/// Transfer only the frozen magnitude into a rested target with one
/// co-located input, as a check of the weight's functional effect.
fn recall(cell: &Neuron, w: f32, bias: f32) -> Result<bool> {
    Ok(cell
        .clone()
        .integrate_input_batch(SimTime(STEP_US), w + bias)?
        .is_some())
}

fn row(d: u64) -> Result<()> {
    let cell = Neuron::new(
        NeuronId(1),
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
    )?;
    let forward = train(d, true, 0.48, true)?;
    let reverse = train(d, false, 0.48, true)?;
    let (a, b) = predicted(d);
    let error = (f64::from(forward.first) - a)
        .abs()
        .max((f64::from(reverse.first) - b).abs());
    assert!(error < 3e-8);
    let (mut plus, mut minus) = (0., 0.);
    let mut changes = [0.; 3];
    let mut gated_delta = 0.;
    let (mut coarse, mut opposite, mut fine, mut inverse) = (0, 0, 0, 0);
    for start in INITIAL {
        let f = train(d, true, start, true)?;
        let r = train(d, false, start, true)?;
        for (sum, (fw, bw)) in changes.iter_mut().zip(f.changes.into_iter().zip(r.changes)) {
            *sum += (fw - bw) / INITIAL.len() as f64;
        }
        gated_delta += (f64::from(f.second_only) - f64::from(r.second_only)) / INITIAL.len() as f64;
        let (w, v) = (f.weight, r.weight);
        plus += f64::from(w) / INITIAL.len() as f64;
        minus += f64::from(v) / INITIAL.len() as f64;
        for bias in [0.25, 0.35, 0.45, 0.55, 0.65] {
            let lead = recall(&cell, w, bias)?;
            let trail = recall(&cell, v, bias)?;
            coarse += usize::from(lead && !trail);
            opposite += usize::from(!lead && trail);
        }
        for i in 0..1000 {
            let bias = (i as f32 + 0.5) / 1000.;
            let lead = recall(&cell, w, bias)?;
            let trail = recall(&cell, v, bias)?;
            fine += usize::from(lead && !trail);
            inverse += usize::from(!lead && trail);
        }
    }
    let [first, second, empty] = changes;
    assert!((first + second + empty - (plus - minus)).abs() < 1e-12);
    println!(
        "{},{:.8},{:.8},{:.8},{:.8},{error:.3e},{:.8},{:.8},{},{},{plus:.6},{minus:.6},{coarse},{opposite},{fine},{inverse},{first:.8},{second:.8},{empty:.8},{gated_delta:.8}",
        d * STEP_US / 1000,
        forward.first_input,
        forward.first_mean,
        forward.first,
        reverse.first,
        forward.last,
        reverse.last,
        forward.positive,
        reverse.positive
    );
    Ok(())
}

fn main() -> Result<()> {
    println!(
        "lag_ms,x_forward,old_mean_forward,e1_forward,e1_reverse,max_abs_error,e64_forward,e64_reverse,positive_forward,positive_reverse,w_forward,w_reverse,only_forward_25,only_reverse_25,only_forward_5000,only_reverse_5000,delta_first_bins,delta_second_bins,delta_empty_bins,delta_gated_second_only"
    );
    for d in LAGS {
        row(d)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isolated_pair_crossing_matches_closed_form() -> Result<()> {
        for d in LAGS {
            let (a, b) = predicted(d);
            let lead = train(d, true, 0.48, true)?;
            let trail = train(d, false, 0.48, true)?;
            assert!((f64::from(lead.first) - a).abs() < 3e-8);
            assert!((f64::from(trail.first) - b).abs() < 3e-8);
            assert_eq!(lead.first > 0., d <= 5);
            assert!(lead.first_input > 0. && trail.first < 0.);
            assert_eq!(lead.first_input > lead.first_mean, d <= 5);
        }
        Ok(())
    }

    #[test]
    fn history_shifts_the_crossing() -> Result<()> {
        for d in LAGS {
            let lead = train(d, true, 0.48, true)?;
            let trail = train(d, false, 0.48, true)?;
            assert_eq!(
                lead.positive,
                match d {
                    1..=4 => 64,
                    5 => 1,
                    _ => 0,
                }
            );
            assert_eq!(trail.positive, 0);
            assert!(lead.weight > trail.weight);
            assert_eq!(lead.second_only > trail.second_only, d <= 5);
        }
        Ok(())
    }

    #[test]
    fn unfiltered_orders_are_identical_even_with_repetition() -> Result<()> {
        for d in LAGS {
            let lead = train(d, true, 0.48, false)?;
            let trail = train(d, false, 0.48, false)?;
            assert!(lead.first < 0.);
            assert_eq!(lead.first, trail.first);
            assert_eq!(lead.last, trail.last);
            assert_eq!(lead.weight, trail.weight);
        }
        Ok(())
    }
}
