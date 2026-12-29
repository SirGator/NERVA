//! Match Dynamics.PulseOrder on an isolated bias-free cell. A strong
//! retained pulse can make the order of two adjacent events hard to read.
use nerva::core::{continuous::ContinuousParams, gated::UpdateGate};

fn drive(recurrent: f32, memory: f32) -> ContinuousParams {
    ContinuousParams {
        memory,
        gate: Some(UpdateGate {
            recurrent,
            input: 8.,
            bias: -0.5,
        }),
        ..ContinuousParams::default()
    }
}

fn contrast(p: ContinuousParams, amplitude: f32) -> (f32, f32, f32) {
    let quiet = p.forward(0., 0.);
    let last = p.forward(quiet.output, amplitude);
    let first = p.forward(0., amplitude);
    let retained = p.forward(first.output, 0.);
    assert_eq!(quiet.output, 0.);
    assert_eq!(last.output, first.output);
    // The recurrent gate uses the previous activity, zero on both first ticks.
    let g = p.backward(retained, -1.);
    let gradient = p.backward(last, 1.).gate[0] + g.gate[0] + p.backward(first, g.previous).gate[0];
    (last.output, last.output - retained.output, gradient)
}

#[test]
fn adjacent_order_contrast_and_recurrent_gradient_match_scalar_reference() {
    for amplitude in [0.1_f32, 0.5, 0.9, 1.5] {
        for memory in [0_f32, 0.3, 0.9, 0.99] {
            let z = f64::from(amplitude);
            let fresh = z.tanh() / (1. + (0.5 - 8. * z).exp());
            let mut prev = 0.;
            for recurrent in [-6_f32, -4., -2., -1., 0., 1.] {
                let (response, gap, slope) = contrast(drive(recurrent, memory), amplitude);
                let update = 1. / (1. + (0.5 - f64::from(recurrent) * fresh).exp());
                let expected = update * (fresh - (f64::from(memory) * fresh).tanh());
                let derivative = fresh * (1. - update) * expected;
                assert!((f64::from(response) - fresh).abs() < 2e-7);
                assert!((f64::from(gap) - expected).abs() < 2e-7);
                assert!((f64::from(slope) - derivative).abs() < 2e-7);
                assert!(gap > prev && slope > 0.);
                prev = gap;
            }
        }
    }
}

#[test]
fn changing_order_changes_activity_without_changing_pulse_strength() {
    for r in [-6., -4., -2., -1.] {
        let (response, gap, slope) = contrast(drive(r, 0.3), 0.9);
        let rms = gap * (2_f32 / 67.).sqrt();
        println!("r={r} fresh={response:.8} gap={gap:.8} slope={slope:.8} rms67={rms:.8}");
        let delta = 1e-2;
        let numeric = (contrast(drive(r + delta, 0.3), 0.9).1
            - contrast(drive(r - delta, 0.3), 0.9).1)
            / (2. * delta);
        assert!((numeric - slope).abs() < 1e-5);
    }
}
