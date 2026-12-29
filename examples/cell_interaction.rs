//! Single-cell factorial probes using only the ordinary numerical kernels.
//! The caller delivers aggregate current. The identity control documents
//! the limit of that interface, independently of any upstream routing.
use nerva::{
    config::NeuronConfig,
    core::{
        Neuron, NeuronId, Polarity, SimTime,
        continuous::{Activation, ContinuousParams, SlowState},
        gated::UpdateGate,
    },
    math::Position3D,
};
use std::io::{BufWriter, Write};

const STRENGTHS: [f32; 6] = [0.25, 0.5, 0.75, 1., 1.5, 2.];
const BIASES: [f32; 9] = [-3., -2., -1., -0.5, 0., 0.5, 1., 2., 3.];
const MEMORY: [f32; 4] = [0., 0.3, 0.85, 0.98];
const CELLS: [&str; 7] = [
    "linear", "tanh", "relu", "silu", "opening", "closing", "slow",
];

#[derive(Clone, Copy)]
enum Cell {
    Regular(ContinuousParams),
    Spike,
}

impl Cell {
    fn new(name: &str, bias: f32, memory: f32) -> Self {
        let mut p = ContinuousParams {
            bias,
            memory,
            ..Default::default()
        };
        match name {
            "linear" => p.activation = Activation::Identity,
            "tanh" => (),
            "relu" => p.activation = Activation::Relu,
            "silu" => p.activation = Activation::Silu,
            "opening" => {
                p.gate = Some(UpdateGate {
                    recurrent: 0.,
                    input: 4.,
                    bias: -2.,
                })
            }
            "closing" => {
                p.gate = Some(UpdateGate {
                    recurrent: 0.,
                    input: -4.,
                    bias: 6.,
                })
            }
            "slow" => {
                p.slow = Some(SlowState {
                    retention: 0.9,
                    input_gain: 0.5,
                    coupling: 1.,
                })
            }
            _ => panic!("unknown profile"),
        }
        Self::Regular(p)
    }

    fn observe(self, lag: u32, a: f32, b: f32) -> f64 {
        match self {
            Self::Regular(p) => {
                let mut h = 0.;
                let mut slow = 0.;
                for t in 0..=lag {
                    let i = if t == 0 { a } else { 0. } + if t == lag { b } else { 0. };
                    let step = p.forward_state(h, slow, i);
                    assert!(step.is_finite());
                    (h, slow) = (step.output, step.slow);
                }
                h.into()
            }
            Self::Spike => {
                let mut n = Neuron::new(
                    NeuronId(7),
                    Position3D::ORIGIN,
                    Polarity::Excitatory,
                    None,
                    NeuronConfig {
                        resting_potential: 0.,
                        reset_potential: 0.,
                        threshold: 1.,
                        membrane_tau_us: 20_000.,
                        refractory_period_us: 5_000,
                        ..Default::default()
                    },
                    SimTime::ZERO,
                )
                .unwrap();
                let last = if lag == 0 {
                    a + b
                } else {
                    n.integrate_input_batch(SimTime(1), a).unwrap();
                    b
                };
                let now = SimTime(1 + u64::from(lag) * 1000);
                f64::from(n.integrate_input_batch(now, last).unwrap().is_some())
            }
        }
    }

    fn sample(self, lag: u32, a: f32, b: f32) -> [f64; 4] {
        let corners = [(0., 0.), (a, 0.), (0., b), (a, b)].map(|(i, j)| self.observe(lag, i, j));
        if lag == 0 {
            assert_eq!(corners[3].to_bits(), self.observe(0, a + b, 0.).to_bits());
        }
        corners
    }
}

fn contrast(y: [f64; 4]) -> f64 {
    (y[3] - y[1]) - (y[2] - y[0])
}

// Positive means that a single threshold exists for the entire range.
// Keep both orientations. A sign reversal across trials does not qualify.
fn separation(min: [f64; 4], max: [f64; 4]) -> [f64; 2] {
    [
        min[0].min(min[3]) - max[1].max(max[2]),
        min[1].min(min[2]) - max[0].max(max[3]),
    ]
}

fn measure(
    out: &mut impl Write,
    name: &str,
    cell: Cell,
    lag: u32,
    bias: &str,
    memory: &str,
) -> std::io::Result<()> {
    for s in STRENGTHS {
        let y = cell.sample(lag, s, s);
        let mut min = y;
        let mut max = y;
        for i in [0.9, 1., 1.1] {
            for j in [0.9, 1., 1.1] {
                let perturbed = cell.sample(lag, i * s, j * s);
                for k in 0..4 {
                    min[k] = min[k].min(perturbed[k]);
                    max[k] = max[k].max(perturbed[k]);
                }
            }
        }
        let unit = if name == "lif" { "ms" } else { "ticks" };
        write!(out, "{name}\t{lag}\t{unit}\t{bias}\t{memory}\t{s}")?;
        for z in [y, min, max]
            .into_iter()
            .flatten()
            .chain([contrast(y)])
            .chain(separation(min, max))
        {
            write!(out, "\t{z:.12}")?;
        }
        writeln!(out)?;
    }
    Ok(())
}

fn recurrent(out: &mut impl Write) -> std::io::Result<()> {
    for name in ["opening", "closing"] {
        for k in [0., -2., 2., -4., 4., -8., 8., -16., 16.] {
            let profile = format!("{name}@{k}");
            for b in BIASES {
                for m in MEMORY {
                    let Cell::Regular(mut p) = Cell::new(name, b, m) else {
                        unreachable!()
                    };
                    p.gate.as_mut().unwrap().recurrent = k;
                    for lag in [1, 2, 4, 8, 16] {
                        measure(
                            out,
                            &profile,
                            Cell::Regular(p),
                            lag,
                            &b.to_string(),
                            &m.to_string(),
                        )?;
                    }
                }
            }
        }
    }
    out.flush()
}

fn main() -> std::io::Result<()> {
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "cell\tlag\tunit\tbias\tmemory\tstrength\ty00\ty10\ty01\ty11\tmin00\tmin10\tmin01\tmin11\tmax00\tmax10\tmax01\tmax11\tdelta\tgap_equal\tgap_single"
    )?;
    match std::env::args().skip(1).collect::<Vec<_>>().as_slice() {
        [] => (),
        [mode] if mode == "--recurrent" => return recurrent(&mut out),
        _ => {
            return Err(std::io::Error::other(
                "expected no arguments or --recurrent",
            ));
        }
    }
    for name in CELLS {
        for b in BIASES {
            for lag in [0, 1, 2, 4, 8, 16] {
                let memory = if lag == 0 { &MEMORY[1..2] } else { &MEMORY[..] };
                for &m in memory {
                    measure(
                        &mut out,
                        name,
                        Cell::new(name, b, m),
                        lag,
                        &b.to_string(),
                        &m.to_string(),
                    )?;
                }
            }
        }
    }
    for lag in [0, 1, 5, 10, 20, 50] {
        measure(&mut out, "lif", Cell::Spike, lag, "-", "-")?;
    }
    out.flush()
}

#[test]
fn additive_control_and_native_nonlinearities() {
    for lag in [0, 1, 2, 4, 8, 16] {
        let z = Cell::new("linear", -0.5, 0.85).sample(lag, 0.75, 0.5);
        assert!(contrast(z).abs() < 1e-6);
    }
    let y = Cell::new("tanh", 0., 0.3).sample(0, 1., 1.);
    assert!(contrast(y) < 0.);
    let z = Cell::new("tanh", -2., 0.3).sample(0, 1., 1.);
    assert!(contrast(z) > 0.);
    assert!(separation(z, z).into_iter().all(|d| d <= 0.));
    let gated = Cell::new("closing", 0., 0.3).sample(0, 1., 1.);
    assert!(separation(gated, gated)[1] > 0.5);
}

#[test]
fn spike_at_last_observation_respects_aggregation_leak_and_refractory_interval() {
    assert_eq!(Cell::Spike.sample(0, 0.75, 0.75), [0., 0., 0., 1.]);
    assert_eq!(Cell::Spike.sample(50, 0.75, 0.75), [0.; 4]);
    assert_eq!(Cell::Spike.sample(1, 1.5, 1.5), [0., 0., 1., 0.]);
    assert_eq!(Cell::Spike.sample(5, 1.5, 1.5), [0., 0., 1., 1.]);
}

#[test]
fn whole_intervals_must_separate_even_when_nominal_values_do() {
    let base = [1., 0., 0., 1.];
    assert_eq!(separation(base, base), [1., -1.]);
    assert!(separation([0., 0., 0., 1.], [1., 0.2, 0.2, 1.])[0] < 0.);
}

/// Constructive witness from NERVA.Dynamics.CellUpdate, then produce both
/// prior activities from rest. Both choices are present at each step.
#[test]
fn signed_currents_make_both_terms_of_the_update_rule_functional() {
    let params = |memory, recurrent| ContinuousParams {
        memory,
        gate: Some(UpdateGate {
            recurrent,
            input: 8.,
            bias: 6.,
        }),
        ..Default::default()
    };
    let p = params(1., 8.);
    let fixed = [(0.25, -1.25), (0.75, -1.25), (0.25, -0.75), (0.75, -0.75)]
        .map(|(x, z)| f64::from(p.forward(x, z).output));
    assert!(fixed[0].min(fixed[3]) > 0. && fixed[1].max(fixed[2]) < 0.);
    println!("fixed {fixed:.8?}");
    for (m, r) in [(1., 8.), (1., 0.5), (1., 0.), (0., 8.)] {
        let p = params(m, r);
        let mut low = [f64::INFINITY; 4];
        let mut high = [f64::NEG_INFINITY; 4];
        for i in 90..=110 {
            for j in 90..=110 {
                for (k, (a, b)) in [(0.25, -1.25), (1., -1.25), (0.25, -0.75), (1., -0.75)]
                    .into_iter()
                    .enumerate()
                {
                    let x = p.forward(0., a * (i as f32 / 100.)).output;
                    let y = f64::from(p.forward(x, b * (j as f32 / 100.)).output);
                    assert!(y.is_finite() && y.abs() <= 1.);
                    low[k] = low[k].min(y);
                    high[k] = high[k].max(y);
                }
            }
        }
        let gap = separation(low, high);
        println!("m={m} r={r} min={low:.8?} max={high:.8?} gap={gap:.8?}");
        if m == 1. && r == 8. {
            assert!(gap[0] > 0.05);
        } else {
            assert!(gap.into_iter().all(|v| v < 0.));
        }
    }
}
