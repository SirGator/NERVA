//! Fit the existing shared tanh transition on a small temporal interaction.
//! Independent examples start at rest. The second answer is supervised.
use nerva::core::{continuous::ContinuousParams, gated::UpdateGate};
use nerva::training::Sgd;
use std::io::{BufWriter, Write};

const PAIRS: [(f32, f32, f32); 4] = [
    (0.25, -1.25, 0.25),
    (1., -1.25, -0.25),
    (0.25, -0.75, -0.25),
    (1., -0.75, 0.25),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Credit {
    Local,
    Both,
    NoMemory,
    NoRecurrent,
}

fn project(mut p: ContinuousParams, credit: Credit) -> ContinuousParams {
    assert!(p.is_valid());
    p.memory = if credit == Credit::NoMemory {
        0.
    } else {
        p.memory.clamp(0., 1.)
    };
    p.bias = p.bias.clamp(-3., 3.);
    let gate = p.gate.as_mut().unwrap();
    gate.recurrent = if credit == Credit::NoRecurrent {
        0.
    } else {
        gate.recurrent.clamp(-16., 16.)
    };
    gate.input = gate.input.clamp(-16., 16.);
    gate.bias = gate.bias.clamp(-16., 16.);
    p
}

fn gradient(p: ContinuousParams, credit: Credit) -> [f32; 5] {
    let mut total = [0.; 5];
    for (a, b, target) in PAIRS {
        for u in [0.95, 1.05] {
            let from = p.forward(0., a * u);
            for v in [0.95, 1.05] {
                let to = p.forward(from.output, b * v);
                let last = p.backward(to, to.output - target);
                let mut add = |g: nerva::core::continuous::ContinuousGradient| {
                    total[0] += g.memory;
                    total[1] += g.bias;
                    for (dst, part) in total[2..].iter_mut().zip(g.gate) {
                        *dst += part;
                    }
                };
                add(last);
                if credit != Credit::Local {
                    add(p.backward(from, last.previous));
                }
            }
        }
    }
    total.map(|v| v / 16.)
}

#[derive(Clone, Copy, Debug)]
struct Range {
    min: f32,
    max: f32,
    errors: u32,
}
impl Default for Range {
    fn default() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            errors: 0,
        }
    }
}
impl Range {
    fn include(&mut self, y: f32, target: f32) {
        assert!(y.is_finite());
        if target > 0. {
            self.min = self.min.min(y);
        } else {
            self.max = self.max.max(y);
        }
        self.errors += u32::from(y * target <= 0.);
    }
    fn gap(self) -> f32 {
        self.min - self.max
    }
}

fn evaluate(p: ContinuousParams) -> [Range; 2] {
    let mut all = Range::default();
    let mut novel = Range::default();
    for (a, b, target) in PAIRS {
        for i in 90..=110 {
            let x = p.forward(0., a * (i as f32 / 100.)).output;
            for j in 90..=110 {
                let y = p.forward(x, b * (j as f32 / 100.)).output;
                all.include(y, target);
                if !(matches!(i, 95 | 105) && matches!(j, 95 | 105)) {
                    novel.include(y, target);
                }
            }
        }
    }
    [all, novel]
}

fn starts() -> Vec<ContinuousParams> {
    let mut rows = Vec::new();
    let grid = [-6., -2., 0., 2., 6.];
    for memory in [0.3, 0.85] {
        for bias in [-0.5, 0., 0.5] {
            for recurrent in grid {
                for input in grid {
                    for c in grid {
                        rows.push(ContinuousParams {
                            memory,
                            bias,
                            gate: Some(UpdateGate {
                                recurrent,
                                input,
                                bias: c,
                            }),
                            ..Default::default()
                        });
                    }
                }
            }
        }
    }
    rows
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let optimizer = Sgd::new(0.75)?;
    let mut out = BufWriter::new(std::io::stdout().lock());
    writeln!(
        out,
        "id\tcredit\tstep\tm\tb\tr\ta\tc\tmin_same\tmax_different\tgap\terrors\tnovel_gap\tnovel_errors"
    )?;
    let mut measure = |id: usize, rule: &str, t: usize, p: ContinuousParams| {
        let [all, novel] = evaluate(p);
        let g = p.gate.unwrap();
        writeln!(
            out,
            "{id}\t{rule}\t{t}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            p.memory,
            p.bias,
            g.recurrent,
            g.input,
            g.bias,
            all.min,
            all.max,
            all.gap(),
            all.errors,
            novel.gap(),
            novel.errors
        )
    };
    for (id, initial) in starts().into_iter().enumerate() {
        measure(id, "Fixed", 0, initial)?;
        for rule in [
            Credit::Local,
            Credit::Both,
            Credit::NoMemory,
            Credit::NoRecurrent,
        ] {
            let mut p = project(initial, rule);
            for t in 1..=2048 {
                let [m, b, r, a, c] = gradient(p, rule);
                p = project(optimizer.step_gated(p, m, b, [r, a, c])?, rule);
                if matches!(t, 64 | 512 | 2048) {
                    measure(id, &format!("{rule:?}"), t, p)?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn both_local_gradients_match_their_own_objective() {
        let starts = starts();
        assert_eq!(starts.len(), 750);
        let p = starts[251];
        for rule in [Credit::Local, Credit::Both] {
            let exact = gradient(p, rule);
            for i in 0..5 {
                let loss = |epsilon: f32| {
                    let mut q = p;
                    let g = q.gate.as_mut().unwrap();
                    let fields = [
                        &mut q.memory,
                        &mut q.bias,
                        &mut g.recurrent,
                        &mut g.input,
                        &mut g.bias,
                    ];
                    *fields[i] += epsilon;
                    let mut l = 0.;
                    for (a, b, target) in PAIRS {
                        for u in [0.95, 1.05] {
                            let old = if rule == Credit::Both { q } else { p };
                            let x = old.forward(0., a * u).output;
                            for v in [0.95, 1.05] {
                                let d = f64::from(q.forward(x, b * v).output) - f64::from(target);
                                l += d * d / 32.;
                            }
                        }
                    }
                    l
                };
                let fd = (loss(0.001) - loss(-0.001)) / 0.002;
                assert!(
                    (fd - f64::from(exact[i])).abs() < 0.00005,
                    "{rule:?} {i} {fd} vs {}",
                    exact[i]
                );
            }
        }
    }

    #[test]
    fn controls_freeze_the_requested_coordinate_and_ties_fail() {
        let p = starts()[0];
        assert_eq!(project(p, Credit::NoMemory).memory, 0.);
        assert_eq!(project(p, Credit::NoRecurrent).gate.unwrap().recurrent, 0.);
        let mut r = Range::default();
        for v in [-0.25, 0.25] {
            r.include(0., v);
        }
        assert_eq!(r.errors, 2);
        assert_eq!(r.gap(), 0.);
    }
}
