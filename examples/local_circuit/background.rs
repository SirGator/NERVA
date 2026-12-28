//! Noisy afferent streams. Each local neuron compares its actual response
//! with a running mean from the immediately preceding observation window.
use super::*;

const WARM: usize = 32; // disjoint pairs, two observations per pair

#[derive(Clone, Copy, PartialEq, Eq)]
enum Policy {
    Local,
    Raw,
    Bits,
    Known,
    Positive,
    All,
    Random,
    Fixed,
    Slope,
}

impl Policy {
    fn name(self) -> &'static str {
        match self {
            Self::Local => "local",
            Self::Raw => "raw",
            Self::Bits => "bits",
            Self::Known => "known",
            Self::Positive => "positive",
            Self::All => "all",
            Self::Random => "random",
            Self::Fixed => "fixed",
            Self::Slope => "slope",
        }
    }
}

#[derive(Default)]
struct Levels {
    previous: [f32; 2],
    next: [LocalResponse<0>; 2],
}

impl Levels {
    fn observe(&mut self, values: [f32; 2]) -> Result<[f32; 2]> {
        let bits = std::array::from_fn(|i| f32::from(values[i] > self.previous[i]));
        for (window, x) in self.next.iter_mut().zip(values) {
            window.observe(&[], x)?;
        }
        if self.next[0].samples() == 2 * WARM {
            for (p, window) in self.previous.iter_mut().zip(std::mem::take(&mut self.next)) {
                *p = window.estimate(&[], 0., 0.01)?;
            }
        }
        Ok(bits)
    }
}

struct Sample {
    event: Event,
    side: [f32; 2],
    input: [f32; 2],
}

#[derive(Default)]
struct Counts {
    accepted: usize,
    false_positive: usize,
    missed: usize,
}

fn practice(
    stream: Stream,
    s: &[Source; N],
    policy: Policy,
    quota: usize,
) -> Result<(Learned, Counts)> {
    let d = scales(stream.seed);
    let mut noise = Rng(stream.seed ^ 0xb24b_3d14_7fd1);
    let mut choose = vec![false; PAIR_COUNT - WARM];
    if policy == Policy::Random {
        choose[..quota].fill(true);
        Rng(stream.seed ^ 0xb28c_7b0e).shuffle(&mut choose);
    }
    let mut adjust = match policy {
        Policy::Fixed => None,
        Policy::Slope => Some(Adjustment::new()?),
        _ => Some(Adjustment::with_rate(0.5, true)?),
    };
    let mut pairs = stream.pairs(PAIR_COUNT).enumerate();
    let mut levels = Levels::default();
    let mut history: LocalResponse<2> = LocalResponse::default();
    let mut count = Counts::default();
    let graph = grow_until_end(
        build_trial(s, [1.; 2])?,
        s,
        0.1,
        None,
        2 * WINDOW,
        |lane, _| {
            let mut next = LocalResponse::default();
            let mut evidence = [PairingEvidence::default(); N];
            for (n, (a, b)) in pairs.by_ref() {
                let mut present = |bits: [f32; 2]| -> Result<Sample> {
                    let x = std::array::from_fn(|j| {
                        let r = noise.unit();
                        d[j] * if bits[j] == 0. {
                            0.01 + 0.07 * r
                        } else {
                            0.7 + 0.6 * r
                        }
                    });
                    let event = observe(lane, x, adjust.as_mut())?;
                    let release = event.released.map(|v| v / 2.);
                    let side = match policy {
                        Policy::Known => bits,
                        Policy::Positive => event.active,
                        Policy::Raw => levels.observe(x)?,
                        _ => levels.observe(release)?,
                    };
                    let input = match policy {
                        Policy::Known | Policy::Positive | Policy::Bits => side,
                        _ => release,
                    };
                    Ok(Sample { event, side, input })
                };
                let first = present(a)?;
                let second = present(b)?;
                if (n + 1) % BATCH == 0
                    && let Some(a) = &mut adjust
                {
                    a.apply(lane)?;
                }
                if n < WARM {
                    continue;
                }
                let take = match policy {
                    Policy::Random => choose[n - WARM],
                    Policy::All => true,
                    _ => Selection::Both.accept(first.side, second.side, n),
                };
                // Only the explicit Known control receives hidden bits. This
                // diagnostic comparison has no path back to learning.
                let expected = Selection::Both.accept(a, b, n);
                count.false_positive += usize::from(take && !expected);
                count.missed += usize::from(!take && expected);
                if !take {
                    continue;
                }
                count.accepted += 1;
                for x in [first, second] {
                    let estimate = history.estimate(&x.input, 8., 0.01)?;
                    for (e, v) in evidence.iter_mut().zip(x.event.source) {
                        e.observe(v, estimate, 0.5)?;
                    }
                    next.observe(&x.input, x.event.response)?;
                }
                if next.samples() == 2 * WINDOW {
                    history = next;
                    return Ok(Some(evidence));
                }
            }
            Ok(None)
        },
    )?;
    if policy == Policy::Random {
        assert_eq!(quota, count.accepted);
    }
    Ok((graph, count))
}

pub(crate) fn study() -> Result<()> {
    println!("p4\tq4\tbackground\td1\td2\tw1\tw2\taccepted\textra\tmissed\t{HEADER}");
    for seed in 15711..=15750 {
        let cells = sources(seed);
        let d = scales(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let mut quota = 0;
            for policy in [
                Policy::Local,
                Policy::Raw,
                Policy::Bits,
                Policy::Known,
                Policy::Positive,
                Policy::All,
                Policy::Random,
                Policy::Fixed,
                Policy::Slope,
            ] {
                let (mut graph, counts) = practice(Stream { seed, p, q }, &cells, policy, quota)?;
                if policy == Policy::Local {
                    quota = counts.accepted;
                }
                let trial = Trial {
                    seed,
                    rate: 0.1,
                    cycles: counts.accepted / WINDOW,
                };
                let log = |g: &mut Learned, name: &str| -> Result<()> {
                    let [w1, w2] = weights(&g.lane);
                    for level in [0, 4, 8] {
                        let map = |v: f32| if v == 0. { level as f32 / 100. } else { v };
                        let stats = measure_grid(70, 130, 2, |x, y| {
                            stimulate(&mut g.lane, [d[0] * map(x), d[1] * map(y)])?;
                            for _ in 0..3 {
                                g.lane.tick_inference(&[])?;
                            }
                            Ok(read(&g.lane, OUT))
                        })?;
                        print!(
                            "{p}\t{q}\t{level}\t{}\t{}\t{w1}\t{w2}\t{}\t{}\t{}\t",
                            d[0], d[1], counts.accepted, counts.false_positive, counts.missed
                        );
                        trial.print(g, name, &cells, &stats);
                    }
                    Ok(())
                };
                log(&mut graph, policy.name())?;
                if policy == Policy::Local {
                    let full = graph.lane.network().clone();
                    for (polarity, name) in [
                        (Polarity::Excitatory, "block-e"),
                        (Polarity::Inhibitory, "block-i"),
                    ] {
                        graph.block(&full, polarity)?;
                        log(&mut graph, name)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn previous_mean_cannot_use_the_pending_window() -> Result<()> {
    let mut levels = Levels::default();
    for _ in 0..2 * WARM {
        assert_eq!(levels.observe([0.1, 0.9])?, [1., 1.]);
    }
    assert_eq!(levels.previous, [0.1, 0.9]);
    assert_eq!(levels.observe([0.5, 0.5])?, [1., 0.]);
    assert_eq!(levels.observe([0.1, 0.9])?, [0., 0.]);
    Ok(())
}
