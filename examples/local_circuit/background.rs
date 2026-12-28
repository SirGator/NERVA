//! Noisy afferent streams. Each local neuron compares its actual response
//! with a reference from the immediately preceding observation window.
use super::*;
use nerva::development::{ActivityLevels, LevelStatistic};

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
    Mid,
    RawMid,
    LongMid,
    Selective,
    Oracle,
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
            Self::Mid => "mid",
            Self::RawMid => "raw-mid",
            Self::LongMid => "long-mid",
            Self::Selective => "selective",
            Self::Oracle => "oracle",
        }
    }

    fn levels(self) -> Result<ActivityLevels<2>> {
        use LevelStatistic::*;
        let (n, kind) = match self {
            Self::LongMid | Self::Selective => (256, Midrange),
            Self::Mid | Self::RawMid => (64, Midrange),
            _ => (64, Mean),
        };
        Ok(ActivityLevels::new(n, kind)?)
    }
}

#[derive(Clone, Copy)]
struct Environment {
    warm: usize,
    bits: u32,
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
    env: Environment,
) -> Result<(Learned, Counts)> {
    let d = scales(stream.seed);
    let mut noise = Rng(stream.seed ^ 0xb24b_3d14_7fd1);
    let mut choose = vec![false; PAIR_COUNT - env.warm];
    if policy == Policy::Random {
        choose[..quota].fill(true);
        Rng(stream.seed ^ 0xb28c_7b0e).shuffle(&mut choose);
    }
    let mut adjust = match policy {
        Policy::Fixed => None,
        Policy::Slope => Some(Adjustment::new()?),
        _ => Some(Adjustment::with_rate(0.5, true)?),
    };
    let mut pairs = stream.pairs_with_bits(PAIR_COUNT, env.bits).enumerate();
    let mut levels = policy.levels()?;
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
                    let raw = stimulate(lane, x)?;
                    // Compare the actual receptor response. Only the explicit
                    // oracle and known controls have access to the latent state.
                    let high = match policy {
                        Policy::Known | Policy::Oracle => Some(bits.map(|v| v > 0.)),
                        Policy::Raw | Policy::RawMid | Policy::LongMid | Policy::Selective => {
                            levels.observe(raw)?
                        }
                        _ => None,
                    };
                    let learn =
                        if n >= env.warm && matches!(policy, Policy::Selective | Policy::Oracle) {
                            high.expect("warm-up finished")
                        } else {
                            [true; 2]
                        };
                    let event = propagate(lane, raw, adjust.as_mut(), learn)?;
                    let release = event.released.map(|v| v / 2.);
                    let side = match policy {
                        Policy::Positive => event.active,
                        Policy::Known
                        | Policy::Oracle
                        | Policy::Raw
                        | Policy::RawMid
                        | Policy::LongMid
                        | Policy::Selective => high.unwrap_or_default().map(f32::from),
                        _ => levels.observe(release)?.unwrap_or_default().map(f32::from),
                    };
                    let input = match policy {
                        Policy::Known | Policy::Oracle | Policy::Positive | Policy::Bits => side,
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
                if n < env.warm {
                    continue;
                }
                let take = match policy {
                    Policy::Random => choose[n - env.warm],
                    Policy::All => true,
                    _ => Selection::Both.accept(first.side, second.side, n),
                };
                // Only explicit controls receive hidden bits. This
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
    execute(
        15711..=15750,
        &[(1, 1), (2, 2), (3, 3), (1, 3)],
        &[
            Policy::Local,
            Policy::Raw,
            Policy::Bits,
            Policy::Known,
            Policy::Positive,
            Policy::All,
            Policy::Random,
            Policy::Fixed,
            Policy::Slope,
        ],
        Environment {
            warm: WARM,
            bits: 2,
        },
    )
}

pub(crate) fn scarcity() -> Result<()> {
    execute(
        15751..=15790,
        &[(8, 8), (2, 2), (14, 14), (2, 14), (1, 1), (15, 15), (1, 15)],
        &[
            Policy::Selective,
            Policy::Local,
            Policy::Mid,
            Policy::RawMid,
            Policy::LongMid,
            Policy::Oracle,
        ],
        Environment { warm: 128, bits: 4 },
    )
}

fn execute(
    seeds: std::ops::RangeInclusive<u64>,
    frequencies: &[(u64, u64)],
    policies: &[Policy],
    env: Environment,
) -> Result<()> {
    let denominator = 1 << env.bits;
    println!(
        "p{denominator}\tq{denominator}\tbackground\td1\td2\tw1\tw2\taccepted\textra\tmissed\t{HEADER}"
    );
    for seed in seeds {
        let cells = sources(seed);
        let d = scales(seed);
        for &(p, q) in frequencies {
            let mut quota = 0;
            for &policy in policies {
                let (mut graph, counts) =
                    practice(Stream { seed, p, q }, &cells, policy, quota, env)?;
                if policy == policies[0] {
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
                if policy == policies[0] {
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
fn sixteen_levels_include_both_constant_limits() {
    let stream = Stream {
        seed: 15751,
        p: 0,
        q: 16,
    };
    assert!(
        stream
            .pairs_with_bits(512, 4)
            .all(|(a, b)| a == [0., 1.] && b == a)
    );
    let sparse = Stream {
        p: 1,
        q: 15,
        ..stream
    };
    let (a, b) = sparse
        .pairs_with_bits(512, 4)
        .fold((0., 0.), |(x, y), (a, b)| {
            (x + a[0] + b[0], y + a[1] + b[1])
        });
    assert!((20.0..100.0).contains(&a) && (920.0..1010.0).contains(&b));
}

#[test]
fn previous_mean_cannot_use_the_pending_window() -> Result<()> {
    let mut levels = Policy::Local.levels()?;
    for _ in 0..2 * WARM {
        assert_eq!(levels.observe([0.1, 0.9])?, None);
    }
    assert_eq!(levels.levels(), Some([0.1, 0.9]));
    assert_eq!(levels.observe([0.5, 0.5])?, Some([true, false]));
    assert_eq!(levels.observe([0.1, 0.9])?, Some([false, false]));
    Ok(())
}
