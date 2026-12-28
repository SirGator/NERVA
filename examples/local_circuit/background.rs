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

const FREQ: [(u64, u64); 7] = [(8, 8), (2, 2), (14, 14), (2, 14), (1, 1), (15, 15), (1, 15)];

#[derive(Clone, Copy, PartialEq, Eq)]
struct Schedule {
    policy: Policy,
    sliding: bool,
    window: usize,
}

impl Schedule {
    fn original(policy: Policy) -> Self {
        Self {
            policy,
            sliding: false,
            window: WINDOW,
        }
    }

    fn frequency(sliding: bool, window: usize) -> Self {
        Self {
            policy: Policy::Selective,
            sliding,
            window,
        }
    }

    fn name(self) -> String {
        if self.policy == Policy::Selective {
            format!(
                "{}-{}",
                if self.sliding { "sliding" } else { "separate" },
                self.window
            )
        } else {
            self.policy.name().to_owned()
        }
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
    schedule: Schedule,
    quota: usize,
    env: Environment,
) -> Result<(Learned, Counts)> {
    let policy = schedule.policy;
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
    let mut events = stream
        .pairs_with_bits(PAIR_COUNT, env.bits)
        .flat_map(|(a, b)| [a, b])
        .enumerate();
    let mut previous: Option<(Sample, [f32; 2])> = None;
    let mut levels = policy.levels()?;
    let mut history: LocalResponse<2> = LocalResponse::default();
    let mut count = Counts::default();
    let graph = grow_until_end(
        build_trial(s, [1.; 2])?,
        s,
        0.1,
        None,
        2 * schedule.window,
        |lane, _| {
            let mut next = LocalResponse::default();
            let mut evidence = [PairingEvidence::default(); N];
            for (index, bits) in events.by_ref() {
                let n = index / 2;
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
                let learn = if n >= env.warm && matches!(policy, Policy::Selective | Policy::Oracle)
                {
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
                let current = Sample { event, side, input };
                if (index + 1) % (2 * BATCH) == 0
                    && let Some(a) = &mut adjust
                {
                    a.apply(lane)?;
                }
                if n < env.warm {
                    continue;
                }
                // Compare with one retained observation. For sliding pairs
                // the second member becomes the first of the next pair,
                // even across a weight update. Never re-run a stimulus.
                let Some((first, a)) = previous.replace((current, bits)) else {
                    continue;
                };
                if !schedule.sliding && index % 2 == 0 {
                    continue;
                }
                let (second, b) = previous.as_ref().unwrap();
                let take = match policy {
                    Policy::Random => choose[n - env.warm],
                    Policy::All => true,
                    _ => Selection::Both.accept(first.side, second.side, n),
                };
                // Only explicit controls receive hidden bits. This
                // diagnostic comparison has no path back to learning.
                let expected = Selection::Both.accept(a, *b, n);
                count.false_positive += usize::from(take && !expected);
                count.missed += usize::from(!take && expected);
                if !take {
                    continue;
                }
                count.accepted += 1;
                for x in [&first, second] {
                    let estimate = history.estimate(&x.input, 8., 0.01)?;
                    for (e, v) in evidence.iter_mut().zip(x.event.source) {
                        e.observe(v, estimate, 0.5)?;
                    }
                    next.observe(&x.input, x.event.response)?;
                }
                if next.samples() == 2 * schedule.window {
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
        ]
        .map(Schedule::original),
        Environment {
            warm: WARM,
            bits: 2,
        },
        Report::Original,
    )
}

pub(crate) fn scarcity() -> Result<()> {
    execute(
        15751..=15790,
        &FREQ,
        &[
            Policy::Selective,
            Policy::Local,
            Policy::Mid,
            Policy::RawMid,
            Policy::LongMid,
            Policy::Oracle,
        ]
        .map(Schedule::original),
        Environment { warm: 128, bits: 4 },
        Report::Original,
    )
}

pub(crate) fn frequency(args: &[String]) -> Result<()> {
    let grid: Vec<_> = [false, true]
        .into_iter()
        .flat_map(|sliding| [1, 2, 4, 8, 16].map(|w| Schedule::frequency(sliding, w)))
        .collect();
    let (seeds, plans) = match args {
        [] => (15791..=15800, grid),
        [name] if name != "separate-16" => {
            let selected = grid
                .iter()
                .find(|p| p.name() == *name)
                .copied()
                .ok_or("unknown frequency condition")?;
            let mut plans = vec![selected];
            for item in grid {
                if item != selected && [16, selected.window].contains(&item.window) {
                    plans.push(item);
                }
            }
            (15801..=15840, plans)
        }
        _ => return Err("expected frequency [SELECTED]".into()),
    };
    execute(
        seeds,
        &FREQ,
        &plans,
        Environment { warm: 128, bits: 4 },
        if args.is_empty() {
            Report::Search
        } else {
            Report::Confirmation
        },
    )
}

enum Report {
    Original,
    Search,
    Confirmation,
}

fn execute(
    seeds: std::ops::RangeInclusive<u64>,
    frequencies: &[(u64, u64)],
    plans: &[Schedule],
    env: Environment,
    report: Report,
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
            for &plan in plans {
                let (mut graph, counts) =
                    practice(Stream { seed, p, q }, &cells, plan, quota, env)?;
                if plan == plans[0] {
                    quota = counts.accepted;
                }
                let trial = Trial {
                    seed,
                    rate: 0.1,
                    cycles: counts.accepted / plan.window,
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
                let label = if matches!(report, Report::Original) {
                    plan.policy.name().to_owned()
                } else {
                    plan.name()
                };
                log(&mut graph, &label)?;
                if plan == plans[0] && !matches!(report, Report::Search) {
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

#[test]
fn sliding_reuses_only_the_previous_observation_and_never_a_warmup_pair() -> Result<()> {
    let stream = Stream {
        seed: 15801,
        p: 8,
        q: 8,
    };
    let env = Environment { warm: 128, bits: 4 };
    let cells = sources(stream.seed);
    let series = stream
        .pairs_with_bits(PAIR_COUNT, env.bits)
        .skip(env.warm)
        .flat_map(|(a, b)| [a, b])
        .collect::<Vec<_>>();
    let mut w = None;
    for sliding in [false, true] {
        let expected = series
            .windows(2)
            .step_by(if sliding { 1 } else { 2 })
            .filter(|pair| pair[0][0] != pair[1][0] && pair[0][1] != pair[1][1])
            .count();
        let (graph, counts) = practice(stream, &cells, Schedule::frequency(sliding, 8), 0, env)?;
        assert_eq!(
            (counts.accepted, counts.missed, counts.false_positive),
            (expected, 0, 0)
        );
        let current = weights(&graph.lane);
        assert_eq!(*w.get_or_insert(current), current);
    }
    Ok(())
}
