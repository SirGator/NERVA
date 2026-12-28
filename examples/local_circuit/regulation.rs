//! No target current, stimulus category, or expected response is supplied
//! to the learning window. The only external drive reaches A and B.
use super::*;
use nerva::development::LocalResponse;

const SAMPLES: usize = 16;

#[derive(Clone, Copy)]
struct Regulation {
    gain: f32,
    level: f32,
    frequency: usize,
}

impl Regulation {
    fn epoch<const K: usize>(
        self,
        lane: &mut IterativeExecution,
        history: &mut LocalResponse<K>,
    ) -> Result<[PairingEvidence; N]> {
        let mut next = LocalResponse::default();
        let mut evidence = [PairingEvidence::default(); N];
        for i in 0..SAMPLES {
            // Four independent levels per receptor give 1/4, 1/2 or
            // 3/4 activation frequency without changing exposure count.
            let a = f32::from(i % 4 < self.frequency);
            let b = f32::from(i / 4 < self.frequency);
            lane.tick_inference(&[(A, a), (B, b)])?;
            let receptors = [read(lane, A), read(lane, B)];
            lane.tick_inference(&[])?;
            let x: [f32; N] = std::array::from_fn(|j| read(lane, cell(j)));
            let comparison: [f32; K] =
                std::array::from_fn(|j| if K == 2 { receptors[j] } else { x[j] });
            let estimate = history.estimate(&comparison, self.gain, 0.01)?;
            lane.tick_inference(&[])?;
            next.observe(&comparison, read(lane, OUT))?;
            for (w, v) in evidence.iter_mut().zip(x) {
                w.observe(v, estimate, self.level)?;
            }
        }
        *history = next;
        Ok(evidence)
    }

    fn fit<const K: usize>(
        self,
        trial: Trial,
        s: &[Source; N],
        schedule: Option<&[Contact]>,
    ) -> Result<Learned> {
        let mut history = LocalResponse::<K>::default();
        grow(s, trial.rate, trial.cycles, schedule, SAMPLES, |lane, _| {
            self.epoch(lane, &mut history)
        })
    }
}

fn one<const K: usize>(trial: Trial, gain: f32) -> Result<()> {
    let s = sources(trial.seed);
    let params = Regulation {
        gain,
        level: 0.5,
        frequency: 2,
    };
    let mut graph = params.fit::<K>(trial, &s, None)?;
    print!("{K}\t{gain}\t");
    trial.report(&mut graph, "local", &s)?;
    Ok(())
}

pub(crate) fn search(group: &str) -> Result<()> {
    println!("signals\tgain\t{HEADER}");
    for seed in 15401..=15410 {
        for gain in [1., 2., 4., 8.] {
            for rate in [0.02, 0.05, 0.1] {
                for cycles in [32, 128, 512] {
                    let trial = Trial { seed, rate, cycles };
                    if group == "receptors" {
                        one::<2>(trial, gain)?;
                    } else {
                        one::<8>(trial, gain)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn no_mean_drive_cannot_initiate_from_silence() -> Result<()> {
    let trial = Trial {
        seed: 9,
        rate: 0.05,
        cycles: 8,
    };
    let s = sources(trial.seed);
    let params = Regulation {
        gain: 4.,
        level: 0.,
        frequency: 2,
    };
    assert!(params.fit::<8>(trial, &s, None)?.contacts.is_empty());
    assert!(params.fit::<2>(trial, &s, None)?.contacts.is_empty());
    Ok(())
}

fn confirmation<const K: usize>(seed: u64, cycles: usize) -> Result<()> {
    let trial = Trial {
        seed,
        rate: 0.1,
        cycles,
    };
    let s = sources(seed);
    let params = Regulation {
        gain: 8.,
        level: 0.5,
        frequency: 2,
    };
    let mut graph = params.fit::<K>(trial, &s, None)?;
    let report = |graph: &mut Learned, arm: &str, params: Regulation| -> Result<Scores> {
        print!(
            "{K}\t{}\t{}\t{}\t",
            params.gain, params.level, params.frequency
        );
        trial.report(graph, arm, &s)
    };
    let reference = report(&mut graph, "local", params)?;
    let full = graph.lane.network().clone();
    for (p, name) in [
        (Polarity::Excitatory, "block-e"),
        (Polarity::Inhibitory, "block-i"),
    ] {
        let mut net = full.clone();
        for c in &graph.contacts {
            if s[c.index].p == p {
                net.synapse_mut(c.id()).unwrap().set_weight(Weight::ZERO)?;
            }
        }
        graph.lane.replace_network(net)?;
        report(&mut graph, name, params)?;
    }
    graph.lane.replace_network(full)?;
    assert_eq!(reference, report(&mut graph, "restored", params)?);
    let mut random = matched(seed, &s, &graph.contacts);
    for arm in ["random", "fixed"] {
        report(&mut params.fit::<K>(trial, &s, Some(&random))?, arm, params)?;
        for c in &mut random {
            c.born = 0;
        }
    }
    for (name, control) in [
        ("mean", Regulation { gain: 0., ..params }),
        (
            "zero",
            Regulation {
                level: 0.,
                ..params
            },
        ),
        (
            "rare",
            Regulation {
                frequency: 1,
                ..params
            },
        ),
        (
            "often",
            Regulation {
                frequency: 3,
                ..params
            },
        ),
    ] {
        report(&mut control.fit::<K>(trial, &s, None)?, name, control)?;
    }
    Ok(())
}

pub(crate) fn compare() -> Result<()> {
    println!("signals\tgain\tlevel\tfrequency\t{HEADER}");
    for seed in 15411..=15450 {
        confirmation::<2>(seed, 128)?;
        confirmation::<8>(seed, 32)?;
    }
    Ok(())
}
