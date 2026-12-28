//! Reversals of the channel scales after the output contacts have formed.
//! Each evaluation and each new rule starts on a branch of a live graph.
use super::*;

const SPAN: usize = 512;
const AT: [usize; 7] = [0, 8, 32, 64, 128, 256, SPAN];

fn fork(g: &Learned) -> Result<Learned> {
    let point = g.lane.continuous_replay_point()?;
    Ok(Learned {
        lane: g.lane.continuous_template()?.spawn_from_replay(&point)?,
        contacts: g.contacts.clone(),
    })
}

struct Study<'a> {
    cells: &'a [Source; N],
    stream: Stream,
    trial: Trial,
    panel: &'static str,
}

impl Study<'_> {
    fn log(&self, g: &Learned, d: [f32; 2], phase: &str, elapsed: usize, arm: &str) -> Result<()> {
        let mut branch = fork(g)?;
        let [a, b] = weights(&branch.lane);
        let stats = probe(&mut branch, d)?;
        print!(
            "{}\t{}\t{}\t{phase}\t{elapsed}\t{}\t{}\t{a}\t{b}\t",
            self.stream.p, self.stream.q, self.panel, d[0], d[1]
        );
        self.trial.print(&branch, arm, self.cells, &stats);
        Ok(())
    }

    fn evaluate(
        &self,
        parent: &Learned,
        original: [f32; 2],
        shifted: [f32; 2],
        arm: &str,
        mut adjust: Option<Adjustment>,
    ) -> Result<()> {
        let mut g = fork(parent)?;
        let mut pairs = self.stream.pairs(PAIR_COUNT + 2 * SPAN).skip(PAIR_COUNT);
        for (phase, d) in [("shift", shifted), ("return", original)] {
            for n in 0..=SPAN {
                if AT.contains(&n) {
                    self.log(&g, d, phase, n, arm)?;
                    if arm == "relative" && n == 128 {
                        for (polarity, name) in [
                            (Polarity::Excitatory, "block-e"),
                            (Polarity::Inhibitory, "block-i"),
                        ] {
                            let mut lesion = fork(&g)?;
                            lesion.block(g.lane.network(), polarity)?;
                            self.log(&lesion, d, phase, n, name)?;
                        }
                    }
                }
                if n == SPAN {
                    break;
                }
                let (x, y) = pairs.next().unwrap();
                for bits in [x, y] {
                    observe(
                        &mut g.lane,
                        [bits[0] * d[0], bits[1] * d[1]],
                        adjust.as_mut(),
                    )?;
                }
                if (n + 1) % BATCH == 0
                    && let Some(a) = &mut adjust
                {
                    a.apply(&mut g.lane)?;
                }
            }
        }
        assert!(pairs.next().is_none());
        for s in parent.lane.network().synapses() {
            if !EDGES.contains(&s.id()) {
                assert_eq!(g.lane.network().synapse(s.id()), Some(s));
            }
        }
        Ok(())
    }
}

pub(crate) fn study() -> Result<()> {
    println!("p4\tq4\tpanel\tphase\tpairs\td1\td2\tw1\tw2\t{HEADER}");
    for seed in 15671..=15710 {
        let cells = sources(seed);
        let corner = if seed % 2 == 0 {
            [0.4, 1.6]
        } else {
            [1.6, 0.4]
        };
        let draw = scales(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let stream = Stream { seed, p, q };
            for (panel, d, shifted) in [
                ("strong", corner, [corner[1], corner[0]]),
                ("random", draw, draw.map(|v| 2. - v)),
            ] {
                let Run {
                    graph, accepted, ..
                } = train_at(stream, &cells, Mode::Together, d)?;
                let trial = Trial {
                    seed,
                    rate: 0.1,
                    cycles: accepted / WINDOW,
                };
                let run = Study {
                    cells: &cells,
                    stream,
                    trial,
                    panel,
                };
                run.log(&graph, d, "before", 0, "learned")?;
                for (arm, adjust) in [
                    ("frozen", None),
                    ("slope", Some(Adjustment::new()?)),
                    ("fast", Some(Adjustment::with_rate(4., false)?)),
                    ("relative", Some(Adjustment::with_rate(0.5, true)?)),
                ] {
                    run.evaluate(&graph, d, shifted, arm, adjust)?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn branches_preserve_the_live_state_and_saturation_does_not_freeze_recovery() -> Result<()> {
    let s = sources(7);
    let mut parent = Learned {
        lane: build_trial(&s, [24., 1.])?,
        contacts: Vec::new(),
    };
    stimulate(&mut parent.lane, [1.6, 0.4])?;
    let mut child = fork(&parent)?;
    assert_eq!(parent.lane.outputs(), child.lane.outputs());
    let mut a = Adjustment::with_rate(0.5, true)?;
    for _ in 0..2 * BATCH {
        observe(&mut child.lane, [1.6, 0.], Some(&mut a))?;
    }
    a.apply(&mut child.lane)?;
    assert_eq!(weights(&parent.lane), [24., 1.]);
    let [high, silent] = weights(&child.lane);
    assert!(high < 20. && high * Drive::Soft.signal(1.6) > 4.);
    assert_eq!(silent, 1.);
    Ok(())
}
