//! Transfer of locally grown circuits to novel stimulus strengths.
//! All signals are propagated by the normal graph runtime. Only the
//! eligibility trace at a prospective contact needs the released value.
use super::*;
use nerva::runtime::iterative::logistic;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Drive {
    Static,
    Half,
    Soft,
    Raw,
    Lowered,
}

impl Drive {
    pub(super) fn level(self) -> f32 {
        match self {
            Self::Static | Self::Lowered => 1.,
            _ => 4.,
        }
    }

    fn routing(self) -> RoutingConfig {
        match self {
            Self::Static => RoutingConfig::default(),
            Self::Half => RoutingConfig::soft(0., 0.),
            _ => RoutingConfig::soft(2., -0.5),
        }
    }

    fn release(self, x: f32) -> f32 {
        self.routing()
            .soft_source_parameters()
            .map_or(x, |(b, k)| x * logistic(b + k * x))
    }

    pub(super) fn signal(self, x: f32) -> f32 {
        if self == Self::Raw {
            x
        } else {
            self.release(x)
        }
    }

    pub(super) fn build(self, s: &[Source; N]) -> Result<IterativeExecution> {
        build_with(s, self.routing(), self.release(self.level()))
    }
}

fn probe(graph: &mut Learned, drive: Drive) -> Result<Scores> {
    assert_eq!(graph.lane.config().routing, drive.routing());
    evaluate_grid(&mut graph.lane, drive.level(), 70, 130, 2)
}

fn lower(graph: &mut Learned, s: &[Source; N]) -> Result<()> {
    let factor = Drive::Lowered.release(Drive::Lowered.level());
    for (i, c) in s.iter().enumerate() {
        for (k, w) in [c.a, c.b].into_iter().enumerate() {
            let id = SynapseId((2 * i + k + 1) as u64);
            let edge = graph.lane.network_mut().synapse_mut(id).unwrap();
            assert_eq!(edge.post(), cell(i));
            edge.set_weight(Weight::new(w / factor)?)?;
        }
    }
    graph.lane.refresh_edges()?;
    Ok(())
}

pub(crate) fn study() -> Result<()> {
    let window = Window {
        length: 8192,
        width: 16,
        paired: true,
    };
    println!("p4\tq4\tseen00\tseen10\tseen01\tseen11\t{HEADER}");
    for seed in 15591..=15630 {
        let s = sources(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let stream = Stream { seed, p, q };
            let mut random = Vec::new();
            for (drive, arm) in [
                (Drive::Static, "static"),
                (Drive::Half, "half"),
                (Drive::Raw, "raw"),
                (Drive::Soft, "soft"),
                (Drive::Soft, "random"),
            ] {
                let schedule = (arm == "random").then_some(random.as_slice());
                let (mut graph, cases) =
                    window.train_with(stream, &s, Selection::Both, drive, schedule)?;
                let [z, a, b, ab] = cases;
                let trial = Trial {
                    seed,
                    rate: 0.1,
                    cycles: cases.iter().sum::<usize>() / window.width,
                };
                let log = |state: &mut Learned, profile: Drive, name: &str| -> Result<Scores> {
                    let stats = probe(state, profile)?;
                    print!("{p}\t{q}\t{z}\t{a}\t{b}\t{ab}\t");
                    trial.print(state, name, &s, &stats);
                    Ok(stats)
                };
                let baseline = log(&mut graph, drive, arm)?;
                if arm == "soft" {
                    random = matched(seed, &s, &graph.contacts);
                    let full = graph.lane.network().clone();
                    for (sign, name) in [
                        (Polarity::Excitatory, "block-e"),
                        (Polarity::Inhibitory, "block-i"),
                    ] {
                        graph.block(&full, sign)?;
                        log(&mut graph, drive, name)?;
                    }
                    graph.lane.replace_network(full)?;
                    assert_eq!(baseline, log(&mut graph, drive, "restored")?);
                    lower(&mut graph, &s)?;
                    log(&mut graph, Drive::Lowered, "lowered")?;
                }
            }
        }
    }
    Ok(())
}

#[test]
fn receptor_currents_are_matched_and_central_transmission_still_increases() -> Result<()> {
    let s = sources(19);
    for mode in [
        Drive::Static,
        Drive::Soft,
        Drive::Half,
        Drive::Raw,
        Drive::Lowered,
    ] {
        let mut lane = mode.build(&s)?;
        for (a, b) in STIMULI {
            present(&mut lane, mode.level() * a, mode.level() * b)?;
            for (i, c) in s.iter().enumerate() {
                let expected = (a * c.a + b * c.b - c.threshold).max(0.);
                assert!((read(&lane, cell(i)) - expected).abs() < 1e-6);
            }
            lane.tick_inference(&[])?;
            assert_eq!(read(&lane, OUT), 0.);
        }
        for i in 0..2800 {
            assert!(mode.release(i as f32 / 1000.) < mode.release((i + 1) as f32 / 1000.));
        }
    }
    assert!(Drive::Soft.release(4.) > Drive::Soft.release(5.2));
    assert_ne!(Drive::Soft.signal(1.), Drive::Raw.signal(1.));
    Ok(())
}
