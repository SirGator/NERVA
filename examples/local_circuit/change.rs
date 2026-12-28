//! An online comparison of two neighboring signals, never of class labels.
use super::*;
#[path = "amplitude.rs"]
pub(crate) mod amplitude;
#[path = "sensitivity.rs"]
pub(crate) mod sensitivity;
use amplitude::Drive;
use nerva::development::LocalResponse;

const PAIRS: usize = 4096;
const WINDOW: usize = 16;

#[derive(Clone, Copy)]
struct Stream {
    seed: u64,
    p: u64,
    q: u64,
}

impl Stream {
    fn pairs(self, length: usize) -> impl Iterator<Item = ([f32; 2], [f32; 2])> {
        self.pairs_with_bits(length, 2)
    }

    fn pairs_with_bits(
        self,
        length: usize,
        bits: u32,
    ) -> impl Iterator<Item = ([f32; 2], [f32; 2])> {
        assert!((1..=4).contains(&bits));
        let shift = 64 - bits;
        let mut rng = Rng(self.seed ^ (self.p << 36) ^ (self.q << 48) ^ 0x842e_8077);
        let mut draw = move || {
            [
                f32::from((rng.next() >> shift) < self.p),
                f32::from((rng.next() >> shift) < self.q),
            ]
        };
        (0..length).map(move |_| (draw(), draw()))
    }
}

enum Selection<'a> {
    All,
    Either,
    Both,
    Random(&'a [bool]),
}
impl Selection<'_> {
    fn accept(&self, previous: [f32; 2], current: [f32; 2], index: usize) -> bool {
        match self {
            Self::All => true,
            Self::Either => previous != current,
            Self::Both => previous[0] != current[0] && previous[1] != current[1],
            Self::Random(mask) => mask[index],
        }
    }
}

fn activate(lane: &mut IterativeExecution, inputs: [f32; 2], d: f32) -> Result<[f32; 2]> {
    lane.tick_inference(&[(A, d * inputs[0]), (B, d * inputs[1])])?;
    Ok([read(lane, A) / d, read(lane, B) / d])
}

#[derive(Clone, Copy)]
struct Window {
    length: usize,
    width: usize,
    paired: bool,
}

const ORIGINAL: Window = Window {
    length: PAIRS,
    width: WINDOW,
    paired: false,
};

impl Window {
    fn train(
        self,
        stream: Stream,
        s: &[Source; N],
        policy: Selection,
    ) -> Result<(Learned, [usize; 4])> {
        self.train_with(stream, s, policy, Drive::Static, None)
    }

    fn train_with(
        self,
        stream: Stream,
        s: &[Source; N],
        policy: Selection,
        drive: Drive,
        schedule: Option<&[Contact]>,
    ) -> Result<(Learned, [usize; 4])> {
        let mut cases = [0usize; 4];
        let mut history = LocalResponse::default();
        let mut pairs = stream.pairs(self.length).enumerate();
        let samples = self.width * (1 + usize::from(self.paired));
        let graph = grow_until_end(drive.build(s)?, s, 0.1, schedule, samples, |lane, _| {
            let mut next = LocalResponse::default();
            let mut evidence = [PairingEvidence::default(); N];
            for (i, (a, b)) in pairs.by_ref() {
                let previous = activate(lane, a, drive.level())?;
                lane.tick_inference(&[])?;
                let delayed = self
                    .paired
                    .then(|| std::array::from_fn::<_, N, _>(|j| drive.signal(read(lane, cell(j)))));
                lane.tick_inference(&[])?;
                let response = read(lane, OUT);
                let current = activate(lane, b, drive.level())?;
                lane.tick_inference(&[])?;
                let accepted = policy.accept(previous, current, i);
                if accepted {
                    if let Some(trace) = delayed {
                        let estimate = history.estimate(&previous, 8., 0.01)?;
                        for (w, x) in evidence.iter_mut().zip(trace) {
                            w.observe(x, estimate, 0.5)?;
                        }
                        next.observe(&previous, response)?;
                    }
                    let estimate = history.estimate(&current, 8., 0.01)?;
                    for (j, w) in evidence.iter_mut().enumerate() {
                        w.observe(drive.signal(read(lane, cell(j))), estimate, 0.5)?;
                    }
                }
                lane.tick_inference(&[])?;
                if accepted {
                    next.observe(&current, read(lane, OUT))?;
                    cases[usize::from(b[0] > 0.) + 2 * usize::from(b[1] > 0.)] += 1;
                    if next.samples() == samples {
                        history = next;
                        return Ok(Some(evidence));
                    }
                }
            }
            Ok(None)
        })?;
        assert_eq!(pairs.next(), None);
        Ok((graph, cases))
    }
}

fn run(stream: Stream) -> Result<()> {
    let s = sources(stream.seed);
    let mut mask = vec![false; PAIRS];
    for (arm, policy) in [
        ("all", Selection::All),
        ("either", Selection::Either),
        ("both", Selection::Both),
    ] {
        let (mut graph, cases) = ORIGINAL.train(stream, &s, policy)?;
        log(ORIGINAL, stream, &s, &mut graph, cases, arm)?;
        if arm == "both" {
            let full = graph.lane.network().clone();
            for (p, name) in [
                (Polarity::Excitatory, "block-e"),
                (Polarity::Inhibitory, "block-i"),
            ] {
                graph.block(&full, p)?;
                log(ORIGINAL, stream, &s, &mut graph, cases, name)?;
            }
            mask[..cases.iter().sum::<usize>()].fill(true);
        }
    }
    Rng(stream.seed ^ (stream.p << 32) ^ (stream.q << 48) ^ 0x98b2_aaa1).shuffle(&mut mask);
    let (mut graph, cases) = ORIGINAL.train(stream, &s, Selection::Random(&mask))?;
    log(ORIGINAL, stream, &s, &mut graph, cases, "random")
}

fn log(
    window: Window,
    stream: Stream,
    s: &[Source; N],
    graph: &mut Learned,
    cases: [usize; 4],
    arm: &str,
) -> Result<()> {
    let [z, a, b, ab] = cases;
    print!("{}\t{}\t{z}\t{a}\t{b}\t{ab}\t", stream.p, stream.q);
    Trial {
        seed: stream.seed,
        rate: 0.1,
        cycles: cases.iter().sum::<usize>() / window.width,
    }
    .report(graph, arm, s)?;
    Ok(())
}

pub(crate) fn study() -> Result<()> {
    println!("p4\tq4\tseen00\tseen10\tseen01\tseen11\t{HEADER}");
    for seed in 15501..=15540 {
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            run(Stream { seed, p, q })?;
        }
    }
    Ok(())
}

#[test]
fn joint_change_depends_only_on_the_two_transitions() {
    for &(a, b) in &STIMULI {
        let accepted: Vec<_> = STIMULI
            .iter()
            .copied()
            .filter(|&(c, d)| Selection::Both.accept([a, b], [c, d], 0))
            .collect();
        assert_eq!(accepted, vec![(1. - a, 1. - b)]);
    }
}

pub(crate) fn windows() -> Result<()> {
    println!("width\tpaired\tp4\tq4\tseen00\tseen10\tseen01\tseen11\t{HEADER}");
    for seed in 15541..=15550 {
        let s = sources(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let stream = Stream { seed, p, q };
            for width in [16, 32, 64] {
                for paired in [false, true] {
                    let window = Window {
                        length: 8192,
                        width,
                        paired,
                    };
                    let (mut graph, cases) = window.train(stream, &s, Selection::Both)?;
                    print!("{width}\t{paired}\t");
                    log(window, stream, &s, &mut graph, cases, "both")?;
                }
            }
        }
    }
    Ok(())
}

fn report_window(
    window: Window,
    stream: Stream,
    s: &[Source; N],
    graph: &mut Learned,
    cases: [usize; 4],
    arm: &str,
) -> Result<()> {
    print!("{}\t{}\t", window.width, window.paired);
    log(window, stream, s, graph, cases, arm)
}

pub(crate) fn symmetric() -> Result<()> {
    println!("width\tpaired\tp4\tq4\tseen00\tseen10\tseen01\tseen11\t{HEADER}");
    let w = Window {
        length: 8192,
        width: 16,
        paired: true,
    };
    for seed in 15551..=15590 {
        let s = sources(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let stream = Stream { seed, p, q };
            let (mut graph, cases) = w.train(stream, &s, Selection::Both)?;
            report_window(w, stream, &s, &mut graph, cases, "both")?;
            let full = graph.lane.network().clone();
            for (p, name) in [
                (Polarity::Excitatory, "block-e"),
                (Polarity::Inhibitory, "block-i"),
            ] {
                graph.block(&full, p)?;
                report_window(w, stream, &s, &mut graph, cases, name)?;
            }
            let mut mask = vec![false; w.length];
            mask[..cases.iter().sum::<usize>()].fill(true);
            Rng(seed ^ (p << 32) ^ (q << 48) ^ 0x98b2_aaa1).shuffle(&mut mask);
            for (window, policy, arm) in [
                (w, Selection::All, "all"),
                (w, Selection::Random(&mask), "random"),
                (Window { paired: false, ..w }, Selection::Both, "both"),
            ] {
                let (mut graph, cases) = window.train(stream, &s, policy)?;
                report_window(window, stream, &s, &mut graph, cases, arm)?;
            }
        }
    }
    Ok(())
}
