//! An online comparison of two neighboring signals, never of class labels.
use super::*;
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
    fn pairs(self) -> impl Iterator<Item = ([f32; 2], [f32; 2])> {
        let mut rng = Rng(self.seed ^ (self.p << 36) ^ (self.q << 48) ^ 0x842e_8077);
        let mut draw = move || {
            [
                f32::from((rng.next() >> 62) < self.p),
                f32::from((rng.next() >> 62) < self.q),
            ]
        };
        (0..PAIRS).map(move |_| (draw(), draw()))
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

fn activate(lane: &mut IterativeExecution, inputs: [f32; 2]) -> Result<[f32; 2]> {
    lane.tick_inference(&[(A, inputs[0]), (B, inputs[1])])?;
    Ok([read(lane, A), read(lane, B)])
}

fn train(stream: Stream, s: &[Source; N], policy: Selection) -> Result<(Learned, [usize; 4])> {
    let mut cases = [0usize; 4];
    let mut history = LocalResponse::default();
    let mut pairs = stream.pairs().enumerate();
    let graph = grow_until_end(s, 0.1, None, WINDOW, |lane, _| {
        let mut next = LocalResponse::default();
        let mut evidence = [PairingEvidence::default(); N];
        for (i, (a, b)) in pairs.by_ref() {
            let previous = activate(lane, a)?;
            lane.tick_inference(&[])?;
            lane.tick_inference(&[])?;
            let current = activate(lane, b)?;
            lane.tick_inference(&[])?;
            let accepted = policy.accept(previous, current, i);
            if accepted {
                let estimate = history.estimate(&current, 8., 0.01)?;
                for (j, w) in evidence.iter_mut().enumerate() {
                    w.observe(read(lane, cell(j)), estimate, 0.5)?;
                }
            }
            lane.tick_inference(&[])?;
            if accepted {
                next.observe(&current, read(lane, OUT))?;
                cases[usize::from(b[0] > 0.) + 2 * usize::from(b[1] > 0.)] += 1;
                if next.samples() == WINDOW {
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

fn run(stream: Stream) -> Result<()> {
    let s = sources(stream.seed);
    let mut mask = vec![false; PAIRS];
    for (arm, policy) in [
        ("all", Selection::All),
        ("either", Selection::Either),
        ("both", Selection::Both),
    ] {
        let (mut graph, cases) = train(stream, &s, policy)?;
        log(stream, &s, &mut graph, cases, arm)?;
        if arm == "both" {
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
                log(stream, &s, &mut graph, cases, name)?;
            }
            mask[..cases.iter().sum::<usize>()].fill(true);
        }
    }
    Rng(stream.seed ^ (stream.p << 32) ^ (stream.q << 48) ^ 0x98b2_aaa1).shuffle(&mut mask);
    let (mut graph, cases) = train(stream, &s, Selection::Random(&mask))?;
    log(stream, &s, &mut graph, cases, "random")
}

fn log(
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
        cycles: cases.iter().sum::<usize>() / WINDOW,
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
