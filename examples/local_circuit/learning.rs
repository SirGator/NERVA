use super::*;
#[path = "change.rs"]
pub(super) mod change;
#[path = "regulation.rs"]
pub(super) mod regulation;
use nerva::development::{PairingEvidence, PairingRule};

const CAPACITY: usize = 16;
#[derive(Clone, Copy, PartialEq, Eq)]
enum Exposure {
    Paired,
    Coincidence,
    Independent,
    Silent,
    Constant,
}
impl Exposure {
    fn stimulus(self, cycle: usize, k: usize) -> f32 {
        match self {
            Self::Independent => CUE[(k + cycle) % 4],
            Self::Silent => 0.,
            Self::Constant => 0.5,
            _ => CUE[k],
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Contact {
    index: usize,
    born: usize,
}
impl Contact {
    fn id(self) -> SynapseId {
        SynapseId((2 * N + 1 + self.index) as u64)
    }
    fn install(self, net: &mut Network) -> Result<()> {
        net.add_synapse(Synapse::new(
            self.id(),
            cell(self.index),
            OUT,
            Weight::ZERO,
            1,
            true,
        )?)?;
        Ok(())
    }
}

struct Learned {
    lane: IterativeExecution,
    contacts: Vec<Contact>,
}

impl Learned {
    fn block(&mut self, original: &Network, polarity: Polarity) -> Result<()> {
        let mut net = original.clone();
        for c in &self.contacts {
            if net.neuron(cell(c.index)).unwrap().polarity() == polarity {
                net.synapse_mut(c.id()).unwrap().set_weight(Weight::ZERO)?;
            }
        }
        self.lane.replace_network(net)?;
        Ok(())
    }
}

fn window(
    lane: &mut IterativeExecution,
    mode: Exposure,
    cycle: usize,
) -> Result<[PairingEvidence; N]> {
    let mut evidence = [PairingEvidence::default(); N];
    for (k, (a, b)) in STIMULI.into_iter().enumerate() {
        present(lane, a, b)?;
        let x: [f32; N] = std::array::from_fn(|i| read(lane, cell(i)));
        lane.tick_inference(&[])?;
        let free = if mode == Exposure::Coincidence {
            0.
        } else {
            read(lane, OUT)
        };
        let stimulus = mode.stimulus(cycle, k);
        lane.tick_inference(&[(OUT, stimulus)])?;
        let paired = read(lane, OUT);
        assert_eq!(
            paired, stimulus,
            "response was contaminated by the preceding trial"
        );
        for (e, v) in evidence.iter_mut().zip(x) {
            e.observe(v, free, paired)?;
        }
    }
    Ok(evidence)
}

fn learn(
    s: &[Source; N],
    rate: f32,
    cycles: usize,
    mode: Exposure,
    schedule: Option<&[Contact]>,
) -> Result<Learned> {
    grow(s, rate, cycles, schedule, 4, |lane, completed| {
        window(lane, mode, completed)
    })
}

fn grow(
    s: &[Source; N],
    rate: f32,
    cycles: usize,
    schedule: Option<&[Contact]>,
    samples: usize,
    mut observe: impl FnMut(&mut IterativeExecution, usize) -> Result<[PairingEvidence; N]>,
) -> Result<Learned> {
    grow_until_end(build(s)?, s, rate, schedule, samples, |lane, i| {
        if i == cycles {
            Ok(None)
        } else {
            observe(lane, i).map(Some)
        }
    })
}

fn grow_until_end(
    lane: IterativeExecution,
    s: &[Source; N],
    rate: f32,
    schedule: Option<&[Contact]>,
    samples: usize,
    observe: impl FnMut(&mut IterativeExecution, usize) -> Result<Option<[PairingEvidence; N]>>,
) -> Result<Learned> {
    develop(lane, s, |_| rate, schedule, samples, observe)
}

fn develop(
    mut lane: IterativeExecution,
    s: &[Source; N],
    rate: impl Fn(usize) -> f32,
    schedule: Option<&[Contact]>,
    samples: usize,
    mut observe: impl FnMut(&mut IterativeExecution, usize) -> Result<Option<[PairingEvidence; N]>>,
) -> Result<Learned> {
    let initial_edges = lane.network().synapse_count();
    let mut contacts: Vec<Contact> = vec![];
    let mut occupied = [false; N];
    for completed in 0.. {
        let rule = PairingRule::new(samples, 0.01, 1e-6, rate(completed), Weight::new(4.)?)?;
        if completed == 0
            && let Some(entries) = schedule
        {
            for &entry in entries.iter().filter(|c| c.born == 0) {
                entry.install(lane.network_mut())?;
                contacts.push(entry);
            }
            if !contacts.is_empty() {
                lane.refresh_edges()?;
            }
        }
        let Some(evidence) = observe(&mut lane, completed)? else {
            break;
        };
        let born = completed + 1;
        let next = if let Some(entries) = schedule {
            entries.iter().find(|c| c.born == born).copied()
        } else if contacts.len() < CAPACITY {
            rule.select(
                (0..N)
                    .filter(|&i| !occupied[i])
                    .map(|i| (cell(i), s[i].p, evidence[i])),
            )
            .map(|id| Contact {
                index: (id.get() - 4) as usize,
                born,
            })
        } else {
            None
        };
        if let Some(c) = next {
            c.install(lane.network_mut())?;
            contacts.push(c);
            occupied[c.index] = true;
        }
        if contacts.is_empty() {
            continue;
        }
        for c in &contacts {
            let edge = lane.network_mut().synapse_mut(c.id()).unwrap();
            let new = rule.updated(s[c.index].p, evidence[c.index], edge.weight());
            edge.set_weight(new)?;
        }
        lane.refresh_edges()?;
    }
    assert!(contacts.len() <= CAPACITY);
    assert_eq!(
        lane.network().synapse_count(),
        initial_edges + contacts.len()
    );
    Ok(Learned { lane, contacts })
}

fn matched(seed: u64, s: &[Source; N], contacts: &[Contact]) -> Vec<Contact> {
    let mut rng = Rng(seed ^ 0x98a0_b347);
    let mut order: Vec<usize> = (0..N).collect();
    rng.shuffle(&mut order);
    contacts
        .iter()
        .map(|c| {
            let at = order.iter().position(|&i| s[i].p == s[c.index].p).unwrap();
            Contact {
                index: order.remove(at),
                ..*c
            }
        })
        .collect()
}

#[derive(Default, Debug, PartialEq)]
struct Scores {
    correct: [usize; 4],
    nominal: [f32; 4],
    margin: f32,
}
fn evaluate(lane: &mut IterativeExecution) -> Result<Scores> {
    evaluate_grid(lane, 1., 90, 110, 1)
}

fn evaluate_grid(
    lane: &mut IterativeExecution,
    drive: f32,
    low: u32,
    high: u32,
    step: usize,
) -> Result<Scores> {
    measure_grid(low, high, step, |a, b| {
        present(lane, a * drive, b * drive)?;
        lane.tick_inference(&[])?;
        Ok(read(lane, OUT))
    })
}

fn measure_grid(
    low: u32,
    high: u32,
    step: usize,
    mut response: impl FnMut(f32, f32) -> Result<f32>,
) -> Result<Scores> {
    let mut stats = Scores {
        margin: f32::INFINITY,
        ..Default::default()
    };
    let levels = || std::iter::once(0.).chain((low..=high).step_by(step).map(|i| i as f32 / 100.));
    for a in levels() {
        for b in levels() {
            let y = response(a, b)?;
            assert!(y.is_finite());
            let k = usize::from(a != 0.) + 2 * usize::from(b != 0.);
            let margin = (2. * CUE[k] - 1.) * (y - 0.5);
            stats.correct[k] += usize::from(margin > 0.);
            stats.margin = stats.margin.min(margin);
            if [0., 1.].contains(&a) && [0., 1.].contains(&b) {
                stats.nominal[k] = y;
            }
        }
    }
    Ok(stats)
}

#[derive(Clone, Copy)]
struct Trial {
    seed: u64,
    rate: f32,
    cycles: usize,
}
impl Trial {
    fn report(self, graph: &mut Learned, arm: &str, s: &[Source; N]) -> Result<Scores> {
        let stats = evaluate(&mut graph.lane)?;
        self.print(graph, arm, s, &stats);
        Ok(stats)
    }

    fn print(self, graph: &Learned, arm: &str, s: &[Source; N], stats: &Scores) {
        let mut active = [0; 2];
        let mut history = Vec::new();
        for c in &graph.contacts {
            let i = c.index;
            let w = graph.lane.network().synapse(c.id()).unwrap().weight().get();
            let h = usize::from(s[i].p == Polarity::Inhibitory);
            active[h] += usize::from(w > 0.);
            history.push(format!(
                "{}:{}:{}:{}",
                c.born,
                if h == 0 { "E" } else { "I" },
                cell(i).get(),
                w
            ));
        }
        let [e, i] = active;
        let [z, a, b, ab] = stats.correct;
        let [r0, r1, r2, r3] = stats.nominal;
        println!(
            "{}\t{}\t{}\t{arm}\t{e}\t{i}\t{z}\t{a}\t{b}\t{ab}\t{}\t{r0}\t{r1}\t{r2}\t{r3}\t{}",
            self.seed,
            self.rate,
            self.cycles,
            stats.margin,
            if history.is_empty() {
                "-".to_owned()
            } else {
                history.join(",")
            }
        );
    }

    fn run(self, controls: bool) -> Result<()> {
        let s = sources(self.seed);
        let train = |mode, schedule| learn(&s, self.rate, self.cycles, mode, schedule);
        let mut graph = train(Exposure::Paired, None)?;
        let reference = self.report(&mut graph, "paired", &s)?;
        if !controls {
            return Ok(());
        }
        let full = graph.lane.network().clone();
        for (p, name) in [
            (Polarity::Excitatory, "block-e"),
            (Polarity::Inhibitory, "block-i"),
        ] {
            graph.block(&full, p)?;
            self.report(&mut graph, name, &s)?;
        }
        graph.lane.replace_network(full)?;
        assert_eq!(reference, self.report(&mut graph, "restored", &s)?);
        for (mode, arm) in [
            (Exposure::Coincidence, "coincidence"),
            (Exposure::Independent, "independent"),
            (Exposure::Silent, "silent"),
            (Exposure::Constant, "constant"),
        ] {
            self.report(&mut train(mode, None)?, arm, &s)?;
        }
        let mut random = matched(self.seed, &s, &graph.contacts);
        self.report(
            &mut learn(&s, self.rate, self.cycles, Exposure::Paired, Some(&random))?,
            "random",
            &s,
        )?;
        for c in &mut random {
            c.born = 0;
        }
        self.report(
            &mut learn(&s, self.rate, self.cycles, Exposure::Paired, Some(&random))?,
            "fixed",
            &s,
        )?;
        Ok(())
    }
}

const HEADER: &str =
    "seed\trate\tcycles\tarm\te\ti\tquiet\ta\tb\tab\tmargin\ty0\tya\tyb\tyab\tcontacts";
pub(super) fn development() -> Result<()> {
    println!("{HEADER}");
    for seed in 15301..=15310 {
        for rate in [0.02, 0.05, 0.1] {
            for cycles in [32, 128, 512] {
                Trial { seed, rate, cycles }.run(false)?;
            }
        }
    }
    Ok(())
}

#[test]
fn no_teaching_or_no_excess_is_insufficient() -> Result<()> {
    let s = sources(91);
    let silent = learn(&s, 0.1, 8, Exposure::Silent, None)?;
    assert!(silent.contacts.is_empty());
    let hebb = learn(&s, 0.1, 8, Exposure::Coincidence, None)?;
    assert!(!hebb.contacts.is_empty());
    assert!(
        hebb.contacts
            .iter()
            .all(|c| s[c.index].p == Polarity::Excitatory)
    );
    let local = learn(&s, 0.1, 8, Exposure::Paired, None)?;
    let schedule = matched(91, &s, &local.contacts);
    for (c, r) in local.contacts.iter().zip(&schedule) {
        assert_eq!((s[c.index].p, c.born), (s[r.index].p, r.born));
    }
    assert_eq!(
        learn(&s, 0.1, 8, Exposure::Paired, Some(&schedule))?.contacts,
        schedule
    );
    Ok(())
}

pub(super) fn confirmation() -> Result<()> {
    println!("{HEADER}");
    for seed in 15311..=15350 {
        Trial {
            seed,
            rate: 0.05,
            cycles: 32,
        }
        .run(true)?;
    }
    Ok(())
}
