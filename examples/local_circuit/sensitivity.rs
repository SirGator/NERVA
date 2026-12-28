//! Two receptor contacts adapt to unknown gains by following the local
//! derivative of release. The world scale is only used to generate stimuli
//! and construct the explicit calibrated control.
use super::*;
#[path = "background.rs"]
pub(crate) mod background;
#[path = "recovery.rs"]
pub(crate) mod recovery;
use nerva::runtime::iterative::logistic;

const RECEIVERS: [NeuronId; 2] = [A, B];
const RECEPTORS: [NeuronId; 2] = [NeuronId(68), NeuronId(69)];
const EDGES: [SynapseId; 2] = [SynapseId(193), SynapseId(194)];
const PAIR_COUNT: usize = 8192;
const START: usize = 256;
const BATCH: usize = 8;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Mode {
    Delayed,
    Together,
    Fixed,
    Nominal,
    Calibrated,
    Swapped,
}

impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::Delayed => "delayed",
            Self::Together => "together",
            Self::Fixed => "fixed",
            Self::Nominal => "nominal",
            Self::Calibrated => "calibrated",
            Self::Swapped => "swapped",
        }
    }

    fn adapts(self, index: usize) -> bool {
        self == Self::Together || index < START && matches!(self, Self::Delayed | Self::Swapped)
    }

    fn initial(self, input: [f32; 2]) -> [f32; 2] {
        match self {
            Self::Nominal => [4. / Drive::Soft.signal(1.); 2],
            Self::Calibrated => input.map(|v| 4. / Drive::Soft.signal(v)),
            _ => [1.; 2],
        }
    }
}

fn scales(seed: u64) -> [f32; 2] {
    let mut rng = Rng(seed ^ 0xD415_196B);
    std::array::from_fn(|_| 0.4 + 1.2 * rng.unit())
}

fn build_trial(s: &[Source; N], initial: [f32; 2]) -> Result<IterativeExecution> {
    let mut lane = Drive::Soft.build(s)?;
    for k in 0..2 {
        lane.network_mut()
            .add_neuron(neuron(RECEPTORS[k], Polarity::Excitatory)?)?;
        lane.network_mut().add_synapse(Synapse::new(
            EDGES[k],
            RECEPTORS[k],
            RECEIVERS[k],
            Weight::new(initial[k])?,
            1,
            true,
        )?)?;
    }
    lane.refresh_edges()?;
    Ok(lane)
}

fn weights(lane: &IterativeExecution) -> [f32; 2] {
    EDGES.map(|id| lane.network().synapse(id).unwrap().weight().get())
}

struct Adjustment {
    relative: bool,
    rule: PairingRule,
    evidence: [PairingEvidence; 2],
}

impl Adjustment {
    fn new() -> Result<Self> {
        Self::with_rate(1., false)
    }

    fn with_rate(rate: f32, relative: bool) -> Result<Self> {
        Ok(Self {
            relative,
            rule: PairingRule::new(2 * BATCH, 0.01, 0., rate, Weight::new(32.)?)?,
            evidence: [PairingEvidence::default(); 2],
        })
    }

    fn sample(&mut self, lane: &IterativeExecution, trace: [f32; 2]) -> Result<()> {
        let (bias, gain) = lane
            .config()
            .routing
            .soft_source_parameters()
            .ok_or("soft gate required")?;
        for (k, x) in trace.into_iter().enumerate() {
            let u = read(lane, RECEIVERS[k]);
            let factor = logistic(bias + gain * u);
            let relative = 1. + gain * u * (1. - factor);
            let slope = if self.relative {
                relative
            } else {
                factor * relative
            };
            self.evidence[k].observe(x, 0., slope)?;
        }
        Ok(())
    }

    fn apply(&mut self, lane: &mut IterativeExecution) -> Result<()> {
        for (id, evidence) in EDGES.into_iter().zip(std::mem::take(&mut self.evidence)) {
            assert_eq!(evidence.samples(), 2 * BATCH);
            let edge = lane.network_mut().synapse_mut(id).unwrap();
            edge.set_weight(
                self.rule
                    .updated(Polarity::Excitatory, evidence, edge.weight()),
            )?;
        }
        lane.refresh_edges()?;
        Ok(())
    }
}

fn stimulate(lane: &mut IterativeExecution, input: [f32; 2]) -> Result<[f32; 2]> {
    lane.tick_inference(&[(RECEPTORS[0], input[0]), (RECEPTORS[1], input[1])])?;
    Ok(RECEPTORS.map(|id| read(lane, id)))
}

#[derive(Clone, Copy)]
struct Event {
    active: [f32; 2],
    released: [f32; 2],
    source: [f32; N],
    response: f32,
}

fn observe(
    lane: &mut IterativeExecution,
    input: [f32; 2],
    adjust: Option<&mut Adjustment>,
) -> Result<Event> {
    let raw = stimulate(lane, input)?;
    propagate(lane, raw, adjust, [true; 2])
}

fn propagate(
    lane: &mut IterativeExecution,
    raw: [f32; 2],
    adjust: Option<&mut Adjustment>,
    learn: [bool; 2],
) -> Result<Event> {
    let active = raw.map(|v| f32::from(v > 0.));
    lane.tick_inference(&[])?;
    let released = RECEIVERS.map(|id| Drive::Soft.signal(read(lane, id)));
    if let Some(adjust) = adjust {
        adjust.sample(
            lane,
            std::array::from_fn(|i| {
                if learn[i] {
                    Drive::Soft.signal(raw[i])
                } else {
                    0.
                }
            }),
        )?;
    }
    lane.tick_inference(&[])?;
    let source = std::array::from_fn(|i| Drive::Soft.signal(read(lane, cell(i))));
    lane.tick_inference(&[])?;
    Ok(Event {
        active,
        released,
        source,
        response: read(lane, OUT),
    })
}

struct Run {
    graph: Learned,
    start: [f32; 2],
    accepted: usize,
}

fn train(stream: Stream, s: &[Source; N], mode: Mode) -> Result<Run> {
    train_at(stream, s, mode, scales(stream.seed))
}

fn train_at(stream: Stream, s: &[Source; N], mode: Mode, d: [f32; 2]) -> Result<Run> {
    let stimulus = |bits: [f32; 2]| [d[0] * bits[0], d[1] * bits[1]];
    let mut pairs = stream.pairs(PAIR_COUNT).enumerate();
    let mut adjust = Adjustment::new()?;
    let mut history: LocalResponse<2> = LocalResponse::default();
    let mut start = None;
    let mut accepted = 0;
    let lane = build_trial(s, mode.initial(d))?;
    let graph = grow_until_end(lane, s, 0.1, None, 2 * WINDOW, |lane, _| {
        let mut next = LocalResponse::default();
        let mut evidence = [PairingEvidence::default(); N];
        for (i, (a, b)) in pairs.by_ref() {
            let local = mode.adapts(i);
            let first = observe(lane, stimulus(a), local.then_some(&mut adjust))?;
            let second = observe(lane, stimulus(b), local.then_some(&mut adjust))?;
            if local && (i + 1) % BATCH == 0 {
                adjust.apply(lane)?;
            }
            if i + 1 == START {
                if mode == Mode::Swapped {
                    let [x, y] = weights(lane);
                    for (id, w) in EDGES.into_iter().zip([y, x]) {
                        lane.network_mut()
                            .synapse_mut(id)
                            .unwrap()
                            .set_weight(Weight::new(w)?)?;
                    }
                    lane.refresh_edges()?;
                }
                start = Some(weights(lane));
            }
            if (i < START && mode != Mode::Together)
                || !Selection::Both.accept(first.active, second.active, i)
            {
                continue;
            }
            accepted += 1;
            for ev in [first, second] {
                let estimate = history.estimate(&ev.active, 8., 0.01)?;
                for (e, x) in evidence.iter_mut().zip(ev.source) {
                    e.observe(x, estimate, 0.5)?;
                }
                next.observe(&ev.active, ev.response)?;
            }
            if next.samples() == 2 * WINDOW {
                history = next;
                return Ok(Some(evidence));
            }
        }
        Ok(None)
    })?;
    assert!(pairs.next().is_none());
    Ok(Run {
        graph,
        start: start.ok_or("incomplete first phase")?,
        accepted,
    })
}

fn probe(graph: &mut Learned, d: [f32; 2]) -> Result<Scores> {
    measure_grid(70, 130, 2, |a, b| {
        let lane = &mut graph.lane;
        stimulate(lane, [d[0] * a, d[1] * b])?;
        for _ in 0..3 {
            lane.tick_inference(&[])?;
        }
        Ok(read(lane, OUT))
    })
}

pub(crate) fn study() -> Result<()> {
    println!("p4\tq4\td1\td2\tfirst1\tfirst2\tw1\tw2\taccepted\t{HEADER}");
    for seed in 15631..=15670 {
        let s = sources(seed);
        let d = scales(seed);
        for (p, q) in [(1, 1), (2, 2), (3, 3), (1, 3)] {
            let stream = Stream { seed, p, q };
            for mode in [
                Mode::Delayed,
                Mode::Together,
                Mode::Fixed,
                Mode::Nominal,
                Mode::Calibrated,
                Mode::Swapped,
            ] {
                let Run {
                    mut graph,
                    start,
                    accepted,
                } = train(stream, &s, mode)?;
                let trial = Trial {
                    seed,
                    rate: 0.1,
                    cycles: accepted / WINDOW,
                };
                let log = |g: &mut Learned, name: &str| -> Result<Scores> {
                    let [a, b] = weights(&g.lane);
                    let stats = probe(g, d)?;
                    print!(
                        "{p}\t{q}\t{}\t{}\t{}\t{}\t{a}\t{b}\t{accepted}\t",
                        d[0], d[1], start[0], start[1]
                    );
                    trial.print(g, name, &s, &stats);
                    Ok(stats)
                };
                log(&mut graph, mode.name())?;
                if matches!(mode, Mode::Delayed | Mode::Together) {
                    let full = graph.lane.network().clone();
                    for (polarity, which) in
                        [(Polarity::Excitatory, "e"), (Polarity::Inhibitory, "i")]
                    {
                        graph.block(&full, polarity)?;
                        log(&mut graph, &format!("{}-{which}", mode.name()))?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn slope_changes_direction_without_a_reference_stimulus() -> Result<()> {
    let s = sources(111);
    let mut lane = build_trial(&s, [1., 12.])?;
    let mut adjust = Adjustment::new()?;
    for _ in 0..2 * BATCH {
        observe(&mut lane, [1., 1.], Some(&mut adjust))?;
    }
    adjust.apply(&mut lane)?;
    let [a, b] = weights(&lane);
    assert!(a > 1. && b < 12.);
    for _ in 0..2 * BATCH {
        observe(&mut lane, [0., 0.], Some(&mut adjust))?;
    }
    adjust.apply(&mut lane)?;
    assert_eq!(weights(&lane), [a, b]);
    Ok(())
}
