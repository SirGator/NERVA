//! Can a response cell acquire both excitatory and inhibitory afferents?
//! No intermediate cell gets a task-specific role. All measurements use
//! ordinary iterative graph steps, including the later pairing stimulus.
#[path = "local_circuit/learning.rs"]
mod learning;
use nerva::{
    config::NeuronConfig,
    core::{
        Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId,
        continuous::{Activation, ContinuousParams},
    },
    development::{ActivityFormation, ActivityFormationConfig, FormationSelection},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{IterativeConfig, IterativeExecution, RoutingConfig},
};
use std::collections::BTreeMap;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const A: NeuronId = NeuronId(1);
const B: NeuronId = NeuronId(2);
const OUT: NeuronId = NeuronId(3);
const N: usize = 64;
const STIMULI: [(f32, f32); 4] = [(0., 0.), (1., 0.), (0., 1.), (1., 1.)];
const CUE: [f32; 4] = [0., 1., 1., 0.];

fn cell(i: usize) -> NeuronId {
    NeuronId(4 + i as u64)
}

// SplitMix64 for repeatable graph construction outside the learner.
struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut v = self.0;
        v = (v ^ (v >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        v = (v ^ (v >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        v ^ (v >> 31)
    }
    fn unit(&mut self) -> f32 {
        (self.next() >> 40) as f32 / 16777216.
    }
    fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, (self.next() % (i as u64 + 1)) as usize);
        }
    }
}

struct Source {
    p: Polarity,
    a: f32,
    b: f32,
    threshold: f32,
}

fn sources(seed: u64) -> [Source; N] {
    let mut rng = Rng(seed);
    let mut p = [Polarity::Excitatory; N];
    p[N / 2..].fill(Polarity::Inhibitory);
    rng.shuffle(&mut p);
    p.map(|p| Source {
        p,
        a: 0.6 + 0.8 * rng.unit(),
        b: 0.6 + 0.8 * rng.unit(),
        threshold: 2. * rng.unit(),
    })
}

fn neuron(id: NeuronId, p: Polarity) -> Result<Neuron> {
    Ok(Neuron::new(
        id,
        Position3D::ORIGIN,
        p,
        None,
        NeuronConfig::default(),
        SimTime::ZERO,
    )?)
}

fn build(s: &[Source; N]) -> Result<IterativeExecution> {
    build_with(s, RoutingConfig::default(), 1.)
}

fn build_with(
    s: &[Source; N],
    routing: RoutingConfig,
    nominal_release: f32,
) -> Result<IterativeExecution> {
    let mut net = Network::new();
    for id in [A, B, OUT] {
        net.add_neuron(neuron(id, Polarity::Excitatory)?)?;
    }
    let mut offsets = BTreeMap::new();
    for (i, c) in s.iter().enumerate() {
        let id = cell(i);
        net.add_neuron(neuron(id, c.p)?)?;
        offsets.insert(id, -c.threshold);
        for (k, (input, w)) in [(A, c.a), (B, c.b)].into_iter().enumerate() {
            net.add_synapse(Synapse::new(
                SynapseId((2 * i + k + 1) as u64),
                input,
                id,
                Weight::new(w / nominal_release)?,
                1,
                false,
            )?)?;
        }
    }
    let mut lane = IterativeExecution::new_continuous(
        net,
        IterativeConfig {
            routing,
            persistent_state: true,
            ..Default::default()
        },
        ContinuousParams {
            activation: Activation::Relu,
            ..Default::default()
        },
    )?;
    lane.set_continuous_bias_offsets(offsets)?;
    Ok(lane)
}

fn read(lane: &IterativeExecution, id: NeuronId) -> f32 {
    lane.outputs()[lane.edges().row_of(id).unwrap()]
}

fn present(lane: &mut IterativeExecution, a: f32, b: f32) -> Result<()> {
    lane.tick_inference(&[(A, a), (B, b)])?;
    lane.tick_inference(&[])?;
    Ok(())
}

fn first_window(seed: u64) -> Result<()> {
    let s = sources(seed);
    let mut lane = build(&s)?;
    let config = ActivityFormationConfig {
        radius: 1.,
        candidates_per_target: N,
        min_samples: 4,
        min_covariance: 1e-6,
        max_new_synapses: 1,
        initial_weight: Weight::new(0.1)?,
        delay_us: 1,
    };
    let mut formation =
        ActivityFormation::from_candidates(&lane, (0..N).map(|i| (cell(i), OUT)), config)?;
    for ((a, b), cue) in STIMULI.into_iter().zip(CUE) {
        present(&mut lane, a, b)?;
        lane.tick_inference(&[(OUT, cue)])?;
        assert_eq!(read(&lane, OUT), cue);
        formation.observe(&lane)?;
    }
    let mut min = f64::INFINITY;
    let mut max = f64::NEG_INFINITY;
    let mut worst = 0f64;
    assert_eq!(formation.evidence().count(), N);
    for e in formation.evidence() {
        let c = &s[(e.source.get() - 4) as usize];
        let f = |x: f64| (x - f64::from(c.threshold)).max(0.);
        let (a, b) = (f64::from(c.a), f64::from(c.b));
        let expected = (f(a) + f(b) - f(0.) - f(a + b)) / 8.;
        let cov = e.covariance().unwrap();
        assert_eq!((e.target, e.samples, e.passes_threshold), (OUT, 4, false));
        min = min.min(cov);
        max = max.max(cov);
        worst = worst.max((cov - expected).abs());
    }
    assert!(worst < 1e-6);
    use FormationSelection::*;
    let count = |rule| -> Result<usize> {
        Ok(formation
            .clone()
            .with_selection(rule)
            .plan(&lane, SynapseId(128), 1)?
            .synapses
            .len())
    };
    let counts = [
        count(Covariance)?,
        count(Correlation)?,
        count(WeightedCovariance)?,
        count(Random { seed })?,
    ];
    assert_eq!(counts, [0, 0, 0, 1]);
    let [cov, corr, weighted, random] = counts;
    println!("{seed}\t{N}\t{min:.12}\t{max:.12}\t{worst:.12}\t{cov}\t{corr}\t{weighted}\t{random}");
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [cmd, arm] if cmd == "grouping" => {
            learning::change::sensitivity::background::timing::grouping(arm)?
        }
        [cmd, arm] if cmd == "practice" => {
            learning::change::sensitivity::background::eligibility::practice_after_growth(arm)?
        }
        [cmd, rest @ ..] if cmd == "consolidation" => {
            learning::change::sensitivity::background::consolidation::study(rest)?
        }
        [cmd, rest @ ..] if cmd == "statistics" => {
            learning::change::sensitivity::background::timing::statistics(rest)?
        }
        [cmd] if cmd == "recruitment" => {
            learning::change::sensitivity::background::timing::recruitment()?
        }
        [cmd, rest @ ..] if cmd == "timing" => {
            learning::change::sensitivity::background::timing::study(rest)?
        }
        [cmd, rest @ ..] if cmd == "lags" => {
            learning::change::sensitivity::background::eligibility::lags(rest)?
        }
        [cmd, rest @ ..] if cmd == "eligibility" => {
            learning::change::sensitivity::background::eligibility::study(rest)?
        }
        [cmd, rest @ ..] if cmd == "frequency" => {
            learning::change::sensitivity::background::frequency(rest)?
        }
        [cmd] if cmd == "scarcity" => learning::change::sensitivity::background::scarcity()?,
        [cmd] if cmd == "background" => learning::change::sensitivity::background::study()?,
        [cmd] if cmd == "recovery" => learning::change::sensitivity::recovery::study()?,
        [cmd] if cmd == "sensitivity" => learning::change::sensitivity::study()?,
        [cmd] if cmd == "amplitude" => learning::change::amplitude::study()?,
        [cmd] if cmd == "symmetric" => learning::change::symmetric()?,
        [cmd] if cmd == "windows" => learning::change::windows()?,
        [cmd] if cmd == "change" => learning::change::study()?,
        [cmd] if cmd == "regulation" => learning::regulation::compare()?,
        [cmd] if cmd == "covariance" => {
            println!(
                "seed\tsources\tmin_cov\tmax_cov\tmax_error\tcovariance\tcorrelation\tweighted\trandom"
            );
            for seed in 15301..=15310 {
                first_window(seed)?;
            }
        }
        [cmd] if cmd == "development" => learning::development()?,
        [cmd] if cmd == "confirmation" => learning::confirmation()?,
        [cmd] if cmd == "receptors" || cmd == "neighbors" => learning::regulation::search(cmd)?,
        _ => {
            return Err(
                "usage: local_circuit covariance|development|confirmation|receptors|neighbors|regulation|change|windows|symmetric|amplitude|sensitivity|recovery|background|scarcity|frequency [SELECTED]|eligibility [SELECTED]|lags [SELECTED]|timing [SELECTED]|recruitment|statistics [replay|storage]|consolidation [DIVISOR]|practice 4|8|16|repeat|grouping short|long|small|wide|middle"
                    .into(),
            );
        }
    }
    Ok(())
}

#[test]
fn positive_evidence_blocks_the_first_contact() -> Result<()> {
    first_window(3)
}
