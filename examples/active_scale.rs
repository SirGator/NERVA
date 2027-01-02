//! E-32: adaptive single-port probes in a connected native spiking network.
use std::{error::Error, time::Instant};

use nerva::{
    config::{NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::NoPlasticity,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use serde_json::{Value, json};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Runtime = Simulation<NoPlasticity>;

const ALL_DELAYS: u8 = 0b111;
const SLOTS: u64 = 3;
const SPACING_US: u64 = 128;
const TAU_US: f32 = 1.0;
const THRESHOLD: f32 = 1.0;
const STRONG_EDGE: f32 = 1.0;
const WEAK_EDGE: f32 = 0.25;
const WEAK_RING: f32 = 0.25;
const STRONG_RING: f32 = 1.0;
const SIZES: [(usize, usize); 9] = [
    (4, 2),
    (16, 4),
    (64, 8),
    (256, 16),
    (1024, 32),
    (4096, 64),
    (16384, 128),
    (65536, 256),
    (262144, 512),
];
const SEEDS: [u64; 3] = [17, 37, 91];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Path {
    port: usize,
    delay: u8,
}

struct Draw(u64);

impl Draw {
    fn index(&mut self, bound: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut value = self.0;
        value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((value ^ (value >> 31)) % bound as u64) as usize
    }
}

struct Fixture {
    base: Runtime,
    ports_by_sensor: Vec<Vec<usize>>,
    truth: Vec<Option<Path>>,
    port_count: usize,
    build_ms: f64,
}

fn elapsed_ms(start: Instant) -> f64 {
    start.elapsed().as_secs_f64() * 1000.0
}

fn build(sensor_count: usize, port_count: usize, seed: u64, ring_weight: f32) -> Result<Fixture> {
    let start = Instant::now();
    let mut rng = Draw(seed);
    let mut network = Network::new();
    let config = NeuronConfig {
        resting_potential: 0.0,
        reset_potential: 0.0,
        threshold: THRESHOLD,
        membrane_tau_us: TAU_US,
        refractory_period_us: 0,
        ..NeuronConfig::default()
    };
    for id in 0..sensor_count + port_count {
        network.add_neuron(Neuron::new(
            NeuronId(id as u64),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            config,
            SimTime::ZERO,
        )?)?;
    }
    let mut contact_id = 0;
    let mut add_edge = |source, target, delay, magnitude| -> Result<()> {
        network.add_synapse(Synapse::new(
            SynapseId(contact_id),
            NeuronId(source),
            NeuronId(target),
            Weight::new(magnitude)?,
            delay,
            false,
        )?)?;
        contact_id += 1;
        Ok(())
    };
    let mut ports_by_sensor = Vec::with_capacity(sensor_count);
    let mut truth = Vec::with_capacity(sensor_count);
    for sensor in 0..sensor_count {
        let count = 2 + rng.index(port_count.min(4) - 1);
        let mut available: Vec<_> = (0..port_count).collect();
        for index in 0..count {
            let swap = index + rng.index(port_count - index);
            available.swap(index, swap);
        }
        let ports = &available[..count];
        let strong = rng.index(count + 1);
        let mut path = None;
        let target = (port_count + sensor) as u64;
        for (index, &port) in ports.iter().enumerate() {
            let delay = 1 + rng.index(SLOTS as usize);
            let magnitude = if index == strong {
                path = Some(Path {
                    port,
                    delay: delay as u8,
                });
                STRONG_EDGE
            } else {
                WEAK_EDGE
            };
            add_edge(port as u64, target, delay as u64, magnitude)?;
        }
        let successor = (port_count + (sensor + 1) % sensor_count) as u64;
        add_edge(target, successor, 1, ring_weight)?;
        ports_by_sensor.push(ports.to_vec());
        truth.push(path);
    }
    // The sensor ring makes all sensors reachable from each connected port.
    assert!((0..port_count).all(|port| {
        !network
            .outgoing_synapse_ids(NeuronId(port as u64))
            .is_empty()
    }));
    let mut base = Simulation::new(network, NoPlasticity, RuntimeConfig::default(), 1.0)?;
    base.freeze_learning();
    Ok(Fixture {
        base,
        ports_by_sensor,
        truth,
        port_count,
        build_ms: elapsed_ms(start),
    })
}

#[derive(Clone)]
struct CandidatePaths {
    no_path: bool,
    paths: Vec<(usize, u8)>,
}

impl CandidatePaths {
    fn new(ports: &[usize]) -> Self {
        Self {
            no_path: true,
            paths: ports.iter().map(|&port| (port, ALL_DELAYS)).collect(),
        }
    }

    fn count(&self) -> u64 {
        u64::from(self.no_path)
            + self
                .paths
                .iter()
                .map(|&(_, mask)| u64::from(mask.count_ones()))
                .sum::<u64>()
    }

    fn contains(&self, path: Option<Path>) -> bool {
        match path {
            None => self.no_path,
            Some(Path { port, delay }) => self
                .paths
                .iter()
                .any(|&(candidate, mask)| candidate == port && mask & (1 << (delay - 1)) != 0),
        }
    }

    fn observe(&mut self, port: usize, bits: u8) {
        if bits == 0 {
            for (candidate, mask) in &mut self.paths {
                if *candidate == port {
                    *mask = 0;
                }
            }
        } else {
            self.no_path = false;
            for (candidate, mask) in &mut self.paths {
                if *candidate == port && bits.count_ones() == 1 {
                    *mask &= bits;
                } else {
                    *mask = 0;
                }
            }
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Policy {
    PairGain,
    VisibleDrive,
    Fixed,
}

impl Policy {
    fn label(self) -> &'static str {
        match self {
            Self::PairGain => "pair_gain",
            Self::VisibleDrive => "visible_drive",
            Self::Fixed => "fixed",
        }
    }

    fn choose(self, sensors: &[CandidatePaths], tested: &[bool]) -> Option<usize> {
        if matches!(self, Self::Fixed) {
            return tested.iter().position(|&used| !used);
        }
        let mut scores = vec![0_u64; tested.len()];
        for sensor in sensors {
            let remaining = sensor.count();
            if remaining <= 1 {
                continue;
            }
            for &(port, mask) in &sensor.paths {
                let visible = u64::from(mask.count_ones());
                scores[port] += match self {
                    Self::PairGain => pair_gain(remaining, visible),
                    Self::VisibleDrive => visible,
                    Self::Fixed => unreachable!(),
                };
            }
        }
        scores
            .iter()
            .enumerate()
            .filter(|&(port, _)| !tested[port])
            .max_by_key(|&(port, score)| (*score, std::cmp::Reverse(port)))
            .map(|(port, _)| port)
    }
}

/// Each distinct visible delay has a unique positive answer. All other
/// candidates share the all-zero answer.
fn pair_gain(remaining: u64, visible: u64) -> u64 {
    visible * (2 * remaining - visible - 1) / 2
}

struct Observation {
    bits: Vec<u8>,
    processed: usize,
    spikes: usize,
    tail_spikes: usize,
    pending: usize,
}

fn probe(
    runtime: &mut Runtime,
    port: usize,
    port_count: usize,
    sensor_count: usize,
    start: u64,
    bounded: bool,
) -> Result<Observation> {
    runtime.schedule_external_input(SimTime(start), NeuronId(port as u64), 1.0)?;
    let end = start + SLOTS + u64::from(!bounded);
    let report = runtime.run_until(SimTime(end))?;
    let pending = runtime.pending_event_count();
    let mut bits = vec![0; sensor_count];
    let mut impulses = 0;
    let mut tail_spikes = 0;
    for event in runtime.drain_event_log().into_events() {
        let ObservationEvent::SpikeEmitted(spike) = event else {
            continue;
        };
        let id = spike.neuron_id.0 as usize;
        if id < port_count {
            assert_eq!(id, port);
            assert_eq!(spike.time.0, start);
            impulses += 1;
            continue;
        }
        let delay = spike.time.0 - start;
        if (1..=SLOTS).contains(&delay) {
            bits[id - port_count] |= 1 << (delay - 1);
        } else {
            tail_spikes += 1;
        }
    }
    assert_eq!(impulses, 1, "each probe must emit exactly one port spike");
    if !bounded {
        assert_eq!(pending, 0, "events survived the isolated weak-ring window");
        assert_eq!(tail_spikes, 0, "spike outside the measured response");
    }
    Ok(Observation {
        bits,
        processed: report.events_processed,
        spikes: report.spikes_emitted,
        tail_spikes,
        pending,
    })
}

#[derive(Debug, Default, PartialEq, Eq)]
struct Accuracy {
    correct: usize,
    wrong: usize,
    open: usize,
    conflict: usize,
    truth_excluded: usize,
}

impl Accuracy {
    fn measure(sensors: &[CandidatePaths], truth: &[Option<Path>]) -> Self {
        let mut accuracy = Self::default();
        for (sensor, &actual) in sensors.iter().zip(truth) {
            let retained = sensor.contains(actual);
            accuracy.truth_excluded += usize::from(!retained);
            match sensor.count() {
                0 => accuracy.conflict += 1,
                1 if retained => accuracy.correct += 1,
                1 => accuracy.wrong += 1,
                _ => accuracy.open += 1,
            }
        }
        accuracy
    }

    fn json(&self) -> Value {
        json!({
            "correct": self.correct,
            "wrong": self.wrong,
            "open": self.open,
            "conflict": self.conflict,
            "truth_excluded": self.truth_excluded,
        })
    }
}

struct Run {
    half: Accuracy,
    full: Accuracy,
    first_all_unique: Option<usize>,
    mean_probe_to_final_correct: Option<f64>,
    latest_probe_to_final_correct: Option<usize>,
    half_events: usize,
    full_events: usize,
    full_spikes: usize,
    out_of_window_spikes: usize,
    pending_events_at_boundary: usize,
    multi_slot_responses: usize,
    milliseconds: f64,
}

impl Run {
    fn json(&self) -> Value {
        json!({
            "half": self.half.json(),
            "full": self.full.json(),
            "first_all_unique": self.first_all_unique,
            "mean_probe_to_final_correct": self.mean_probe_to_final_correct,
            "latest_probe_to_final_correct": self.latest_probe_to_final_correct,
            "half_events": self.half_events,
            "full_events": self.full_events,
            "full_spikes": self.full_spikes,
            "out_of_window_spikes": self.out_of_window_spikes,
            "pending_events_at_boundary": self.pending_events_at_boundary,
            "multi_slot_responses": self.multi_slot_responses,
            "milliseconds": self.milliseconds,
        })
    }
}

fn run(fixture: &Fixture, policy: Policy, bounded: bool) -> Result<Run> {
    let start = Instant::now();
    let mut runtime = fixture.base.diagnostic_fork()?;
    let mut sensors: Vec<_> = fixture
        .ports_by_sensor
        .iter()
        .map(|ports| CandidatePaths::new(ports))
        .collect();
    let mut tested = vec![false; fixture.port_count];
    let mut unique_at = vec![None; sensors.len()];
    let mut first_all_unique = None;
    let mut half = Accuracy::default();
    let mut half_events = 0;
    let mut full_events = 0;
    let mut full_spikes = 0;
    let mut out_of_window_spikes = 0;
    let mut pending_events_at_boundary = 0;
    let mut multi_slot_responses = 0;
    for probe_index in 1..=fixture.port_count {
        let port = policy.choose(&sensors, &tested).expect("an untested port");
        tested[port] = true;
        let observation = if bounded {
            let mut fresh = fixture.base.diagnostic_fork()?;
            probe(&mut fresh, port, fixture.port_count, sensors.len(), 1, true)?
        } else {
            let at = 1 + (probe_index as u64 - 1) * SPACING_US;
            probe(
                &mut runtime,
                port,
                fixture.port_count,
                sensors.len(),
                at,
                false,
            )?
        };
        full_events += observation.processed;
        full_spikes += observation.spikes;
        out_of_window_spikes += observation.tail_spikes;
        pending_events_at_boundary += observation.pending;
        for ((sensor, first), bits) in sensors.iter_mut().zip(&mut unique_at).zip(observation.bits)
        {
            multi_slot_responses += usize::from(bits.count_ones() > 1);
            sensor.observe(port, bits);
            if sensor.count() == 1 {
                first.get_or_insert(probe_index);
            }
        }
        if first_all_unique.is_none() && sensors.iter().all(|sensor| sensor.count() == 1) {
            first_all_unique = Some(probe_index);
        }
        if probe_index == fixture.port_count / 2 {
            half = Accuracy::measure(&sensors, &fixture.truth);
            half_events = full_events;
        }
    }
    let full = Accuracy::measure(&sensors, &fixture.truth);
    let final_correct: Vec<_> = sensors
        .iter()
        .zip(&fixture.truth)
        .zip(unique_at)
        .filter_map(|((sensor, &actual), first)| {
            if sensor.count() == 1 && sensor.contains(actual) {
                Some(first.expect("correct singleton was measured"))
            } else {
                None
            }
        })
        .collect();
    Ok(Run {
        half,
        full,
        first_all_unique,
        mean_probe_to_final_correct: if final_correct.is_empty() {
            None
        } else {
            Some(final_correct.iter().sum::<usize>() as f64 / final_correct.len() as f64)
        },
        latest_probe_to_final_correct: final_correct.into_iter().max(),
        half_events,
        full_events,
        full_spikes,
        out_of_window_spikes,
        pending_events_at_boundary,
        multi_slot_responses,
        milliseconds: elapsed_ms(start),
    })
}

fn weak_runs(sensor_count: usize, port_count: usize, seed: u64) -> Result<Value> {
    let fixture = build(sensor_count, port_count, seed, WEAK_RING)?;
    let mut policies = serde_json::Map::new();
    for policy in [Policy::PairGain, Policy::VisibleDrive, Policy::Fixed] {
        let run = run(&fixture, policy, false)?;
        assert_eq!(
            run.full,
            Accuracy {
                correct: sensor_count,
                ..Accuracy::default()
            },
            "size {sensor_count}, seed {seed}, policy {policy:?}"
        );
        assert_eq!(run.half.truth_excluded, 0);
        policies.insert(policy.label().into(), run.json());
    }
    eprintln!("checked {sensor_count} sensors / {port_count} ports / seed {seed}");
    Ok(json!({
        "sensors": sensor_count,
        "ports": port_count,
        "seed": seed,
        "neurons": fixture.base.network().neuron_count(),
        "synapses": fixture.base.network().synapse_count(),
        "strong_paths": fixture.truth.iter().filter(|path| path.is_some()).count(),
        "half_budget": port_count / 2,
        "full_budget": port_count,
        "build_ms": fixture.build_ms,
        "policies": policies,
    }))
}

fn strong_control() -> Result<Value> {
    let fixture = build(64, 8, 17, STRONG_RING)?;
    let run = run(&fixture, Policy::PairGain, true)?;
    assert!(run.full.truth_excluded > 0);
    assert!(run.pending_events_at_boundary > 0);
    Ok(json!({
        "sensors": 64,
        "ports": 8,
        "seed": 17,
        "neurons": fixture.base.network().neuron_count(),
        "synapses": fixture.base.network().synapse_count(),
        "half_budget": 4,
        "full_budget": 8,
        "fresh_per_probe": true,
        "observation_slots": SLOTS,
        "ring_weight": STRONG_RING,
        "pair_gain": run.json(),
    }))
}

fn main() -> Result<()> {
    let start = Instant::now();
    let mut runs = Vec::new();
    for (sensors, ports) in SIZES {
        for seed in SEEDS {
            runs.push(weak_runs(sensors, ports, seed)?);
        }
    }
    let strong = strong_control()?;
    println!(
        "{}",
        serde_json::to_string_pretty(&json!({
            "configuration": {
                "threshold": THRESHOLD,
                "strong_edge": STRONG_EDGE,
                "weak_edge": WEAK_EDGE,
                "ring_weight": WEAK_RING,
                "ring_delay_us": 1,
                "membrane_tau_us": TAU_US,
                "probe_spacing_us": SPACING_US,
                "response_delays_us": [1, 2, 3],
                "quiet_tail_us": 1,
                "positions": "coincident, no distance attenuation",
                "backend": "NERVA CPU, NoPlasticity",
            },
            "weak_ring": runs,
            "strong_ring_control": strong,
            "total_ms": elapsed_ms(start),
        }))?
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pair_formula_matches_unordered_pairs() {
        let all: Vec<_> = std::iter::once(None)
            .chain((0..2).flat_map(|port| (1..=3).map(move |delay| Some(Path { port, delay }))))
            .collect();
        for subset in 1_u16..1 << all.len() {
            let candidates: Vec<_> = all
                .iter()
                .enumerate()
                .filter_map(|(index, path)| (subset & (1 << index) != 0).then_some(*path))
                .collect();
            for port in 0..2 {
                let response = |path: Option<Path>| path.filter(|path| path.port == port);
                let mut exact = 0;
                for (index, &first) in candidates.iter().enumerate() {
                    for &second in &candidates[index + 1..] {
                        exact += u64::from(response(first) != response(second));
                    }
                }
                let visible = candidates
                    .iter()
                    .filter(|&&path| response(path).is_some())
                    .count() as u64;
                assert_eq!(pair_gain(candidates.len() as u64, visible), exact);
            }
        }
    }

    #[test]
    fn learner_uses_zero_and_singleton_and_rejects_multiple_slots() {
        let mut sensor = CandidatePaths::new(&[2, 7]);
        assert_eq!(sensor.count(), 7);
        sensor.observe(2, 0);
        assert!(sensor.contains(None));
        assert_eq!(sensor.count(), 4);
        sensor.observe(7, 0b100);
        assert!(sensor.contains(Some(Path { port: 7, delay: 3 })));
        assert_eq!(sensor.count(), 1);
        sensor.observe(7, 0b011);
        assert_eq!(sensor.count(), 0);
    }

    #[test]
    fn weak_ring_preserves_truth_and_strong_ring_breaks_isolation() -> Result<()> {
        weak_runs(64, 8, 17)?;
        strong_control()?;
        Ok(())
    }
}
