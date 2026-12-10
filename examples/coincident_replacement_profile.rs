//! CPU scaling of concurrent closed-window replacement in independent local pools.

use std::{env, error::Error, num::NonZeroUsize, time::Instant};

use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, NeuronRole, Polarity, SimTime, Synapse, SynapseId},
    development::{CoincidentDevelopmentConfig, CoincidentGrowthPool, FormationConfig},
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, RecruitmentMatch, RecruitmentPool, Simulation},
};

const CELLS: u64 = 17;
const RELAY_DELAY: u64 = 3_650;
const AFFERENT_DELAY: u64 = 50;
const WINDOW: u64 = 200;
const FRAME: u64 = 20_000;
const PREFIX_AT: u64 = 1_500;
const PAYLOAD_SPACING: u64 = 37;
const SWEEPS: usize = 6;
const PARTS: [[usize; 2]; 5] = [[0, 1], [1, 2], [1, 2], [0, 3], [0, 4]];

type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d049bb133111eb);
    value ^ (value >> 31)
}

fn order<const N: usize>(start: u64, mut seed: u64) -> [NeuronId; N] {
    let mut ids = std::array::from_fn(|index| NeuronId(start + index as u64));
    for index in (1..N).rev() {
        seed = mix(seed.wrapping_add(0x9e3779b97f4a7c15));
        ids.swap(index, (seed % (index as u64 + 1)) as usize);
    }
    ids
}

#[derive(Clone, Copy)]
struct Domain {
    start: u64,
    payloads: [NeuronId; 5],
    prefixes: [NeuronId; 2],
    relays: [NeuronId; 2],
}

impl Domain {
    fn spike_sources(self, cue: Cue) -> (NeuronId, Vec<NeuronId>) {
        match cue {
            Cue::Atom(index) => (
                self.prefixes[usize::from(index >= 2)],
                PARTS[index].map(|part| self.payloads[part]).to_vec(),
            ),
            Cue::Joint(index) => {
                let payload = if index == 0 {
                    vec![0, 1, 2]
                } else {
                    vec![0, 1, 2, index + 2]
                };
                (
                    self.prefixes[usize::from(index != 0)],
                    payload
                        .into_iter()
                        .map(|part| self.payloads[part])
                        .collect(),
                )
            }
        }
    }
}

fn tissue(domains: u64, seed: u64) -> Result<(Simulation<PairStdp>, Vec<Domain>)> {
    let mut network = Network::new();
    let mut sites = Vec::new();
    let mut growth = Vec::new();
    for index in 0..domains {
        let start = index * CELLS;
        let rank = mix(seed ^ index);
        let domain = Domain {
            start,
            payloads: order(start, rank),
            prefixes: order(start + 5, mix(rank)),
            relays: std::array::from_fn(|offset| NeuronId(start + 7 + offset as u64)),
        };
        let hidden = order::<4>(start + 9, mix(rank ^ 0x4ca3)).to_vec();
        let motors = order::<4>(start + 13, mix(rank ^ 0x6ab7)).to_vec();
        for local in 0..CELLS {
            let role = if local < 7 {
                NeuronRole::Sensory
            } else if local < 13 {
                NeuronRole::Processing
            } else {
                NeuronRole::Motor
            };
            let mut neuron = Neuron::new(
                NeuronId(start + local),
                Position3D::ORIGIN,
                Polarity::Excitatory,
                Some(role),
                NeuronConfig {
                    resting_potential: 0.0,
                    reset_potential: 0.0,
                    threshold: 1.0,
                    membrane_tau_us: 20_000.0,
                    refractory_period_us: 1_000,
                    ..NeuronConfig::default()
                },
                SimTime::ZERO,
            )?;
            if local >= 9 {
                neuron.set_structural_drive_clamped(1.0, 0.0, 2.0)?;
            }
            network.add_neuron(neuron)?;
        }
        for (prefix, relay) in domain.prefixes.into_iter().zip(domain.relays) {
            network.add_synapse(Synapse::new(
                SynapseId((1 << 48) + prefix.0),
                prefix,
                relay,
                Weight::new(1.1)?,
                RELAY_DELAY,
                false,
            )?)?;
        }
        growth.push(CoincidentGrowthPool {
            recruitment: RecruitmentPool {
                members: hidden.clone(),
                minimum_sources: 3,
                match_rule: RecruitmentMatch::ContinualPoolCover,
            },
            sources: domain.payloads.into_iter().chain(domain.relays).collect(),
            max_incoming: 3,
        });
        growth.push(CoincidentGrowthPool {
            recruitment: RecruitmentPool {
                members: motors,
                minimum_sources: 1,
                match_rule: RecruitmentMatch::ContinualPoolCover,
            },
            sources: hidden,
            max_incoming: 1,
        });
        sites.push(domain);
    }
    let pools = growth.iter().map(|pool| pool.recruitment.clone()).collect();
    let rule = PairStdp::try_from_config(&LearningConfig {
        a_plus: 1.0,
        a_minus: 0.0,
        stdp_window_us: 800,
        min_weight: 0.0,
        max_weight: 2.0,
        ..Default::default()
    })?;
    let mut simulation = Simulation::new(network, rule, RuntimeConfig::default(), 1.0)?
        .with_recruitment_window(pools, WINDOW)?
        .with_coincident_development(CoincidentDevelopmentConfig {
            pools: growth,
            formation: FormationConfig {
                initial_weight: Weight::ZERO,
                delay_us: AFFERENT_DELAY,
                growth_threshold: 0.02,
                drive_consumption: 0.025,
                ..Default::default()
            },
            source_age_us: WINDOW,
            coincidence_window_us: WINDOW,
            pruning: None,
        })?
        .with_coincident_pool_replacement(NonZeroUsize::new(3).unwrap())?;
    simulation.set_development_auditing(true);
    Ok((simulation, sites))
}

#[derive(Clone, Copy)]
enum Cue {
    Atom(usize),
    Joint(usize),
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
struct Response {
    hidden: u8,
    motor: u8,
    hidden_count: u8,
    motor_count: u8,
}

impl Response {
    fn combined(self, other: Self) -> Self {
        Self {
            hidden: self.hidden | other.hidden,
            motor: self.motor | other.motor,
            hidden_count: self.hidden_count + other.hidden_count,
            motor_count: self.motor_count + other.motor_count,
        }
    }
}

#[derive(Default)]
struct Tally {
    events: usize,
    spikes: usize,
    added: usize,
    removed: usize,
    probes: usize,
}

struct Run {
    simulation: Simulation<PairStdp>,
    domains: Vec<Domain>,
    seed: u64,
    at: u64,
    tally: Tally,
}

impl Run {
    fn present(&mut self, cue: Cue) -> Result<Vec<Response>> {
        for domain in &self.domains {
            let (prefix, payload) = domain.spike_sources(cue);
            self.simulation
                .schedule_external_input(SimTime(self.at + PREFIX_AT), prefix, 1.1)?;
            for (index, sensor) in payload.into_iter().enumerate() {
                let time = self.at + PREFIX_AT + RELAY_DELAY + PAYLOAD_SPACING * index as u64;
                self.simulation
                    .schedule_external_input(SimTime(time), sensor, 1.1)?;
            }
        }
        self.at += FRAME;
        let report = self.simulation.run_until(SimTime(self.at - 1))?;
        self.tally.events += report.events_processed;
        self.tally.spikes += report.spikes_emitted;
        for change in self.simulation.drain_development_changes() {
            if !change.removals.is_empty() {
                if change.additions.len() != change.removals.len()
                    || change
                        .additions
                        .iter()
                        .zip(&change.removals)
                        .any(|(new, old)| {
                            new.target != old.target
                                || new.weight != old.weight
                                || new.source == old.source
                        })
                {
                    return Err("unmatched or nonconservative contact exchange".into());
                }
            }
            self.tally.added += change.additions.len();
            self.tally.removed += change.removals.len();
        }
        let mut responses = vec![Response::default(); self.domains.len()];
        for event in self.simulation.drain_event_log().events() {
            if let ObservationEvent::SpikeEmitted(spike) = event {
                let local = spike.neuron_id.0 % CELLS;
                let unit = &mut responses[(spike.neuron_id.0 / CELLS) as usize];
                if (9..13).contains(&local) {
                    unit.hidden |= 1 << (local - 9);
                    unit.hidden_count += 1;
                } else if local >= 13 {
                    unit.motor |= 1 << (local - 13);
                    unit.motor_count += 1;
                }
            }
        }
        Ok(responses)
    }

    fn expect(&mut self, cue: Cue, expected: &[Response]) -> Result<()> {
        let seen = self.present(cue)?;
        if let Some(first) = seen.iter().zip(expected).position(|(a, b)| a != b) {
            return Err(format!("domain {first} produced a different native response").into());
        }
        self.tally.probes += seen.len();
        Ok(())
    }

    fn identities(&self, responses: &[Response], atom: usize) -> Result<Vec<[SynapseId; 4]>> {
        let network = self.simulation.network();
        self.domains
            .iter()
            .zip(responses)
            .map(|(domain, response)| {
                if response.hidden_count != 1 || response.motor_count != 1 {
                    return Err(
                        "an isolated association needs one hidden and one motor spike".into(),
                    );
                }
                let hidden = NeuronId(domain.start + 9 + response.hidden.trailing_zeros() as u64);
                let motor = NeuronId(domain.start + 13 + response.motor.trailing_zeros() as u64);
                let payload = PARTS[atom].map(|index| domain.payloads[index]);
                let sources = [
                    domain.relays[usize::from(atom >= 2)],
                    payload[0],
                    payload[1],
                    hidden,
                ];
                let mut identities = [SynapseId(0); 4];
                for (index, (source, target)) in sources
                    .into_iter()
                    .zip([hidden, hidden, hidden, motor])
                    .enumerate()
                {
                    let mut afferents = network.incoming_synapses(target)?.filter(|edge| {
                        edge.pre() == source && edge.is_enabled() && edge.weight() > Weight::ZERO
                    });
                    let one = afferents.next().ok_or("missing positive contact")?;
                    if afferents.next().is_some() {
                        return Err("duplicate positive contact".into());
                    }
                    identities[index] = one.id();
                }
                Ok(identities)
            })
            .collect()
    }

    fn emit(&mut self, stage: &str, started: Instant, exchanges: usize) -> Result<()> {
        let expected = 18 * self.domains.len();
        let edges = self.simulation.network().synapse_count();
        if edges != expected || self.tally.removed != exchanges {
            return Err(format!(
                "wrong occupancy at {stage}: {edges} edges and {} removals",
                self.tally.removed
            )
            .into());
        }
        let tally = std::mem::take(&mut self.tally);
        println!(
            "{},{},{seed},{stage},{edges},{},{},{},{},{},{:.6}",
            CELLS * self.domains.len() as u64,
            self.domains.len(),
            tally.added,
            tally.removed,
            tally.events,
            tally.spikes,
            tally.probes,
            started.elapsed().as_secs_f64(),
            seed = self.seed
        );
        Ok(())
    }
}

fn joint(first: &[Response], second: &[Response]) -> Vec<Response> {
    first
        .iter()
        .zip(second)
        .map(|(&a, &b)| a.combined(b))
        .collect()
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let [domains, seed] = args.as_slice() else {
        return Err("usage: coincident_replacement_profile DOMAINS SEED".into());
    };
    let domains = domains.parse::<u64>()?;
    let seed = seed.parse::<u64>()?;
    if domains == 0 {
        return Err("DOMAINS must be positive".into());
    }
    let setup = Instant::now();
    let (simulation, sites) = tissue(domains, seed)?;
    let mut run = Run {
        simulation,
        domains: sites,
        seed,
        at: 1,
        tally: Tally::default(),
    };
    println!("neurons,domains,seed,stage,contacts,additions,removals,events,spikes,exact,seconds");
    println!(
        "{},{domains},{seed},setup,{},0,0,0,0,0,{:.6}",
        CELLS * domains,
        2 * domains,
        setup.elapsed().as_secs_f64()
    );

    let started = Instant::now();
    for round in 0..SWEEPS {
        for part in 0..4 {
            run.present(Cue::Atom((part + round) % 4))?;
        }
    }
    let mut atoms = Vec::new();
    let mut original = Vec::new();
    for index in 0..4 {
        let response = run.present(Cue::Atom(index))?;
        original.push(run.identities(&response, index)?);
        atoms.push(response);
    }
    let a = joint(&atoms[0], &atoms[1]);
    let b = joint(&atoms[2], &atoms[3]);
    let silence = vec![Response::default(); domains as usize];
    run.expect(Cue::Joint(0), &a)?;
    run.expect(Cue::Joint(1), &b)?;
    run.expect(Cue::Joint(2), &silence)?;
    if run.tally.added != 16 * domains as usize {
        return Err("wrong number of initial formations".into());
    }
    run.emit("initial", started, 0)?;

    let started = Instant::now();
    run.expect(Cue::Atom(4), &silence)?;
    run.expect(Cue::Atom(3), &atoms[3])?;
    if run.identities(&atoms[3], 3)? != original[3] {
        return Err("outlier changed an incumbent".into());
    }
    run.emit("outlier_and_reaffirm", started, 0)?;

    let mut previous = original[3].clone();
    for (stage, atom, combined, stale) in [("switch", 4, 2, 1), ("return", 3, 1, 2)] {
        let started = Instant::now();
        for attempt in 0..3 {
            run.expect(Cue::Atom(atom), &silence)?;
            if run.tally.removed != if attempt == 2 { domains as usize } else { 0 } {
                return Err("wrong exchange threshold".into());
            }
            run.expect(Cue::Joint(0), &a)?;
            run.expect(Cue::Atom(2), &atoms[2])?;
        }
        let current = run.identities(&atoms[3], atom)?;
        if current.iter().zip(&previous).any(|(next, prior)| {
            next[0] != prior[0] || next[1] != prior[1] || next[3] != prior[3] || next[2] == prior[2]
        }) {
            return Err("exchange changed more than one afferent or reused its identity".into());
        }
        for unaffected in 0..3 {
            if run.identities(&atoms[unaffected], unaffected)? != original[unaffected] {
                return Err("exchange altered an unrelated path".into());
            }
        }
        run.expect(Cue::Joint(combined), &b)?;
        run.expect(Cue::Joint(stale), &silence)?;
        run.emit(stage, started, domains as usize)?;
        previous = current;
    }
    Ok(())
}
