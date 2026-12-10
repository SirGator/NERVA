//! CPU scaling of the native sparse forecast circuit in independent domains.

use std::{env, error::Error, num::NonZeroUsize, time::Instant};

use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    development::{ConfirmedGrowthConfig, ConfirmedGrowthDomain},
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};

const CELLS_PER_DOMAIN: u64 = 16;
const MOTORS: u64 = 8;
const INTERVAL: u64 = 3_650;
const ANCHOR_DELAY: u64 = 50;
const SHORT_DELAY: u64 = 3_000;
const LONG_DELAY: u64 = SHORT_DELAY + INTERVAL;
const SWEEPS: u64 = 12;
const EPISODE_US: u64 = 20_000;
const ORIGINAL: [u64; 4] = [4, 5, 6, 7];
const SWITCHED: [u64; 4] = [6, 5, 4, 7];

fn motor(domain: u64, index: u64, seed: u64) -> u64 {
    domain * CELLS_PER_DOMAIN + ((index + (seed ^ domain) % MOTORS) % MOTORS)
}

fn roster(cells: u64) -> Result<(Network, Vec<ConfirmedGrowthDomain>), Box<dyn Error>> {
    let mut network = Network::new();
    let mut domains = Vec::new();
    for domain in 0..cells / CELLS_PER_DOMAIN {
        let start = domain * CELLS_PER_DOMAIN;
        let sources = (start..start + MOTORS).map(NeuronId).collect::<Vec<_>>();
        let mut observations = Vec::new();
        for index in 0..CELLS_PER_DOMAIN {
            network.add_neuron(Neuron::new(
                NeuronId(start + index),
                Position3D::ORIGIN,
                Polarity::Excitatory,
                None,
                NeuronConfig {
                    resting_potential: 0.0,
                    reset_potential: 0.0,
                    threshold: if index < MOTORS { 1.0 } else { 2.6 },
                    membrane_tau_us: 600.0,
                    refractory_period_us: 1_000,
                    ..NeuronConfig::default()
                },
                SimTime::ZERO,
            )?)?;
        }
        let observation_weight = Weight::new(3.2)?;
        for &source in &sources {
            let id = SynapseId(source.0);
            network.add_synapse(Synapse::new(
                id,
                source,
                NeuronId(source.0 + MOTORS),
                observation_weight,
                ANCHOR_DELAY,
                false,
            )?)?;
            observations.push(id);
        }
        domains.push(ConfirmedGrowthDomain {
            sources,
            observations,
        });
    }
    Ok((network, domains))
}

fn present(
    simulation: &mut Simulation<PairStdp>,
    domains: u64,
    seed: u64,
    time: u64,
    cue: u64,
) -> Result<(), Box<dyn Error>> {
    for domain in 0..domains {
        simulation.schedule_external_input(
            SimTime(time),
            NeuronId(motor(domain, cue, seed)),
            1.1,
        )?;
    }
    Ok(())
}

#[derive(Default)]
struct Training {
    events: usize,
    spikes: usize,
    removals: usize,
}

struct Run {
    simulation: Simulation<PairStdp>,
    domains: u64,
    seed: u64,
    next: u64,
}

impl Run {
    fn present(&mut self, time: u64, cue: u64) -> Result<(), Box<dyn Error>> {
        present(&mut self.simulation, self.domains, self.seed, time, cue)
    }

    fn train(
        &mut self,
        successors: [u64; 4],
        sweeps: u64,
        rotate_order: bool,
    ) -> Result<Training, Box<dyn Error>> {
        let mut totals = Training::default();
        for sweep in 0..sweeps {
            for phase in 0..4 {
                let shift = if rotate_order { sweep } else { 0 };
                let row = (phase + shift + self.seed % 4) % 4;
                for (position, cue) in [row / 2, 2 + row % 2, successors[row as usize]]
                    .into_iter()
                    .enumerate()
                {
                    self.present(self.next + INTERVAL * position as u64, cue)?;
                }
                let results = self
                    .simulation
                    .run_until(SimTime(self.next + EPISODE_US - 1))?;
                totals.events += results.events_processed;
                totals.spikes += results.spikes_emitted;
                totals.removals += self
                    .simulation
                    .drain_development_changes()
                    .iter()
                    .map(|change| change.removals.len())
                    .sum::<usize>();
                self.simulation.drain_event_log();
                self.next += EPISODE_US;
            }
        }
        Ok(totals)
    }

    fn verify(&mut self, successors: [u64; 4]) -> Result<(u64, usize), Box<dyn Error>> {
        let mut hits = 0;
        let mut false_alarms = 0;
        let mut probe_events = 0;
        let before = self.simulation.network().synapse_count();
        self.simulation.freeze_learning();
        for row in 0..4 {
            self.present(self.next, row / 2)?;
            self.present(self.next + INTERVAL, 2 + row % 2)?;
            probe_events += self
                .simulation
                .run_until(SimTime(self.next + EPISODE_US - 1))?
                .events_processed;
            let mut seen = vec![false; self.domains as usize];
            for event in self.simulation.drain_event_log().into_events() {
                if let ObservationEvent::SpikeEmitted(spike) = event
                    && spike.neuron_id.0 % CELLS_PER_DOMAIN >= MOTORS
                    && ![
                        self.next + ANCHOR_DELAY,
                        self.next + INTERVAL + ANCHOR_DELAY,
                    ]
                    .contains(&spike.time.0)
                {
                    let domain = spike.neuron_id.0 / CELLS_PER_DOMAIN;
                    let expected = motor(domain, successors[row as usize], self.seed) + MOTORS;
                    if spike.time.0 == self.next + INTERVAL + SHORT_DELAY
                        && spike.neuron_id.0 == expected
                        && !seen[domain as usize]
                    {
                        seen[domain as usize] = true;
                        hits += 1;
                    } else {
                        false_alarms += 1;
                    }
                }
            }
            self.next += EPISODE_US;
        }
        if hits != 4 * self.domains
            || false_alarms != 0
            || self.simulation.pending_event_count() != 0
            || self.simulation.network().synapse_count() != before
        {
            return Err(format!(
                "incomplete forecast replay: {hits} hits, {false_alarms} false alarms"
            )
            .into());
        }
        self.simulation.set_learning_enabled(true);
        Ok((hits, probe_events))
    }
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let Some(cells) = args.next() else {
        return Err("usage: confirmed_growth_profile NEURONS SEED [replacement]".into());
    };
    let cells = cells.parse::<u64>()?;
    let seed = args.next().ok_or("missing seed")?.parse::<u64>()?;
    let replacement = match args.next().as_deref() {
        None => false,
        Some("replacement") => true,
        Some(_) => return Err("expected optional mode replacement".into()),
    };
    if cells == 0 || !cells.is_multiple_of(CELLS_PER_DOMAIN) || args.next().is_some() {
        return Err("NEURONS must be a positive multiple of 16".into());
    }
    let started = Instant::now();
    let (network, groups) = roster(cells)?;
    let rule = PairStdp::try_from_config(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        ..LearningConfig::default()
    })?;
    let mut simulation = Simulation::new(network, rule, RuntimeConfig::default(), 1.0)?
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![SHORT_DELAY, LONG_DELAY],
            window_us: 800,
            candidates_per_delay: if replacement { 1 } else { 8 },
            potentiation: 0.75,
            depression: 0.22,
            domains: groups,
        })?;
    if replacement {
        simulation = simulation.with_confirmed_growth_replacement(NonZeroUsize::new(3).unwrap())?;
        simulation.set_development_auditing(true);
    }
    let setup = started.elapsed();
    let domains = cells / CELLS_PER_DOMAIN;
    let initial_edges = simulation.network().synapse_count();
    let mut run = Run {
        simulation,
        domains,
        seed,
        next: 1,
    };
    let training_start = Instant::now();
    let training = run.train(ORIGINAL, SWEEPS, !replacement)?;
    let training_seconds = training_start.elapsed().as_secs_f64();
    let final_edges = run.simulation.network().synapse_count();
    let formed = final_edges - initial_edges;
    let expected = if replacement { 10 } else { 12 };
    if formed as u64 != expected * domains || training.removals != 0 {
        return Err(format!(
            "expected {expected} fresh contacts per domain, saw {formed} across {domains} domains"
        )
        .into());
    }

    let evaluate_start = Instant::now();
    let (hits, probe_events) = run.verify(ORIGINAL)?;
    let probe_seconds = evaluate_start.elapsed().as_secs_f64();
    if replacement {
        println!(
            "neurons,domains,seed,stage,formed_initial,removed,contacts,training_events,training_spikes,probe_events,probe_hits,setup_seconds,training_seconds,probe_seconds"
        );
        println!(
            "{cells},{domains},{seed},initial,{formed},0,{final_edges},{},{},{probe_events},{hits},{:.6},{training_seconds:.6},{probe_seconds:.6}",
            training.events,
            training.spikes,
            setup.as_secs_f64()
        );
        for (stage, exposure, measure, sweeps, removed) in [
            ("outlier", SWITCHED, ORIGINAL, 1, 0),
            ("reaffirm", ORIGINAL, ORIGINAL, 1, 0),
            ("switch", SWITCHED, SWITCHED, 8, 2 * domains),
            ("return", ORIGINAL, ORIGINAL, 8, 2 * domains),
        ] {
            let train_at = Instant::now();
            let phase = run.train(exposure, sweeps, false)?;
            if stage == "outlier" {
                run.next += 2_000_000;
                run.simulation.run_until(SimTime(run.next - 1))?;
            }
            let train_seconds = train_at.elapsed().as_secs_f64();
            let probe_at = Instant::now();
            let (hits, events) = run.verify(measure)?;
            let probe_seconds = probe_at.elapsed().as_secs_f64();
            let edges = run.simulation.network().synapse_count();
            if phase.removals as u64 != removed || edges != final_edges {
                return Err(format!(
                    "unexpected topology changes in {stage}: {} removals, {edges} edges",
                    phase.removals
                )
                .into());
            }
            println!(
                "{cells},{domains},{seed},{stage},{formed},{removed},{edges},{},{},{events},{hits},0,{train_seconds:.6},{probe_seconds:.6}",
                phase.events, phase.spikes
            );
        }
    } else {
        println!(
            "neurons,domains,seed,initial_edges,formed_edges,final_edges,training_events,training_spikes,probe_events,probe_hits,false_alarms,setup_seconds,training_seconds,probe_seconds"
        );
        println!(
            "{cells},{domains},{seed},{initial_edges},{formed},{final_edges},{},{},{probe_events},{hits},0,{:.6},{training_seconds:.6},{probe_seconds:.6}",
            training.events,
            training.spikes,
            setup.as_secs_f64()
        );
    }
    Ok(())
}
