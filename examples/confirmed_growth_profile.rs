//! CPU scaling of the native sparse forecast circuit in independent domains.

use std::{env, error::Error, time::Instant};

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

fn main() -> Result<(), Box<dyn Error>> {
    let mut args = env::args().skip(1);
    let Some(cells) = args.next() else {
        return Err("usage: confirmed_growth_profile NEURONS SEED".into());
    };
    let cells = cells.parse::<u64>()?;
    let seed = args.next().ok_or("missing seed")?.parse::<u64>()?;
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
            candidates_per_delay: 8,
            potentiation: 0.75,
            depression: 0.22,
            domains: groups,
        })?;
    let setup = started.elapsed();
    let domains = cells / CELLS_PER_DOMAIN;
    let initial_edges = simulation.network().synapse_count();
    let mut next = 1;
    let mut training_events = 0;
    let mut training_spikes = 0;
    let training_start = Instant::now();
    for sweep in 0..SWEEPS {
        for phase in 0..4 {
            let row = (phase + sweep + seed % 4) % 4;
            for (position, cue) in [row / 2, 2 + row % 2, 4 + row].into_iter().enumerate() {
                present(
                    &mut simulation,
                    domains,
                    seed,
                    next + INTERVAL * position as u64,
                    cue,
                )?;
            }
            let run = simulation.run_until(SimTime(next + EPISODE_US - 1))?;
            training_events += run.events_processed;
            training_spikes += run.spikes_emitted;
            simulation.drain_event_log();
            next += EPISODE_US;
        }
    }
    let training = training_start.elapsed();
    let final_edges = simulation.network().synapse_count();
    let formed = final_edges - initial_edges;
    if formed as u64 != 12 * domains {
        return Err(format!(
            "expected 12 contacts per domain, saw {formed} across {domains} domains"
        )
        .into());
    }

    simulation.freeze_learning();
    let evaluate_start = Instant::now();
    let mut hits = 0;
    let mut false_alarms = 0;
    let mut probe_events = 0;
    for row in 0..4 {
        present(&mut simulation, domains, seed, next, row / 2)?;
        present(&mut simulation, domains, seed, next + INTERVAL, 2 + row % 2)?;
        probe_events += simulation
            .run_until(SimTime(next + EPISODE_US - 1))?
            .events_processed;
        let mut seen = vec![false; domains as usize];
        for event in simulation.drain_event_log().into_events() {
            if let ObservationEvent::SpikeEmitted(spike) = event
                && spike.neuron_id.0 % CELLS_PER_DOMAIN >= MOTORS
                && ![next + ANCHOR_DELAY, next + INTERVAL + ANCHOR_DELAY].contains(&spike.time.0)
            {
                let domain = spike.neuron_id.0 / CELLS_PER_DOMAIN;
                let expected = motor(domain, 4 + row, seed) + MOTORS;
                if spike.time.0 == next + INTERVAL + SHORT_DELAY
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
        next += EPISODE_US;
    }
    let evaluate = evaluate_start.elapsed();
    if hits != 4 * domains
        || false_alarms != 0
        || simulation.pending_event_count() != 0
        || simulation.network().synapse_count() != final_edges
    {
        return Err(format!(
            "incomplete forecast replay: {hits} hits, {false_alarms} false alarms"
        )
        .into());
    }
    println!(
        "neurons,domains,seed,initial_edges,formed_edges,final_edges,training_events,training_spikes,probe_events,probe_hits,false_alarms,setup_seconds,training_seconds,probe_seconds"
    );
    println!(
        "{cells},{domains},{seed},{initial_edges},{formed},{final_edges},{training_events},{training_spikes},{probe_events},{hits},{false_alarms},{:.6},{:.6},{:.6}",
        setup.as_secs_f64(),
        training.as_secs_f64(),
        evaluate.as_secs_f64()
    );
    Ok(())
}
