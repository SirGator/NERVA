//! Propagate a learned change around one directed CPU ring using prefix traces.

use super::{
    CONFIRMATIONS, Domain, FRAME, HOME, Instant, LOCAL_DELIVERY, NeuronId, ObservationEvent,
    PREFIX_AT, ROTATED, ROUNDS, Result, SimTime, Simulation, Synapse, SynapseId, Weight,
    network_cells, relay_simulation, route_ids,
};
use nerva::{development::ConfirmedGrowthDomain, learning::PairStdp};

const CELLS: u64 = 15;
const BRIDGE_US: u64 = 300;
const PREFIX_LEAD_US: u64 = 255;
const MARKER_DELAY_US: u64 = 25;
const JITTER_US: [i64; 3] = [-25, 0, 25];

fn marker(domain: Domain, slot: u64) -> NeuronId {
    domain.cell(12 + slot)
}

struct Ring {
    simulation: Simulation<PairStdp>,
    domains: Vec<Domain>,
    time: u64,
    events: u64,
}

impl Ring {
    fn new(count: u64, seed: u64) -> Result<Self> {
        let shared_delay = [2_400, 3_700, 5_100, 6_700][(seed % 4) as usize];
        let domains = (0..count)
            .map(|index| {
                let mut domain = Domain::new(index, seed);
                domain.stride = CELLS;
                domain.delay = shared_delay;
                domain.offset %= 64;
                domain
            })
            .collect::<Vec<_>>();
        let mut network = network_cells(count * CELLS)?;
        let mut groups = Vec::new();
        let mut next = 1 << 48;
        let mut add = |source, target, weight, delay| -> Result<_> {
            let id = SynapseId(next);
            network.add_synapse(Synapse::new(
                id,
                source,
                target,
                Weight::new(weight)?,
                delay,
                false,
            )?)?;
            next += 1;
            Ok(id)
        };
        for &domain in &domains {
            let neighbor = domains[((domain.index + 1) % count) as usize];
            let mut observations = Vec::new();
            for slot in HOME {
                observations.push(add(
                    marker(domain, slot),
                    domain.relay(slot),
                    0.1,
                    MARKER_DELAY_US,
                )?);
                add(
                    domain.payload(slot),
                    marker(domain, slot),
                    1.1,
                    MARKER_DELAY_US,
                )?;
                add(domain.relay(slot), domain.motor(slot), 1.1, LOCAL_DELIVERY)?;
                add(domain.relay(slot), marker(neighbor, slot), 0.6, BRIDGE_US)?;
                for prefix in HOME {
                    add(
                        domain.prefix(prefix),
                        marker(domain, slot),
                        0.65,
                        MARKER_DELAY_US,
                    )?;
                }
            }
            groups.push(ConfirmedGrowthDomain {
                sources: HOME
                    .map(|slot| domain.prefix(slot))
                    .into_iter()
                    .chain(HOME.map(|slot| marker(domain, slot)))
                    .collect(),
                observations,
            });
        }
        let simulation = relay_simulation(network, groups)?;
        Ok(Self {
            simulation,
            domains,
            time: 0,
            events: 0,
        })
    }

    fn advance(&mut self) -> Result<()> {
        self.time += FRAME;
        self.events += self
            .simulation
            .run_until(SimTime(self.time))?
            .events_processed as u64;
        Ok(())
    }

    fn rehearse(&mut self, bootstrap: bool) -> Result<()> {
        for _ in 0..ROUNDS {
            for prefix in HOME {
                for &domain in &self.domains {
                    let prefix_at = self.time + PREFIX_AT + domain.offset;
                    let due = prefix_at + domain.delay;
                    self.simulation.schedule_external_input(
                        SimTime(prefix_at),
                        domain.prefix(prefix),
                        1.1,
                    )?;
                    let payload = if bootstrap {
                        [
                            (due - 120, (prefix + 1) % 3),
                            (due - 65, (prefix + 2) % 3),
                            (due + 45, prefix),
                        ]
                    } else {
                        [(due, 0), (due + 37, 1), (due + 74, 2)]
                    };
                    for (at, slot) in payload {
                        self.simulation.schedule_external_input(
                            SimTime(at),
                            domain.payload(slot),
                            1.1,
                        )?;
                    }
                }
                self.advance()?;
                self.simulation.drain_event_log();
            }
        }
        Ok(())
    }

    fn transfer(&mut self, donor_parity: usize, order: [u64; 3]) -> Result<u64> {
        let count = self.domains.len();
        let recipient_parity = 1 - donor_parity;
        let mut hits = 0;
        for (prefix, donor_prefix) in HOME.into_iter().zip(order) {
            for jitter in JITTER_US {
                let start = self.time;
                for &source in self.domains.iter().skip(donor_parity).step_by(2) {
                    let recipient = self.domains[(source.index as usize + 1) % count];
                    let local = start + PREFIX_AT + recipient.offset;
                    let lead = (local - PREFIX_LEAD_US).saturating_add_signed(jitter);
                    self.simulation.schedule_external_input(
                        SimTime(lead),
                        source.prefix(donor_prefix),
                        1.1,
                    )?;
                    self.simulation.schedule_external_input(
                        SimTime(local),
                        recipient.prefix(prefix),
                        1.1,
                    )?;
                }
                self.advance()?;
                let mut seen = vec![false; count / 2];
                for event in self.simulation.drain_event_log().into_events() {
                    let ObservationEvent::SpikeEmitted(spike) = event else {
                        continue;
                    };
                    let index = (spike.neuron_id.0 / CELLS) as usize;
                    if index % 2 != recipient_parity || spike.neuron_id.0 % CELLS < 12 {
                        continue;
                    }
                    let recipient = self.domains[index];
                    let time = (start + PREFIX_AT + recipient.offset + recipient.delay + BRIDGE_US
                        - PREFIX_LEAD_US)
                        .saturating_add_signed(jitter);
                    if seen[index / 2]
                        || spike.neuron_id != marker(recipient, ROTATED[prefix as usize])
                        || spike.time.0 != time
                    {
                        return Err("unexpected endogenous marker".into());
                    }
                    seen[index / 2] = true;
                    hits += 1;
                }
                if seen.contains(&false) {
                    return Err("missing endogenous marker".into());
                }
            }
        }
        Ok(hits)
    }

    fn verify_turn(
        &self,
        recipient_parity: usize,
        initial: &[[SynapseId; 3]],
        had_other_turn: bool,
    ) -> Result<()> {
        for &domain in &self.domains {
            let received_now = domain.index as usize % 2 == recipient_parity;
            let targets = if received_now || had_other_turn {
                ROTATED
            } else {
                HOME
            };
            let current = route_ids(self.simulation.network(), domain, targets, received_now)?;
            let previous = initial[domain.index as usize];
            if (received_now && current.iter().zip(previous).any(|(&now, old)| now == old))
                || (!received_now && !had_other_turn && current != previous)
            {
                return Err("unexpected route replacement".into());
            }
        }
        Ok(())
    }

    fn probe(&mut self) -> Result<u64> {
        let count = self.domains.len();
        let mut outputs = 0;
        for (source, target) in HOME.into_iter().zip(ROTATED) {
            let start = self.time;
            for &domain in &self.domains {
                self.simulation.schedule_external_input(
                    SimTime(start + PREFIX_AT + domain.offset),
                    domain.prefix(source),
                    1.1,
                )?;
            }
            self.advance()?;
            let mut fired = vec![false; count];
            for event in self.simulation.drain_event_log().into_events() {
                let ObservationEvent::SpikeEmitted(spike) = event else {
                    continue;
                };
                if !(9..12).contains(&(spike.neuron_id.0 % CELLS)) {
                    continue;
                }
                let index = (spike.neuron_id.0 / CELLS) as usize;
                let domain = self.domains[index];
                let time = start + PREFIX_AT + domain.offset + domain.delay + LOCAL_DELIVERY;
                if fired[index] || spike.neuron_id != domain.motor(target) || spike.time.0 != time {
                    return Err("unexpected motor output".into());
                }
                fired[index] = true;
                outputs += 1;
            }
            if fired.contains(&false) {
                return Err("missing motor output".into());
            }
        }
        Ok(outputs)
    }
}

pub(super) fn run(count: u64, seed: u64) -> Result<()> {
    if !count.is_multiple_of(2) {
        return Err("prefix feedback requires an even number of domains".into());
    }
    let start = Instant::now();
    let mut ring = Ring::new(count, seed)?;
    let fixed = ring.simulation.network().synapse_count();
    ring.rehearse(true)?;
    let initial = ring
        .domains
        .iter()
        .map(|&domain| route_ids(ring.simulation.network(), domain, HOME, false))
        .collect::<Result<Vec<_>>>()?;
    let forward_markers = ring.transfer(0, ROTATED)?;
    ring.verify_turn(1, &initial, false)?;
    ring.rehearse(false)?;
    let return_markers = ring.transfer(1, HOME)?;
    ring.verify_turn(0, &initial, true)?;
    ring.rehearse(false)?;
    let outputs = ring.probe()?;
    let edges = ring.simulation.network().synapse_count();
    if edges != fixed + 3 * count as usize {
        return Err("contact count changed during feedback propagation".into());
    }
    println!(
        "seed,domains,cells,ring_edges,final_edges,first_wave_rotations,second_wave_rotations,forward_markers,return_markers,correct_outputs,events,wall_seconds"
    );
    println!(
        "{seed},{count},{},{},{edges},{},{},{forward_markers},{return_markers},{outputs},{},{:.6}",
        count * CELLS,
        3 * count,
        count / 2,
        count / 2,
        ring.events,
        start.elapsed().as_secs_f64()
    );
    assert_eq!(JITTER_US.len(), CONFIRMATIONS.get());
    Ok(())
}
