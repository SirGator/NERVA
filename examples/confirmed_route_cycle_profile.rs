//! CPU stress test of learned three-way relay exchanges and cross-domain delivery.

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

#[path = "confirmed_route_cycle_profile/prefix_feedback.rs"]
mod prefix_feedback;

const CELLS: u64 = 13;
const DOMAIN_LIMIT: u64 = 32_000;
const PREFIX_AT: u64 = 1_500;
const WINDOW: u64 = 150;
const FRAME: u64 = 25_000;
const HOME: [u64; 3] = [0, 1, 2];
const ROTATED: [u64; 3] = [1, 2, 0];
const CONFIRMATIONS: NonZeroUsize = NonZeroUsize::new(3).unwrap();
const ROUNDS: usize = 6;
const LOCAL_DELIVERY: u64 = 250;
const NEIGHBOR_DELIVERY: u64 = 500;
const OWN_RECEIPT: u64 = 9_000;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Bindings = Vec<[SynapseId; 3]>;

#[derive(Clone, Copy)]
struct Domain {
    index: u64,
    stride: u64,
    delay: u64,
    offset: u64,
    order: [u64; 3],
}

impl Domain {
    fn new(index: u64, seed: u64) -> Self {
        let rank = index.wrapping_mul(0x9E37_79B9) ^ seed.wrapping_mul(0x85EB_CA6B);
        let shift = (rank >> 4) % 3;
        let mut order = HOME.map(|site| (site + shift) % 3);
        if rank & 2 == 0 {
            order.swap(0, 1);
        }
        Self {
            index,
            stride: CELLS,
            delay: [2_400, 3_700, 5_100, 6_700][((rank >> 7) % 4) as usize],
            offset: (rank >> 3) % 256,
            order,
        }
    }

    fn prefix(self, route: u64) -> NeuronId {
        self.cell(self.order[route as usize])
    }

    fn payload(self, slot: u64) -> NeuronId {
        self.cell(3 + slot)
    }

    fn relay(self, slot: u64) -> NeuronId {
        self.cell(6 + slot)
    }

    fn motor(self, slot: u64) -> NeuronId {
        self.cell(9 + slot)
    }

    fn cell(self, local: u64) -> NeuronId {
        NeuronId(self.stride * self.index + local)
    }
}

fn network_cells(cells: u64) -> Result<Network> {
    let mut network = Network::new();
    for id in 0..cells {
        network.add_neuron(Neuron::new(
            NeuronId(id),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig {
                resting_potential: 0.0,
                reset_potential: 0.0,
                threshold: 1.0,
                membrane_tau_us: 20_000.0,
                refractory_period_us: 1_000,
                ..Default::default()
            },
            SimTime::ZERO,
        )?)?;
    }
    Ok(network)
}

fn setup(count: u64, seed: u64) -> Result<(Simulation<PairStdp>, Vec<Domain>)> {
    let domains = (0..count)
        .map(|id| Domain::new(id, seed))
        .collect::<Vec<_>>();
    let mut network = network_cells(count * CELLS)?;
    let mut groups = Vec::new();
    let mut fixed_id = 1 << 48;
    let weak = Weight::new(0.1)?;
    let strong = Weight::new(1.1)?;
    for &domain in &domains {
        let mut observations = Vec::new();
        let receiver = domains[((domain.index + 1) % count) as usize].cell(12);
        for slot in HOME {
            observations.push(SynapseId(fixed_id));
            for (source, target, weight, delay) in [
                (domain.payload(slot), domain.relay(slot), weak, 25),
                (
                    domain.relay(slot),
                    domain.motor(slot),
                    strong,
                    LOCAL_DELIVERY,
                ),
                (domain.relay(slot), receiver, strong, NEIGHBOR_DELIVERY),
                (domain.relay(slot), domain.cell(12), strong, OWN_RECEIPT),
            ] {
                network.add_synapse(Synapse::new(
                    SynapseId(fixed_id),
                    source,
                    target,
                    weight,
                    delay,
                    false,
                )?)?;
                fixed_id += 1;
            }
        }
        groups.push(ConfirmedGrowthDomain {
            sources: (0..6).map(|index| domain.cell(index)).collect(),
            observations,
        });
    }
    let simulation = relay_simulation(network, groups)?;
    Ok((simulation, domains))
}

fn relay_simulation(
    network: Network,
    groups: Vec<ConfirmedGrowthDomain>,
) -> Result<Simulation<PairStdp>> {
    let rule = PairStdp::try_from_config(&LearningConfig {
        min_weight: 0.0,
        max_weight: 2.0,
        a_plus: 0.0,
        a_minus: 0.0,
        ..Default::default()
    })?;
    let simulation = Simulation::new(network, rule, RuntimeConfig::default(), 1.0)?
        .with_confirmed_growth(ConfirmedGrowthConfig {
            delays_us: vec![2_400, 3_700, 5_100, 6_700],
            window_us: WINDOW,
            candidates_per_delay: 1,
            potentiation: 0.7,
            depression: 0.15,
            domains: groups,
        })?
        .with_confirmed_route_exchanges(CONFIRMATIONS)?;
    Ok(simulation)
}

fn route_ids(
    network: &Network,
    domain: Domain,
    targets: [u64; 3],
    fresh: bool,
) -> Result<[SynapseId; 3]> {
    let mut ids = [SynapseId(0); 3];
    for (prefix, target) in HOME.into_iter().zip(targets) {
        let mut outgoing = network
            .outgoing_synapses(domain.prefix(prefix))?
            .filter(|edge| edge.is_plastic());
        let edge = outgoing.next().ok_or("missing confirmed route")?;
        if outgoing.next().is_some()
            || edge.post() != domain.relay(target)
            || edge.delay_us() != domain.delay
            || (fresh && edge.weight() != Weight::ZERO)
        {
            return Err(format!("invalid route in domain {}", domain.index).into());
        }
        ids[prefix as usize] = edge.id();
    }
    Ok(ids)
}

struct Cycle {
    simulation: Simulation<PairStdp>,
    domains: Vec<Domain>,
    time: u64,
    events: u64,
}

impl Cycle {
    fn stimulate(&mut self, prefix: u64, observation: Option<u64>) -> Result<()> {
        for &domain in &self.domains {
            let start = self.time + domain.offset;
            self.simulation.schedule_external_input(
                SimTime(start + PREFIX_AT),
                domain.prefix(prefix),
                1.1,
            )?;
            if let Some(target) = observation {
                let arrival = start + PREFIX_AT + domain.delay;
                for (offset, payload) in [
                    (arrival - 120, (target + 1) % 3),
                    (arrival - 65, (target + 2) % 3),
                    (arrival + 45, target),
                ] {
                    self.simulation.schedule_external_input(
                        SimTime(offset),
                        domain.payload(payload),
                        1.1,
                    )?;
                }
            }
        }
        self.time += FRAME;
        self.events += self
            .simulation
            .run_until(SimTime(self.time))?
            .events_processed as u64;
        Ok(())
    }

    fn rehearse(&mut self, targets: [u64; 3]) -> Result<()> {
        for _ in 0..ROUNDS {
            for (prefix, target) in HOME.into_iter().zip(targets) {
                self.stimulate(prefix, Some(target))?;
                self.simulation.drain_event_log();
            }
        }
        Ok(())
    }

    fn bindings(&self, targets: [u64; 3], fresh: bool) -> Result<Bindings> {
        self.domains
            .iter()
            .map(|&domain| route_ids(self.simulation.network(), domain, targets, fresh))
            .collect()
    }

    fn exchange(
        &mut self,
        old: [u64; 3],
        new: [u64; 3],
        order: [u64; 3],
        before: &Bindings,
    ) -> Result<Bindings> {
        for prefix in order {
            for confirmation in 1..=CONFIRMATIONS.get() {
                self.stimulate(prefix, Some(new[prefix as usize]))?;
                self.simulation.drain_event_log();
                if prefix != order[2] || confirmation != CONFIRMATIONS.get() {
                    if self.bindings(old, false)? != *before {
                        return Err("premature topology change".into());
                    }
                }
            }
        }
        let after = self.bindings(new, true)?;
        if before
            .iter()
            .zip(&after)
            .any(|(old, new)| old.iter().zip(new).any(|(a, b)| a == b))
        {
            return Err("expected three fresh routes per domain".into());
        }
        Ok(after)
    }

    fn probe(&mut self, targets: [u64; 3]) -> Result<[u64; 2]> {
        let n = self.domains.len();
        for (prefix, target) in HOME.into_iter().zip(targets) {
            let start = self.time;
            self.stimulate(prefix, None)?;
            let mut local = vec![false; n];
            let mut received = vec![false; n];
            let mut own_receipt = vec![false; n];
            for event in self.simulation.drain_event_log().into_events() {
                let ObservationEvent::SpikeEmitted(spike) = event else {
                    continue;
                };
                let index = (spike.neuron_id.0 / CELLS) as usize;
                match spike.neuron_id.0 % CELLS {
                    9..=11 => {
                        let domain = self.domains[index];
                        let expected =
                            start + domain.offset + PREFIX_AT + domain.delay + LOCAL_DELIVERY;
                        if local[index]
                            || spike.neuron_id != domain.motor(target)
                            || spike.time.0 != expected
                        {
                            return Err("unexpected local output".into());
                        }
                        local[index] = true;
                    }
                    12 => {
                        let sender = self.domains[(index + n - 1) % n];
                        let local_sender = self.domains[index];
                        let expected =
                            start + sender.offset + PREFIX_AT + sender.delay + NEIGHBOR_DELIVERY;
                        let own = start
                            + local_sender.offset
                            + PREFIX_AT
                            + local_sender.delay
                            + OWN_RECEIPT;
                        if spike.time.0 == expected && !received[index] {
                            received[index] = true;
                        } else if spike.time.0 == own && !own_receipt[index] {
                            own_receipt[index] = true;
                        } else {
                            return Err("unexpected ring receipt".into());
                        }
                    }
                    _ => {}
                }
            }
            if local.contains(&false) || received.contains(&false) || own_receipt.contains(&false) {
                return Err("missing local or cross-domain output".into());
            }
        }
        Ok([3 * n as u64, 3 * n as u64])
    }
}

fn main() -> Result<()> {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let (domains, seed, prefix_mode) = match args.as_slice() {
        [domains, seed] => (domains, seed, false),
        [domains, seed, mode] if mode == "prefix-feedback" => (domains, seed, true),
        _ => {
            return Err(
                "usage: confirmed_route_cycle_profile DOMAINS SEED [prefix-feedback]".into(),
            );
        }
    };
    let count: u64 = domains.parse()?;
    let seed: u64 = seed.parse()?;
    if !(2..=DOMAIN_LIMIT).contains(&count) {
        return Err("domain count must be between 2 and 32000".into());
    }
    if prefix_mode {
        return prefix_feedback::run(count, seed);
    }
    let start = Instant::now();
    let (simulation, domains) = setup(count, seed)?;
    let fixed_edges = simulation.network().synapse_count();
    let mut run = Cycle {
        simulation,
        domains,
        time: 0,
        events: 0,
    };
    run.rehearse(HOME)?;
    let boot = run.bindings(HOME, false)?;
    let initial = run.probe(HOME)?;
    let rotated = run.exchange(HOME, ROTATED, HOME, &boot)?;
    run.rehearse(ROTATED)?;
    let forward = run.probe(ROTATED)?;
    run.exchange(ROTATED, HOME, [2, 1, 0], &rotated)?;
    run.rehearse(HOME)?;
    let reverse = run.probe(HOME)?;
    let total_edges = run.simulation.network().synapse_count();
    if total_edges != fixed_edges + 3 * count as usize {
        return Err("contact count changed across round trip".into());
    }
    println!(
        "seed,domains,cells,ring_edges,final_edges,rotated,restored,local_outputs,cross_domain_outputs,events,wall_seconds"
    );
    println!(
        "{seed},{count},{},{},{total_edges},{count},{count},{},{},{},{:.6}",
        count * CELLS,
        3 * count,
        initial[0] + forward[0] + reverse[0],
        initial[1] + forward[1] + reverse[1],
        run.events,
        start.elapsed().as_secs_f64()
    );
    Ok(())
}
