#![cfg(feature = "development")]

use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{
        GraphBuilder,
        aesm::{Aesm, AesmConfig, AesmError, Budget, Growth, Protection, WindowStats, Wiring},
    },
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
};

const SOURCE: NeuronId = NeuronId(1);
const FOUNDER: NeuronId = NeuronId(3);
const CHILD: NeuronId = NeuronId(4);
const STARTER: SynapseId = SynapseId(9);

fn config() -> AesmConfig {
    AesmConfig {
        weight_plasticity: false,
        budget: Some(Budget {
            capacity: 64,
            initial: 64,
            refill: 64,
        }),
        growth: Some(Growth {
            min_arrivals: 1,
            confirmations: 1,
            max_children: 1,
            delay_us: 100,
            offset: 0.25,
            weight: 0.4,
            retire_after: 2,
        }),
        ..Default::default()
    }
}

fn build(cfg: AesmConfig) -> Aesm {
    build_at(cfg, Position3D::ORIGIN)
}

fn build_at(cfg: AesmConfig, founder: Position3D) -> Aesm {
    let mut net = Network::new();
    for id in [SOURCE, FOUNDER] {
        let params = NeuronConfig {
            threshold: 1.,
            resting_potential: 0.,
            reset_potential: 0.,
            refractory_period_us: 50,
            ..Default::default()
        };
        net.add_neuron(
            Neuron::new(
                id,
                if id == FOUNDER {
                    founder
                } else {
                    Position3D::ORIGIN
                },
                Polarity::Excitatory,
                None,
                params,
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    net.add_synapse(
        Synapse::new(
            SynapseId(8),
            SOURCE,
            FOUNDER,
            Weight::new(1.5).unwrap(),
            100,
            true,
        )
        .unwrap(),
    )
    .unwrap();
    GraphBuilder::new(
        net,
        PairStdp::new(&LearningConfig::default()),
        RuntimeConfig::default(),
        5.,
    )
    .build_aesm(cfg)
    .unwrap()
}

fn step(a: &mut Aesm, stimulate: bool) -> WindowStats {
    let start = a.completed_until().unwrap_or(SimTime::ZERO).0;
    if stimulate {
        a.schedule_external_input(SimTime(start + 10), SOURCE, 2.)
            .unwrap();
    }
    let report = a.run_window(SimTime(start + 1_000), true).unwrap();
    let s = report.stats;
    if a.config().budget.is_some() {
        assert_eq!(s.before + s.supplied, s.spent + s.discarded + s.after);
    }
    #[cfg(feature = "checkpoint")]
    a.validate_checkpoint().unwrap();
    s
}

#[test]
fn birth_needs_consecutive_local_activity_and_is_replayable() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().confirmations = 2;
    let mut a = build(cfg);
    assert_eq!(step(&mut a, true).born, 0);
    assert_eq!(a.cell(FOUNDER).unwrap().overload, 1);
    assert_eq!(a.cell(SOURCE).unwrap().overload, 0);
    assert_eq!(step(&mut a, false).born, 0);
    assert_eq!(a.cell(FOUNDER).unwrap().overload, 0);
    assert_eq!(step(&mut a, true).born, 0);
    let mut fork = a.fork().unwrap();
    let stats = step(&mut a, true);
    assert_eq!(stats, step(&mut fork, true));
    assert_eq!(a.network(), fork.network());
    assert_eq!((stats.born, stats.formed), (1, 1));
    let child = a.network().neuron(CHILD).unwrap();
    let parent = a.network().neuron(FOUNDER).unwrap();
    assert_eq!(child.params(), parent.params());
    assert_eq!(child.polarity(), parent.polarity());
    assert_eq!(child.last_update(), SimTime(4000));
    assert_eq!(child.spike_count(), 0);
    assert!((child.position().distance_to(parent.position()) - 0.25).abs() < 1e-6);
    let account = a.cell(CHILD).unwrap();
    assert_eq!(
        (account.energy, account.parent, account.starter),
        (Some(0), Some(FOUNDER), Some(STARTER))
    );
    let edge = a.network().synapse(STARTER).unwrap();
    assert_eq!(
        (
            edge.pre(),
            edge.post(),
            edge.delay_us(),
            edge.weight().get()
        ),
        (FOUNDER, CHILD, 100, 0.4)
    );
}

#[test]
fn payment_is_local_and_all_or_nothing() {
    // At the founder 6 for service, then 16 + 8 + ceil(0.25) for birth.
    for (available, born, remaining) in [(30, 0, 24), (31, 1, 0)] {
        let mut cfg = config();
        cfg.budget = Some(Budget {
            capacity: available,
            initial: available,
            refill: 0,
        });
        let mut a = build(cfg);
        let s = step(&mut a, true);
        assert_eq!(s.born, born);
        assert_eq!(s.formed, born);
        assert_eq!(s.rejected, 1 - born);
        assert_eq!(s.spent, 10 + 25 * born);
        assert_eq!(a.cell(FOUNDER).unwrap().energy, Some(remaining));
        assert_eq!(a.cell(FOUNDER).unwrap().children, u16::from(born != 0));
        assert_eq!(a.cell(CHILD).is_some(), born != 0);
    }
}

#[test]
fn pending_delivery_and_then_arrival_keep_child_alive_without_refunding_birth() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().delay_us = 2500;
    let mut a = build(cfg);
    assert_eq!(step(&mut a, true).born, 1);
    assert_eq!(step(&mut a, true).removed, 0);
    assert_eq!(step(&mut a, false).removed, 0);
    assert_eq!(a.cell(CHILD).unwrap().idle, 2);
    let arrived = step(&mut a, false);
    assert_eq!((arrived.arrivals, arrived.spikes), (1, 0));
    assert_eq!(a.cell(CHILD).unwrap().idle, 0);
    assert_eq!(step(&mut a, false).removed, 0);
    let removed = step(&mut a, false);
    assert_eq!(
        (removed.removed, removed.pruned, removed.discarded),
        (1, 1, 61)
    );
    assert!(a.network().neuron(CHILD).is_none());
    assert!(a.cell(CHILD).is_none() && a.trace(STARTER).is_none());
    assert_eq!(a.cell(FOUNDER).unwrap().children, 1);
    assert_eq!(step(&mut a, true).born, 0);
}

#[test]
fn spiking_children_cannot_found_a_second_generation() {
    let mut cfg = config();
    cfg.budget = None;
    cfg.growth.as_mut().unwrap().weight = 1.5;
    cfg.growth.as_mut().unwrap().max_children = 2;
    let mut a = build(cfg);
    for expected in [1, 1, 0, 0] {
        assert_eq!(step(&mut a, true).born, expected);
    }
    assert_eq!(a.network().neuron_count(), 4);
    for id in [CHILD, NeuronId(5)] {
        assert!(a.network().neuron(id).unwrap().spike_count() > 0);
        assert_eq!(a.cell(id).unwrap().children, 0);
        assert_eq!(a.cell(id).unwrap().energy, None);
    }
}

#[test]
fn pruning_a_starter_then_retiring_its_cell_never_double_counts() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().retire_after = 1;
    cfg.wiring = Some(Wiring {
        max_in: 0,
        prune_after: 1,
        ..Default::default()
    });
    let mut a = build(cfg);
    assert_eq!(step(&mut a, true).born, 1);
    let p = step(&mut a, false);
    assert_eq!((p.pruned, p.removed), (2, 0));
    assert_eq!(a.cell(CHILD).unwrap().starter, None);
    let r = step(&mut a, false);
    assert_eq!((r.pruned, r.removed), (0, 1));
}

#[test]
fn repeated_birth_keeps_founder_and_earlier_child_at_their_original_sites() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().max_children = 2;
    let origin = Position3D::new(0.5, 0., 0.);
    let mut a = build_at(cfg, origin);
    assert_eq!(step(&mut a, true).born, 1);
    let first = a.network().neuron(CHILD).unwrap().position();
    let stats = step(&mut a, true);
    assert_eq!((stats.born, stats.moved), (1, 0));
    assert_eq!(a.network().neuron(FOUNDER).unwrap().position(), origin);
    assert_eq!(a.network().neuron(CHILD).unwrap().position(), first);
    let second = a.network().neuron(NeuronId(5)).unwrap().position();
    assert_ne!(first, second);
    for site in [first, second] {
        assert!((site.distance_to(origin) - 0.25).abs() < 1e-6);
    }
}

#[test]
fn protection_covers_the_last_held_window_before_retirement() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().retire_after = 1;
    cfg.growth.as_mut().unwrap().weight = 1.5;
    cfg.protection = Some(Protection {
        confirmations: 1,
        hold_windows: 1,
        ..Default::default()
    });
    let mut a = build(cfg);
    assert_eq!(step(&mut a, true).born, 1);
    assert_eq!(step(&mut a, true).spikes, 3);
    assert_eq!(a.trace(STARTER).unwrap().hold, 1);
    assert_eq!(step(&mut a, false).removed, 0);
    assert_eq!(a.trace(STARTER).unwrap().hold, 0);
    assert_eq!(step(&mut a, false).removed, 1);
}

#[test]
fn independently_formed_edge_prevents_retirement() {
    let mut cfg = config();
    cfg.growth.as_mut().unwrap().retire_after = 1;
    cfg.growth.as_mut().unwrap().weight = 1.5;
    cfg.wiring = Some(Wiring {
        max_in: 2,
        confirmations: 1,
        prune_after: 0,
        ..Default::default()
    });
    let mut a = build(cfg);
    assert_eq!(step(&mut a, true).born, 1);
    assert_eq!(step(&mut a, true).formed, 1);
    assert_eq!(a.network().incoming_synapse_ids(CHILD).len(), 2);
    assert_eq!(step(&mut a, false).removed, 0);
    assert_eq!(a.cell(CHILD).unwrap().idle, 1);
}

#[test]
fn birth_cost_overflow_preserves_inputs_and_accounts() {
    let mut cfg = config();
    cfg.prices.birth = u64::MAX;
    let mut a = build(cfg);
    a.schedule_external_input(SimTime(10), SOURCE, 2.).unwrap();
    let mut fork = a.fork().unwrap();
    assert!(matches!(
        a.run_window(SimTime(1_000), true),
        Err(AesmError::Overflow)
    ));
    assert_eq!(a.windows(), 0);
    assert_eq!(a.completed_until(), None);
    assert_eq!(a.network(), fork.network());
    assert_eq!(a.cell(FOUNDER), fork.cell(FOUNDER));
    let report = a.run_window(SimTime(1_000), false).unwrap();
    assert_eq!(report, fork.run_window(SimTime(1_000), false).unwrap());
    assert_eq!((report.stats.spikes, report.stats.born), (2, 0));
}
