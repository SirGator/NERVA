#![cfg(feature = "development")]

use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{
        GraphBuilder,
        aesm::{
            AesmConfig, AesmError, Budget, ContactCompetition, DevelopingTissue, DevelopmentPlan,
            EntryWeight, Protection, WindowReport, Wiring, WiringGate,
        },
    },
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
    runtime::ObservationEvent,
};
use std::collections::BTreeSet;

const OLD: SynapseId = SynapseId(31);
const TARGET: NeuronId = NeuronId(9);
const PAIR: &[(u64, u64)] = &[(1, 100), (9, 400)];
const ADD: WiringGate = WiringGate {
    formation: true,
    pruning: false,
};
const DROP: WiringGate = WiringGate {
    formation: false,
    pruning: true,
};

fn connect(net: &mut Network, id: u64, source: u64, weight: f32, delay: u64) {
    net.add_synapse(
        Synapse::new(
            SynapseId(id),
            NeuronId(source),
            TARGET,
            Weight::new(weight).unwrap(),
            delay,
            true,
        )
        .unwrap(),
    )
    .unwrap();
}

fn network() -> Network {
    // At search radius 0.9, 1 and 2 are in the same shell, 3 is farther
    // and 4 is outside. 6 is inhibitory. Only 9 has an existing contact.
    let mut net = Network::new();
    for (i, x) in [
        (1, 0.15),
        (2, 0.20),
        (3, 0.65),
        (4, 1.0),
        (6, 0.),
        (7, 0.),
        (8, 0.5),
        (9, 0.),
    ] {
        let params = NeuronConfig {
            threshold: 1.,
            reset_potential: 0.,
            resting_potential: 0.,
            refractory_period_us: 50,
            ..Default::default()
        };
        net.add_neuron(
            Neuron::new(
                NeuronId(i),
                Position3D::new(x, 0., 0.),
                if i == 6 {
                    Polarity::Inhibitory
                } else {
                    Polarity::Excitatory
                },
                None,
                params,
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    connect(&mut net, OLD.0, 8, 0.25, 100);
    net
}

fn cfg(max_in: usize) -> AesmConfig {
    AesmConfig {
        weight_plasticity: false,
        wiring: Some(Wiring {
            max_in,
            confirmations: 1,
            prune_after: 1,
            radius: 0.9,
            weight: 0.8,
            delay_us: 100,
            window_us: 500,
        }),
        ..Default::default()
    }
}

fn exchange() -> DevelopmentPlan {
    DevelopmentPlan {
        competition: Some(ContactCompetition::ClosestArrival),
        ..Default::default()
    }
}

fn build(net: Network, cfg: AesmConfig, plan: DevelopmentPlan) -> DevelopingTissue {
    GraphBuilder::new(
        net,
        PairStdp::new(&LearningConfig::default()),
        RuntimeConfig::default(),
        5.,
    )
    .build_aesm(cfg)
    .unwrap()
    .with_development(plan)
    .unwrap()
}

fn step(s: &mut DevelopingTissue, inputs: &[(u64, u64)], gate: WiringGate) -> WindowReport {
    let start = s.completed_until().unwrap_or(SimTime::ZERO).0;
    for &(id, t) in inputs {
        s.schedule_external_input(SimTime(start + t), NeuronId(id), 2.)
            .unwrap();
    }
    let report = s
        .run_controlled_window(SimTime(start + 1000), true, gate)
        .unwrap();
    s.network().validate_indices().unwrap();
    #[cfg(feature = "checkpoint")]
    s.validate_checkpoint().unwrap();
    report
}

#[test]
fn independent_gates_preserve_candidate_and_idle_evidence() {
    let mut c = cfg(2);
    c.wiring.as_mut().unwrap().confirmations = 2;
    c.wiring.as_mut().unwrap().prune_after = 2;
    let mut first = build(network(), c, DevelopmentPlan::default());
    step(&mut first, PAIR, WiringGate::CLOSED);
    assert_eq!(first.trace(OLD).unwrap().idle, 1);
    for (gate, formed, pruned) in [
        (WiringGate::CLOSED, 0, 0),
        (ADD, 1, 0),
        (DROP, 0, 1),
        (WiringGate::OPEN, 1, 1),
    ] {
        let mut s = first.fork().unwrap();
        let stats = step(&mut s, PAIR, gate).stats;
        assert_eq!((stats.formed, stats.pruned), (formed, pruned));
        assert_eq!(s.network().synapse(OLD).is_none(), pruned == 1);
        assert_eq!(s.network().synapse(SynapseId(32)).is_some(), formed == 1);
    }
    // A real lapse of coactivity resets the streak even while both gates are closed.
    step(&mut first, &[], WiringGate::CLOSED);
    assert_eq!(step(&mut first, PAIR, ADD).stats.formed, 0);
    assert_eq!(step(&mut first, PAIR, ADD).stats.formed, 1);
}

#[test]
fn a_full_receiver_can_swap_only_when_both_gates_are_open() {
    let mut c = cfg(1);
    c.wiring.as_mut().unwrap().confirmations = 2;
    let mut s = build(network(), c, exchange());
    for gate in [WiringGate::CLOSED, ADD, DROP] {
        let r = step(&mut s, PAIR, gate);
        assert_eq!((r.stats.formed, r.stats.pruned), (0, 0));
        assert!(s.network().synapse(OLD).is_some());
    }
    let r = step(&mut s, PAIR, WiringGate::OPEN);
    assert_eq!((r.stats.formed, r.stats.pruned), (1, 1));
    assert_eq!(s.network().synapse_count(), 1);
    assert!(s.trace(OLD).is_none());
    assert_eq!(
        s.network().synapse(SynapseId(32)).unwrap().pre(),
        NeuronId(1)
    );
}

#[test]
fn closest_arrival_beats_id_and_the_replacement_respects_the_old_signal_cap() {
    let mut s = build(network(), cfg(1), exchange());
    let bound = 0.25 * s.network().synaptic_attenuation(OLD, 5.).unwrap();
    let r = step(
        &mut s,
        &[(1, 100), (2, 290), (3, 150), (4, 300), (6, 300), (9, 400)],
        WiringGate::OPEN,
    );
    assert_eq!((r.stats.formed, r.stats.pruned), (1, 1));
    let e = s.network().synapse(SynapseId(32)).unwrap();
    assert_eq!(
        (e.pre(), e.post(), e.delay_us()),
        (NeuronId(2), TARGET, 100)
    );
    assert_eq!(e.weight().get(), bound);
    // An idle contact alone is insufficient to trigger a deletion here.
    assert_eq!(step(&mut s, &[], WiringGate::OPEN).stats.pruned, 0);
}

#[test]
fn exchange_is_all_or_nothing_including_length_and_never_uses_virtual_credit() {
    // Target maintenance 1 + contact 1 + length 1 + spike 3, then 8 + 1.
    for funds in [14, 15] {
        let mut c = cfg(1);
        c.budget = Some(Budget {
            initial: funds,
            capacity: funds,
            refill: 0,
        });
        let mut s = build(network(), c, exchange());
        let r = step(&mut s, PAIR, WiringGate::OPEN).stats;
        let paid = u64::from(funds == 15);
        assert_eq!((r.formed, r.pruned, r.rejected), (paid, paid, 1 - paid));
        assert_eq!(s.cell(TARGET).unwrap().energy, Some(funds - 6 - 9 * paid));
        assert_eq!(s.network().synapse_count(), 1);
        assert_eq!(s.trace(OLD).is_some(), funds == 14);
        assert_eq!(s.trace(SynapseId(32)).is_some(), funds == 15);
    }
}

#[test]
fn overflow_during_exchange_rolls_back_even_after_the_batch_fired() {
    let mut c = cfg(1);
    c.prices.formation = u64::MAX;
    let mut s = build(network(), c, exchange());
    for &(id, t) in PAIR {
        s.schedule_external_input(SimTime(t), NeuronId(id), 2.)
            .unwrap();
    }
    let mut reference = s.fork().unwrap();
    assert!(matches!(
        s.run_window(SimTime(1000), true),
        Err(AesmError::Overflow)
    ));
    assert_eq!(s.network(), reference.network());
    assert_eq!(s.trace(OLD), reference.trace(OLD));
    assert_eq!(s.windows(), 0);
    assert_eq!(step(&mut s, &[], DROP), step(&mut reference, &[], DROP));
}

#[test]
fn pending_delivery_and_arrival_each_exclude_the_donor() {
    let mut s = build(network(), cfg(1), exchange());
    let r = step(&mut s, &[(1, 100), (9, 400), (8, 950)], WiringGate::OPEN);
    assert_eq!((r.stats.arrivals, r.stats.pruned), (0, 0));
    assert_eq!(s.trace(OLD).unwrap().idle, 1);
    let r = step(&mut s, PAIR, WiringGate::OPEN);
    assert!(r.events.iter().any(|e| matches!(
        e,
        ObservationEvent::SynapticArrival {
            time: SimTime(1050),
            synapse_id: OLD,
            ..
        }
    )));
    assert_eq!((r.stats.arrivals, r.stats.pruned), (1, 0));
    assert_eq!(s.trace(OLD).unwrap().idle, 0);
    assert_eq!(step(&mut s, PAIR, WiringGate::OPEN).stats.pruned, 1);
}

#[test]
fn protected_donor_survives_the_final_hold_window() {
    let mut c = cfg(1);
    c.protection = Some(Protection {
        window_us: 500,
        confirmations: 1,
        hold_windows: 1,
        lock: true,
    });
    let mut s = build(network(), c, exchange());
    step(&mut s, &[(8, 10), (9, 400)], WiringGate::OPEN);
    assert_eq!(s.trace(OLD).unwrap().hold, 1);
    let r = step(&mut s, PAIR, WiringGate::OPEN);
    assert_eq!(
        (r.stats.protected, r.stats.pruned, r.stats.formed),
        (1, 0, 0)
    );
    assert_eq!(s.trace(OLD).unwrap().hold, 0);
    assert_eq!(step(&mut s, PAIR, WiringGate::OPEN).stats.formed, 1);
}

#[test]
fn entry_scaling_follows_cap_and_counts_distinct_positive_contacts_only() {
    for (entry_weight, divisor) in [
        (EntryWeight::Full, 1.),
        (EntryWeight::FixedDivisor(4.try_into().unwrap()), 4.),
        (EntryWeight::InputShare, 3.),
    ] {
        let mut net = network();
        // Two contacts from the same excitatory source deliver twice each.
        // Another source delivers an inhibitory impulse, which does not count.
        connect(&mut net, 32, 7, 0.05, 10);
        connect(&mut net, 33, 7, 0.05, 20);
        connect(&mut net, 34, 6, 0.05, 10);
        let cap = 0.25 * net.synaptic_attenuation(OLD, 5.).unwrap();
        let mut s = build(
            net,
            cfg(4),
            DevelopmentPlan {
                entry_weight,
                ..exchange()
            },
        );
        let r = step(
            &mut s,
            &[(7, 10), (6, 50), (7, 100), (1, 300), (9, 400)],
            WiringGate::OPEN,
        );
        assert_eq!(
            (r.stats.arrivals, r.stats.formed, r.stats.pruned),
            (5, 1, 1)
        );
        assert_eq!(
            s.network().synapse(SynapseId(35)).unwrap().weight().get(),
            cap / divisor
        );
        assert_eq!(
            s.network().synapse(SynapseId(32)).unwrap().weight().get(),
            0.05
        );
    }
}

#[test]
fn matched_random_replays_and_never_selects_another_shell() {
    let mut chosen = BTreeSet::new();
    for seed in 0..24 {
        let plan = DevelopmentPlan {
            competition: Some(ContactCompetition::MatchedRandom { seed }),
            ..Default::default()
        };
        let mut s = build(network(), cfg(1), plan);
        let mut twin = build(network(), cfg(1), plan);
        let trial = &[(1, 100), (2, 300), (3, 200), (9, 400)];
        assert_eq!(
            step(&mut s, trial, WiringGate::OPEN),
            step(&mut twin, trial, WiringGate::OPEN)
        );
        assert_eq!(s.network(), twin.network());
        chosen.insert(s.network().synapse(SynapseId(32)).unwrap().pre().0);
    }
    assert_eq!(chosen, BTreeSet::from([1, 2]));
}
