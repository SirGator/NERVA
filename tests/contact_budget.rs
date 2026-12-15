use nerva::{
    config::{NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::budget::{BudgetSide, ContactBudget},
    learning::NoPlasticity,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};

type Net = Simulation<NoPlasticity>;

fn graph() -> Net {
    let mut net = Network::new();
    for n in 0..5 {
        let polarity = if n == 2 {
            Polarity::Inhibitory
        } else {
            Polarity::Excitatory
        };
        let cfg = NeuronConfig {
            threshold: 1.,
            reset_potential: 0.,
            resting_potential: 0.,
            ..Default::default()
        };
        net.add_neuron(
            Neuron::new(
                NeuronId(n),
                Position3D::ORIGIN,
                polarity,
                None,
                cfg,
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    let edges = [
        (0, 1, 1.),
        (0, 2, 0.5),
        (2, 1, 0.5),
        (3, 2, 0.25),
        (3, 0, 0.25),
    ];
    for (i, (a, b, w)) in edges.into_iter().enumerate() {
        let mut e = Synapse::new(
            SynapseId(i as u64),
            NeuronId(a),
            NeuronId(b),
            Weight::new(w).unwrap(),
            1500,
            i != 3,
        )
        .unwrap();
        if i == 4 {
            e.set_enabled(false);
        }
        net.add_synapse(e).unwrap();
    }
    Simulation::new(net, NoPlasticity, RuntimeConfig::default(), 5.).unwrap()
}

fn amounts(s: &Net) -> Vec<f32> {
    s.network().synapses().map(|e| e.weight().get()).collect()
}
fn limit(n: u64, max: f64, keep: f32) -> (NeuronId, ContactBudget) {
    (
        NeuronId(n),
        ContactBudget {
            maximum: max,
            reserve: Weight::new(keep).unwrap(),
        },
    )
}

#[test]
fn same_sum_different_direction_no_sign_cancellation() {
    let mut a = graph();
    let mut b = graph();
    let r = BudgetSide::Outgoing
        .apply(&mut a, &[limit(0, 0.75, 0.)])
        .unwrap();
    assert_eq!((r.limited, r.changed, r.removed), (1, 2, 0.75));
    assert_eq!(amounts(&a), [0.5, 0.25, 0.5, 0.25, 0.25]);
    BudgetSide::Incoming
        .apply(&mut b, &[limit(1, 0.75, 0.)])
        .unwrap();
    assert_eq!(amounts(&b), [0.5, 0.5, 0.25, 0.25, 0.25]);
    assert_eq!(
        b.network().neuron(NeuronId(2)).unwrap().polarity(),
        Polarity::Inhibitory
    );
}

#[test]
fn reserve_is_truncated_and_projection_is_idempotent() {
    let mut s = graph();
    let limits = [limit(0, 1.125, 0.625), limit(2, 0., 0.), limit(4, 0., 1.)];
    let a = BudgetSide::Outgoing.apply(&mut s, &limits).unwrap();
    assert_eq!((a.pools, a.limited, a.changed), (3, 2, 2));
    assert_eq!(amounts(&s), [0.625, 0.5, 0., 0.25, 0.25]);
    let b = BudgetSide::Outgoing.apply(&mut s, &limits).unwrap();
    assert_eq!(b.changed, 0);
}

#[test]
fn errors_never_publish_partial_changes() {
    for invalid in [
        limit(0, 2., 0.),
        limit(1, f64::INFINITY, 0.),
        limit(1, f64::NAN, 0.),
        limit(2, -1., 0.),
        limit(2, 0.25, 0.5),
        limit(3, 0.49, 0.),
        limit(99, 1., 0.),
    ] {
        let mut s = graph();
        let initial = amounts(&s);
        assert!(
            BudgetSide::Outgoing
                .apply(&mut s, &[limit(0, 0.1, 0.), invalid])
                .is_err()
        );
        assert_eq!(amounts(&s), initial);
    }
}

#[test]
fn frozen_and_fixed_equality_pools_are_respected() {
    let mut s = graph();
    let before = amounts(&s);
    s.set_learning_enabled(false);
    assert_eq!(
        BudgetSide::Outgoing
            .apply(&mut s, &[limit(0, 0., 0.)])
            .unwrap()
            .changed,
        0
    );
    assert_eq!(before, amounts(&s));
    s.set_learning_enabled(true);
    let mut fixed = s
        .with_incoming_competition(&[NeuronId(0), NeuronId(1)])
        .unwrap();
    assert!(
        BudgetSide::Outgoing
            .apply(&mut fixed, &[limit(0, 0., 0.)])
            .is_err()
    );
    assert_eq!(before, amounts(&fixed));
}

#[test]
fn added_contacts_enter_the_next_boundary_without_moving_cells() {
    let mut s = graph();
    let p = s.network().neuron(NeuronId(0)).unwrap().position();
    let b = [limit(0, 1.5, 0.)];
    assert_eq!(BudgetSide::Outgoing.apply(&mut s, &b).unwrap().changed, 0);
    s.add_synapse(
        Synapse::new(
            SynapseId(10),
            NeuronId(0),
            NeuronId(4),
            Weight::new(0.5).unwrap(),
            100,
            true,
        )
        .unwrap(),
    )
    .unwrap();
    let r = BudgetSide::Outgoing.apply(&mut s, &b).unwrap();
    assert_eq!((r.changed, r.max_after), (3, 1.5));
    assert_eq!(s.network().neuron(NeuronId(0)).unwrap().position(), p);
}

#[test]
fn already_emitted_impulses_retain_their_amplitude() {
    let mut s = graph();
    s.schedule_external_input(SimTime(1000), NeuronId(0), 1.5)
        .unwrap();
    s.run_until(SimTime(1100)).unwrap();
    assert!(s.pending_event_count() > 0);
    BudgetSide::Outgoing
        .apply(&mut s, &[limit(0, 0., 0.)])
        .unwrap();
    s.run_until(SimTime(2600)).unwrap();
    assert!(s.drain_event_log().into_events().iter().any(|e| matches!(e,ObservationEvent::SpikeEmitted(spike) if spike.neuron_id==NeuronId(1) && spike.time==SimTime(2500))));
}

#[test]
fn nonbinary_caps_round_conservatively() {
    for i in 0..=150 {
        let mut s = graph();
        let bound = i as f64 / 100.;
        let r = BudgetSide::Outgoing
            .apply(&mut s, &[limit(0, bound, 0.)])
            .unwrap();
        assert!(r.max_after <= bound && bound - r.max_after < 2e-7);
        assert_eq!(
            BudgetSide::Outgoing
                .apply(&mut s, &[limit(0, bound, 0.)])
                .unwrap()
                .changed,
            0
        );
    }
}
