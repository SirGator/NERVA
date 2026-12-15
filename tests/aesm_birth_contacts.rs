#![cfg(feature = "development")]

use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{
        GraphBuilder,
        aesm::{
            AesmConfig, BirthContacts, Budget, DevelopingTissue, DevelopmentPlan, Growth,
            WindowStats, Wiring,
        },
    },
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
};

const PARENT: NeuronId = NeuronId(4);
const CHILD: NeuronId = NeuronId(5);
const FIRST: SynapseId = SynapseId(9);

fn cfg(balance: u64) -> AesmConfig {
    AesmConfig {
        budget: Some(Budget {
            initial: balance,
            capacity: balance,
            refill: balance,
        }),
        growth: Some(Growth {
            min_arrivals: 1,
            confirmations: 1,
            max_children: 1,
            delay_us: 100,
            weight: 0.4,
            offset: 0.05,
            retire_after: 2,
        }),
        weight_plasticity: false,
        ..Default::default()
    }
}

fn plan() -> DevelopmentPlan {
    DevelopmentPlan {
        birth_contacts: Some(BirthContacts {
            count: 3,
            active_only: true,
            radius: 0.9,
        }),
        ..Default::default()
    }
}

// 1 excites 4. 2 and 3 allow us to vary distance, polarity and firing independently.
fn build(cfg: AesmConfig, plan: DevelopmentPlan, x: f32, sign: Polarity) -> DevelopingTissue {
    let mut net = Network::new();
    for i in 1..=4 {
        net.add_neuron(
            Neuron::new(
                NeuronId(i),
                Position3D::new(if i == 2 { x } else { 0. }, 0., 0.),
                if i == 2 { sign } else { Polarity::Excitatory },
                None,
                NeuronConfig {
                    threshold: 1.,
                    resting_potential: 0.,
                    reset_potential: 0.,
                    membrane_tau_us: 4_000.,
                    refractory_period_us: 50,
                    ..Default::default()
                },
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    net.add_synapse(
        Synapse::new(
            SynapseId(8),
            NeuronId(1),
            PARENT,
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
    .with_development(plan)
    .unwrap()
}

fn step(s: &mut DevelopingTissue, input: &[u64]) -> WindowStats {
    let start = s.completed_until().unwrap_or(SimTime::ZERO).0;
    for &id in input {
        s.schedule_external_input(SimTime(start + 10), NeuronId(id), 2.)
            .unwrap();
    }
    let result = s.run_window(SimTime(start + 20_000), true).unwrap().stats;
    assert_eq!(
        result.before + result.supplied,
        result.after + result.spent + result.discarded
    );
    #[cfg(feature = "checkpoint")]
    s.validate_checkpoint().unwrap();
    result
}

#[test]
fn no_partial_bundle_on_shortage_even_when_only_one_length_unit_is_missing() {
    // At 4 the baseline service is 6. Birth costs 16 + 3*8 + (1+1+2).
    let mut opt = plan();
    opt.birth_contacts.as_mut().unwrap().radius = 2.;
    for balance in [49, 50] {
        let mut s = build(cfg(balance), opt, 1.5, Polarity::Excitatory);
        let r = step(&mut s, &[1, 2]);
        let ok = u64::from(balance == 50);
        assert_eq!((r.born, r.formed, r.rejected), (ok, 3 * ok, 1 - ok));
        assert_eq!(s.cell(PARENT).unwrap().energy, Some(balance - 6 - 44 * ok));
        assert_eq!(s.cell(PARENT).unwrap().children, ok as u16);
        assert_eq!(s.network().synapse_count(), (1 + 3 * ok) as usize);
        assert_eq!(s.cell(CHILD).is_some(), ok != 0);
    }
}

#[test]
fn active_founders_only_within_radius_and_of_positive_sign() {
    for (x, sign, inputs) in [
        (2., Polarity::Excitatory, &[1, 2][..]),
        (0., Polarity::Inhibitory, &[1, 2]),
        (0., Polarity::Excitatory, &[1]),
    ] {
        let mut s = build(cfg(64), plan(), x, sign);
        assert_eq!(step(&mut s, inputs).born, 0);
    }
    let mut s = build(cfg(64), plan(), 0., Polarity::Excitatory);
    assert_eq!(step(&mut s, &[1, 2, 3]).born, 1);
    let sources: Vec<_> = (9..12)
        .map(|id| s.network().synapse(SynapseId(id)).unwrap().pre().0)
        .collect();
    assert_eq!(sources, [4, 1, 2]); // Parent first, then tied neighbors ordered by ID.
    assert_eq!(s.cell(CHILD).unwrap().energy, Some(0));
    let mut copy = s.fork().unwrap();
    assert_eq!(step(&mut s, &[1, 2]), step(&mut copy, &[1, 2]));
    assert_eq!(s.network(), copy.network());
    assert_eq!(s.network().neuron(CHILD).unwrap().spike_count(), 1);
    assert_eq!(s.cell(CHILD).unwrap().children, 0);
}

#[test]
fn subthreshold_arrivals_do_not_keep_an_unresponsive_child_alive() {
    let mut opt = plan();
    opt.birth_contacts.as_mut().unwrap().active_only = false;
    let mut s = build(cfg(64), opt, 0., Polarity::Excitatory);
    assert_eq!(step(&mut s, &[1]).born, 1);
    assert_eq!(step(&mut s, &[1]).arrivals, 3);
    assert_eq!(s.cell(CHILD).unwrap().idle, 1);
    let retired = step(&mut s, &[1]);
    assert_eq!((retired.removed, retired.pruned), (1, 3));
    assert!(s.cell(CHILD).is_none());
    assert_eq!(s.cell(PARENT).unwrap().children, 1);
    assert_eq!(step(&mut s, &[1, 2, 3]).born, 0);
}

#[test]
fn pruning_the_anchor_does_not_orphan_the_rest_of_the_bundle() {
    let mut config = cfg(64);
    config.wiring = Some(Wiring {
        max_in: 0,
        prune_after: 1,
        ..Default::default()
    });
    let mut s = build(config, plan(), 0., Polarity::Excitatory);
    assert_eq!(step(&mut s, &[1, 2]).born, 1);
    step(&mut s, &[2]);
    assert!(s.network().synapse(FIRST).is_none());
    assert_eq!(s.cell(CHILD).unwrap().starter, Some(FIRST));
    // The second idle contact is removed by ordinary pruning, then the
    // remaining active but subthreshold one at the next safe boundary.
    assert_eq!(step(&mut s, &[2]).removed, 0);
    let r = step(&mut s, &[2]);
    assert_eq!((r.removed, r.pruned), (1, 1));
    assert_eq!(s.network().synapse_count(), 0);
}

#[test]
fn queued_arrivals_block_retirement_and_the_slot_cannot_be_reused() {
    let mut config = cfg(64);
    config.growth.as_mut().unwrap().delay_us = 45_000;
    config.growth.as_mut().unwrap().retire_after = 1;
    let mut s = build(config, plan(), 0., Polarity::Excitatory);
    assert_eq!(step(&mut s, &[1, 2]).born, 1);
    assert_eq!(step(&mut s, &[1]).removed, 0);
    assert_eq!(step(&mut s, &[]).removed, 0);
    let r = step(&mut s, &[]);
    assert_eq!((r.arrivals, r.removed, r.pruned), (2, 1, 3));
    assert_eq!(step(&mut s, &[1, 2]).born, 0);
}
