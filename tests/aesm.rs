#![cfg(feature = "development")]
use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{GraphBuilder, aesm::*},
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
    runtime::ObservationEvent,
};

fn builder(delay: Option<u64>) -> GraphBuilder<PairStdp> {
    builder_at(delay, 0.5)
}

fn builder_at(delay: Option<u64>, distance: f32) -> GraphBuilder<PairStdp> {
    let mut net = Network::new();
    for i in 0..2 {
        net.add_neuron(
            Neuron::new(
                NeuronId(i),
                Position3D::new(i as f32 * distance, 0., 0.),
                Polarity::Excitatory,
                None,
                NeuronConfig::default(),
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    if let Some(d) = delay {
        net.add_synapse(
            Synapse::new(
                SynapseId(1),
                NeuronId(0),
                NeuronId(1),
                Weight::new(0.2).unwrap(),
                d,
                true,
            )
            .unwrap(),
        )
        .unwrap();
    }
    GraphBuilder::new(
        net,
        PairStdp::new(&LearningConfig::default()),
        RuntimeConfig::default(),
        10.,
    )
}
fn pair(a: &mut Aesm, lag: u64, learn: bool) -> WindowReport {
    let t = a.completed_until().unwrap_or(SimTime::ZERO).0;
    a.schedule_external_input(SimTime(t + 1000), NeuronId(0), 30.)
        .unwrap();
    a.schedule_external_input(SimTime(t + 1000 + lag), NeuronId(1), 30.)
        .unwrap();
    a.run_window(SimTime(t + 20000), learn).unwrap()
}
fn delay(a: &Aesm) -> u64 {
    a.network().synapse(SynapseId(1)).unwrap().delay_us()
}

#[test]
fn disabled_development_matches_native_including_queued_spikes() {
    let mut a = builder(Some(2000))
        .build_aesm(AesmConfig::default())
        .unwrap();
    let mut b = builder(Some(2000)).build().unwrap();
    for (time, id) in [(0, 0), (3000, 1), (19000, 0), (20600, 1)] {
        a.schedule_external_input(SimTime(time), NeuronId(id), 30.)
            .unwrap();
        b.schedule_external_input(SimTime(time), NeuronId(id), 30.)
            .unwrap();
    }
    for end in [0, 4000, 20000, 32000] {
        let r = a.run_window(SimTime(end), true).unwrap();
        b.run_until(SimTime(end)).unwrap();
        assert_eq!(r.events, b.drain_event_log().into_events());
        assert_eq!(a.network(), b.network());
        assert_eq!(r.stats.spent, r.stats.demand);
        assert_eq!(r.stats.shortage, 0);
    }
    assert!(
        a.schedule_external_input(SimTime(30000), NeuronId(1), 30.)
            .is_err()
    );
    assert!(a.run_window(SimTime(32000), true).is_err());
}

#[test]
fn delay_learns_both_directions_requires_recurrence_and_clips() {
    let cfg = AesmConfig {
        weight_plasticity: false,
        conduction: Some(Conduction {
            min_us: 1920,
            max_us: 2110,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut a = builder(Some(2000)).build_aesm(cfg).unwrap();
    assert_eq!(pair(&mut a, 2500, true).stats.delay_changes, 0);
    assert_eq!(pair(&mut a, 1500, true).stats.delay_changes, 0);
    assert_eq!(pair(&mut a, 1500, true).stats.delay_changes, 1);
    assert_eq!(delay(&a), 1920);
    assert_eq!(pair(&mut a, 1500, true).stats.delay_changes, 0);
    pair(&mut a, 1960, true);
    pair(&mut a, 1960, true);
    assert_eq!(delay(&a), 1960);
    assert_eq!(pair(&mut a, 1960, true).stats.delay_changes, 0);
    for _ in 0..5 {
        assert_eq!(pair(&mut a, 2600, true).stats.weight_changes, 0);
    }
    assert_eq!(delay(&a), 2110);
    let mut probe = a.fork().unwrap();
    let trace = probe.trace(SynapseId(1)).cloned();
    for _ in 0..4 {
        assert_eq!(pair(&mut probe, 1500, false).stats.delay_changes, 0);
    }
    assert_eq!(probe.trace(SynapseId(1)), trace.as_ref());
    assert_eq!(a.windows(), 12);
}

#[test]
fn delay_adapts_while_sites_and_spatial_attenuation_stay_fixed() {
    let mut a = builder(Some(2000))
        .build_aesm(AesmConfig {
            conduction: Some(Conduction::default()),
            ..Default::default()
        })
        .unwrap();
    let factor = a.network().synaptic_attenuation(SynapseId(1), 10.).unwrap();
    for _ in 0..8 {
        assert_eq!(pair(&mut a, 2300, true).stats.moved, 0);
        assert_eq!(
            a.network().neuron(NeuronId(0)).unwrap().position(),
            Position3D::ORIGIN
        );
        assert_eq!(
            a.network().neuron(NeuronId(1)).unwrap().position(),
            Position3D::new(0.5, 0., 0.)
        );
        assert_eq!(
            a.network().synaptic_attenuation(SynapseId(1), 10.).unwrap(),
            factor
        );
    }
    assert_eq!(delay(&a), 2300);
}

#[test]
fn distant_new_contact_keeps_its_length_charge_and_impulse_attenuation() {
    let cfg = AesmConfig {
        weight_plasticity: false,
        wiring: Some(Wiring {
            radius: 2.5,
            confirmations: 1,
            delay_us: 1_000,
            weight: 0.4,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut a = builder_at(None, 2.5).build_aesm(cfg).unwrap();
    let creation = pair(&mut a, 2000, true).stats;
    assert_eq!((creation.formed, creation.spent), (1, 2 + 6 + 8 + 3));
    let r = pair(&mut a, 2000, true);
    assert_eq!((r.stats.arrivals, r.stats.spent), (1, 2 + 6 + 1 + 3 + 1));
    assert!(
        r.events
            .iter()
            .any(|e| matches!(e, ObservationEvent::SynapticArrival {
        amplitude, ..
    } if (*amplitude - 0.4 * (-0.25f32).exp()).abs()<1e-6))
    );
    assert_eq!(a.network().neuron(NeuronId(1)).unwrap().position().x, 2.5);
}

#[test]
fn exhausted_account_blocks_optional_updates_without_erasing_impulses() {
    let cfg = AesmConfig {
        conduction: Some(Conduction::default()),
        budget: Some(Budget {
            capacity: 1,
            initial: 0,
            refill: 0,
        }),
        ..Default::default()
    };
    let mut a = builder(Some(2000)).build_aesm(cfg).unwrap();
    pair(&mut a, 2200, true);
    let s = pair(&mut a, 2200, true).stats;
    assert_eq!(
        (s.spikes, s.arrivals, s.masked, s.weight_changes),
        (2, 1, 1, 0)
    );
    assert_eq!((s.before, s.supplied, s.after, s.spent), (0, 0, 0, 0));
    assert_eq!(s.shortage, s.demand);
    assert_eq!(s.rejected, 1);
    assert_eq!(s.uncovered_operation + 2, s.shortage);
    assert_eq!(delay(&a), 2000);
    assert!(a.network().synapse(SynapseId(1)).unwrap().is_plastic());
}

#[test]
fn limited_field_cannot_supply_a_distant_cell_or_create_credit() {
    let cfg = AesmConfig {
        budget: Some(Budget {
            capacity: 5,
            initial: 0,
            refill: 0,
        }),
        reservoirs: vec![Reservoir {
            center: Position3D::ORIGIN,
            radius: 0.5,
            budget: Budget {
                capacity: 6,
                initial: 6,
                refill: 1,
            },
            transfer: 5,
        }],
        ..Default::default()
    };
    let mut a = builder(None).build_aesm(cfg).unwrap();
    let s = a.run_window(SimTime(1), true).unwrap().stats;
    assert_eq!((s.before, s.overflow, s.transferred, s.after), (6, 1, 5, 5));
    assert_eq!(a.cell(NeuronId(0)).unwrap().energy, Some(4));
    assert_eq!(a.cell(NeuronId(1)).unwrap().energy, Some(0));
    assert_eq!(a.reservoir_balances(), &[1]);
    let s = a.run_window(SimTime(2), true).unwrap().stats;
    assert_eq!(
        (s.before, s.supplied, s.spent, s.after, s.shortage),
        (5, 1, 1, 5, 1)
    );
}

#[test]
fn formation_needs_repeated_local_order_and_respects_radius_and_degree() {
    for (radius, degree, expected) in [(0.49, 1, 0), (0.5, 1, 1), (1., 0, 0)] {
        let cfg = AesmConfig {
            wiring: Some(Wiring {
                radius,
                max_in: degree,
                ..Default::default()
            }),
            ..Default::default()
        };
        let mut a = builder(None).build_aesm(cfg).unwrap();
        pair(&mut a, 1200, true);
        a.run_window(SimTime(30000), true).unwrap();
        assert_eq!(pair(&mut a, 1200, true).stats.formed, 0);
        assert_eq!(pair(&mut a, 1200, true).stats.formed, expected);
        assert_eq!(pair(&mut a, 1200, true).stats.formed, 0);
        if expected > 0 {
            let e = a.network().synapses().next().unwrap();
            assert_eq!((e.pre(), e.post()), (NeuronId(0), NeuronId(1)));
        }
    }
}

#[test]
fn memory_lock_freezes_weight_and_delay_for_exactly_the_promised_windows() {
    let cfg = AesmConfig {
        wiring: Some(Wiring {
            prune_after: 1,
            ..Default::default()
        }),
        protection: Some(Protection {
            confirmations: 1,
            hold_windows: 2,
            lock: true,
            ..Default::default()
        }),
        conduction: Some(Conduction::default()),
        ..Default::default()
    };
    let mut a = builder(Some(2000)).build_aesm(cfg).unwrap();
    assert!(pair(&mut a, 2450, true).stats.weight_changes > 0);
    let s = pair(&mut a, 2450, true).stats;
    assert_eq!(
        (s.masked, s.protected, s.weight_changes, s.delay_changes),
        (1, 1, 0, 0)
    );
    for t in [45000, 50000] {
        let s = a.run_window(SimTime(t), true).unwrap().stats;
        assert_eq!((s.protected, s.pruned), (1, 0));
    }
    assert_eq!(a.run_window(SimTime(55000), true).unwrap().stats.pruned, 1);
    assert!(a.trace(SynapseId(1)).is_none());
}

#[test]
fn pending_delivery_defers_pruning_and_carries_old_delay() {
    let cfg = AesmConfig {
        wiring: Some(Wiring {
            prune_after: 1,
            ..Default::default()
        }),
        conduction: Some(Conduction {
            confirmations: 1,
            ..Default::default()
        }),
        ..Default::default()
    };
    let mut a = builder(Some(2000)).build_aesm(cfg).unwrap();
    for (time, id) in [(100, 0), (3000, 1), (9000, 0)] {
        a.schedule_external_input(SimTime(time), NeuronId(id), 30.)
            .unwrap();
    }
    a.run_window(SimTime(9500), true).unwrap();
    assert_eq!(delay(&a), 2100);
    assert_eq!(a.run_window(SimTime(10000), true).unwrap().stats.pruned, 0);
    let r = a.run_window(SimTime(11000), true).unwrap();
    assert!(r.events.iter().any(|e| matches!(
        e,
        ObservationEvent::SynapticArrival {
            time: SimTime(11000),
            ..
        }
    )));
    assert_eq!(a.run_window(SimTime(12000), true).unwrap().stats.pruned, 1);
}

#[test]
fn accounting_failure_rolls_back_even_after_execution() {
    let cfg = AesmConfig {
        prices: Prices {
            spike: u64::MAX,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut a = builder(None).build_aesm(cfg).unwrap();
    a.schedule_external_input(SimTime(100), NeuronId(0), 30.)
        .unwrap();
    let saved = a.fork().unwrap();
    for _ in 0..2 {
        assert!(matches!(
            a.run_window(SimTime(100), true),
            Err(AesmError::Overflow)
        ));
        assert_eq!(a.network(), saved.network());
        assert_eq!(a.completed_until(), None);
    }
    assert_eq!(a.run_window(SimTime(99), false).unwrap().stats.spikes, 0);
}
#[test]
fn invalid_options_rejected_at_construction() {
    for cfg in [
        AesmConfig {
            version: 9,
            ..Default::default()
        },
        AesmConfig {
            budget: Some(Budget {
                initial: 10,
                capacity: 9,
                refill: 1,
            }),
            ..Default::default()
        },
        AesmConfig {
            conduction: Some(Conduction {
                min_us: 2000,
                max_us: 1999,
                ..Default::default()
            }),
            ..Default::default()
        },
        AesmConfig {
            wiring: Some(Wiring {
                radius: f32::NAN,
                ..Default::default()
            }),
            ..Default::default()
        },
    ] {
        assert!(builder(None).build_aesm(cfg).is_err());
    }
}

#[test]
fn paired_intervention_cuts_only_future_emissions_on_the_branch() {
    let mut a = builder(Some(2000))
        .build_aesm(AesmConfig::default())
        .unwrap();
    a.schedule_external_input(SimTime(1000), NeuronId(0), 30.)
        .unwrap();
    a.run_window(SimTime(1500), true).unwrap();
    let input = [(SimTime(7000), NeuronId(0), 30.)];
    assert!(a.probe(SimTime(5000), input, &[]).is_err());
    let natural = a.probe(SimTime(12000), input, &[]).unwrap();
    let cut = a.probe(SimTime(12000), input, &[SynapseId(1)]).unwrap();
    assert_eq!((natural.stats.arrivals, cut.stats.arrivals), (2, 1));
    assert!(cut.events.iter().any(|e| matches!(
        e,
        ObservationEvent::SynapticArrival {
            time: SimTime(3000),
            ..
        }
    )));
    assert!(a.probe(SimTime(12000), input, &[SynapseId(9)]).is_err());
    assert_eq!(a.probe(SimTime(12000), input, &[]).unwrap(), natural);
    assert_eq!(a.windows(), 1);
    assert!(a.network().synapse(SynapseId(1)).unwrap().is_enabled());
}

#[test]
fn incompatible_pool_mask_is_rejected_without_changing_the_graph() {
    let sim = builder(Some(2000))
        .build()
        .unwrap()
        .with_incoming_competition(&[NeuronId(0), NeuronId(1)])
        .unwrap();
    let mut a = Aesm::new(
        sim,
        AesmConfig {
            budget: Some(Budget {
                capacity: 1,
                initial: 0,
                refill: 0,
            }),
            ..Default::default()
        },
    )
    .unwrap();
    let natural = a.fork().unwrap();
    assert!(matches!(
        a.run_window(SimTime(1000), true),
        Err(AesmError::Invalid(_))
    ));
    assert_eq!(a.windows(), 0);
    assert_eq!(a.network(), natural.network());
    assert!(a.run_window(SimTime(1000), false).is_ok());
}
