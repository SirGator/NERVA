#![cfg(feature = "development")]

use nerva::{
    config::{HomeostasisConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::{LocalHomeostasis, PlasticityRule},
    math::Position3D,
    primitives::Weight,
    runtime::{
        GeometryUpdate, ObservationEvent, RecruitmentMatch, RecruitmentPool, Simulation,
        SimulationError,
    },
};

// Record cleanup notifications without changing the graph or its weights.
#[derive(Clone, Debug, Default, PartialEq)]
struct Recorder {
    cells: Vec<NeuronId>,
    edges: Vec<SynapseId>,
}

impl PlasticityRule for Recorder {
    fn accepts(&self, _: &Synapse, _: Polarity) -> bool {
        false
    }
    fn on_pre_arrival(&mut self, _: &mut Synapse, _: &Neuron, _: SimTime) {}
    fn on_post_spike(&mut self, _: &Neuron, _: &mut [Synapse], _: SimTime) {}
    fn on_synapse_removed(&mut self, id: SynapseId) {
        self.edges.push(id);
    }
    fn on_neuron_removed(&mut self, id: NeuronId) {
        self.cells.push(id);
    }
}

fn cell(id: u64, birth: u64) -> Neuron {
    let params = NeuronConfig {
        threshold: 1.0,
        reset_potential: 0.0,
        resting_potential: 0.0,
        refractory_period_us: 5,
        ..NeuronConfig::default()
    };
    Neuron::new(
        NeuronId(id),
        Position3D::ORIGIN,
        Polarity::Excitatory,
        None,
        params,
        SimTime(birth),
    )
    .unwrap()
}

fn contact(id: u64, source: u64, target: u64) -> Synapse {
    Synapse::new(
        SynapseId(id),
        NeuronId(source),
        NeuronId(target),
        Weight::new(1.5).unwrap(),
        100,
        true,
    )
    .unwrap()
}

fn graph() -> Simulation<Recorder> {
    let mut net = Network::new();
    for i in 0..4 {
        net.add_neuron(cell(i, 0)).unwrap();
    }
    net.add_synapse(contact(0, 0, 1)).unwrap();
    net.add_synapse(contact(1, 2, 3)).unwrap();
    Simulation::new(net, Recorder::default(), RuntimeConfig::default(), 5.).unwrap()
}

fn reject(sim: &mut Simulation<Recorder>, at: u64, plan: GeometryUpdate) {
    let before = sim.diagnostic_fork().unwrap();
    assert!(sim.apply_geometry(SimTime(at), plan).is_err());
    assert!(sim.same_replay_state(&before));
    assert_eq!(sim.event_log(), before.event_log());
    #[cfg(feature = "checkpoint")]
    sim.validate_checkpoint().unwrap();
}

#[test]
fn travelling_spikes_keep_emission_time_and_amplitude_and_can_be_overtaken() {
    let mut sim = graph();
    for t in [10, 30, 50] {
        sim.schedule_external_input(SimTime(t), NeuronId(0), 2.)
            .unwrap();
    }
    sim.run_until(SimTime(20)).unwrap();
    assert_eq!(sim.current_time(), SimTime(10));
    sim.apply_geometry(
        SimTime(20),
        GeometryUpdate {
            delays: vec![(SynapseId(0), 10)],
            ..Default::default()
        },
    )
    .unwrap();
    sim.update_synapse(SynapseId(0), |s| s.set_weight(Weight::new(0.5).unwrap()))
        .unwrap();
    assert_eq!(sim.current_time(), SimTime(20));
    assert_eq!(
        sim.network().neuron(NeuronId(0)).unwrap().last_spike(),
        Some(SimTime(10))
    );
    assert!(
        sim.schedule_external_input(SimTime(20), NeuronId(1), 2.)
            .is_err()
    );
    sim.run_until(SimTime(35)).unwrap();
    sim.apply_geometry(
        SimTime(35),
        GeometryUpdate {
            enabled: vec![(SynapseId(0), false)],
            ..Default::default()
        },
    )
    .unwrap();
    assert!(sim.has_pending_arrival(SynapseId(0)));
    #[cfg(feature = "checkpoint")]
    sim.validate_checkpoint().unwrap();
    let mut fork = sim.diagnostic_fork().unwrap();
    for state in [&mut sim, &mut fork] {
        state.run_until(SimTime(110)).unwrap();
        let arrivals: Vec<_> = state
            .event_log()
            .iter()
            .filter_map(|event| match event {
                ObservationEvent::SynapticArrival {
                    time, amplitude, ..
                } => Some((time.0, *amplitude)),
                _ => None,
            })
            .collect();
        assert_eq!(arrivals, vec![(40, 0.5), (110, 1.5)]);
        assert_eq!(
            state.network().neuron(NeuronId(1)).unwrap().last_spike(),
            Some(SimTime(110))
        );
        assert_eq!(
            state.network().neuron(NeuronId(0)).unwrap().spike_count(),
            3
        );
        assert!(!state.has_pending_arrival(SynapseId(0)));
    }
    assert!(sim.same_replay_state(&fork));
}

#[test]
fn removal_is_local_and_never_discards_deliveries_or_inputs() {
    let mut sim = graph();
    sim.schedule_external_input(SimTime(10), NeuronId(0), 2.)
        .unwrap();
    sim.schedule_external_input(SimTime(150), NeuronId(2), 2.)
        .unwrap();
    sim.run_until(SimTime(10)).unwrap();
    for i in 0..3 {
        assert!(sim.has_pending_neuron_event(NeuronId(i)));
    }
    assert!(!sim.has_pending_neuron_event(NeuronId(3)));
    assert!(!sim.has_pending_arrival(SynapseId(1)));
    let plan = |edge, cell| GeometryUpdate {
        remove_synapses: vec![SynapseId(edge)],
        removals: vec![NeuronId(cell)],
        ..Default::default()
    };
    reject(&mut sim, 20, plan(0, 0));
    reject(&mut sim, 20, plan(1, 2));
    reject(
        &mut sim,
        20,
        GeometryUpdate {
            removals: vec![NeuronId(3)],
            ..Default::default()
        },
    );
    sim.apply_geometry(SimTime(20), plan(1, 3)).unwrap();
    assert_eq!(sim.pending_event_count(), 2);
    assert_eq!(sim.plasticity_rule().edges, vec![SynapseId(1)]);
    assert_eq!(sim.plasticity_rule().cells, vec![NeuronId(3)]);
    sim.run_until(SimTime(110)).unwrap();
    sim.apply_geometry(SimTime(110), plan(0, 0)).unwrap();
    assert_eq!(sim.pending_event_count(), 1);
    sim.run_until(SimTime(150)).unwrap();
    assert_eq!(
        sim.network().neuron(NeuronId(2)).unwrap().last_spike(),
        Some(SimTime(150))
    );
    sim.network().validate_indices().unwrap();
}

#[test]
fn failed_birth_rolls_back_deletions_delays_time_and_clock_bookings() {
    let mut sim = graph();
    sim.schedule_external_input(SimTime(200), NeuronId(0), 2.)
        .unwrap();
    let mut birth = cell(4, 100);
    birth.set_intrinsic_current(1_000_000.).unwrap();
    let mut plan = GeometryUpdate {
        delays: vec![(SynapseId(0), 500)],
        enabled: vec![(SynapseId(0), false)],
        neurons: vec![birth],
        synapses: vec![contact(2, 4, 0), contact(3, 4, 99)],
        remove_synapses: vec![SynapseId(1)],
        removals: vec![NeuronId(3)],
    };
    reject(&mut sim, 100, plan.clone());
    plan.synapses.pop();
    sim.apply_geometry(SimTime(100), plan).unwrap();
    assert!(sim.next_intrinsic_spike(NeuronId(4)).unwrap() > SimTime(100));
    assert!(sim.has_pending_neuron_event(NeuronId(4)));
    assert_eq!(sim.network().synapse(SynapseId(0)).unwrap().delay_us(), 500);
    assert!(sim.network().synapse(SynapseId(2)).is_some());
    assert_eq!(sim.plasticity_rule().edges, vec![SynapseId(1)]);
    assert_eq!(sim.plasticity_rule().cells, vec![NeuronId(3)]);
    sim.network().validate_indices().unwrap();
    #[cfg(feature = "checkpoint")]
    sim.validate_checkpoint().unwrap();
}

#[test]
fn birth_in_silence_starts_local_clock_at_boundary() {
    let homeostasis = LocalHomeostasis::new(&HomeostasisConfig {
        enabled: true,
        update_interval_us: 100,
        ..Default::default()
    });
    let mut sim = Simulation::new(
        Network::new(),
        Recorder::default(),
        RuntimeConfig::default(),
        5.,
    )
    .unwrap()
    .with_homeostasis(homeostasis)
    .unwrap();
    sim.run_until(SimTime(1_000)).unwrap();
    reject(
        &mut sim,
        1_000,
        GeometryUpdate {
            neurons: vec![cell(4, 0)],
            ..Default::default()
        },
    );
    sim.apply_geometry(
        SimTime(1_000),
        GeometryUpdate {
            neurons: vec![cell(4, 1_000)],
            ..Default::default()
        },
    )
    .unwrap();
    let due = sim.next_homeostasis_update(NeuronId(4)).unwrap();
    assert!((1_001..=1_100).contains(&due.0));
    reject(
        &mut sim,
        1_000,
        GeometryUpdate {
            removals: vec![NeuronId(4)],
            ..Default::default()
        },
    );
    sim.run_until(due).unwrap();
    assert_eq!(
        sim.next_homeostasis_update(NeuronId(4)),
        Some(SimTime(due.0 + 100))
    );
}

#[test]
fn invalid_properties_or_unprocessed_timestamps_are_atomic_failures() {
    let mut sim = graph();
    sim.schedule_external_input(SimTime(40), NeuronId(0), 2.)
        .unwrap();
    let edit = GeometryUpdate {
        delays: vec![(SynapseId(1), 7)],
        ..Default::default()
    };
    reject(&mut sim, 40, edit.clone());
    reject(&mut sim, 41, edit.clone());
    sim.apply_geometry(SimTime(30), edit.clone()).unwrap();
    reject(&mut sim, 29, edit.clone());
    // A remove-and-add pair cannot replace a survivor under its old identity.
    reject(
        &mut sim,
        35,
        GeometryUpdate {
            removals: vec![NeuronId(2)],
            remove_synapses: vec![SynapseId(1)],
            neurons: vec![cell(2, 35)],
            ..Default::default()
        },
    );
    for pair in [
        (SynapseId(0), 0),
        (SynapseId(0), u64::MAX),
        (SynapseId(99), 1),
        (SynapseId(1), 8),
    ] {
        reject(
            &mut sim,
            35,
            GeometryUpdate {
                delays: vec![(SynapseId(1), 10), pair],
                ..Default::default()
            },
        );
    }
    reject(
        &mut sim,
        35,
        GeometryUpdate {
            remove_synapses: vec![SynapseId(0)],
            synapses: vec![contact(0, 1, 2)],
            ..Default::default()
        },
    );
}

#[test]
fn fixed_pool_memberships_survive_rejected_changes() {
    let mut sim = graph()
        .with_incoming_competition(&[NeuronId(0), NeuronId(1)])
        .unwrap();
    let plan = GeometryUpdate {
        enabled: vec![(SynapseId(0), false)],
        ..Default::default()
    };
    assert!(matches!(
        sim.apply_geometry(SimTime(1), plan),
        Err(SimulationError::Competition(_))
    ));
    assert_eq!(sim.current_time(), SimTime::ZERO);
    assert!(sim.network().synapse(SynapseId(0)).unwrap().is_enabled());
    let mut sim = graph()
        .with_recruitment_pools(vec![RecruitmentPool {
            members: vec![NeuronId(1)],
            minimum_sources: 1,
            match_rule: RecruitmentMatch::Overlap,
        }])
        .unwrap();
    reject(
        &mut sim,
        1,
        GeometryUpdate {
            remove_synapses: vec![SynapseId(0)],
            removals: vec![NeuronId(1)],
            ..Default::default()
        },
    );
}

#[test]
fn intrinsic_updates_apply_only_after_silent_observation_and_refresh_events() {
    let mut sim = graph();
    let id = NeuronId(1);
    sim.apply_intrinsic_currents(SimTime(10_000), &[(id, 200.)])
        .unwrap();
    let driven = sim.network().neuron(id).unwrap();
    assert_eq!(driven.last_update(), SimTime(10_000));
    assert_eq!(driven.membrane_potential(), 0.);
    let due = driven
        .predicted_intrinsic_spike_at(SimTime(10_000))
        .unwrap();
    assert_eq!(sim.next_event_time(), Some(due));
    let mut live = sim.diagnostic_fork().unwrap();
    live.run_until(due).unwrap();
    assert_eq!(live.network().neuron(id).unwrap().last_spike(), Some(due));
    let t = SimTime(11_000);
    assert!(t < due);
    let mut expected = sim.network().neuron(id).unwrap().clone();
    expected.advance_to(t).unwrap();
    sim.apply_intrinsic_currents(t, &[(id, 0.)]).unwrap();
    assert_eq!(sim.current_time(), t);
    assert_eq!(
        sim.network().neuron(id).unwrap().membrane_potential(),
        expected.membrane_potential()
    );
    assert!(expected.membrane_potential() > 0.);
    assert_eq!(sim.next_event_time(), None);
    assert_eq!(
        sim.network().neuron(NeuronId(3)).unwrap().last_update(),
        SimTime::ZERO
    );
    assert!(sim.schedule_external_input(t, id, 0.5).is_err());
    #[cfg(feature = "checkpoint")]
    sim.validate_checkpoint().unwrap();
}

#[test]
fn invalid_local_update_cannot_advance_time_or_leave_a_crossing() {
    let mut sim = graph();
    sim.schedule_external_input(SimTime(25_000), NeuronId(3), 0.5)
        .unwrap();
    for (time, other, current) in [
        (25_000, 2, 1.),
        (20_000, 1, 1.),
        (20_000, 2, f32::NAN),
        (20_000, 99, 1.),
    ] {
        let before = sim.diagnostic_fork().unwrap();
        assert!(
            sim.apply_intrinsic_currents(
                SimTime(time),
                &[(NeuronId(1), 200.), (NeuronId(other), current)]
            )
            .is_err()
        );
        assert!(sim.same_replay_state(&before));
        assert_eq!(sim.next_event_time(), Some(SimTime(25_000)));
    }
}
