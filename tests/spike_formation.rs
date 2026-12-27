#![cfg(feature = "development")]

use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime, SynapseId, continuous::ContinuousParams},
    development::{
        ActivityFormation, ActivityFormationConfig, ActivityFormationError, FormationSelection,
        SpikeFormation,
    },
    math::Position3D,
    ports::read_spike_traces,
    primitives::Weight,
    runtime::iterative::{IterativeConfig, IterativeExecution},
};

type Test = Result<(), Box<dyn std::error::Error>>;

fn tissue() -> Network {
    let mut net = Network::new();
    for (id, x) in [(7, 0.1), (12, 0.0), (33, 0.2), (60, 2.0)] {
        net.add_neuron(
            Neuron::new(
                NeuronId(id),
                Position3D::new(x, 0., 0.),
                Polarity::Excitatory,
                None,
                NeuronConfig::default(),
                SimTime::ZERO,
            )
            .unwrap(),
        )
        .unwrap();
    }
    net
}

fn config() -> ActivityFormationConfig {
    ActivityFormationConfig {
        radius: 0.5,
        candidates_per_target: 2,
        min_samples: 8,
        min_covariance: 0.02,
        max_new_synapses: 1,
        initial_weight: Weight::new(0.125).unwrap(),
        delay_us: 1000,
    }
}

#[test]
fn same_sampled_activity_selects_identical_edges_in_both_backends() -> Test {
    let base = tissue();
    let [a, b, tonic, far] = [7, 12, 33, 60].map(NeuronId);
    let pairs = [(tonic, b), (a, b), (a, b), (far, b), (b, b)];
    let fast = IterativeExecution::new_continuous(
        base.clone(),
        IterativeConfig::default(),
        ContinuousParams::default(),
    )?;
    let mut iterative = ActivityFormation::from_candidates(&fast, pairs, config())?;
    let mut spikes = SpikeFormation::from_candidates(&base, pairs, config())?;
    assert!(
        spikes
            .evidence()
            .all(|e| e.covariance().is_none() && !e.passes_threshold)
    );
    for i in 0..8 {
        // Each presentation is an independent episode with two observations.
        let mut net = base.clone();
        let first = SimTime(1);
        let second = SimTime(1001);
        net.neuron_mut(tonic)
            .unwrap()
            .integrate_input(first, 20.)?
            .unwrap();
        if i % 2 == 0 {
            net.neuron_mut(a)
                .unwrap()
                .integrate_input(first, 20.)?
                .unwrap();
            net.neuron_mut(far)
                .unwrap()
                .integrate_input(first, 20.)?
                .unwrap();
        }
        let before = read_spike_traces(&net, fast.neuron_ids(), first)?;
        spikes.sample(&net, first)?;
        assert_eq!(spikes.samples(), i);
        if i % 2 == 0 {
            net.neuron_mut(b)
                .unwrap()
                .integrate_input(second, 20.)?
                .unwrap();
        }
        spikes.sample(&net, second)?;
        spikes.end_recording();
        let after = read_spike_traces(&net, fast.neuron_ids(), second)?;
        iterative.observe_recording(&fast, &[before, after])?;
        assert_eq!(spikes.samples(), i + 1);
        assert!(spikes.evidence().eq(iterative.evidence()));
        assert_eq!(
            spikes.evidence().filter(|e| e.passes_threshold).count(),
            usize::from(i == 7)
        );
        assert_eq!(
            spikes.plan(&net, SynapseId(10), 2)?,
            iterative.plan(&fast, SynapseId(10), 2)?
        );
        if i < 7 {
            assert!(spikes.plan(&net, SynapseId(10), 2)?.is_empty());
        }
    }
    let readings: Vec<_> = spikes.evidence().collect();
    assert_eq!(readings.len(), 2);
    assert_eq!((readings[0].source, readings[0].target), (a, b));
    assert_eq!(readings[0].samples, 8);
    assert!((readings[0].covariance().unwrap() - 0.25).abs() < 1e-12);
    assert_eq!(readings[1].source, tonic);
    assert_eq!(readings[1].covariance(), Some(0.));
    assert!((readings[0].correlation.unwrap() - 1.).abs() < 1e-12);
    assert_eq!(readings[1].correlation, None);
    for mode in [
        FormationSelection::Correlation,
        FormationSelection::WeightedCovariance,
    ] {
        let p = spikes
            .clone()
            .with_selection(mode)
            .plan(&base, SynapseId(10), 2)?;
        let q = iterative
            .clone()
            .with_selection(mode)
            .plan(&fast, SynapseId(10), 2)?;
        assert_eq!(p, q);
        assert_eq!(p.synapses.len(), 1);
        assert_eq!((p.synapses[0].pre(), p.synapses[0].post()), (a, b));
    }
    let mut net = base.clone();
    let proposal = spikes.plan(&net, SynapseId(10), 2)?;
    assert_eq!(proposal.synapses.len(), 1);
    let edge = &proposal.synapses[0];
    assert_eq!((edge.id(), edge.pre(), edge.post()), (SynapseId(11), a, b));
    assert_eq!(net.synapse_count(), 0);
    assert!(spikes.plan(&net, SynapseId(10), 0)?.is_empty());
    assert!(matches!(
        spikes.plan(&net, SynapseId(u64::MAX), 1),
        Err(ActivityFormationError::SynapseIdExhausted)
    ));
    net.add_synapse(edge.clone())?;
    assert!(spikes.plan(&net, SynapseId(1), 2)?.is_empty());
    let control = spikes
        .clone()
        .with_selection(FormationSelection::Random { seed: 2 });
    let second = control.plan(&net, SynapseId(1), 1)?;
    assert_eq!(second.synapses.len(), 1);
    let edge = &second.synapses[0];
    assert_eq!(
        (edge.id(), edge.pre(), edge.post()),
        (SynapseId(12), tonic, b)
    );
    spikes.clear_window();
    assert_eq!(spikes.samples(), 0);
    assert!(spikes.plan(&base, SynapseId(1), 1)?.is_empty());
    Ok(())
}

#[test]
fn spiking_observation_is_atomic_on_invalid_time_or_removed_cell() -> Test {
    let mut net = tissue();
    let [a, b, x] = [7, 12, 99].map(NeuronId);
    for pair in [(a, x), (x, b)] {
        assert!(
            matches!(SpikeFormation::from_candidates(&net,[pair],config()), Err(ActivityFormationError::UnknownCell(id)) if id == x)
        );
    }
    assert!(matches!(
        SpikeFormation::from_candidates(
            &net,
            [(a, b)],
            ActivityFormationConfig {
                min_samples: 1,
                ..config()
            }
        ),
        Err(ActivityFormationError::InvalidConfig)
    ));
    let mut w = SpikeFormation::from_candidates(&net, [(a, b)], config())?;
    w.sample(&net, SimTime::ZERO)?;
    net.neuron_mut(a)
        .unwrap()
        .integrate_input(SimTime(10), 2.)?;
    for t in [0, 1, 9] {
        assert!(matches!(
            w.sample(&net, SimTime(t)),
            Err(ActivityFormationError::RepeatedOrEarlierTime)
        ));
    }
    assert_eq!(w.samples(), 0);
    w.sample(&net, SimTime(10))?;
    assert_eq!(w.samples(), 1);
    let live = net.clone();
    net.remove_neuron(b)?;
    assert!(
        matches!(w.plan(&net,SynapseId(1),1),Err(ActivityFormationError::UnknownCell(id)) if id==b)
    );
    assert!(
        matches!(w.sample(&net,SimTime(11)),Err(ActivityFormationError::UnknownCell(id)) if id==b)
    );
    assert_eq!(w.samples(), 1);
    w.sample(&live, SimTime(11))?;
    assert_eq!(w.samples(), 2);
    Ok(())
}
