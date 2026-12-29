#![cfg(feature = "development")]

use nerva::{
    config::NeuronConfig,
    core::{
        Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId,
        continuous::ContinuousParams,
    },
    development::{ActivityFormation, ActivityFormationConfig, ActivityFormationError},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{IterativeConfig, IterativeExecution, RoutingConfig},
};

#[test]
fn lagged_activity_selects_correlated_source_over_a_tonic_decoy()
-> Result<(), Box<dyn std::error::Error>> {
    let [a, b, tonic, driver] = [1, 2, 3, 4].map(NeuronId);
    let mut network = Network::new();
    for (id, x) in [(a, 0.1), (b, 0.0), (tonic, 0.2), (driver, 5.0)] {
        network.add_neuron(Neuron::new(
            id,
            Position3D::new(x, 0.0, 0.0),
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    network.add_synapse(Synapse::new(
        SynapseId(10),
        driver,
        b,
        Weight::new(0.4)?,
        1,
        true,
    )?)?;
    let mut execution = IterativeExecution::new_continuous(
        network,
        IterativeConfig {
            routing: RoutingConfig::soft(0.0, 0.5),
            persistent_state: true,
            ..Default::default()
        },
        ContinuousParams::default(),
    )?;
    execution.tick_inference(&[(tonic, 0.9)])?;

    let config = ActivityFormationConfig {
        radius: 1.0,
        candidates_per_target: 2,
        min_samples: 8,
        min_covariance: 0.001,
        max_new_synapses: 1,
        initial_weight: Weight::new(0.1)?,
        delay_us: 1,
    };
    let mut formation = ActivityFormation::new(&execution, &[b], config)?;
    let mut recorded = ActivityFormation::from_candidates(
        &execution,
        [(tonic, b), (a, b), (driver, b), (b, b), (a, b)],
        config,
    )?;
    let mut restricted =
        ActivityFormation::from_candidates(&execution, [(tonic, b), (driver, b), (b, b)], config)?;
    assert!(matches!(
        ActivityFormation::from_candidates(&execution, [(NeuronId(5), b)], config),
        Err(ActivityFormationError::UnknownCell(NeuronId(5)))
    ));
    assert!(matches!(
        ActivityFormation::from_candidates(&execution, [(a, NeuronId(5))], config),
        Err(ActivityFormationError::UnknownCell(NeuronId(5)))
    ));
    let mut history = vec![execution.outputs().to_vec()];
    let mut nearest = ActivityFormation::new(
        &execution,
        &[b],
        ActivityFormationConfig {
            candidates_per_target: 1,
            ..config
        },
    )?;
    let paired = [(tonic, 0.9), (a, 0.9), (driver, 0.9)];
    let baseline = [(tonic, 0.9)];
    for sample in 0..12 {
        execution.tick_inference(if sample % 2 == 0 { &paired } else { &baseline })?;
        history.push(execution.outputs().to_vec());
        formation.observe(&execution)?;
        nearest.observe(&execution)?;
    }
    assert!(matches!(
        formation.observe(&execution),
        Err(ActivityFormationError::RepeatedOrEarlierTime),
    ));
    let id_floor = SynapseId(20);
    recorded.observe_recording(&execution, &history)?;
    restricted.observe_recording(&execution, &history)?;
    assert_eq!(recorded.samples(), formation.samples());
    assert_eq!(recorded.samples(), 12);
    assert!(restricted.plan(&execution, id_floor, 4)?.is_empty());
    let mut damaged = history.clone();
    damaged[9][execution.edges().row_of(b).unwrap()] = f32::NAN;
    for invalid in [&damaged[..], &history[..1], &[vec![0.], vec![0.]][..]] {
        assert!(matches!(
            recorded.observe_recording(&execution, invalid),
            Err(ActivityFormationError::InvalidActivity)
        ));
        assert_eq!(recorded.samples(), 12);
    }
    assert!(formation.plan(&execution, id_floor, 0)?.is_empty());
    let plan = formation.plan(&execution, id_floor, 4)?;
    assert_eq!(plan, recorded.plan(&execution, id_floor, 4)?);
    assert_eq!(plan, nearest.plan(&execution, id_floor, 4)?);
    assert_eq!(plan.synapses.len(), 1);
    let edge = &plan.synapses[0];
    assert_eq!((edge.id(), edge.pre(), edge.post()), (SynapseId(21), a, b));
    assert!(plan.neurons.is_empty());
    assert_eq!(execution.network().synapse_count(), 1);

    // A lower id changes the row numbers of all surviving candidates.
    let mut before_insertion = recorded.clone();
    let mut shifted = IterativeExecution::new_continuous(
        execution.network().clone(),
        IterativeConfig::default(),
        ContinuousParams::default(),
    )?;
    let mut edit = nerva::runtime::iterative::StructuralPlan::default();
    edit.neurons.push(Neuron::new(
        NeuronId(0),
        Position3D::ORIGIN,
        Polarity::Excitatory,
        None,
        NeuronConfig::default(),
        SimTime::ZERO,
    )?);
    edit.removed_neurons.push(tonic);
    edit.apply(&mut shifted)?;
    assert!(matches!(
        before_insertion.plan(&shifted, id_floor, 4),
        Err(ActivityFormationError::LayoutChanged(_))
    ));
    before_insertion.rebind_survivors(&shifted);
    assert_eq!(before_insertion.samples(), 12);
    assert_eq!(before_insertion.plan(&shifted, id_floor, 4)?, plan);
    let mut delete_source = nerva::runtime::iterative::StructuralPlan::default();
    delete_source.removed_neurons.push(a);
    delete_source.apply(&mut shifted)?;
    before_insertion.rebind_survivors(&shifted);
    assert!(before_insertion.plan(&shifted, id_floor, 4)?.is_empty());
    plan.apply(&mut execution)?;
    assert!(formation.plan(&execution, id_floor, 4)?.is_empty());
    formation.clear_window();
    assert!(formation.plan(&execution, id_floor, 4)?.is_empty());
    Ok(())
}

#[test]
fn independent_recordings_never_link_the_end_to_the_next_start()
-> Result<(), Box<dyn std::error::Error>> {
    let (a, b) = (NeuronId(8), NeuronId(11));
    let mut graph = Network::new();
    for (id, x) in [(a, 0.), (b, 4.)] {
        graph.add_neuron(Neuron::new(
            id,
            Position3D::new(x, 0., 0.),
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    let lane = IterativeExecution::new_continuous(
        graph,
        IterativeConfig::default(),
        ContinuousParams::default(),
    )?;
    let config = ActivityFormationConfig {
        radius: 5.,
        candidates_per_target: 1,
        min_samples: 2,
        min_covariance: 0.01,
        max_new_synapses: 1,
        initial_weight: Weight::new(0.1)?,
        delay_us: 1,
    };
    let mut local = ActivityFormation::from_candidates(&lane, [(a, b)], config)?;
    let mut joined = local.clone();
    let mut too_far = ActivityFormation::from_candidates(
        &lane,
        [(a, b)],
        ActivityFormationConfig {
            radius: 1.,
            ..config
        },
    )?;
    let x = vec![1., 0.];
    let y = vec![0., 1.];
    let zero = vec![0., 0.];
    let first = vec![zero.clone(), x];
    let second = vec![y, zero];
    local.observe_recording(&lane, &first)?;
    local.observe_recording(&lane, &second)?;
    assert_eq!(local.samples(), 2);
    assert!(local.plan(&lane, SynapseId(0), 1)?.is_empty());
    let mut batch = local.clone();
    batch.clear_window();
    let states = [
        first[0].clone(),
        second[0].clone(),
        first[1].clone(),
        second[1].clone(),
    ]
    .concat();
    let mut damaged = states.clone();
    damaged[7] = f32::NAN;
    for (count, data) in [
        (2, &damaged[..]),
        (2, &states[..7]),
        (2, &states[..4]),
        (0, &states),
        (usize::MAX, &states),
    ] {
        assert!(matches!(
            batch.observe_batch(&lane, data, count),
            Err(ActivityFormationError::InvalidActivity)
        ));
        assert_eq!(batch.samples(), 0);
    }
    batch.observe_batch(&lane, &states, 2)?;
    assert_eq!(batch.samples(), local.samples());
    assert_eq!(
        batch.plan(&lane, SynapseId(0), 1)?,
        local.plan(&lane, SynapseId(0), 1)?
    );
    let contiguous = [first, second].concat();
    joined.observe_recording(&lane, &contiguous)?;
    too_far.observe_recording(&lane, &contiguous)?;
    assert_eq!(joined.samples(), 3);
    assert_eq!(joined.plan(&lane, SynapseId(0), 1)?.synapses.len(), 1);
    assert!(too_far.plan(&lane, SynapseId(0), 1)?.is_empty());
    local.clear_window();
    assert_eq!(local.samples(), 0);
    Ok(())
}

#[test]
fn separate_centering_removes_between_recording_offsets_and_controls_keep_budgets()
-> Result<(), Box<dyn std::error::Error>> {
    use nerva::development::FormationSelection;
    use std::collections::BTreeSet;

    let [a, b, x, y] = [1, 2, 3, 4].map(NeuronId);
    let mut graph = Network::new();
    for id in [a, b, x, y] {
        graph.add_neuron(Neuron::new(
            id,
            Position3D::new(id.get() as f32, 0., 0.),
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    let lane = IterativeExecution::new_continuous(
        graph,
        IterativeConfig::default(),
        ContinuousParams::default(),
    )?;
    let config = ActivityFormationConfig {
        radius: 5.,
        candidates_per_target: 2,
        min_samples: 4,
        min_covariance: 0.01,
        max_new_synapses: 2,
        initial_weight: Weight::new(0.1)?,
        delay_us: 1,
    };
    let mut pooled = ActivityFormation::from_candidates(
        &lane,
        [(a, x), (b, x), (a, y), (b, y), (y, y)],
        config,
    )?;
    let mut within = pooled.clone().centered_per_recording();
    let floor = SynapseId(10);
    let random = FormationSelection::Random { seed: 3 };
    for window in [&mut pooled, &mut within] {
        window.observe_recording(&lane, &vec![vec![0.; 4]; 3])?;
        assert!(
            window
                .clone()
                .with_selection(random)
                .plan(&lane, floor, 2)?
                .is_empty()
        );
        window.observe_recording(&lane, &vec![vec![1.; 4]; 3])?;
    }
    assert_eq!(pooled.samples(), 4);
    assert_eq!(within.samples(), 4);
    assert_eq!(pooled.plan(&lane, floor, 2)?.synapses.len(), 2);
    assert!(within.plan(&lane, floor, 2)?.is_empty());
    assert_eq!(
        within
            .clone()
            .with_selection(random)
            .plan(&lane, floor, 2)?
            .synapses
            .len(),
        2
    );
    assert!(
        within
            .clone()
            .with_selection(FormationSelection::RandomSource { seed: 1 })
            .plan(&lane, floor, 2)?
            .is_empty()
    );

    // x follows a, y follows b at half the amplitude.
    let series = vec![
        vec![1., 0., 0., 0.],
        vec![0., 1., 1., 0.],
        vec![1., 0., 0., 0.5],
    ];
    within.clear_window();
    for _ in 0..2 {
        within.observe_recording(&lane, &series)?;
    }
    let plan = within.plan(&lane, floor, 10)?;
    let mut batched = within.clone();
    batched.clear_window();
    let states: Vec<f32> = series
        .iter()
        .flat_map(|row| row.iter().chain(row))
        .copied()
        .collect();
    batched.observe_batch(&lane, &states, 2)?;
    assert_eq!(batched.samples(), within.samples());
    assert_eq!(batched.plan(&lane, floor, 10)?, plan);

    // Independent recordings of two and one transitions. A non-finite
    // placeholder in the unused last row cannot affect either window.
    let mut prefixes = batched.clone();
    prefixes.clear_window();
    let mut truncated = prefixes.clone();
    truncated.observe_recording(&lane, &series)?;
    truncated.observe_recording(&lane, &series[..2])?;
    let mut padded = states.clone();
    *padded.last_mut().unwrap() = f32::NAN;
    for lengths in [&[][..], &[1, 0], &[3, 1], &[2, 2]] {
        assert!(
            prefixes
                .observe_batch_prefixes(&lane, &padded, lengths)
                .is_err()
        );
        assert_eq!(prefixes.samples(), 0);
    }
    prefixes.observe_batch_prefixes(&lane, &padded, &[2, 1])?;
    assert_eq!(prefixes.samples(), 3);
    assert_eq!(
        prefixes.plan(&lane, floor, 10)?,
        truncated.plan(&lane, floor, 10)?
    );
    assert_eq!(
        plan.synapses
            .iter()
            .map(|s| (s.pre(), s.post()))
            .collect::<Vec<_>>(),
        [(a, x), (b, y)]
    );
    let mut targets = BTreeSet::new();
    let mut sources = BTreeSet::new();
    for seed in 0..32 {
        let control = |choice| within.clone().with_selection(choice).plan(&lane, floor, 1);
        let target = control(FormationSelection::RandomTarget { seed })?;
        let source = control(FormationSelection::RandomSource { seed })?;
        let both = control(FormationSelection::Random { seed })?;
        assert_eq!(both, control(FormationSelection::Random { seed })?);
        assert_eq!(both.synapses.len(), 1);
        assert_eq!(both.synapses[0].id(), SynapseId(11));
        let t = &target.synapses[0];
        let s = &source.synapses[0];
        assert!([(a, x), (b, y)].contains(&(t.pre(), t.post())));
        assert_eq!(s.post(), x);
        assert_eq!(both.synapses[0].post(), t.post());
        targets.insert(t.post());
        sources.insert(s.pre());
    }
    assert_eq!(targets, BTreeSet::from([x, y]));
    assert_eq!(sources, BTreeSet::from([a, b]));
    Ok(())
}

#[test]
fn normalizing_covariance_selects_the_consistent_source_without_relaxing_the_threshold()
-> Result<(), Box<dyn std::error::Error>> {
    use nerva::development::FormationSelection::{Correlation, Covariance, WeightedCovariance};

    let [a, b, x, y] = [1, 2, 3, 4].map(NeuronId);
    let mut network = Network::new();
    for id in [a, b, x, y] {
        network.add_neuron(Neuron::new(
            id,
            Position3D::new(0.0, 0.0, 0.0),
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    let lane = IterativeExecution::new_continuous(
        network,
        IterativeConfig::default(),
        ContinuousParams::default(),
    )?;
    let config = ActivityFormationConfig {
        radius: 1.,
        candidates_per_target: 2,
        min_samples: 4,
        min_covariance: 0.01,
        max_new_synapses: 2,
        initial_weight: Weight::new(0.1)?,
        delay_us: 1,
    };
    let candidates = [(a, x), (b, x), (a, y)];
    let mut window = ActivityFormation::from_candidates(&lane, candidates, config)?;
    let recording = vec![
        vec![0., 0., 0., 0.],
        vec![0.75, 0., 0., 1.],
        vec![0., 0., 1., 1.],
        vec![0.75, 2., 0., 1.],
        vec![0., 0., 1., 1.],
    ];
    window.observe_recording(&lane, &recording)?;
    let e = window.evidence().collect::<Vec<_>>();
    assert_eq!(e[0].covariance(), Some(0.1875));
    assert_eq!(e[0].correlation, Some(1.));
    assert_eq!(e[1].covariance(), Some(0.25));
    assert!((e[1].correlation.unwrap() - 1. / 3f64.sqrt()).abs() < 1e-14);
    assert_eq!(e[2].correlation, None);
    for (mode, chosen) in [(Covariance, b), (Correlation, a), (WeightedCovariance, a)] {
        let rank = window.clone().with_selection(mode);
        assert_eq!(rank.evidence().collect::<Vec<_>>(), e);
        let plan = rank.plan(&lane, SynapseId(0), 2)?;
        assert_eq!(plan.synapses.len(), 1);
        assert_eq!(
            (plan.synapses[0].pre(), plan.synapses[0].post()),
            (chosen, x)
        );
        let mut strict = ActivityFormation::from_candidates(
            &lane,
            candidates,
            ActivityFormationConfig {
                min_covariance: 0.20,
                ..config
            },
        )?
        .with_selection(mode);
        strict.observe_recording(&lane, &recording)?;
        assert_eq!(strict.plan(&lane, SynapseId(0), 1)?.synapses[0].pre(), b);
    }
    let mut centered = window.clone().centered_per_recording();
    for shift in [0., 100.] {
        let rows = recording
            .iter()
            .map(|r| r.iter().map(|x| x + shift).collect())
            .collect::<Vec<Vec<_>>>();
        centered.observe_recording(&lane, &rows)?;
    }
    for (p, q) in centered.evidence().zip(e) {
        // Translating the second segment changes rounding in its running mean.
        assert!((p.covariance().unwrap() - q.covariance().unwrap()).abs() < 1e-14);
        match (p.correlation, q.correlation) {
            (Some(x), Some(y)) => assert!((x - y).abs() < 1e-14),
            (x, y) => assert_eq!(x, y),
        }
    }
    window.clear_window();
    assert!(window.evidence().all(|e| e.correlation.is_none()));
    Ok(())
}
