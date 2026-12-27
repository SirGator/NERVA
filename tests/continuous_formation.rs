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
        formation.observe(&execution)?;
        nearest.observe(&execution)?;
    }
    assert!(matches!(
        formation.observe(&execution),
        Err(ActivityFormationError::RepeatedOrEarlierTime),
    ));
    let id_floor = SynapseId(20);
    assert!(formation.plan(&execution, id_floor, 0)?.is_empty());
    let plan = formation.plan(&execution, id_floor, 4)?;
    assert_eq!(plan, nearest.plan(&execution, id_floor, 4)?);
    assert_eq!(plan.synapses.len(), 1);
    let edge = &plan.synapses[0];
    assert_eq!((edge.id(), edge.pre(), edge.post()), (SynapseId(21), a, b));
    assert!(plan.neurons.is_empty());
    assert_eq!(execution.network().synapse_count(), 1);

    plan.apply(&mut execution)?;
    assert!(formation.plan(&execution, id_floor, 4)?.is_empty());
    formation.clear_window();
    assert!(formation.plan(&execution, id_floor, 4)?.is_empty());
    Ok(())
}
