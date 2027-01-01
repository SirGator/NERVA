//! E-23: structural edits after repeated native counterfactual observations.
use std::error::Error;

use nerva::{
    config::{NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::NoPlasticity,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use serde_json::json;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const TARGET: NeuronId = NeuronId(3);
const DECISION: SimTime = SimTime(2);

#[derive(Clone, Copy)]
struct Trial {
    sources: [bool; 2],
    direct_drive: bool,
    expected: Option<bool>,
}

#[derive(Clone, Copy)]
struct Comparison {
    with_correct: bool,
    without_correct: bool,
}

fn empty_graph() -> Result<Network> {
    let mut network = Network::new();
    for id in [NeuronId(1), NeuronId(2), TARGET] {
        network.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig {
                resting_potential: 0.0,
                reset_potential: 0.0,
                threshold: 1.0,
                refractory_period_us: 0,
                ..NeuronConfig::default()
            },
            SimTime::ZERO,
        )?)?;
    }
    Ok(network)
}

fn add(network: &mut Network, id: SynapseId) -> Result<()> {
    network.add_synapse(Synapse::new(
        id,
        NeuronId(id.0),
        TARGET,
        Weight::new(1.0)?,
        1,
        false,
    )?)?;
    Ok(())
}

fn replay(network: Network, trial: Trial, id: SynapseId) -> Result<(bool, bool)> {
    let mut runtime = Simulation::new(network, NoPlasticity, RuntimeConfig::default(), 1.0)?;
    for (source, fires) in [NeuronId(1), NeuronId(2)].into_iter().zip(trial.sources) {
        if fires {
            runtime.schedule_external_input(SimTime(1), source, 1.0)?;
        }
    }
    if trial.direct_drive {
        runtime.schedule_external_input(DECISION, TARGET, 1.0)?;
    }
    runtime.run_until(DECISION)?;
    let mut spike = false;
    let mut arrived = false;
    for event in runtime.event_log() {
        match *event {
            ObservationEvent::SynapticArrival {
                synapse_id,
                target: TARGET,
                time: DECISION,
                amplitude,
                ..
            } if synapse_id == id && amplitude != 0.0 => arrived = true,
            ObservationEvent::SpikeEmitted(spike_event)
                if spike_event.neuron_id == TARGET && spike_event.time == DECISION =>
            {
                spike = true
            }
            _ => {}
        }
    }
    Ok((spike, arrived))
}

fn compare(graph: &Network, candidate: SynapseId, trial: Trial) -> Result<Option<Comparison>> {
    let Some(expected) = trial.expected else {
        return Ok(None);
    };
    let mut with = graph.clone();
    if with.synapse(candidate).is_none() {
        add(&mut with, candidate)?;
    }
    let (with_spike, arrived) = replay(with, trial, candidate)?;
    if !arrived {
        return Ok(None);
    }
    let mut without = graph.clone();
    if without.synapse(candidate).is_some() {
        without.remove_synapse(candidate)?;
    }
    let (without_spike, _) = replay(without, trial, candidate)?;
    Ok(Some(Comparison {
        with_correct: with_spike == expected,
        without_correct: without_spike == expected,
    }))
}

struct Structure {
    graph: Network,
    streaks: [u8; 2],
}

impl Structure {
    fn new(graph: Network) -> Self {
        Self {
            graph,
            streaks: [0; 2],
        }
    }

    fn observe(&mut self, candidate: SynapseId, trial: Trial) -> Result<bool> {
        let exists = self.graph.synapse(candidate).is_some();
        let vote = compare(&self.graph, candidate, trial)?.is_some_and(|comparison| {
            comparison.with_correct && comparison.without_correct == exists
        });
        let streak = &mut self.streaks[candidate.0 as usize - 1];
        *streak = if vote { *streak + 1 } else { 0 };
        if *streak < 3 {
            return Ok(false);
        }
        if exists {
            self.graph.remove_synapse(candidate)?;
        } else {
            add(&mut self.graph, candidate)?;
        }
        self.streaks.fill(0);
        Ok(true)
    }
}

fn expect_three(structure: &mut Structure, candidate: SynapseId, trial: Trial) -> Result<()> {
    for expected in [false, false, true] {
        assert_eq!(structure.observe(candidate, trial)?, expected);
    }
    Ok(())
}

fn main() -> Result<()> {
    let first = SynapseId(1);
    let second = SynapseId(2);
    let needed = Trial {
        sources: [true, false],
        direct_drive: false,
        expected: Some(true),
    };
    let redundant = Trial {
        direct_drive: true,
        ..needed
    };
    let inactive = Trial {
        sources: [false, false],
        expected: Some(false),
        ..needed
    };

    let mut structure = Structure::new(empty_graph()?);
    expect_three(&mut structure, first, needed)?;
    for _ in 0..2 {
        assert!(!structure.observe(first, redundant)?);
    }
    assert!(!structure.observe(
        first,
        Trial {
            expected: None,
            ..redundant
        }
    )?);
    for _ in 0..2 {
        assert!(!structure.observe(first, redundant)?);
    }
    for _ in 0..65_536 {
        assert!(!structure.observe(first, inactive)?);
    }
    assert!(structure.graph.synapse(first).is_some());
    assert!(!structure.observe(first, redundant)?);
    assert!(!structure.observe(first, needed)?);
    assert!(replay(structure.graph.clone(), needed, first)?.0);
    expect_three(&mut structure, first, redundant)?;
    assert!(structure.graph.synapse(first).is_none());
    expect_three(&mut structure, first, needed)?;
    assert!(structure.graph.synapse(first).is_some());

    let shared = Trial {
        sources: [true, true],
        ..needed
    };
    let mut graph = empty_graph()?;
    add(&mut graph, first)?;
    add(&mut graph, second)?;
    for candidate in [first, second] {
        let comparison = compare(&graph, candidate, shared)?.unwrap();
        assert!(comparison.with_correct && comparison.without_correct);
    }
    assert!(!replay(empty_graph()?, shared, first)?.0);
    let mut sequential = Structure::new(graph);
    expect_three(&mut sequential, first, shared)?;
    for _ in 0..3 {
        assert!(!sequential.observe(second, shared)?);
    }
    assert!(sequential.graph.synapse(second).is_some());
    assert!(replay(sequential.graph, shared, second)?.0);

    println!(
        "{}",
        json!({
            "confirmation_count": 3,
            "inactive_windows": 65_536,
            "rare_contact_retained": true,
            "repeated_redundancy_removed_contact": true,
            "repeated_need_reformed_contact": true,
            "both_single_cuts_correct": true,
            "simultaneous_cut_correct": false,
            "sequential_cut_correct": true
        })
    );
    Ok(())
}
