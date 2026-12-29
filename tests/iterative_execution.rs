//! The second execution mode over the same graph as the event-driven runtime.

use std::collections::BTreeMap;

use nerva::{
    config::NeuronConfig,
    core::{
        Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId,
        continuous::{Activation, ContinuousParams},
    },
    framework::layered::{ConnectionPlan, LayerSpec, LayeredPlan},
    math::Position3D,
    primitives::Weight,
    runtime::iterative::{
        HaltReason, HaltingConfig, HaltingDecision, HaltingMode, IterativeConfig, IterativeError,
        IterativeExecution, RoutingConfig, SignalChannel, SynapticReadGate, SynapticWriteGate,
        TransmissionDynamics, WriteDamping, logistic,
    },
};

fn neuron(id: u64, polarity: Polarity) -> Neuron {
    Neuron::new(
        NeuronId(id),
        Position3D::new(id as f32, 0.0, 0.0),
        polarity,
        None,
        NeuronConfig::default(),
        SimTime::ZERO,
    )
    .expect("valid neuron")
}

fn synapse(id: u64, pre: u64, post: u64) -> Synapse {
    Synapse::new(
        SynapseId(id),
        NeuronId(pre),
        NeuronId(post),
        Weight::new(0.5).expect("valid magnitude"),
        1,
        true,
    )
    .expect("valid synapse")
}

/// Two layers of one neuron with a forward and a backward connection.
fn cyclic_network() -> Network {
    let mut network = Network::new();
    network
        .add_neuron(neuron(1, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_neuron(neuron(2, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_synapse(synapse(1, 1, 2))
        .expect("endpoints exist");
    network
        .add_synapse(synapse(2, 2, 1))
        .expect("endpoints exist");
    network
}

fn config(steps: u32) -> IterativeConfig {
    IterativeConfig {
        step_us: 1_000,
        halting: HaltingConfig::fixed(steps),
        ..IterativeConfig::default()
    }
}

#[test]
fn every_connection_reads_the_previous_step() {
    let mut execution = IterativeExecution::new(cyclic_network(), config(3)).expect("valid graph");
    let used_gates = execution.gates().as_ptr();

    let first = execution
        .step(&[(NeuronId(1), 10.0)])
        .expect("step executes");

    assert_eq!(first.step, 1);
    assert_eq!(first.time, SimTime::from_micros(1_000));
    assert_eq!(first.active_edges, 2);
    assert_eq!(first.aggregated_edges, 2);
    assert_eq!(first.gates.as_ptr(), used_gates);
    assert_eq!(
        first.gates,
        vec![1.0, 1.0],
        "static routing records full gates"
    );
    assert!(
        execution.outputs()[0] > 0.0,
        "external input reaches layer 0"
    );
    assert_eq!(
        execution.outputs()[1],
        0.0,
        "layer 1 still reads the previous output of layer 0"
    );

    let second = execution.step(&[]).expect("step executes");
    assert_eq!(second.step, 2);
    assert!(
        execution.outputs()[1] > 0.0,
        "the forward connection acts one step later"
    );

    let before_feedback = execution.outputs()[0];
    execution.step(&[]).expect("step executes");
    assert!(
        execution.outputs()[0] > before_feedback,
        "the backward connection re-activates layer 0 with the changed state"
    );
}

#[test]
fn runs_are_deterministic() {
    let input = [(NeuronId(1), 7.5)];

    let mut first = IterativeExecution::new(cyclic_network(), config(4)).expect("valid graph");
    let mut second = IterativeExecution::new(cyclic_network(), config(4)).expect("valid graph");

    assert_eq!(
        first.run(&input).expect("run completes"),
        second.run(&input).expect("run completes")
    );
}

#[test]
fn neutral_local_gate_matches_explicit_half_writes_at_each_boundary() {
    let gate = SynapticWriteGate::new([0.0; 4]).unwrap();
    let mut local =
        IterativeExecution::new_continuous(cyclic_network(), config(3), Default::default()).unwrap();
    let mut explicit = local.continuous_template().unwrap().spawn(0).unwrap();
    explicit.set_synaptic_trace_read(true);
    for (id, drive) in [(1, 0.8), (2, 0.5), (1, -0.75), (2, 0.4)] {
        let input = [(NeuronId(id), drive)];
        let previous = explicit.outputs().to_vec();
        let report = explicit.run_inference(&input).unwrap();
        let current = explicit.outputs().to_vec();
        explicit.advance_synaptic_trace(&previous, &current, 0.99, 0.5).unwrap();
        assert_eq!(local.run_gated_trace(&input, 0.99, gate).unwrap(), report);
        assert_eq!(local.outputs(), current);
        assert_eq!(local.synaptic_trace(), explicit.synaptic_trace());
    }
    assert!(local.synaptic_trace().iter().any(|&s| s != 0.0));
    let time = local.state().time();
    for retention in [f32::NAN, -0.01, 1.01] {
        assert!(local.run_gated_trace(&[], retention, gate).is_err());
        assert_eq!(local.state().time(), time);
        assert_eq!(local.synaptic_trace(), explicit.synaptic_trace());
    }
}

#[test]
fn observed_writes_use_the_old_trace_and_report_before_clipping() -> Result<(), IterativeError> {
    use WriteDamping::*;
    let mut network = Network::new();
    for (id, sign) in [
        (1, Polarity::Excitatory),
        (2, Polarity::Inhibitory),
        (3, Polarity::Excitatory),
        (4, Polarity::Excitatory),
    ] {
        network.add_neuron(neuron(id, sign))?;
    }
    for (id, pre, post) in [(1, 1, 3), (2, 2, 3), (3, 4, 3), (4, 4, 2)] {
        network.add_synapse(synapse(id, pre, post))?;
    }
    network
        .synapse_mut(SynapseId(4))
        .unwrap()
        .set_enabled(false);
    let mut lane = IterativeExecution::new_continuous(network, config(1), linear_params())?;
    lane.set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)]))?;
    lane.step(&[(NeuronId(1), 0.73), (NeuronId(2), 0.23), (NeuronId(4), 1.0)])?;
    let template = lane.continuous_template()?;
    let base = SynapticWriteGate::new([-0.5, 1.0, 0.25, 0.1])?;
    assert_eq!(base.damping(), Off);
    let input = [(NeuronId(3), 2.0), (NeuronId(2), 0.5)];
    for old in [[0.9, -0.9, 0.3, 0.4], [-0.03, 0.07, 0.0, 0.0], [0.0; 4]] {
        lane.set_synaptic_trace(old.to_vec())?;
        let point = lane.continuous_replay_point()?;
        for rule in [Off, Half, Agreement, Depression] {
            let gate = base.with_damping(rule);
            assert_eq!(gate.damping(), rule);
            assert_eq!(gate.coefficients(), base.coefficients());
            let mut observed = template.spawn_from_replay(&point)?;
            let mut direct = template.spawn_from_replay(&point)?;
            let mut writes = Vec::new();
            let report =
                observed.run_gated_trace_observed(&input, 1.0, gate, |i, s, u, change| {
                    writes.push((i, s, u, change));
                })?;
            assert_eq!(report, direct.run_gated_trace(&input, 1.0, gate)?);
            assert_eq!(observed.outputs(), direct.outputs());
            assert_eq!(observed.write_depression(), direct.write_depression());
            assert_eq!(observed.write_depression().is_empty(), rule != Depression);
            assert_eq!(writes.len(), old.len());
            let y = observed.outputs()[2].clamp(-1.0, 1.0);
            for (i, (edge, s, u, change)) in writes.into_iter().enumerate() {
                assert_eq!((edge, s), (i, old[i]));
                let x = [0.73, -0.23, 0.0, 0.0][i];
                let e = x * y;
                let z = s / (0.001 + s.abs());
                let strength = logistic(-0.5 + e.abs() + 0.25 * z.abs() + 0.1 * e * z);
                let raw = strength * (0.225 * x * y);
                assert_eq!(u.to_bits(), raw.to_bits());
                let expected = match rule {
                    Half => raw / 2.0,
                    Agreement if raw * s > 0.0 => raw / (1.0 + s.abs() / 0.01),
                    _ => raw,
                };
                assert_eq!(change.to_bits(), expected.to_bits());
                let trace = (s + expected).clamp(-0.9, 0.9).to_bits();
                assert_eq!(observed.synaptic_trace()[i].to_bits(), trace);
                assert_eq!(direct.synaptic_trace()[i].to_bits(), trace);
            }
        }
    }
    Ok(())
}

#[test]
fn depression_tracks_attempts_recovers_on_silence_and_replays() -> Result<(), IterativeError> {
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(2), Default::default())?;
    let template = lane.continuous_template()?;
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    let input = [(NeuronId(1), 0.8), (NeuronId(2), 0.3)];
    let mut expected = [0.0; 2];
    for _ in 0..4 {
        lane.run_gated_trace_observed(&input, 0.99, gate, |i, _, raw, change| {
            let d = expected[i];
            assert_eq!(change, (1.0 - d) * raw);
            let q = raw.abs() / (0.01 + raw.abs());
            expected[i] = (15.0 / 16.0) * (d + (1.0 - d) * q);
        })?;
        assert_eq!(lane.write_depression(), expected);
    }
    assert!(expected.iter().all(|d| *d > 0.0 && *d < 1.0));
    assert_ne!(expected[0], expected[1]);
    let point = lane.continuous_replay_point()?;
    let mut fork = template.spawn_from_replay(&point)?;
    assert_eq!(fork.write_depression(), expected);
    let trace = lane.synaptic_trace().to_vec();
    lane.set_synaptic_trace_read(true);
    lane.run_inference(&input)?;
    lane.reset()?;
    assert_eq!(lane.write_depression(), expected);
    assert_eq!(lane.synaptic_trace(), trace);
    lane.run_gated_trace(&[], 1.0, gate)?;
    assert_eq!(lane.write_depression(), expected.map(|d| d * 15.0 / 16.0));
    lane.clear_synaptic_trace();
    assert!(lane.write_depression().is_empty());
    assert!(lane.synaptic_trace().is_empty());
    lane.restore_continuous_replay_point(&point)?;
    assert_eq!(lane.write_depression(), expected);
    fork.run_gated_trace(&input, 0.99, gate)?;
    lane.run_gated_trace(&input, 0.99, gate)?;
    assert_eq!(lane.synaptic_trace(), fork.synaptic_trace());
    assert_eq!(lane.write_depression(), fork.write_depression());
    lane.refresh_edges()?;
    assert_eq!(lane.synaptic_trace(), fork.synaptic_trace());
    assert_eq!(lane.write_depression(), fork.write_depression());
    lane.clear_synaptic_trace();
    assert!(lane.write_depression().is_empty());
    assert!(lane.synaptic_trace().is_empty());
    assert!(!fork.write_depression().is_empty());
    assert!(template.spawn(0)?.write_depression().is_empty());
    Ok(())
}

#[test]
fn structural_edits_keep_live_contacts_and_do_not_disturb_unrelated_dynamics()
-> Result<(), Box<dyn std::error::Error>> {
    use nerva::{core::continuous::SlowState, runtime::iterative::StructuralPlan};

    let params = ContinuousParams {
        slow: Some(SlowState {
            retention: 0.9,
            input_gain: 0.1,
            coupling: 0.3,
        }),
        ..Default::default()
    };
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(2), params)?;
    lane.set_transmission_dynamics(Some(TransmissionDynamics::new([0.25, 1.0, 0.5, 0.0])?))?;
    lane.set_synaptic_trace_read(true);
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    let input = [(NeuronId(1), 0.8), (NeuronId(2), 0.3)];
    for _ in 0..3 {
        lane.run_gated_trace(&input, 0.99, gate)?;
    }
    let point = lane.continuous_replay_point()?;
    let mut control = lane.continuous_template()?.spawn_from_replay(&point)?;
    assert!(control.write_depression().iter().all(|&d| d > 0.0));
    assert_ne!(control.synaptic_trace()[0], control.synaptic_trace()[1]);

    // Both the original edge indices and the original neuron rows shift.
    let add = StructuralPlan {
        neurons: vec![
            neuron(0, Polarity::Excitatory),
            neuron(3, Polarity::Excitatory),
        ],
        synapses: vec![synapse(0, 0, 3)],
        ..Default::default()
    };
    add.apply(&mut lane)?;
    assert!(lane.restore_continuous_replay_point(&point).is_err());
    assert!(add.apply(&mut lane).is_err());
    assert_eq!(lane.state().time(), control.state().time());
    assert_eq!(lane.state().step(), 0);
    assert_eq!(&lane.outputs()[1..3], control.outputs());
    assert_eq!(&lane.slow_states()[1..3], control.slow_states());
    assert_eq!(&lane.synaptic_trace()[1..], control.synaptic_trace());
    assert_eq!(&lane.write_depression()[1..], control.write_depression());
    assert_eq!(lane.synaptic_trace()[0], 0.0);
    assert_eq!(lane.write_depression()[0], 0.0);

    // Receptor and modulation history affect this first transition.
    lane.run_gated_trace(&input, 0.99, gate)?;
    control.run_gated_trace(&input, 0.99, gate)?;
    assert_eq!(&lane.outputs()[1..3], control.outputs());
    assert_eq!(&lane.synaptic_trace()[1..], control.synaptic_trace());
    assert_eq!(&lane.write_depression()[1..], control.write_depression());
    StructuralPlan {
        removed_synapses: vec![SynapseId(0), SynapseId(1)],
        removed_neurons: vec![NeuronId(0), NeuronId(3)],
        ..Default::default()
    }
    .apply(&mut lane)?;
    assert_eq!(lane.outputs(), control.outputs());
    assert_eq!(lane.synaptic_trace(), &control.synaptic_trace()[1..]);
    assert_eq!(lane.write_depression(), &control.write_depression()[1..]);
    Ok(())
}

#[test]
fn changing_a_contact_role_clears_only_its_history() -> Result<(), Box<dyn std::error::Error>> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    let input = [(NeuronId(1), 0.6), (NeuronId(2), 0.4)];
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    lane.tick_inference(&input)?;
    lane.run_gated_trace(&input, 1.0, gate)?;
    let trace = lane.synaptic_trace().to_vec();
    let depression = lane.write_depression().to_vec();
    assert!(trace.iter().all(|&value| value > 0.0));
    assert!(depression.iter().all(|&value| value > 0.0));

    lane.set_channels(BTreeMap::from([(SynapseId(1), SignalChannel::Gate)]))?;
    assert_eq!(lane.synaptic_trace(), [0.0, trace[1]]);
    assert_eq!(lane.write_depression(), [0.0, depression[1]]);
    lane.set_channels(BTreeMap::new())?;
    assert_eq!(lane.synaptic_trace(), [0.0, trace[1]]);
    assert_eq!(lane.write_depression(), [0.0, depression[1]]);
    Ok(())
}

#[test]
fn reused_ids_and_recreated_pairs_do_not_inherit_removed_contact_history()
-> Result<(), Box<dyn std::error::Error>> {
    let mut network = cyclic_network();
    network.add_neuron(neuron(3, Polarity::Excitatory))?;
    network.add_synapse(synapse(3, 3, 2))?;
    let mut lane = IterativeExecution::new_continuous(network, config(1), linear_params())?;
    lane.set_transmission_dynamics(Some(TransmissionDynamics::new([0.0, 1.0, 0.0, 0.0])?))?;
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    let input = [(NeuronId(1), 0.6), (NeuronId(2), 0.4), (NeuronId(3), 0.2)];
    lane.tick_inference(&input)?;
    lane.run_gated_trace(&input, 1.0, gate)?;
    assert!(lane.synaptic_trace().iter().all(|&s| s > 0.0));
    assert!(lane.write_depression().iter().all(|&d| d > 0.0));

    // ID 1 changes target, ID 2 changes source, ID 3 is retired.
    let mut replacement = lane.network().clone();
    for id in 1..=3 {
        replacement.remove_synapse(SynapseId(id))?;
    }
    replacement.add_synapse(synapse(1, 1, 3))?;
    replacement.add_synapse(synapse(2, 3, 1))?;
    replacement.add_synapse(synapse(4, 3, 2))?;
    lane.replace_network(replacement)?;
    assert_eq!(lane.synaptic_trace(), [0.0; 3]);
    assert_eq!(lane.write_depression(), [0.0; 3]);
    // Receptor 2 starts with zero history, so only this tick contributes.
    let pre = lane.outputs()[2];
    let post = lane.outputs()[0];
    let receptor = 0.25 * pre.abs().min(1.0) * (1.0 + post.abs().min(1.0));
    assert_eq!(lane.step(&[])?.delivered[1], 0.5 * pre * (1.0 + receptor));
    lane.run_gated_trace(&input, 1.0, gate)?;
    assert!(lane.write_depression().iter().all(|&d| d > 0.0));
    Ok(())
}

#[test]
fn only_successful_changes_of_write_rule_restart_depression() -> Result<(), IterativeError> {
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), Default::default())?;
    let base = SynapticWriteGate::new([0.0; 4])?;
    let gate = base.with_damping(WriteDamping::Depression);
    let input = [(NeuronId(1), 0.8), (NeuronId(2), 0.3)];
    lane.run_inference(&input)?;
    lane.run_gated_trace(&input, 0.99, gate)?;
    let point = lane.continuous_replay_point()?;
    let expected = lane.write_depression().to_vec();
    assert!(expected.iter().all(|d| *d > 0.0));
    assert!(
        lane.run_gated_trace_observed(&[], f32::NAN, base, |_, _, _, _| panic!())
            .is_err()
    );
    assert!(lane.advance_synaptic_trace(&[], &[], 1.0, 1.0).is_err());
    assert_eq!(lane.write_depression(), expected);
    let next = SynapticWriteGate::new([1.0; 4])?.with_damping(WriteDamping::Depression);
    lane.run_gated_trace_observed(&input, 0.99, next, |_, _, raw, change| {
        assert_ne!(raw, 0.0);
        assert_eq!(change, raw);
    })?;
    lane.run_gated_trace(&input, 0.99, base)?;
    assert!(lane.write_depression().is_empty());
    lane.restore_continuous_replay_point(&point)?;
    lane.run_intrinsic_trace(&input, 0.99)?;
    assert!(lane.write_depression().is_empty());
    lane.restore_continuous_replay_point(&point)?;
    lane.advance_synaptic_trace(&[1.0; 2], &[1.0; 2], 1.0, 0.5)?;
    assert!(lane.write_depression().is_empty());
    Ok(())
}

#[test]
fn constant_read_gate_matches_rescaled_traces_without_mutating_edges() -> Result<(), IterativeError> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(4), Default::default())?;
    let template = lane.continuous_template()?;
    let input = [(NeuronId(1), 0.8), (NeuronId(2), -0.5)];
    let weights = lane.edges().amplitudes().to_vec();
    let trace = [0.8, -0.4];
    assert_eq!(lane.synaptic_read_gate(), None);
    lane.set_synaptic_trace(trace.to_vec())?;
    for bias in [0.0, 1.5, -2.0] {
        lane.reset()?;
        lane.set_synaptic_trace_read(true);
        lane.set_synaptic_read_gate(Some(SynapticReadGate::new([bias, 0.0, 0.0, 0.0, 0.0])?));
        let mut reference = template.spawn(0)?;
        reference.set_synaptic_trace_read(true);
        reference.set_synaptic_trace(trace.map(|s| logistic(bias) * s).to_vec())?;
        lane.run_inference(&input)?;
        reference.run_inference(&input)?;
        assert_eq!(lane.outputs(), reference.outputs());
        assert_eq!(lane.synaptic_trace(), trace);
        assert_eq!(lane.edges().amplitudes(), weights);
    }
    Ok(())
}

#[test]
fn dynamic_gate_recomputes_each_delivery_before_writing() -> Result<(), IterativeError> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(4), Default::default())?;
    let template = lane.continuous_template()?;
    let trace = [0.8, -0.4];
    let input = [(NeuronId(1), 0.8), (NeuronId(2), -0.5)];
    lane.set_synaptic_trace(trace.to_vec())?;
    lane.set_synaptic_read_gate(Some(SynapticReadGate::new([0.0, 2.0, -3.0, 0.0, 0.0])?));
    // Installing the rule alone leaves reads disabled.
    let mut reference = template.spawn(0)?;
    assert_eq!(lane.run(&input)?, reference.run(&input)?);
    let previous = lane.outputs().to_vec();
    let write = SynapticWriteGate::new([0.0; 4])?;
    lane.run_gated_trace(&input, 0.9, write)?;
    reference.set_synaptic_trace_read(true);
    for _ in 0..4 {
        let x = reference.outputs()[0].abs();
        let y = reference.outputs()[1].abs();
        reference.set_synaptic_trace(vec![
            logistic(2.0 * x - 3.0 * y) * trace[0],
            logistic(2.0 * y - 3.0 * x) * trace[1],
        ])?;
        reference.step(&input)?;
    }
    assert_eq!(lane.outputs(), reference.outputs());
    // The local write must start from the original, unscaled trace.
    reference.set_synaptic_trace(trace.to_vec())?;
    let current = reference.outputs().to_vec();
    reference.advance_synaptic_trace(&previous, &current, 0.9, 0.5)?;
    assert_eq!(lane.synaptic_trace(), reference.synaptic_trace());
    reference.set_synaptic_trace_read(false);
    lane.run_inference(&input)?;
    reference.run_inference(&input)?;
    assert_eq!(lane.outputs(), reference.outputs());
    Ok(())
}

#[test]
fn read_gate_survives_template_replay_and_packed_inference() -> Result<(), IterativeError> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(4), Default::default())?;
    let template = lane.continuous_template()?;
    let gate = SynapticReadGate::new([-0.5, 1.0, 3.0, -1.0, 8.0])?;
    lane.set_synaptic_read_gate(Some(gate));
    assert_eq!(lane.continuous_template()?.spawn(0)?.synaptic_read_gate(), Some(gate));
    lane.set_synaptic_trace(vec![0.8, -0.4])?;
    lane.set_synaptic_trace_read(true);
    let point = lane.continuous_replay_point()?;
    let input = vec![(NeuronId(1), 0.8), (NeuronId(2), -0.5)];
    lane.run_inference(&input)?;
    let expected = lane.outputs().to_vec();
    let mut packed = [template.spawn_from_replay(&point)?, template.spawn_from_replay(&point)?];
    packed[1].set_synaptic_read_gate(None);
    IterativeExecution::run_inference_batch(
        &mut packed, &[input.clone(), input.clone()], &mut nerva::compute::CpuCompute,
    )?;
    assert_eq!(packed[0].synaptic_read_gate(), Some(gate));
    assert_eq!(packed[0].outputs(), expected);
    assert_ne!(packed[1].outputs(), expected);
    lane.set_synaptic_read_gate(None);
    lane.set_synaptic_trace_read(false);
    lane.clear_synaptic_trace();
    lane.restore_continuous_replay_point(&point)?;
    assert_eq!(lane.synaptic_read_gate(), Some(gate));
    lane.run_inference(&input)?;
    assert_eq!(lane.outputs(), expected);
    Ok(())
}

#[test]
fn transmission_is_opt_in_and_rejects_bad_coefficients() -> Result<(), IterativeError> {
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        for i in 0..4 {
            let mut c = [0.0; 4];
            c[i] = bad;
            assert!(TransmissionDynamics::new(c).is_err());
        }
    }
    let rule = TransmissionDynamics::new([1.0; 4])?;
    assert_eq!(rule.coefficients(), [1.0; 4]);
    let mut discrete = IterativeExecution::new(cyclic_network(), config(3))?;
    assert!(discrete.set_transmission_dynamics(Some(rule)).is_err());
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(3), Default::default())?;
    let mut baseline = lane.continuous_template()?.spawn(0)?;
    lane.set_transmission_dynamics(Some(rule))?;
    assert!(lane.run_continuous_for_backward(&[]).is_err());
    assert!(nerva::runtime::iterative::stability::continuous_bounds(&lane, 1.0).is_err());
    for cfg in [Some(TransmissionDynamics::new([0.0; 4])?), None] {
        lane.set_transmission_dynamics(cfg)?;
        assert_eq!(lane.transmission_dynamics(), None);
        let input = [(NeuronId(2), -0.5)];
        assert_eq!(lane.run(&input)?, baseline.run(&input)?);
    }
    Ok(())
}

fn linear_params() -> ContinuousParams {
    ContinuousParams { activation: Activation::Identity, ..Default::default() }
}

#[test]
fn persistent_ticks_and_one_boundary_write_match_a_gated_run_bit_for_bit()
-> Result<(), IterativeError> {
    use WriteDamping::*;
    let mut cfg = config(3);
    cfg.routing = RoutingConfig::soft(0.0, 0.5);
    let mut source = IterativeExecution::new_continuous(cyclic_network(), cfg, linear_params())?;
    source.set_transmission_dynamics(Some(TransmissionDynamics::new([0.0, 0.5, 0.0, 0.0])?))?;
    source.set_synaptic_read_gate(Some(SynapticReadGate::new([-0.5, 1.0, 3.0, -1.0, 8.0])?));
    let template = source.continuous_template()?;
    let bits = |row: &[f32]| row.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
    for damping in [Off, Half, Agreement, Depression] {
        let gate = SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?.with_damping(damping);
        let mut runs = template.spawn(0)?;
        let mut ticks = template.spawn(0)?;
        ticks.set_synaptic_trace_read(true);
        for lane in [&mut runs, &mut ticks] {
            lane.set_synaptic_trace(vec![0.4, -0.5])?;
        }
        for (x, y) in [(2.5, 0.25), (0.25, -2.0), (-1.5, 0.3), (0.0, 0.0)] {
            let input = [(NeuronId(1), x), (NeuronId(2), y)];
            let mut expected = Vec::new();
            let report = runs.run_gated_trace_observed(&input, 0.9995, gate, |i, s, u, v| {
                expected.push((i, s.to_bits(), u.to_bits(), v.to_bits()));
            })?;
            let previous = ticks.outputs().to_vec();
            for _ in 0..report.steps {
                ticks.tick_inference(&input)?;
            }
            let mut observed = Vec::new();
            ticks.advance_gated_trace_observed(&previous, 0.9995, gate, 1.0, |i, s, u, v| {
                observed.push((i, s.to_bits(), u.to_bits(), v.to_bits()));
            })?;
            assert_eq!(observed, expected);
            assert_eq!(runs.state().time(), ticks.state().time());
            assert_eq!(bits(runs.outputs()), bits(ticks.outputs()));
            assert_eq!(bits(runs.gates()), bits(ticks.gates()));
            assert_eq!(bits(runs.synaptic_trace()), bits(ticks.synaptic_trace()));
            assert_eq!(
                bits(runs.write_depression()),
                bits(ticks.write_depression())
            );
        }
        assert_eq!(ticks.state().step(), 12);
    }
    Ok(())
}

#[test]
fn ticks_keep_the_read_flag_and_continue_past_a_halt_without_recording()
-> Result<(), IterativeError> {
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    lane.set_synaptic_trace(vec![0.5, 0.5])?;
    let first = lane.tick_inference(&[(NeuronId(1), 2.0)])?;
    assert_eq!(
        first.decision,
        HaltingDecision::Halt(HaltReason::FixedStepsReached)
    );
    assert!(first.continuous.is_none() && first.outputs.is_empty());
    assert!(first.gates.is_empty() && first.delivered.is_empty());
    assert_eq!(lane.tick_inference(&[])?.step, 2);
    assert_eq!(lane.outputs(), [0.0, 1.0]);
    lane.set_synaptic_trace_read(true);
    assert_eq!(lane.tick_inference(&[])?.updates, 6);
    assert_eq!(lane.outputs(), [0.75, 0.0]);
    assert_eq!(lane.synaptic_trace(), [0.5, 0.5]);
    Ok(())
}

#[test]
fn channel_scales_act_once_by_polarity_and_leave_memory_and_drives_intact()
-> Result<(), IterativeError> {
    let mut network = Network::new();
    network.add_neuron(neuron(1, Polarity::Excitatory))?;
    network.add_neuron(neuron(2, Polarity::Inhibitory))?;
    network.add_neuron(neuron(3, Polarity::Excitatory))?;
    network.add_synapse(synapse(1, 1, 3))?;
    network.add_synapse(synapse(2, 2, 3))?;
    let params = ContinuousParams { memory: 0.5, ..linear_params() };
    let template = IterativeExecution::new_continuous(network, config(1), params)?
        .continuous_template()?;
    for read in [false, true] {
        let (e, i) = if read { (0.75, -0.25) } else { (0.5, -0.5) };
        for sign in [1.0, -1.0] {
            for (se, si) in [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.25, 0.5), (1.0, 1.0)] {
                let mut lane = template.spawn(0)?;
                lane.set_synaptic_trace(vec![0.5, -0.5])?;
                lane.set_synaptic_trace_read(read);
                lane.tick_inference(&[(NeuronId(1), 1.0), (NeuronId(2), sign), (NeuronId(3), 0.5)])?;
                let step = lane.tick_inference_with_channel_scales(&[(NeuronId(3), 0.25)], se, si)?;
                assert_eq!(step.step, 2);
                assert!(step.continuous.is_none() && step.delivered.is_empty());
                // Memory and external input each supply 0.25, even with both channels muted.
                let target = 0.5 + se * e + si * i * sign;
                assert_eq!(lane.outputs(), [0.5, 0.5 * sign, target]);
                lane.tick_inference(&[])?;
                assert_eq!(lane.outputs()[2], 0.5 * (target + e + i * sign));
                assert_eq!(lane.synaptic_trace_read(), read);
                assert_eq!(lane.synaptic_trace(), [0.5, -0.5]);
            }
        }
    }
    Ok(())
}

#[test]
fn neutral_channel_scales_preserve_routing_transmission_and_trace_history()
-> Result<(), IterativeError> {
    let mut cfg = config(1);
    cfg.routing = RoutingConfig::soft(0.0, 0.5);
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), cfg, Default::default())?;
    lane.set_transmission_dynamics(Some(TransmissionDynamics::new([0.0, 0.5, 0.25, 0.0])?))?;
    lane.set_synaptic_read_gate(Some(SynapticReadGate::new([-0.5, 1.0, 3.0, -1.0, 8.0])?));
    lane.set_synaptic_trace_read(true);
    let input = [(NeuronId(1), 0.8), (NeuronId(2), -0.4)];
    lane.tick_inference(&input)?;
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    lane.advance_gated_trace_observed(&[1.0, -1.0], 1.0, gate, 1.0, |_, _, _, _| {})?;
    let trace = lane.synaptic_trace().to_vec();
    let depression = lane.write_depression().to_vec();
    let point = lane.continuous_replay_point()?;
    let template = lane.continuous_template()?;
    let mut scaled = template.spawn_from_replay(&point)?;
    let mut direct = template.spawn_from_replay(&point)?;
    for drives in [&input[..], &[], &input, &[]] {
        let report = scaled.tick_inference_with_channel_scales(drives, 1.0, 1.0)?;
        assert_eq!(report, direct.tick_inference(drives)?);
        assert_eq!(scaled.state(), direct.state());
        assert_eq!(scaled.outputs(), lane.step(drives)?.outputs);
    }
    scaled.tick_inference_with_channel_scales(&[], 0.25, 0.0)?;
    assert_eq!(scaled.synaptic_trace(), trace);
    assert_eq!(scaled.write_depression(), depression);
    Ok(())
}

#[test]
fn scaling_only_changes_the_damped_addition_and_depression_uses_the_write_clock()
-> Result<(), IterativeError> {
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    let input = [(NeuronId(1), 2.0), (NeuronId(2), -2.0)];
    lane.tick_inference(&input)?;
    lane.advance_gated_trace_observed(&[2.0, -2.0], 1.0, gate, 1.0, |_, _, _, _| {})?;
    // At positive scales only the first edge reaches the clip limit.
    lane.set_synaptic_trace(vec![-0.899, -0.125])?;
    let previous = lane.outputs().to_vec();
    let old = lane.synaptic_trace().to_vec();
    let depression = lane.write_depression().to_vec();
    assert!(depression.iter().all(|d| *d > 0.0));
    for _ in 0..4 {
        lane.tick_inference(&input)?;
        assert_eq!(lane.synaptic_trace(), old);
        assert_eq!(lane.write_depression(), depression);
    }
    let point = lane.continuous_replay_point()?;
    for scale in [0.0, 0.375, 1.0] {
        lane.restore_continuous_replay_point(&point)?;
        let state = lane.state().clone();
        let mut writes = 0;
        lane.advance_gated_trace_observed(&previous, 0.999, gate, scale, |i, s, raw, change| {
            assert_eq!(s, old[i]);
            assert_eq!(raw, -0.5 * 0.225);
            assert_eq!(change, (1.0 - depression[i]) * raw * scale);
            writes += 1;
        })?;
        assert_eq!(writes, 2);
        assert_eq!(*lane.state(), state);
        for (i, &d) in depression.iter().enumerate() {
            let q = 0.1125 / (0.01 + 0.1125);
            assert_eq!(
                lane.write_depression()[i],
                (15.0 / 16.0) * (d + (1.0 - d) * q)
            );
            let next = 0.999 * old[i] - (1.0 - d) * 0.1125 * scale;
            assert_eq!(lane.synaptic_trace()[i], next.clamp(-0.9, 0.9));
        }
    }
    Ok(())
}

#[test]
fn selected_sources_match_the_corresponding_edges_of_a_full_write() -> Result<(), IterativeError> {
    let mut network = Network::new();
    network.add_neuron(neuron(1, Polarity::Excitatory))?;
    network.add_neuron(neuron(2, Polarity::Inhibitory))?;
    network.add_neuron(neuron(3, Polarity::Excitatory))?;
    for (id, pre, post) in [(1, 1, 2), (2, 1, 3), (3, 2, 1), (4, 2, 3), (5, 3, 1)] {
        network.add_synapse(synapse(id, pre, post))?;
    }
    network
        .synapse_mut(SynapseId(4))
        .unwrap()
        .set_enabled(false);
    let mut lane = IterativeExecution::new_continuous(network, config(1), linear_params())?;
    lane.set_channels(BTreeMap::from([(SynapseId(5), SignalChannel::Gate)]))?;
    lane.tick_inference(&[(NeuronId(1), 2.0), (NeuronId(2), -0.7), (NeuronId(3), 0.6)])?;
    let old = [-0.899, 0.25, -0.0, 0.3, -0.0];
    lane.set_synaptic_trace(old.to_vec())?;
    let template = lane.continuous_template()?;
    let point = lane.continuous_replay_point()?;
    let gate = SynapticWriteGate::new([-0.5, 12.0, 9.0, 8.0])?;
    let previous = [2.4, -0.7, 0.35];
    let sources = [0, 0, 1, 1, 2];
    for scale in [0.0, 0.375, 1.0] {
        let mut full = template.spawn_from_replay(&point)?;
        let mut expected = Vec::new();
        full.advance_gated_trace_observed(&previous, 1.0, gate, scale, |i, s, u, v| {
            expected.push((i, s.to_bits(), u.to_bits(), v.to_bits()));
        })?;
        assert_eq!(expected.len(), 5);
        assert_eq!(expected[3].3, 0.0_f32.to_bits());
        for mask in [
            [true; 3],
            [true, false, false],
            [false, true, true],
            [false; 3],
        ] {
            lane.restore_continuous_replay_point(&point)?;
            let state = lane.state().clone();
            let mut observed = Vec::new();
            lane.advance_gated_sources_observed(&previous, &mask, gate, scale, |i, s, u, v| {
                observed.push((i, s.to_bits(), u.to_bits(), v.to_bits()));
            })?;
            let selected: Vec<_> = expected
                .iter()
                .copied()
                .filter(|e| mask[sources[e.0]])
                .collect();
            assert_eq!(observed, selected);
            assert_eq!(*lane.state(), state);
            let mut modulated = template.spawn_from_replay(&point)?;
            let mut per_source = Vec::new();
            modulated.advance_modulated_sources_observed(
                &previous,
                &mask,
                gate,
                &[scale; 3],
                |i, s, u, v| per_source.push((i, s.to_bits(), u.to_bits(), v.to_bits())),
            )?;
            assert_eq!(per_source, observed);
            for (i, &source) in sources.iter().enumerate() {
                let target = if mask[source] {
                    full.synaptic_trace()[i]
                } else {
                    old[i]
                };
                assert_eq!(lane.synaptic_trace()[i].to_bits(), target.to_bits());
                assert_eq!(modulated.synaptic_trace()[i].to_bits(), target.to_bits());
            }
        }
    }
    Ok(())
}

#[test]
fn modulation_applies_one_scale_to_every_edge_from_the_same_source() -> Result<(), IterativeError> {
    let mut graph = cyclic_network();
    graph.add_neuron(neuron(3, Polarity::Excitatory))?;
    graph.add_synapse(synapse(3, 1, 3))?;
    graph.add_synapse(synapse(4, 3, 1))?;
    let mut lane = IterativeExecution::new_continuous(graph, config(1), linear_params())?;
    lane.tick_inference(&[(NeuronId(1), 1.0), (NeuronId(2), -1.0), (NeuronId(3), 0.5)])?;
    let old = [0.4, 0.01, 0.89, -0.88];
    lane.set_synaptic_trace(old.to_vec())?;
    let gate = SynapticWriteGate::new([0.0; 4])?;
    let mut writes = Vec::new();
    lane.advance_modulated_sources_observed(
        &[1.0, 1.0, -1.0],
        &[true; 3],
        gate,
        &[0.25, 0.0, 1.0],
        |i, s, raw, v| {
            assert_eq!(s.to_bits(), old[i].to_bits());
            writes.push((i, raw, v));
        },
    )?;
    let raw = [-0.1125, 0.1125, 0.05625, -0.1125];
    let scaled = [raw[0] * 0.25, 0.0, raw[2] * 0.25, raw[3]];
    assert_eq!(writes.len(), raw.len());
    for i in 0..raw.len() {
        assert_eq!(writes[i], (i, raw[i], scaled[i]));
        assert_eq!(
            lane.synaptic_trace()[i],
            (old[i] + scaled[i]).clamp(-0.9, 0.9)
        );
    }
    Ok(())
}

#[test]
fn invalid_scales_even_on_unselected_rows_reject_the_whole_write() -> Result<(), IterativeError> {
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    lane.tick_inference(&[(NeuronId(1), 0.5), (NeuronId(2), 1.0)])?;
    lane.set_synaptic_trace(vec![0.25, -0.25])?;
    let gate = SynapticWriteGate::new([0.0; 4])?;
    let state = lane.state().clone();
    let mut reject = |scales: &[f32], selected: [bool; 2]| {
        assert!(
            lane.advance_modulated_sources_observed(
                &[1.0; 2],
                &selected,
                gate,
                scales,
                |_, _, _, _| panic!("invalid write observed"),
            )
            .is_err()
        );
        assert_eq!(*lane.state(), state);
        assert_eq!(lane.synaptic_trace(), [0.25, -0.25]);
    };
    reject(&[0.5], [true; 2]);
    reject(&[0.5; 3], [false; 2]);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.1, 1.1] {
        reject(&[1.0, bad], [true, false]);
        reject(&[1.0, bad], [true; 2]);
        reject(&[bad, 0.0], [false; 2]);
    }
    Ok(())
}

#[test]
fn no_selected_edges_leave_an_empty_trace_unallocated() -> Result<(), IterativeError> {
    let mut graph = cyclic_network();
    graph.add_neuron(neuron(3, Polarity::Excitatory))?;
    let mut lane = IterativeExecution::new_continuous(graph, config(1), linear_params())?;
    let gate = SynapticWriteGate::new([0.0; 4])?;
    for mask in [[false; 3], [false, false, true]] {
        lane.advance_gated_sources_observed(&[1.0; 3], &mask, gate, 1.0, |_, _, _, _| panic!())?;
        assert!(lane.synaptic_trace().is_empty());
        assert!(lane.write_depression().is_empty());
    }
    lane.tick_inference(&[(NeuronId(1), 1.0), (NeuronId(2), 1.0)])?;
    lane.advance_gated_sources_observed(
        &[1.0; 3],
        &[true, false, false],
        gate,
        1.0,
        |_, _, _, _| {},
    )?;
    assert_eq!(lane.synaptic_trace(), [0.1125, 0.0]);
    Ok(())
}

#[test]
fn selective_writes_validate_before_mutation_even_for_empty_masks() -> Result<(), IterativeError> {
    let gate = SynapticWriteGate::new([0.0; 4])?;
    let never = |_, _, _, _| panic!("invalid write observed");
    let mut discrete = IterativeExecution::new(cyclic_network(), config(1))?;
    assert!(
        discrete
            .advance_gated_sources_observed(&[1.0; 2], &[false; 2], gate, 1.0, never)
            .is_err()
    );
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    lane.tick_inference(&[(NeuronId(1), 1.0), (NeuronId(2), -0.5)])?;
    let previous = [1.0, 1.0];
    let none = [false; 2];
    let mut reject = |prev: &[f32], mask: &[bool], rule, scale| {
        assert!(
            lane.advance_gated_sources_observed(prev, mask, rule, scale, never)
                .is_err()
        );
        assert!(
            lane.advance_modulated_sources_observed(prev, mask, rule, &[scale; 2], never)
                .is_err()
        );
    };
    reject(&[], &none, gate, 1.0);
    reject(&previous, &[true], gate, 1.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        reject(&[1.0, bad], &[true, false], gate, 1.0);
    }
    for bad in [f32::NAN, -0.1, 1.1] {
        reject(&previous, &none, gate, bad);
    }
    for rule in [
        WriteDamping::Half,
        WriteDamping::Agreement,
        WriteDamping::Depression,
    ] {
        reject(&previous, &none, gate.with_damping(rule), 1.0);
    }
    assert!(lane.synaptic_trace().is_empty());
    let depressed = gate.with_damping(WriteDamping::Depression);
    lane.advance_gated_trace_observed(&previous, 1.0, depressed, 1.0, |_, _, _, _| {})?;
    let trace = lane.synaptic_trace().to_vec();
    let d = lane.write_depression().to_vec();
    for mask in [none, [true; 2]] {
        assert!(
            lane.advance_gated_sources_observed(&previous, &mask, gate, 1.0, never)
                .is_err()
        );
        assert!(
            lane.advance_modulated_sources_observed(&previous, &mask, gate, &[1.0; 2], never)
                .is_err()
        );
        assert_eq!(lane.synaptic_trace(), trace);
        assert_eq!(lane.write_depression(), d);
    }
    Ok(())
}

#[test]
fn invalid_ticks_and_writes_leave_the_lane_unchanged() -> Result<(), IterativeError> {
    let mut discrete = IterativeExecution::new(cyclic_network(), config(1))?;
    assert!(discrete.tick_inference(&[]).is_err());
    assert!(discrete.tick_inference_with_channel_scales(&[], 0.5, 0.0).is_err());
    let mut cfg = config(1);
    cfg.persistent_state = false;
    let mut reset = IterativeExecution::new_continuous(cyclic_network(), cfg, linear_params())?;
    assert!(reset.tick_inference(&[]).is_err());
    assert!(reset.tick_inference_with_channel_scales(&[], 0.5, 0.0).is_err());
    let mut lane =
        IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    let gate = SynapticWriteGate::new([0.0; 4])?.with_damping(WriteDamping::Depression);
    lane.set_synaptic_trace(vec![0.25, -0.25])?;
    let state = lane.state().clone();
    assert!(lane.tick_inference(&[(NeuronId(99), 1.0)]).is_err());
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.01, 1.01] {
        assert!(lane.tick_inference_with_channel_scales(&[], bad, 1.0).is_err());
        assert!(lane.tick_inference_with_channel_scales(&[], 1.0, bad).is_err());
    }
    let mut reject = |previous: &[f32], retention, scale| {
        assert!(
            lane.advance_gated_trace_observed(
                previous,
                retention,
                gate,
                scale,
                |_, _, _, _| panic!("invalid write observed")
            )
            .is_err()
        );
    };
    reject(&[], 1.0, 1.0);
    for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        reject(&[bad, 0.0], 1.0, 1.0);
    }
    for bad in [f32::NAN, -0.01, 1.01] {
        reject(&[0.0; 2], bad, 1.0);
        reject(&[0.0; 2], 1.0, bad);
    }
    assert_eq!(*lane.state(), state);
    assert_eq!(lane.synaptic_trace(), [0.25, -0.25]);
    assert!(lane.write_depression().is_empty());
    Ok(())
}

#[test]
fn receptors_accumulate_across_fixed_activity_only_in_history_mode() -> Result<(), IterativeError> {
    let rule = TransmissionDynamics::new([0.0, 1.0, 0.0, 0.0])?;
    for (cfg, first, second) in [(rule, 0.625, 0.6875), (rule.instantaneous(), 0.75, 0.75)] {
        let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
        lane.set_transmission_dynamics(Some(cfg))?;
        lane.step(&[(NeuronId(1), 1.0)])?;
        let input = [(NeuronId(1), 1.0), (NeuronId(2), -first)];
        assert_eq!(lane.step(&input)?.delivered[0], first);
        assert_eq!(lane.outputs(), [1.0, 0.0]);
        let point = lane.continuous_replay_point()?;
        assert!(lane.step(&[(NeuronId(9), 1.0)]).is_err());
        assert!(lane.step(&[(NeuronId(1), f32::NAN)]).is_err());
        assert_eq!(lane.step(&[])?.delivered[0], second);
        lane.restore_continuous_replay_point(&point)?;
        lane.set_transmission_dynamics(Some(cfg))?;
        assert_eq!(lane.step(&[])?.delivered[0], first);
        lane.restore_continuous_replay_point(&point)?;
        lane.refresh_edges()?;
        assert_eq!(lane.step(&[])?.delivered[0], second);
        lane.reset()?;
        lane.step(&[(NeuronId(1), 1.0)])?;
        assert_eq!(lane.step(&[])?.delivered[0], first);
    }
    Ok(())
}

#[test]
fn inhibition_acts_on_outgoing_edges_and_combines_with_soft_routing_and_trace() -> Result<(), IterativeError> {
    let mut network = Network::new();
    network.add_neuron(neuron(1, Polarity::Inhibitory))?;
    for id in 2..=4 {
        network.add_neuron(neuron(id, Polarity::Excitatory))?;
    }
    for (id, pre, post) in [(1, 1, 3), (2, 2, 3), (3, 3, 2), (4, 4, 3), (5, 4, 2)] {
        network.add_synapse(synapse(id, pre, post))?;
    }
    network.synapse_mut(SynapseId(5)).unwrap().set_enabled(false);
    let mut cfg = config(2);
    cfg.routing = RoutingConfig::soft(0.0, 0.5);
    let mut lane = IterativeExecution::new_continuous(network, cfg, linear_params())?;
    lane.set_channels(BTreeMap::from([(SynapseId(4), SignalChannel::Gate)]))?;
    lane.set_synaptic_trace(vec![0.0, 0.0, 0.5, 0.0, 0.0])?;
    lane.set_synaptic_trace_read(true);
    lane.set_synaptic_read_gate(Some(SynapticReadGate::new([0.0; 5])?));
    lane.set_transmission_dynamics(Some(TransmissionDynamics::new([1.0, 1.0, 1.0, 0.0])?))?;
    lane.step(&[(NeuronId(1), -0.75), (NeuronId(2), 0.25), (NeuronId(3), -0.5), (NeuronId(4), 1.0)])?;
    let result = lane.step(&[])?;
    // At 3, q = (0.75 + 0.25)/2 and b = 0.75. Its gate input is excluded.
    let positive = result.gates[0] * -0.5 * -0.75 * (1.0 + 0.25 * 0.75 * 1.5);
    assert_eq!(result.delivered[0], positive);
    // At 2, q = 0.5 because the edge from 4 is disabled.
    let gain = (1.0 + 0.25 * 0.5 * 1.25) * (1.0 - 0.5 * 0.75) * (1.0 + 0.25 * (0.5 - 0.25));
    assert_eq!(result.delivered[2], logistic(-0.25) * 0.5 * 1.25 * -0.5 * gain);
    assert_eq!(&result.delivered[3..], &[0.0; 2]);
    Ok(())
}

#[test]
fn competition_thresholds_signed_recurrent_sums_before_external_drives() -> Result<(), IterativeError> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(1), linear_params())?;
    lane.set_transmission_dynamics(Some(TransmissionDynamics::new([0.0, 0.0, 0.0, 0.5])?))?;
    lane.step(&[(NeuronId(1), 2.0), (NeuronId(2), -0.5)])?;
    let report = lane.step(&[(NeuronId(1), 0.5), (NeuronId(2), -0.25)])?;
    // The feature clamps to one, while transmission still uses the full output.
    assert_eq!(report.delivered, [1.0, -0.25]);
    assert_eq!(report.outputs, [0.5, 0.25]);
    Ok(())
}

#[test]
fn transmission_state_survives_replay_but_is_local_to_each_lane() -> Result<(), IterativeError> {
    let mut lane = IterativeExecution::new_continuous(cyclic_network(), config(3), Default::default())?;
    let rule = TransmissionDynamics::new([0.5, 0.75, 0.25, 0.125])?;
    lane.set_transmission_dynamics(Some(rule))?;
    let input = vec![(NeuronId(1), 0.7), (NeuronId(2), -0.4)];
    lane.run_inference(&input)?;
    let first = lane.outputs().to_vec();
    let template = lane.continuous_template()?;
    let point = lane.continuous_replay_point()?;
    lane.run_inference(&input)?;
    let second = lane.outputs().to_vec();
    assert_ne!(first, second);
    let mut packed = [template.spawn(0)?, template.spawn_from_replay(&point)?];
    IterativeExecution::run_inference_batch(
        &mut packed, &[input.clone(), input.clone()], &mut nerva::compute::CpuCompute,
    )?;
    assert_eq!(packed[0].outputs(), first);
    assert_eq!(packed[1].outputs(), second);
    lane.set_transmission_dynamics(None)?;
    lane.restore_continuous_replay_point(&point)?;
    assert_eq!(lane.transmission_dynamics(), Some(rule));
    lane.run_inference(&input)?;
    assert_eq!(lane.outputs(), second);
    lane.reset()?;
    lane.run_inference(&input)?;
    assert_eq!(lane.outputs(), first);
    Ok(())
}

#[test]
fn fixed_halting_runs_exactly_the_configured_steps() {
    let mut execution = IterativeExecution::new(cyclic_network(), config(3)).expect("valid graph");
    let report = execution.run(&[]).expect("run completes");

    assert_eq!(report.steps, 3);
    assert_eq!(report.halt, HaltReason::FixedStepsReached);
    assert_eq!(report.step_reports.len(), 3);
    assert_eq!(report.updates, 3 * 2);
    assert!(report.outputs.iter().all(|output| output.is_finite()));
}

#[test]
fn convergence_stops_early_and_the_hard_limit_still_applies() {
    let mut converging = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig::convergence(1, 8, 1e-6),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph");
    let report = converging.run(&[]).expect("run completes");

    assert_eq!(report.halt, HaltReason::Converged);
    assert!(report.steps < 8);

    let mut bounded = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig {
                mode: HaltingMode::Learned,
                min_steps: 1,
                max_steps: 2,
                ..HaltingConfig::default()
            },
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph");
    let report = bounded.run(&[(NeuronId(1), 25.0)]).expect("run completes");

    assert_eq!(report.steps, 2);
    assert_eq!(report.halt, HaltReason::MaxStepsReached);
}

#[test]
fn budget_halting_stops_once_updates_are_spent() {
    let mut execution = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            halting: HaltingConfig::budget(1, 8, 4),
            ..IterativeConfig::default()
        },
    )
    .expect("valid graph");
    let report = execution
        .run(&[(NeuronId(1), 25.0)])
        .expect("run completes");

    assert_eq!(report.halt, HaltReason::BudgetExhausted);
    assert_eq!(report.updates, 4);
}

#[test]
fn state_persists_only_when_configured() {
    let input = [(NeuronId(1), 12.0)];

    let mut persistent = IterativeExecution::new(cyclic_network(), config(2)).expect("valid graph");
    let first = persistent.run(&input).expect("run completes");
    let second = persistent.run(&input).expect("run completes");
    assert_ne!(first.outputs, second.outputs);

    let mut isolated = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            persistent_state: false,
            ..config(2)
        },
    )
    .expect("valid graph");
    let first = isolated.run(&input).expect("run completes");
    let second = isolated.run(&input).expect("run completes");
    assert_eq!(first.outputs, second.outputs);
    assert_eq!(first.steps, second.steps);
    assert_eq!(first.halt, second.halt);
    assert!(
        second.step_reports[0].time > first.step_reports[0].time,
        "isolated runs still advance simulation time"
    );
}

#[test]
fn gate_channels_scale_without_contributing_an_amplitude() {
    let mut network = cyclic_network();
    network
        .add_neuron(neuron(3, Polarity::Excitatory))
        .expect("unique identity");
    network
        .add_synapse(synapse(3, 3, 2))
        .expect("endpoints exist");

    let mut execution = IterativeExecution::new(network, config(1)).expect("valid graph");
    execution
        .set_channels(BTreeMap::from([(SynapseId(3), SignalChannel::Gate)]))
        .expect("gate channel accepts any polarity");

    let report = execution
        .step(&[(NeuronId(1), 10.0), (NeuronId(3), 10.0)])
        .expect("step executes");

    assert_eq!(report.active_edges, 3);
    assert_eq!(
        report.aggregated_edges, 2,
        "the gate channel is active but aggregates no amplitude"
    );
    assert_eq!(
        execution.outputs()[1],
        0.0,
        "a gate channel contributes no amplitude of its own"
    );
    assert!(
        execution.gates()[0] < 1.0,
        "the gate channel scales the edges into its target"
    );
}

#[test]
fn sparse_routing_skips_edges_instead_of_aggregating_zeros() {
    let mut execution = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            routing: RoutingConfig::sparse(-4.0, 1.0, 0.6),
            ..config(2)
        },
    )
    .expect("valid graph");

    let report = execution
        .run(&[(NeuronId(1), 10.0)])
        .expect("run completes");

    let first = &report.step_reports[0];
    assert_eq!(
        first.active_edges, 0,
        "resting outputs fall below the threshold"
    );
    assert_eq!(first.aggregated_edges, 0);
    assert!(first.gates.iter().all(|gate| *gate == 0.0));
    assert!(first.delivered.iter().all(|amplitude| *amplitude == 0.0));

    for step in &report.step_reports {
        let positive = step.gates.iter().filter(|gate| **gate > 0.0).count();
        assert_eq!(step.aggregated_edges, positive);
        assert!(step.aggregated_edges <= step.active_edges);
        for (edge, amplitude) in step.delivered.iter().enumerate() {
            if step.gates[edge] <= 0.0 {
                assert_eq!(*amplitude, 0.0, "a skipped edge delivers nothing");
            }
        }
    }
}

#[test]
fn sparse_routing_without_a_threshold_matches_soft_routing() {
    let input = [(NeuronId(1), 9.0)];

    let mut soft = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            routing: RoutingConfig::soft(0.0, 1.0),
            ..config(3)
        },
    )
    .expect("valid graph");
    let mut sparse = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            routing: RoutingConfig::sparse(0.0, 1.0, 0.0),
            ..config(3)
        },
    )
    .expect("valid graph");

    let soft_report = soft.run(&input).expect("run completes");
    let sparse_report = sparse.run(&input).expect("run completes");

    assert_eq!(soft_report.outputs, sparse_report.outputs);
    assert_eq!(
        soft_report
            .step_reports
            .iter()
            .map(|step| step.aggregated_edges)
            .collect::<Vec<_>>(),
        sparse_report
            .step_reports
            .iter()
            .map(|step| step.aggregated_edges)
            .collect::<Vec<_>>()
    );
}

#[test]
fn soft_routing_keeps_gates_inside_the_unit_interval() {
    let mut execution = IterativeExecution::new(
        cyclic_network(),
        IterativeConfig {
            routing: RoutingConfig::soft(0.0, 1.0),
            ..config(3)
        },
    )
    .expect("valid graph");
    let report = execution
        .run(&[(NeuronId(1), 20.0)])
        .expect("run completes");

    assert!(
        execution
            .gates()
            .iter()
            .all(|gate| (0.0..=1.0).contains(gate))
    );
    assert!(report.outputs.iter().all(|output| output.is_finite()));
}

#[test]
fn unknown_external_neurons_are_rejected() {
    let mut execution = IterativeExecution::new(cyclic_network(), config(1)).expect("valid graph");

    assert_eq!(
        execution.step(&[(NeuronId(99), 1.0)]),
        Err(IterativeError::UnknownNeuron(NeuronId(99)))
    );
}

#[test]
fn reset_restores_the_initial_state() {
    let mut execution = IterativeExecution::new(cyclic_network(), config(3)).expect("valid graph");
    let initial = execution.outputs().to_vec();

    execution
        .run(&[(NeuronId(1), 15.0)])
        .expect("run completes");
    assert_ne!(execution.outputs(), initial);

    execution.reset().expect("snapshot is valid");
    assert_eq!(execution.outputs(), initial);
    assert_eq!(execution.state().step(), 0);
}

#[test]
fn layered_construction_feeds_iterative_execution() {
    let plan = LayeredPlan::new(
        vec![
            LayerSpec::new(3, NeuronConfig::default()),
            LayerSpec::new(3, NeuronConfig::default()),
        ],
        ConnectionPlan {
            forward: true,
            backward: true,
            lateral: true,
            self_recurrent: true,
            ..ConnectionPlan::default()
        },
    );
    let built = plan.build().expect("valid plan");

    let mut execution =
        IterativeExecution::new(built.into_network(), config(4)).expect("valid graph");
    let report = execution
        .run(&[(NeuronId(1), 18.0), (NeuronId(2), 18.0)])
        .expect("run completes");

    assert_eq!(report.steps, 4);
    assert_eq!(execution.neuron_ids().len(), 6);
    assert!(report.outputs.iter().all(|output| output.is_finite()));
    assert!(
        report
            .step_reports
            .iter()
            .all(|step| step.max_output_delta.is_finite())
    );
}

#[test]
fn coordinate_probe_bounds_both_directions_of_a_sparse_gate_switch() {
    use nerva::core::continuous::ContinuousParams;
    use nerva::runtime::iterative::stability::{
        StabilityError, continuous_coordinate_perturbation_probe,
        continuous_weight_perturbation_probe,
    };

    let original = cyclic_network();
    let mut changed = original.clone();
    changed.synapse_mut(SynapseId(1)).unwrap()
        .set_weight(Weight::new(0.1).unwrap()).unwrap();
    let config = IterativeConfig {
        routing: RoutingConfig::sparse(0.0, 1.0, 0.55),
        ..config(8)
    };
    for (reference, perturbed) in [(original.clone(), changed.clone()), (changed, original)] {
        let mut reference = IterativeExecution::new_continuous(
            reference, config.clone(), ContinuousParams::default(),
        ).unwrap();
        let mut perturbed = IterativeExecution::new_continuous(
            perturbed, config.clone(), ContinuousParams::default(),
        ).unwrap();
        assert!(matches!(
            continuous_weight_perturbation_probe(&reference, &perturbed, 0.8, 1.0),
            Err(StabilityError::UnavailableGain)
        ));
        let probe = continuous_coordinate_perturbation_probe(
            &reference, &perturbed, 0.8, 1.0,
        ).unwrap();
        let mut budget = probe.equal_initial_coordinates();
        let drive = [(NeuronId(1), 0.8)];
        let mut switched = false;
        for _ in 0..8 {
            let previous = reference.outputs().to_vec();
            let a = reference.run(&drive).unwrap();
            let b = perturbed.run(&drive).unwrap();
            for (a, b) in a.step_reports.iter().zip(&b.step_reports) {
                switched |= (a.gates[1] == 0.0) != (b.gates[1] == 0.0);
            }
            probe.advance_coordinates(&mut budget, &previous, &a).unwrap();
            for ((a, b), radius) in a.outputs.iter().zip(&b.outputs).zip(budget.activity()) {
                assert!((f64::from(*a) - f64::from(*b)).abs() <= radius + 1e-6);
            }
        }
        assert!(switched);
    }
}

#[test]
fn coordinate_probe_bounds_a_change_in_the_top_incoming_edge() {
    use std::num::NonZeroUsize;

    use nerva::core::continuous::ContinuousParams;
    use nerva::runtime::iterative::stability::continuous_coordinate_perturbation_probe;

    let mut original = Network::new();
    for id in 1..=3 {
        original.add_neuron(neuron(id, Polarity::Excitatory)).unwrap();
    }
    for (id, from, to) in [(1, 1, 1), (2, 1, 3), (3, 2, 3)] {
        original.add_synapse(synapse(id, from, to)).unwrap();
    }
    let mut changed = original.clone();
    changed.synapse_mut(SynapseId(1)).unwrap()
        .set_weight(Weight::new(0.1).unwrap()).unwrap();
    let config = IterativeConfig {
        routing: RoutingConfig::soft(0.0, 1.0)
            .with_incoming_budget(NonZeroUsize::new(1).unwrap()),
        ..config(1)
    };
    for (reference, perturbed) in [(original.clone(), changed.clone()), (changed, original)] {
        let mut reference = IterativeExecution::new_continuous(
            reference, config.clone(), ContinuousParams::default(),
        ).unwrap();
        let mut perturbed = IterativeExecution::new_continuous(
            perturbed, config.clone(), ContinuousParams::default(),
        ).unwrap();
        let probe = continuous_coordinate_perturbation_probe(
            &reference, &perturbed, 0.5, 1.0,
        ).unwrap();
        let mut budget = probe.equal_initial_coordinates();
        let inputs = [(NeuronId(1), 0.4), (NeuronId(2), 0.5)];
        let mut switched = false;
        for _ in 0..12 {
            let previous = reference.outputs().to_vec();
            let a = reference.run(&inputs).unwrap();
            let b = perturbed.run(&inputs).unwrap();
            switched |= (a.step_reports[0].gates[1] > 0.0) != (b.step_reports[0].gates[1] > 0.0);
            probe.advance_coordinates(&mut budget, &previous, &a).unwrap();
            for ((a, b), radius) in a.outputs.iter().zip(&b.outputs).zip(budget.activity()) {
                assert!((f64::from(*a) - f64::from(*b)).abs() <= radius + 1e-6);
            }
        }
        assert!(switched);
    }
}

#[test]
fn continuous_graph_composes_in_a_bounded_transactional_plan() {
    use nerva::{
        core::{
            continuous::{ContinuousParams, SlowState},
            stochastic::{AdditiveNoise, NoiseDistribution},
        },
        framework::mechanism::{
            ContinuousGraph, ExecutionMode, PlanBudget, PlanSpec, PortRegistry,
        },
    };

    let config = IterativeConfig {
        persistent_state: true,
        ..config(3)
    };
    let params = ContinuousParams {
        memory: 0.4,
        slow: Some(SlowState {
            retention: 0.5,
            input_gain: 0.2,
            coupling: 0.3,
        }),
        noise: Some(AdditiveNoise {
            distribution: NoiseDistribution::Uniform,
            deviation: 0.1,
        }),
        ..ContinuousParams::default()
    };
    let spike = IterativeExecution::new(cyclic_network(), config.clone()).unwrap();
    assert!(matches!(
        ContinuousGraph::new(&spike, 91),
        Err(IterativeError::Config(_))
    ));
    let mut learned =
        IterativeExecution::new_continuous(cyclic_network(), config.clone(), params).unwrap();
    learned
        .set_halting(HaltingConfig {
            mode: HaltingMode::Learned,
            ..HaltingConfig::fixed(3)
        })
        .unwrap();
    assert!(matches!(
        ContinuousGraph::new(&learned, 91),
        Err(IterativeError::Config(_))
    ));
    let mut native = IterativeExecution::new_continuous(cyclic_network(), config, params).unwrap();
    native.set_noise_stream_state(91);
    type Drive = Vec<(NeuronId, f32)>;
    let mut registry = PortRegistry::default();
    registry
        .register_borrowed::<Drive, _>("graph".into(), ContinuousGraph::new(&native, 91).unwrap())
        .unwrap();
    registry
        .register_join("readout".into(), |input: &Drive, outputs: &Vec<f32>| {
            if input.is_empty() {
                return Err(IterativeError::Config("empty readout request"));
            }
            Ok(outputs.clone())
        })
        .unwrap();
    let spec = PlanSpec::Parallel {
        branches: vec![PlanSpec::Sequence(vec![]), PlanSpec::Call("graph".into())],
        join: "readout".into(),
    };
    let plan = registry
        .compile_bounded::<Drive, Vec<f32>>(
            &spec,
            ExecutionMode::TokenInference,
            PlanBudget {
                calls: 2,
                node_visits: 3,
            },
        )
        .unwrap();
    let mut session = plan.session().unwrap();
    let mut independent = plan.session().unwrap();
    let input = vec![(NeuronId(1), 0.3)];
    native.run_inference(&input).unwrap();
    let first = session.run(input.clone()).unwrap();
    assert_eq!(first.as_slice(), native.outputs());
    assert_eq!(independent.run(input.clone()).unwrap(), first);

    assert!(session.run(vec![]).is_err());
    native.run_inference(&input).unwrap();
    let second = session.run(input.clone()).unwrap();
    assert_eq!(second.as_slice(), native.outputs());
    assert_ne!(first, second);

    session.reset().unwrap();
    assert_eq!(session.run(input).unwrap(), first);
}

#[test]
fn continuous_graph_and_multiscale_memory_share_a_typed_plan() {
    use nerva::{
        core::continuous::ContinuousParams,
        framework::mechanism::{
            ContinuousGraph, DifferentiableMechanism, ExecutionMode, InstanceError,
            MapMechanismError, Mechanism, MemoryError, MemoryState, MultiScaleMemory, PlanBudget,
            PlanSpec, PortRegistry, PortRunError,
        },
    };
    use std::num::NonZeroUsize;

    #[derive(Debug, PartialEq)]
    enum OperationError {
        Graph(IterativeError),
        Memory(MemoryError),
    }

    let mut native = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            persistent_state: true,
            ..config(2)
        },
        ContinuousParams::default(),
    )
    .unwrap();
    let width = NonZeroUsize::new(native.neuron_ids().len()).unwrap();
    let retentions = vec![0.0, 0.75];
    let reference = MultiScaleMemory::new(width, retentions.clone()).unwrap();
    let mut reference_state = reference.initial_state().unwrap();
    let memory = MultiScaleMemory::new(width, retentions).unwrap();
    let mapped_memory = MapMechanismError::new(memory, OperationError::Memory);
    let valid_seed = vec![1.0; width.get() * 2];
    let drive = vec![0.25; width.get()];
    let native_gradient = mapped_memory
        .inner()
        .backward(&drive, &reference_state, &valid_seed, &valid_seed)
        .unwrap();
    assert_eq!(
        mapped_memory.backward(&drive, &reference_state, &valid_seed, &valid_seed),
        Ok(native_gradient)
    );
    assert!(matches!(
        mapped_memory.backward(&drive, &reference_state, &[], &valid_seed),
        Err(OperationError::Memory(MemoryError::InputWidth { .. }))
    ));

    type Drive = Vec<(NeuronId, f32)>;
    let mut registry = PortRegistry::default();
    let graph = ContinuousGraph::new(&native, 9).unwrap();
    registry
        .register_borrowed::<Drive, _>(
            "graph".into(),
            MapMechanismError::new(graph, OperationError::Graph),
        )
        .unwrap();
    registry
        .register_borrowed::<Vec<f32>, _>("memory".into(), mapped_memory)
        .unwrap();
    let plan = registry
        .compile_bounded::<Drive, MemoryState>(
            &PlanSpec::Sequence(vec![
                PlanSpec::Call("graph".into()),
                PlanSpec::Call("memory".into()),
            ]),
            ExecutionMode::TokenInference,
            PlanBudget {
                calls: 2,
                node_visits: 3,
            },
        )
        .unwrap();
    let mut session = plan.session().unwrap();
    for amplitude in [0.2, 0.4, -0.3] {
        assert!(matches!(
            session.run(vec![(NeuronId(999), amplitude)]),
            Err(InstanceError::Mechanism(PortRunError::Operation(
                OperationError::Graph(IterativeError::UnknownNeuron(NeuronId(999)))
            )))
        ));
        let input = vec![(NeuronId(1), amplitude)];
        native.run_inference(&input).unwrap();
        let (_, next) = reference
            .transition(native.outputs(), &reference_state)
            .unwrap();
        reference_state = next;
        assert_eq!(
            session.run(input).unwrap().as_ref().as_ref(),
            reference_state.as_ref()
        );
    }
}

#[cfg(feature = "training")]
#[test]
fn continuous_graph_pullback_matches_sequence_finite_differences() {
    use nerva::{
        core::continuous::{ContinuousParams, SlowState},
        framework::mechanism::{
            ContinuousGraph, ContinuousGraphCotangent, ExecutionMode, PlanSpec, PortCotangent,
            PortRegistry,
        },
    };

    type Drive = Vec<(NeuronId, f32)>;
    for persistent_state in [false, true] {
        let config = IterativeConfig {
            persistent_state,
            ..config(3)
        };
        let params = ContinuousParams {
            memory: 0.4,
            slow: Some(SlowState {
                retention: 0.5,
                input_gain: 0.2,
                coupling: 0.3,
            }),
            ..ContinuousParams::default()
        };
        let native = IterativeExecution::new_continuous(cyclic_network(), config, params).unwrap();
        let mut registry = PortRegistry::default();
        ContinuousGraph::new(&native, 9)
            .unwrap()
            .register(&mut registry, "graph".into())
            .unwrap();
        let spec = PlanSpec::Call("graph".into());
        let plan = registry
            .compile::<Drive, Vec<f32>>(&spec, ExecutionMode::Research, 1)
            .unwrap();
        let inputs = vec![
            vec![(NeuronId(1), 0.2), (NeuronId(1), -0.05)],
            vec![(NeuronId(2), 0.3)],
        ];
        let seeds = || vec![None, Some(PortCotangent::new(vec![1.0_f32, -0.5]))];
        let (_, full) = plan
            .session()
            .unwrap()
            .record_sequence(inputs.clone(), 2)
            .unwrap();
        let (_, replay) = plan
            .session()
            .unwrap()
            .record_checkpointed_sequence(inputs.clone(), 2, std::num::NonZeroUsize::MIN)
            .unwrap();
        let full = full.backward(seeds(), BTreeMap::new()).unwrap();
        let replay = replay.backward(seeds(), BTreeMap::new()).unwrap();
        assert_eq!(full.initial_states.contains_key("graph"), persistent_state);
        if persistent_state {
            assert_eq!(
                full.initial_states["graph"]
                    .get::<ContinuousGraphCotangent>()
                    .unwrap(),
                replay.initial_states["graph"]
                    .get::<ContinuousGraphCotangent>()
                    .unwrap(),
            );
        }
        let evaluate = |inputs: Vec<Drive>| {
            let mut session = plan.session().unwrap();
            session.run(inputs[0].clone()).unwrap();
            let output = session.run(inputs[1].clone()).unwrap();
            output[0] - 0.5 * output[1]
        };
        for (step, drive) in inputs.iter().enumerate() {
            let analytic = full.steps[step].input.as_ref();
            let replayed = replay.steps[step].input.as_ref();
            assert_eq!(analytic.is_some(), replayed.is_some());
            for index in 0..drive.len() {
                let mut plus = inputs.clone();
                let mut minus = inputs.clone();
                let delta = 0.001;
                plus[step][index].1 += delta;
                minus[step][index].1 -= delta;
                let numeric = (evaluate(plus) - evaluate(minus)) / (2.0 * delta);
                let derivative = analytic.map_or(0.0, |row| row.get::<Vec<f32>>().unwrap()[index]);
                assert!((numeric - derivative).abs() < 0.0002);
                if let Some(row) = replayed {
                    assert_eq!(derivative, row.get::<Vec<f32>>().unwrap()[index]);
                }
            }
        }
        assert!(full.steps.iter().all(|step| step.parameters.is_empty()));
    }
}

#[cfg(feature = "training")]
#[test]
fn graph_and_memory_pullbacks_compose_across_calls() {
    use nerva::{
        core::continuous::ContinuousParams,
        framework::mechanism::{
            ContinuousGraph, ExecutionMode, MemoryState, MultiScaleMemory, PlanSpec, PortCotangent,
            PortRegistry,
        },
    };
    use std::{error::Error, num::NonZeroUsize};

    type Drive = Vec<(NeuronId, f32)>;
    let native = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            persistent_state: true,
            ..config(2)
        },
        ContinuousParams::default(),
    )
    .unwrap();
    // Boxing retains each originating error as a downcastable source.
    let mut registry: PortRegistry<'_, Box<dyn Error>> = PortRegistry::default();
    ContinuousGraph::new(&native, 9)
        .unwrap()
        .register_mapped(&mut registry, "graph".into())
        .unwrap();
    let width = NonZeroUsize::new(native.neuron_ids().len()).unwrap();
    let memory = MultiScaleMemory::new(width, vec![0.25, 0.8]).unwrap();
    memory.register(&mut registry, "memory".into()).unwrap();
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Call("graph".into()),
        PlanSpec::Call("memory".into()),
    ]);
    let plan = registry
        .compile::<Drive, MemoryState>(&spec, ExecutionMode::Research, 2)
        .unwrap();
    let input = |amplitude| vec![vec![(NeuronId(1), amplitude)], vec![(NeuronId(2), -0.1)]];
    let (_, recording) = plan
        .session()
        .unwrap()
        .record_sequence(input(0.3), 2)
        .unwrap();
    let gradients = recording
        .backward(
            vec![None, Some(PortCotangent::new(vec![0.0_f32, 0.0, 0.5, 1.0]))],
            BTreeMap::new(),
        )
        .unwrap();
    let derivative = gradients.steps[0]
        .input
        .as_ref()
        .unwrap()
        .get::<Vec<f32>>()
        .unwrap()[0];
    let evaluate = |amplitude| {
        let mut session = plan.session().unwrap();
        let [first, last] = input(amplitude).try_into().unwrap();
        session.run(first).unwrap();
        let output = session.run(last).unwrap();
        let row: &[f32] = output.as_ref().as_ref();
        0.5 * row[2] + row[3]
    };
    let delta = 0.001;
    let numeric = (evaluate(0.3 + delta) - evaluate(0.3 - delta)) / (2.0 * delta);
    assert!(derivative.abs() > 0.01);
    assert!((numeric - derivative).abs() < 0.0002);
    assert!(gradients.initial_states.contains_key("graph"));
    assert!(gradients.initial_states.contains_key("memory"));

    let error = plan
        .session()
        .unwrap()
        .run(vec![(NeuronId(999), 0.3)])
        .unwrap_err();
    use nerva::framework::mechanism::{InstanceError, PortRunError};
    let InstanceError::Mechanism(PortRunError::Operation(error)) = error else {
        panic!("expected an operation error");
    };
    assert!(matches!(
        error.downcast_ref::<IterativeError>(),
        Some(IterativeError::UnknownNeuron(NeuronId(999)))
    ));
}

#[cfg(feature = "training")]
#[test]
fn continuous_graph_biases_and_weights_train_in_a_materialized_plan() {
    use nerva::{
        core::continuous::ContinuousParams,
        framework::mechanism::{
            ContinuousGraph, ExecutionMode, PlanDocument, PlanSpec, PortCotangent,
        },
        training::{NamedGradients, PlanBuildError, PlanFactories, PlanParameters, Sgd},
    };

    type Drive = Vec<(NeuronId, f32)>;
    let mut native = IterativeExecution::new_continuous(
        cyclic_network(),
        IterativeConfig {
            persistent_state: true,
            ..config(2)
        },
        ContinuousParams {
            memory: 0.3,
            ..ContinuousParams::default()
        },
    )
    .unwrap();
    native
        .set_continuous_bias_offsets(BTreeMap::from([(NeuronId(2), -0.07)]))
        .unwrap();
    let mut factories = PlanFactories::<IterativeError>::default();
    factories
        .register_continuous_graph_parameters(
            "graph",
            ContinuousGraph::new(&native, 9).unwrap(),
            [NeuronId(1)].into(),
            [SynapseId(2)].into(),
        )
        .unwrap();
    let document = PlanDocument::V1(PlanSpec::Call("graph".into()));
    let initial = |bias, weight| {
        let mut table = PlanParameters::default();
        table
            .register("graph", "bias_offset.1", bias, -1.0..=1.0)
            .unwrap();
        table
            .register("graph", "synapse_weight.2", weight, -1.0..=1.0)
            .unwrap();
        table
    };
    let inputs = || vec![vec![(NeuronId(1), 0.17)], vec![(NeuronId(2), 0.21)]];
    let evaluate = |table: &PlanParameters| {
        let generation = factories.materialize(&document, table).unwrap();
        let plan = generation
            .compile::<Drive, Vec<f32>>(ExecutionMode::Research, 1)
            .unwrap();
        let (outputs, recorded) = plan
            .session()
            .unwrap()
            .record_checkpointed_sequence(inputs(), 2, std::num::NonZeroUsize::MIN)
            .unwrap();
        let gradients = recorded
            .backward(
                vec![None, Some(PortCotangent::new(vec![0.5_f32, 1.0]))],
                BTreeMap::new(),
            )
            .unwrap();
        (0.5 * outputs[1][0] + outputs[1][1], gradients.steps)
    };

    assert!(matches!(
        factories.materialize(&document, &initial(0.13, -0.1)),
        Err(PlanBuildError::Mechanism(IterativeError::Config(_)))
    ));
    let table = initial(0.13, 0.41);
    let (before, steps) = evaluate(&table);
    native
        .set_continuous_bias_offsets(BTreeMap::from([(NeuronId(1), 0.13), (NeuronId(2), -0.07)]))
        .unwrap();
    native
        .network_mut()
        .synapse_mut(SynapseId(2))
        .unwrap()
        .set_weight(Weight::new(0.41).unwrap())
        .unwrap();
    native.refresh_edges().unwrap();
    for input in inputs() {
        native.run_inference(&input).unwrap();
    }
    assert_eq!(before, 0.5 * native.outputs()[0] + native.outputs()[1]);
    let analytic = |parameter: &str| -> f32 {
        steps
            .iter()
            .flat_map(|step| &step.parameters)
            .map(|call| {
                let named = call.gradient.downcast_ref::<NamedGradients>().unwrap();
                assert_eq!(named.len(), 2);
                named[parameter].derivative
            })
            .sum()
    };
    let delta = 0.001;
    let bias_numeric = (evaluate(&initial(0.13 + delta, 0.41)).0
        - evaluate(&initial(0.13 - delta, 0.41)).0)
        / (2.0 * delta);
    let weight_numeric = (evaluate(&initial(0.13, 0.41 + delta)).0
        - evaluate(&initial(0.13, 0.41 - delta)).0)
        / (2.0 * delta);
    assert!(weight_numeric.abs() > 0.01);
    assert!((analytic("bias_offset.1") - bias_numeric).abs() < 0.0002);
    assert!((analytic("synapse_weight.2") - weight_numeric).abs() < 0.0002);
    let updated = Sgd::new(0.05)
        .unwrap()
        .update_plan_parameters(&table, &steps)
        .unwrap();
    assert!(evaluate(&updated).0 < before);
}

#[test]
fn changing_incoming_budget_recomputes_gates_without_changing_activity() {
    use std::num::NonZeroUsize;
    use nerva::core::continuous::ContinuousParams;
    let mut network = Network::new();
    for id in 1..=3 {
        network.add_neuron(neuron(id, Polarity::Excitatory)).unwrap();
    }
    for (id, from, to) in [(1, 1, 3), (2, 2, 3)] {
        network.add_synapse(synapse(id, from, to)).unwrap();
    }
    let mut runtime = IterativeExecution::new_continuous(network, config(1), ContinuousParams::default()).unwrap();
    runtime.run(&[(NeuronId(1), 0.4)]).unwrap();
    let time = runtime.state().time();
    let outputs = runtime.outputs().to_vec();
    let full_gates = runtime.gates().to_vec();
    runtime.set_incoming_budget(Some(NonZeroUsize::MIN));
    assert_eq!(runtime.state().time(), time);
    assert_eq!(runtime.outputs(), outputs);
    assert_eq!(runtime.gates().iter().filter(|&&gate| gate > 0.0).count(), 1);
    let routed = runtime.run(&[(NeuronId(1), 0.4)]).unwrap();
    assert_eq!(routed.step_reports[0].aggregated_edges, 1);
    runtime.set_incoming_budget(None);
    assert_eq!(runtime.gates(), full_gates);
}

#[test]
fn continuous_batch_matches_rebuild_and_preserves_captured_graph()
-> Result<(), Box<dyn std::error::Error>> {
    let mut network = cyclic_network();
    network.add_neuron(neuron(9, Polarity::Inhibitory))?;
    network.add_synapse(synapse(7, 9, 2))?;
    let mut config = config(4);
    config.decay_length = Some(3.);
    let mut live = IterativeExecution::new_continuous(
        network.clone(),
        config.clone(),
        ContinuousParams::default(),
    )?;
    let previous = live.continuous_template()?;
    live.tick_inference(&[(NeuronId(1), 0.6)])?;
    live.set_synaptic_trace(vec![0.4; 3])?;
    live.set_synaptic_trace_read(true);
    let params = ContinuousParams {
        memory: 0.8,
        ..Default::default()
    };
    let bias = BTreeMap::from([(NeuronId(1), 0.2)]);
    let memory = BTreeMap::from([(NeuronId(9), -0.5)]);
    let ids = live.edges().synapse_ids().to_vec();
    let weights = [0.1, 0.2, 0.9].map(|w| Weight::new(w).unwrap());
    live.commit_continuous_batch(&ids, &weights, params, bias.clone(), memory.clone())?;
    let old = previous.spawn(0)?;
    assert_eq!(old.network(), &network);
    assert_ne!(old.edges(), live.edges());
    for (syn, weight) in network.synapses_mut().zip(weights) {
        syn.set_weight(weight)?;
    }
    let mut rebuilt = IterativeExecution::new_continuous(network, config, params)?;
    rebuilt.set_continuous_bias_offsets(bias)?;
    rebuilt.set_continuous_memory_offsets(memory)?;
    assert_eq!(rebuilt.edges(), live.edges());
    assert_eq!(rebuilt.network(), live.network());
    assert!(live.synaptic_trace().is_empty());
    assert!(!live.synaptic_trace_read());
    assert_eq!(live.state(), rebuilt.state());
    let cells = [NeuronId(9), NeuronId(1), NeuronId(2)];
    for n in 0..27 {
        let input = [(cells[n % 3], 0.5)];
        live.tick_inference(&input)?;
        rebuilt.tick_inference(&input)?;
        assert_eq!(live.state(), rebuilt.state());
    }
    Ok(())
}

#[test]
fn rejected_continuous_batch_keeps_weights_and_live_history()
-> Result<(), Box<dyn std::error::Error>> {
    let mut network = cyclic_network();
    network
        .synapse_mut(SynapseId(2))
        .unwrap()
        .set_plastic(false);
    let params = ContinuousParams::default();
    let mut live = IterativeExecution::new_continuous(network.clone(), config(4), params)?;
    live.tick_inference(&[(NeuronId(1), 0.6)])?;
    live.set_synaptic_trace(vec![0.4; 2])?;
    let state = live.state().clone();
    let ids = [SynapseId(1), SynapseId(2)];
    let weights = [Weight::new(0.9)?, Weight::new(0.5)?];
    let wrong = [Weight::new(0.9)?; 2];
    let unknown = BTreeMap::from([(NeuronId(3), 0.2)]);
    let invalid = BTreeMap::from([(NeuronId(2), f32::NAN)]);
    for (ids, values, bias) in [
        (ids, wrong, BTreeMap::new()),
        ([ids[1], ids[0]], weights, BTreeMap::new()),
        (ids, weights, unknown),
        (ids, weights, invalid),
    ] {
        assert!(
            live.commit_continuous_batch(&ids, &values, params, bias, BTreeMap::new())
                .is_err()
        );
        assert_eq!(live.state(), &state);
        assert_eq!(live.synaptic_trace(), [0.4; 2]);
        assert_eq!(live.network(), &network);
    }
    let _ = live.network_mut();
    let commit = |e: &mut IterativeExecution| {
        e.commit_continuous_batch(&ids, &weights, params, BTreeMap::new(), BTreeMap::new())
    };
    assert!(commit(&mut live).is_err());
    assert!(commit(&mut live.continuous_template()?.spawn(0)?).is_err());
    live.refresh_edges()?;
    commit(&mut live)?;
    assert_eq!(live.edges().amplitudes(), &[0.9, 0.5]);
    Ok(())
}

#[test]
fn paired_trace_exchange_is_involutive_and_does_not_transfer_detector_state()
-> Result<(), IterativeError> {
    let build = || IterativeExecution::new_continuous(cyclic_network(), config(2), linear_params());
    let mut x = build()?;
    let mut y = build()?;
    let gate = SynapticWriteGate::new([0.; 4])?.with_damping(WriteDamping::Depression);
    x.run_gated_trace(&[(NeuronId(1), 0.8), (NeuronId(2), 0.3)], 0.99, gate)?;
    let first = x.synaptic_trace().to_vec();
    let depression = x.write_depression().to_vec();
    assert!(x.exchange_synaptic_traces(&mut y).is_err());
    assert_eq!(x.synaptic_trace(), first);
    assert!(y.synaptic_trace().is_empty());
    y.run_inference(&[(NeuronId(1), -0.5)])?;
    x.set_synaptic_trace_read(true);
    y.set_synaptic_trace_read(false);
    let a = x.state().clone();
    let b = y.state().clone();
    assert_ne!(a, b);
    x.exchange_synaptic_traces(&mut y)?;
    assert_eq!(x.state(), &a);
    assert_eq!(y.state(), &b);
    assert!(x.synaptic_trace().is_empty());
    assert_eq!(y.synaptic_trace(), first);
    assert_eq!(x.write_depression(), depression);
    assert!(y.write_depression().is_empty());
    assert!(x.synaptic_trace_read() && !y.synaptic_trace_read());
    y.exchange_synaptic_traces(&mut x)?;
    assert_eq!(x.synaptic_trace(), first);
    assert!(y.synaptic_trace().is_empty());
    let mut other = build()?;
    other.set_channels(BTreeMap::from([(SynapseId(1), SignalChannel::Gate)]))?;
    other.run_inference(&[])?;
    assert_eq!(other.state().time(), x.state().time());
    assert!(x.exchange_synaptic_traces(&mut other).is_err());
    assert_eq!(x.synaptic_trace(), first);
    assert!(other.synaptic_trace().is_empty());
    let mut plain = IterativeExecution::new(cyclic_network(), config(2))?;
    assert!(build()?.exchange_synaptic_traces(&mut plain).is_err());
    Ok(())
}

#[test]
fn saved_cell_transfer_preserves_edges_and_checks_time_before_mutation()
-> Result<(), IterativeError> {
    use nerva::core::continuous::SlowState;
    for slow in [
        None,
        Some(SlowState {
            retention: 0.9,
            input_gain: 0.1,
            coupling: 0.3,
        }),
    ] {
        let params = ContinuousParams {
            slow,
            ..Default::default()
        };
        let build = || IterativeExecution::new_continuous(cyclic_network(), config(3), params);
        let mut lane = build()?;
        lane.set_synaptic_trace_read(true);
        let start = lane.continuous_tick_point()?;
        lane.set_synaptic_trace(vec![0.1, 0.2])?;
        for _ in 0..3 {
            lane.tick_inference(&[(NeuronId(1), 0.9)])?;
        }
        let a = lane.state().clone();
        let slow_a = lane.slow_states().to_vec();
        let mut mixed = lane.continuous_tick_point()?;
        lane.restore_continuous_tick_point(&start)?;
        lane.set_synaptic_trace(vec![-0.3, -0.4])?;
        let mut foreign = build()?;
        for _ in 0..3 {
            lane.tick_inference(&[(NeuronId(2), -0.5)])?;
            foreign.tick_inference(&[])?;
        }
        let b = lane.state().clone();
        let slow_b = lane.slow_states().to_vec();
        let donor = lane.continuous_tick_point()?;
        for mask in [&[][..], &[true], &[true, true, true]] {
            assert!(mixed.copy_cells_from(&donor, mask).is_err());
        }
        assert!(mixed.copy_cells_from(&start, &[true; 2]).is_err());
        assert!(
            mixed
                .copy_cells_from(&foreign.continuous_tick_point()?, &[true; 2])
                .is_err()
        );
        mixed.copy_cells_from(&donor, &[false; 2])?;
        lane.restore_continuous_tick_point(&mixed)?;
        assert_eq!(lane.state(), &a);
        assert_eq!(lane.slow_states(), slow_a);
        mixed.copy_cells_from(&donor, &[true, false])?;
        lane.restore_continuous_tick_point(&mixed)?;
        assert_eq!(lane.state().time(), a.time());
        assert_eq!(lane.state().step(), a.step());
        assert_eq!(lane.outputs(), &[b.outputs()[0], a.outputs()[1]]);
        assert_eq!(
            lane.state().previous_outputs(),
            &[b.previous_outputs()[0], a.previous_outputs()[1]]
        );
        if slow.is_some() {
            assert_ne!(slow_a, slow_b);
            assert_eq!(lane.slow_states(), &[slow_b[0], slow_a[1]]);
        }
        assert_eq!(lane.synaptic_trace(), &[0.1, 0.2]);
        mixed.copy_cells_from(&donor, &[true; 2])?;
        lane.restore_continuous_tick_point(&mixed)?;
        assert_eq!(lane.state(), &b);
        assert_eq!(lane.slow_states(), slow_b);
        assert_eq!(lane.synaptic_trace(), &[0.1, 0.2]);
        lane.restore_continuous_tick_point(&donor)?;
        assert_eq!(lane.state(), &b);
        assert_eq!(lane.synaptic_trace(), &[-0.3, -0.4]);
    }
    Ok(())
}

#[test]
fn tick_points_preserve_history_time_and_the_next_transition() -> Result<(), IterativeError> {
    let mut cfg = config(5);
    cfg.persistent_state = true;
    let build = || {
        IterativeExecution::new_continuous(cyclic_network(), cfg.clone(), Default::default())
    };
    let mut lane = build()?;
    let mut other = build()?;
    lane.set_synaptic_trace_read(true);
    lane.set_synaptic_trace(vec![-0.1, 0.3])?;
    for _ in 0..7 {
        lane.tick_inference(&[(NeuronId(1), 0.75)])?;
    }
    let before = lane.state().clone();
    assert_ne!(before.outputs(), before.previous_outputs());
    let point = lane.continuous_tick_point()?;
    let untouched = other.state().clone();
    assert!(other.restore_continuous_tick_point(&point).is_err());
    assert_eq!(other.state(), &untouched);
    let next = lane.tick_inference(&[])?;
    let after = lane.state().clone();
    for _ in 0..3 {
        lane.clear_synaptic_trace();
        lane.reset()?;
        lane.tick_inference(&[(NeuronId(2), -0.5)])?;
        lane.restore_continuous_tick_point(&point)?;
        assert_eq!(lane.state(), &before);
        assert_eq!(lane.synaptic_trace(), &[-0.1, 0.3]);
        assert_eq!(lane.tick_inference(&[])?, next);
        assert_eq!(lane.state(), &after);
    }
    Ok(())
}

#[test]
fn continuous_current_capture_matches_the_live_lane_before_memory_and_bias()
-> Result<(), IterativeError> {
    let params = ContinuousParams {
        bias: -0.07,
        memory: 0.6,
        gate: Some(nerva::core::gated::UpdateGate {
            recurrent: -1.2,
            input: 1.5,
            bias: -0.2,
        }),
        ..Default::default()
    };
    let mut live = IterativeExecution::new_continuous(cyclic_network(), config(1), params)?;
    let mut captured = IterativeExecution::new_continuous(cyclic_network(), config(1), params)?;
    let drive = [(NeuronId(1), 0.8), (NeuronId(2), -0.4)];
    for input in [&drive[..], &[], &drive, &[], &[]] {
        let currents = captured.tick_with_currents(input)?;
        live.tick_inference(input)?;
        assert_eq!(live.state(), captured.state());
        assert_eq!(currents.len(), 2);
        for (j, z) in currents.into_iter().enumerate() {
            let previous = live.state().previous_outputs()[j];
            assert_eq!(params.forward(previous, z).output, live.outputs()[j]);
        }
    }
    Ok(())
}
