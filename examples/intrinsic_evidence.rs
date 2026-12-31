//! E-15: delayed synaptic evidence from the native event observer.
use std::error::Error;

use nerva::{
    config::{NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::NoPlasticity,
    math::Position3D,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};
use serde_json::{Value, json};

const CUE_SOURCE: NeuronId = NeuronId(1);
const TARGET: NeuronId = NeuronId(2);
const RELAY: NeuronId = NeuronId(3);
const CONTACT: SynapseId = SynapseId(1);
const CUE: SimTime = SimTime(2);
const PROBE: SimTime = SimTime(4);
const INITIAL: f32 = 0.25;
const WINDOWS: u32 = 1024;
type Result<T> = std::result::Result<T, Box<dyn Error>>;

fn present(
    weight: f32,
    return_enabled: bool,
    external: &[f32],
    refractory: u64,
    audit: bool,
) -> Result<Simulation<NoPlasticity>> {
    let mut network = Network::new();
    for (id, threshold, refractory_period_us) in [
        (CUE_SOURCE, 0.5, 0),
        (TARGET, 0.25, refractory),
        (RELAY, 0.5, 0),
    ] {
        let config = NeuronConfig {
            resting_potential: 0.0,
            reset_potential: 0.0,
            threshold,
            refractory_period_us,
            ..NeuronConfig::default()
        };
        network.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            config,
            SimTime::ZERO,
        )?)?;
    }
    for (id, source, target, amplitude, enabled) in [
        (CONTACT, CUE_SOURCE, TARGET, 0.125 + 0.75 * weight, true),
        (SynapseId(2), TARGET, RELAY, 1.0, true),
        (SynapseId(3), RELAY, TARGET, 0.25, return_enabled),
    ] {
        let mut synapse = Synapse::new(id, source, target, Weight::new(amplitude)?, 1, false)?;
        synapse.set_enabled(enabled);
        network.add_synapse(synapse)?;
    }

    let mut runtime = Simulation::new(network, NoPlasticity, RuntimeConfig::default(), 1.0)?;
    runtime.set_dynamics_auditing(audit);
    runtime.schedule_external_input(SimTime(1), CUE_SOURCE, 1.0)?;
    for &amplitude in external {
        runtime.schedule_external_input(PROBE, TARGET, amplitude)?;
    }
    runtime.run_until(PROBE)?;
    Ok(runtime)
}

#[derive(Default)]
struct Sample {
    innovation: Option<f32>,
    contribution: f64,
    external: Option<f64>,
}

fn samples(events: &[ObservationEvent]) -> (Sample, Sample) {
    let mut cue = Sample::default();
    let mut probe = Sample::default();
    for event in events {
        match *event {
            ObservationEvent::SynapticArrival {
                synapse_id: CONTACT,
                target: TARGET,
                time: CUE,
                amplitude,
                ..
            } => cue.contribution += f64::from(amplitude),
            ObservationEvent::ExternalInput {
                target: TARGET,
                time: PROBE,
                amplitude,
            } => *probe.external.get_or_insert(0.0) += f64::from(amplitude),
            ObservationEvent::NeuronIntegrated {
                target: TARGET,
                time,
                summed_input,
                refractory_until,
                ..
            } if time >= refractory_until => {
                if time == CUE {
                    cue.innovation = Some(summed_input);
                } else if time == PROBE {
                    probe.innovation = Some(summed_input);
                }
            }
            _ => {}
        }
    }
    (cue, probe)
}

#[derive(Clone, Copy)]
enum Reference {
    Total,
    External,
}

fn evidence(cue: &Sample, probe: &Sample, reference: Reference) -> Option<f32> {
    let prediction = cue.innovation?;
    let probe_input = probe.innovation?;
    if cue.contribution == 0.0 {
        return None;
    }
    let observation = match reference {
        Reference::Total => f64::from(probe_input),
        Reference::External => probe.external?,
    };
    Some((2.0 * cue.contribution * (observation - f64::from(prediction))) as f32)
}

fn update(weight: f32, evidence: Option<f32>) -> f32 {
    let Some(evidence) = evidence else {
        return weight;
    };
    let target = if evidence > 0.0 { 1.0 } else { 0.0 };
    weight + 0.25 * evidence.abs().min(1.0) * (target - weight)
}

fn compare_inputs() -> Result<Value> {
    let intact = present(INITIAL, true, &[0.25], 0, true)?;
    let cut = present(INITIAL, false, &[0.25], 0, true)?;
    let alias = present(INITIAL, false, &[0.5], 0, true)?;
    let silent = present(INITIAL, true, &[], 0, true)?;
    let zero = present(INITIAL, true, &[0.25, -0.25], 0, true)?;
    let refractory = present(INITIAL, true, &[0.25], 3, true)?;
    let without_audit = present(INITIAL, true, &[0.25], 0, false)?;
    assert_eq!(intact.network(), without_audit.network());
    assert_eq!(intact.next_event_time(), without_audit.next_event_time());

    let (cue, probe) = samples(intact.event_log());
    let (cut_cue, cut_probe) = samples(cut.event_log());
    let (alias_cue, alias_probe) = samples(alias.event_log());
    assert_eq!(cue.innovation, Some(5.0 / 16.0));
    assert_eq!(cue.innovation, alias_cue.innovation);
    assert_eq!(probe.innovation, alias_probe.innovation);
    assert_eq!(probe.innovation, Some(0.5));
    let raw = evidence(&cue, &probe, Reference::Total);
    let corrected = evidence(&cue, &probe, Reference::External);
    assert_eq!(raw, Some(15.0 / 128.0));
    assert_eq!(corrected, Some(-5.0 / 128.0));
    assert_eq!(corrected, evidence(&cut_cue, &cut_probe, Reference::Total));
    assert_eq!(raw, evidence(&alias_cue, &alias_probe, Reference::External));
    assert!(intact.event_log().iter().any(|event| matches!(
        event,
        ObservationEvent::NeuronIntegrated {
            target: TARGET,
            time: CUE,
            potential_after: 0.0,
            spiked: true,
            ..
        }
    )));

    for (runtime, expected) in [
        (silent, None),
        (zero, Some(-25.0 / 128.0)),
        (refractory, None),
    ] {
        let (cue, probe) = samples(runtime.event_log());
        let measured = evidence(&cue, &probe, Reference::External);
        assert_eq!(measured, expected);
        if expected.is_none() {
            assert_eq!(update(INITIAL, measured), INITIAL);
        }
    }
    Ok(json!({
        "untagged_evidence": raw,
        "external_evidence": corrected,
        "tagged_alias_distinguished": true,
        "missing_and_cancelled_input_distinguished": true,
        "refractory_probe_excluded": true,
        "audit_network_equal": true,
    }))
}

fn train() -> Result<Value> {
    let mut tagged = INITIAL;
    let mut cut = INITIAL;
    let mut raw = INITIAL;
    for _ in 0..WINDOWS {
        for (weight, enabled, reference) in [
            (&mut tagged, true, Reference::External),
            (&mut cut, false, Reference::Total),
            (&mut raw, true, Reference::Total),
        ] {
            let runtime = present(*weight, enabled, &[0.5], 0, true)?;
            let (cue, probe) = samples(runtime.event_log());
            let measured = evidence(&cue, &probe, reference);
            assert!(measured.is_some(), "expected an eligible probe");
            *weight = update(*weight, measured);
            assert!((0.0..=1.0).contains(weight));
        }
        assert_eq!(tagged, cut);
    }
    assert!((tagged - 0.5).abs() <= 0.001);
    assert!((raw - 5.0 / 6.0).abs() <= 0.001);
    Ok(json!({
        "presentations": WINDOWS,
        "external_reference_weight": tagged,
        "physical_cut_weight": cut,
        "summed_input_weight": raw,
        "matching_weight_history": true,
    }))
}

fn main() -> Result<()> {
    println!(
        "{}",
        json!({"controls": compare_inputs()?, "learning": train()?})
    );
    Ok(())
}
