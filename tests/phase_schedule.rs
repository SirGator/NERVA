//! Phase scheduling of a developing model, driven the way a host drives it.

#![cfg(feature = "training")]

use nerva::training::{
    PhaseEvidence, PhaseScheduler, PhaseSettings, PlasticityLevel, TopologyMode, TrainingPhase,
    TransitionConfig, TransitionReason,
};

fn config() -> TransitionConfig {
    TransitionConfig {
        stability_windows: 3,
        min_yield: 0.001,
        yield_windows: 2,
        max_development_evaluations: 100,
        max_consolidation_evaluations: 100,
    }
}

/// Evidence of a host that grew the graph and measured quality.
fn window(quality: f32, structural_changes: u64, neurons: u64, synapses: u64) -> PhaseEvidence {
    PhaseEvidence {
        quality,
        structural_changes,
        neurons,
        synapses,
        updates: 0,
        neuron_budget: u64::MAX,
        synapse_budget: u64::MAX,
        update_budget: u64::MAX,
    }
}

#[test]
fn a_growing_model_stays_in_development_until_its_topology_settles() {
    let mut scheduler = PhaseScheduler::new(config()).expect("valid configuration");
    let mut phases = Vec::new();

    let windows = [
        window(0.10, 40, 30, 200),
        window(0.25, 25, 34, 260),
        window(0.40, 12, 36, 300),
        window(0.55, 0, 36, 300),
        window(0.60, 0, 36, 300),
        window(0.62, 0, 36, 300),
    ];

    for evidence in windows {
        if let Some(transition) = scheduler.evaluate(&evidence) {
            phases.push((transition.from, transition.to, transition.reason));
        }
    }

    assert_eq!(
        phases,
        vec![(
            TrainingPhase::Development,
            TrainingPhase::Consolidation,
            TransitionReason::TopologyStable
        )]
    );
    assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);

    // The scheduler reports settings; applying them stays with the host.
    let settings = scheduler.settings();
    assert_eq!(settings.neurogenesis, PlasticityLevel::Off);
    assert_eq!(settings.topology, TopologyMode::Consolidating);
    assert!(scheduler.learning_rate(0.02) < 0.02);

    // Pretraining is done, so the host ends consolidation itself.
    assert_eq!(scheduler.advance(), Ok(TrainingPhase::FineTuning));
    assert_eq!(scheduler.settings().topology, TopologyMode::Fixed);
    assert!(!scheduler.settings().allows_structural_change());
}

#[test]
fn a_resource_budget_ends_development_before_the_topology_settles() {
    let mut scheduler = PhaseScheduler::new(config()).expect("valid configuration");

    let mut evidence = window(0.30, 30, 512, 4_096);
    assert_eq!(scheduler.evaluate(&evidence), None);

    evidence.neuron_budget = 512;
    let transition = scheduler.evaluate(&evidence).expect("budget reached");
    assert_eq!(transition.reason, TransitionReason::BudgetReached);
    assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
}

#[test]
fn growth_that_stops_paying_off_ends_development() {
    let mut scheduler = PhaseScheduler::new(config()).expect("valid configuration");

    assert_eq!(scheduler.evaluate(&window(0.50, 20, 40, 400)), None);
    // Twenty more connections, no measurable gain.
    assert_eq!(scheduler.evaluate(&window(0.50, 20, 42, 420)), None);

    let transition = scheduler
        .evaluate(&window(0.50, 20, 44, 440))
        .expect("second low-yield window");
    assert_eq!(transition.reason, TransitionReason::LowStructuralYield);
    assert_eq!(scheduler.phase(), TrainingPhase::Consolidation);
}

#[test]
fn inference_settings_share_the_frozen_topology_of_fine_tuning() {
    let fine_tuning = PhaseSettings::for_phase(TrainingPhase::FineTuning);
    let inference = PhaseSettings::inference();

    assert_eq!(inference.topology, fine_tuning.topology);
    assert_eq!(inference.neurogenesis, fine_tuning.neurogenesis);
    assert!(!inference.allows_structural_change());
    assert_eq!(inference.learning_rate_factor, 0.0);
    assert!(fine_tuning.learning_rate_factor > inference.learning_rate_factor);
}
