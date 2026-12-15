//! Two overlapping construction fields in a single native runtime.
//! Run with `cargo run --example framework_minimal`.
use nerva::{
    RegionConfig, SystemConfig,
    core::{NeuronId, SimTime},
    framework::{Observe, Registry, Step, TissuePlan},
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut left = RegionConfig::new(8);
    left.geometry.center.x = -0.5;
    let mut right = left;
    right.geometry.center.x = 0.5;
    right.plasticity.learning_rate *= 0.5;
    let plan = TissuePlan::new(SystemConfig {
        seed: 75,
        fan_in: 3,
        ..Default::default()
    })
    .with(Step::Spawn(vec![left, right]))
    .with(Step::Learning(true));
    let mut system = plan.build(&Registry::default())?;
    system.schedule_external_input(SimTime(10), NeuronId(0), 25.)?;
    let view = system.advance(SimTime(2_000))?;
    println!(
        "cells={} contacts={} spikes={} horizon_us={}",
        view.network.neuron_count(),
        view.network.synapse_count(),
        view.report.spikes_emitted,
        view.horizon.0
    );
    Ok(())
}
