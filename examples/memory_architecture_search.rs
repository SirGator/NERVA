use nerva::{
    experiment::architecture_search::{ArchitectureSpace, Objectives, pareto_frontier},
    framework::mechanism::{
        Effects, ExecutionMode, Mechanism, MemoryError, MemoryState, MultiScaleMemory, PlanSpec,
        PortRegistry, TypedPlan,
    },
};
use std::{collections::BTreeMap, error::Error, num::NonZeroUsize};

struct ReadMemory;

impl Mechanism for ReadMemory {
    type Input = MemoryState;
    type Output = Vec<f32>;
    type State = ();
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), MemoryError> {
        Ok(())
    }

    fn transition(&self, input: &MemoryState, _: &()) -> Result<(Vec<f32>, ()), MemoryError> {
        Ok((input.as_ref().to_vec(), ()))
    }
}

fn call(name: &str) -> PlanSpec {
    PlanSpec::Call(name.into())
}

fn samples(start: usize) -> impl Iterator<Item = (f32, f32)> {
    (start..start + 256).map(|index| {
        let signal = if index % 20 < 10 { 1.0 } else { -1.0 };
        let noise = (index as f64 * 2.71).sin() as f32 * 0.8;
        (signal + noise, signal)
    })
}

fn evaluate(
    plan: &TypedPlan<'_, '_, Vec<f32>, Vec<f32>, MemoryError>,
    start: usize,
) -> Result<f64, Box<dyn Error>> {
    let mut session = plan.session()?;
    let mut error = 0.0;
    for (input, expected) in samples(start) {
        let output = session.run(vec![input])?;
        error += f64::from(output[0] - expected).powi(2);
    }
    Ok(error / 256.0)
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut registry = PortRegistry::default();
    for (name, retention) in [("fast", 0.25), ("medium", 0.5), ("slow", 0.75)] {
        let memory = MultiScaleMemory::new(NonZeroUsize::MIN, vec![retention])?;
        registry.register_borrowed::<Vec<f32>, _>(name.into(), memory)?;
    }
    registry.register("read".into(), ReadMemory)?;

    let alternatives = |names: &[&str]| {
        std::iter::once(PlanSpec::Sequence(vec![]))
            .chain(
                names
                    .iter()
                    .map(|name| PlanSpec::Sequence(vec![call(name), call("read")])),
            )
            .collect::<Vec<_>>()
    };
    let space = ArchitectureSpace {
        template: PlanSpec::Sequence(vec![call("first"), call("second")]),
        choices: BTreeMap::from([
            ("first".into(), alternatives(&["fast", "medium"])),
            ("second".into(), alternatives(&["slow"])),
        ]),
    };
    let candidates = space.candidates(6)?;
    let mut plans = Vec::new();
    let mut points = Vec::new();
    for candidate in &candidates {
        let plan = registry.compile::<Vec<f32>, Vec<f32>>(
            candidate.plan.specification(),
            ExecutionMode::TokenInference,
            4,
        )?;
        let validation_loss = evaluate(&plan, 0)?;
        let calls = plan.calls_per_run() as u128;
        let states = candidate
            .choices
            .values()
            .filter(|&&choice| choice > 0)
            .count() as u128;
        points.push(Objectives {
            validation_loss,
            resources: [calls, states],
        });
        plans.push(plan);
    }
    let frontier = pareto_frontier(&points)?;
    println!("first,second,calls,state_values,validation_mse,test_mse,pareto");
    for (index, ((candidate, plan), point)) in candidates.iter().zip(plans).zip(points).enumerate()
    {
        let test = evaluate(&plan, 512)?;
        println!(
            "{},{},{},{},{:.6},{:.6},{}",
            candidate.choices["first"],
            candidate.choices["second"],
            point.resources[0],
            point.resources[1],
            point.validation_loss,
            test,
            frontier.contains(&index)
        );
    }
    Ok(())
}
