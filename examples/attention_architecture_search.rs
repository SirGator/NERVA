use nerva::{
    compute::tensor::attention::{AttentionError, DiscardedMassBudget, KeyValueWindow},
    experiment::architecture_search::{ArchitectureSpace, Objectives, pareto_frontier},
    framework::mechanism::{
        AssociativeInput, AssociativeWriteRule, ExecutionMode, KeyValueRow,
        LinearAssociativeMemory, MemoryError, PlanBudget, PlanSpec, PortRegistry, TypedPlan,
        WindowAttention, WindowAttentionInput, WindowAttentionSelection, WindowMemory,
    },
};
use std::{borrow::Borrow, collections::BTreeMap, error::Error, num::NonZeroUsize, rc::Rc};

const SEEDS: [u64; 5] = [7, 29, 71, 113, 227];
const WIDTH: usize = 16;
const ROWS: usize = 64;
const SAMPLES: usize = 128;
const WINDOWS: [usize; 3] = [8, 32, ROWS];

struct Step(AssociativeInput);

impl Borrow<KeyValueRow> for Step {
    fn borrow(&self) -> &KeyValueRow {
        self.0.write.as_ref().expect("each benchmark step writes")
    }
}

impl Borrow<AssociativeInput> for Step {
    fn borrow(&self) -> &AssociativeInput {
        &self.0
    }
}

impl Step {
    fn write(&self) -> &KeyValueRow {
        self.borrow()
    }
}

struct Sample {
    steps: Vec<Step>,
    expected: f32,
}

fn samples(seed: u64) -> Vec<Sample> {
    let mut state = seed;
    let mut next = || {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
        state >> 32
    };
    (0..SAMPLES)
        .map(|index| {
            let age = 1 + (index + (seed as usize % (ROWS - 1))) % (ROWS - 1);
            let mut steps = (0..ROWS)
                .map(|_| {
                    Step(AssociativeInput {
                        query: Vec::new(),
                        write: Some(KeyValueRow {
                            key: (0..WIDTH)
                                .map(|_| if next() & 1 == 0 { -2.0 } else { 2.0 })
                                .collect(),
                            value: vec![if next() & 1 == 0 { -1.0 } else { 1.0 }],
                        }),
                    })
                })
                .collect::<Vec<_>>();
            let target = steps[ROWS - 1 - age].write();
            let expected = target.value[0];
            let cue = target.key.clone();
            for step in &mut steps {
                step.0.query = step.write().key.clone();
            }
            steps[ROWS - 1].0.query = cue;
            Sample { steps, expected }
        })
        .collect()
}

#[derive(Default)]
struct Score {
    squared_error: f64,
    correct: usize,
}

fn evaluate<E: Error + 'static>(
    plan: &TypedPlan<'_, '_, Step, Vec<f32>, E>,
    dataset: Vec<Sample>,
    scale: f32,
) -> Result<Score, Box<dyn Error>> {
    let mut result = Score::default();
    let mut session = plan.session()?;
    for Sample { steps, expected } in dataset {
        session.reset()?;
        let mut output = 0.0;
        for step in steps {
            output = session.run(step)?[0];
        }
        output *= scale;
        result.squared_error += (f64::from(output) - f64::from(expected)).powi(2);
        result.correct += usize::from(output.is_sign_positive() == expected.is_sign_positive());
    }
    Ok(result)
}

enum RecallPlan<'r, 'a> {
    Window(TypedPlan<'r, 'a, Step, Vec<f32>, AttentionError>),
    Associative(TypedPlan<'r, 'a, Step, Vec<f32>, MemoryError>, f32),
}

impl RecallPlan<'_, '_> {
    fn evaluate(&self, seed: u64) -> Result<Score, Box<dyn Error>> {
        let dataset = samples(seed);
        match self {
            Self::Window(plan) => evaluate(plan, dataset, 1.0),
            Self::Associative(plan, scale) => evaluate(plan, dataset, *scale),
        }
    }

    fn calls_per_step(&self) -> usize {
        match self {
            Self::Window(plan) => plan.calls_per_run(),
            Self::Associative(plan, _) => plan.calls_per_run(),
        }
    }
}

fn call(name: &str) -> PlanSpec {
    PlanSpec::Call(name.into())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mode = std::env::args().nth(1);
    let (compare_associative, compare_delta) = match mode.as_deref() {
        None => (false, false),
        Some("--include-associative") => (true, false),
        Some("--include-delta") => (true, true),
        Some(_) => {
            return Err("select --include-associative, --include-delta, or omit the option".into());
        }
    };
    let mut registry = PortRegistry::default();
    let window_names: Vec<_> = WINDOWS
        .iter()
        .map(|width| format!("window-{width}"))
        .collect();
    for (&window, name) in WINDOWS.iter().zip(&window_names) {
        registry.register_borrowed::<Step, _>(
            name.clone(),
            WindowMemory::new(NonZeroUsize::new(window).unwrap(), WIDTH, 1)?,
        )?;
    }
    registry.register_join(
        "query_cache".into(),
        |step: &Step, window: &Rc<KeyValueWindow>| {
            Ok(WindowAttentionInput {
                query: step.0.query.clone(),
                window: Rc::clone(window),
            })
        },
    )?;
    let selections = [
        ("dense", WindowAttentionSelection::Dense),
        ("top-1", WindowAttentionSelection::TopK(NonZeroUsize::MIN)),
        (
            "top-4",
            WindowAttentionSelection::TopK(NonZeroUsize::new(4).unwrap()),
        ),
        (
            "mass-0.35",
            WindowAttentionSelection::Mass(DiscardedMassBudget::new(0.35).unwrap()),
        ),
    ];
    for &(name, selection) in &selections {
        registry.register(name.into(), WindowAttention::new(selection, vec![])?)?;
    }
    let space = ArchitectureSpace {
        template: PlanSpec::Sequence(vec![
            PlanSpec::Parallel {
                branches: vec![PlanSpec::Sequence(vec![]), call("storage")],
                join: "query_cache".into(),
            },
            call("readout"),
        ]),
        choices: BTreeMap::from([
            (
                "storage".into(),
                window_names.iter().map(|name| call(name)).collect(),
            ),
            (
                "readout".into(),
                selections.iter().map(|(name, _)| call(name)).collect(),
            ),
        ]),
    };
    let candidates = space.candidates(WINDOWS.len() * selections.len())?;
    let mut associative_registry = PortRegistry::default();
    let mut plans = Vec::new();
    for candidate in &candidates {
        let plan = registry.compile_bounded::<Step, Vec<f32>>(
            candidate.plan.specification(),
            ExecutionMode::TokenInference,
            PlanBudget {
                calls: 3,
                node_visits: 5,
            },
        )?;
        let window = WINDOWS[candidate.choices["storage"]];
        let method = selections[candidate.choices["readout"]].0;
        let key_scores: usize = (1..=ROWS).map(|rows| rows.min(window)).sum();
        plans.push((
            RecallPlan::Window(plan),
            window,
            method,
            window * (WIDTH + 1),
            key_scores,
        ));
    }
    if compare_associative {
        let mut alternatives = vec![
            ("associative-0.90", 0.90, AssociativeWriteRule::Additive),
            ("associative-0.97", 0.97, AssociativeWriteRule::Additive),
            ("associative-1.00", 1.0, AssociativeWriteRule::Additive),
        ];
        if compare_delta {
            alternatives.extend([
                ("delta-0.90", 0.90, AssociativeWriteRule::Delta),
                ("delta-0.97", 0.97, AssociativeWriteRule::Delta),
                ("delta-1.00", 1.0, AssociativeWriteRule::Delta),
            ]);
        }
        for &(name, retention, rule) in &alternatives {
            associative_registry.register_borrowed::<Step, _>(
                name.into(),
                LinearAssociativeMemory::new(
                    NonZeroUsize::new(WIDTH).unwrap(),
                    NonZeroUsize::MIN,
                    retention,
                )?
                .with_write_rule(rule),
            )?;
        }
        let space = ArchitectureSpace {
            template: call("associative"),
            choices: BTreeMap::from([(
                "associative".into(),
                alternatives.iter().map(|(name, _, _)| call(name)).collect(),
            )]),
        };
        for candidate in space.candidates(alternatives.len())? {
            let plan = associative_registry.compile_bounded::<Step, Vec<f32>>(
                candidate.plan.specification(),
                ExecutionMode::TokenInference,
                PlanBudget {
                    calls: 1,
                    node_visits: 1,
                },
            )?;
            let (method, _, rule) = alternatives[candidate.choices["associative"]];
            // The additive write scales a perfect match by ||key||².
            // Delta instead writes a correction in the value's own scale.
            let scale = match rule {
                AssociativeWriteRule::Additive => 1.0 / (4 * WIDTH) as f32,
                AssociativeWriteRule::Delta => 1.0,
            };
            plans.push((RecallPlan::Associative(plan, scale), 0, method, WIDTH, ROWS));
        }
    }
    let mut results = Vec::new();
    let mut objectives = Vec::new();
    for (plan, window, method, state_floats, query_dots) in plans {
        let validation: Vec<_> = SEEDS
            .iter()
            .map(|seed| plan.evaluate(*seed))
            .collect::<Result<_, _>>()?;
        objectives.push(Objectives {
            validation_loss: validation
                .iter()
                .map(|score| score.squared_error)
                .sum::<f64>()
                / (SAMPLES * SEEDS.len()) as f64,
            resources: [state_floats as u128, query_dots as u128],
        });
        results.push((plan, window, method, validation));
    }
    let frontier = pareto_frontier(&objectives)?;
    let dot_column = if compare_associative {
        "query_dots"
    } else {
        "key_scores"
    };
    println!(
        "seed,window,selection,state_floats,{dot_column},calls_per_step,pareto,split,samples,mse,accuracy"
    );
    for (index, ((plan, window, selection, validation), objective)) in
        results.iter().zip(objectives).enumerate()
    {
        for (seed, valid) in SEEDS.into_iter().zip(validation) {
            let test = plan.evaluate(seed + (1 << 32))?;
            for (split, score) in [("validation", valid), ("test", &test)] {
                println!(
                    "{seed},{window},{selection},{},{},{},{},{split},{SAMPLES},{:.6},{:.6}",
                    objective.resources[0],
                    objective.resources[1],
                    plan.calls_per_step(),
                    frontier.contains(&index),
                    score.squared_error / SAMPLES as f64,
                    score.correct as f64 / SAMPLES as f64,
                );
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn splits_use_distinct_sequences_with_an_earlier_matching_key() {
        let mut seen = BTreeSet::new();
        for seed in SEEDS.into_iter().chain(SEEDS.map(|seed| seed + (1 << 32))) {
            for sample in samples(seed) {
                let (last, prefix) = sample.steps.split_last().unwrap();
                assert!(prefix.iter().any(|entry| {
                    entry.write().key == last.0.query && entry.write().value == [sample.expected]
                }));
                let signature: Vec<_> = sample
                    .steps
                    .iter()
                    .flat_map(|step| {
                        step.write()
                            .key
                            .iter()
                            .chain(&step.write().value)
                            .chain(&step.0.query)
                    })
                    .map(|value| value.is_sign_positive())
                    .collect();
                assert!(seen.insert(signature));
            }
        }
        assert_eq!(seen.len(), 2 * SEEDS.len() * SAMPLES);
    }
}
