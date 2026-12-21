use nerva::compute::tensor::attention::{AttentionError, KeyValueWindow};
use nerva::framework::mechanism::{
    ExecutionMode, KeyValueRow, PlanSpec, PortCotangent, PortRegistry, WindowAttention,
    WindowAttentionInput, WindowAttentionSelection, WindowMemory, WindowMemoryGradient,
};
use std::{collections::BTreeMap, num::NonZeroUsize, rc::Rc, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [steps, capacity, width, mode] = args.as_slice() else {
        return Err("Usage: sequence_replay_profile STEPS CAPACITY WIDTH full|SEGMENT_SIZE".into());
    };
    let steps = steps.parse::<NonZeroUsize>()?.get();
    let capacity = capacity.parse::<NonZeroUsize>()?;
    let width = width.parse::<NonZeroUsize>()?.get();
    let segment = if mode == "full" {
        None
    } else {
        Some(mode.parse::<NonZeroUsize>()?)
    };

    let mut registry = PortRegistry::<AttentionError>::default();
    WindowMemory::new(capacity, width, width)?.register(&mut registry, "cache".into())?;
    registry.register_join_with_pullback(
        "query_cache".into(),
        |row: &KeyValueRow, window: &Rc<KeyValueWindow>| {
            Ok(WindowAttentionInput {
                query: row.key.clone(),
                window: Rc::clone(window),
            })
        },
        move |_, _, _, seed| {
            let seed = seed.get::<nerva::framework::mechanism::WindowAttentionGradient>()?;
            Ok([
                Some(PortCotangent::new(WindowMemoryGradient {
                    keys: seed.query.clone(),
                    values: vec![0.0; width],
                })),
                Some(PortCotangent::new(seed.window.clone())),
            ])
        },
    )?;
    WindowAttention::new(WindowAttentionSelection::Dense, vec![])?
        .register(&mut registry, "attention".into())?;
    let spec = PlanSpec::Sequence(vec![
        PlanSpec::Parallel {
            branches: vec![PlanSpec::Sequence(vec![]), PlanSpec::Call("cache".into())],
            join: "query_cache".into(),
        },
        PlanSpec::Call("attention".into()),
    ]);
    let plan = registry.compile::<KeyValueRow, Vec<f32>>(&spec, ExecutionMode::Research, 4)?;
    let mut session = plan.session()?;
    let inputs = (0..steps)
        .map(|step| KeyValueRow {
            key: (0..width)
                .map(|channel| ((step + channel * 3) % 97) as f32 / 96.0)
                .collect(),
            value: (0..width)
                .map(|channel| ((step * 5 + channel) % 89) as f32 / 88.0)
                .collect(),
        })
        .collect();
    let seeds = (0..steps)
        .map(|_| Some(PortCotangent::new(vec![1.0_f32; width])))
        .collect();
    let start = Instant::now();
    let (outputs, gradients, forward, backward) = if let Some(size) = segment {
        let (outputs, recording) = session.record_checkpointed_sequence(inputs, steps, size)?;
        let forward = start.elapsed();
        let backward_start = Instant::now();
        let gradients = recording.backward(seeds, BTreeMap::new())?;
        (outputs, gradients, forward, backward_start.elapsed())
    } else {
        let (outputs, recording) = session.record_sequence(inputs, steps)?;
        let forward = start.elapsed();
        let backward_start = Instant::now();
        let gradients = recording.backward(seeds, BTreeMap::new())?;
        (outputs, gradients, forward, backward_start.elapsed())
    };

    let output_sum: f64 = outputs
        .iter()
        .flat_map(|row| row.iter())
        .map(|&x| f64::from(x))
        .sum();
    let gradient_sum = gradients.steps.iter().try_fold(0.0, |sum, step| {
        let gradient = step.input.as_ref().ok_or("missing input gradient")?;
        let row = gradient.get::<WindowMemoryGradient>()?;
        Ok::<_, Box<dyn std::error::Error>>(
            sum + row
                .keys
                .iter()
                .chain(&row.values)
                .map(|&x| f64::from(x))
                .sum::<f64>(),
        )
    })?;
    println!(
        "{mode},{steps},{capacity},{width},{:.3},{:.3},{output_sum:.9},{gradient_sum:.9}",
        forward.as_secs_f64() * 1_000.0,
        backward.as_secs_f64() * 1_000.0,
    );
    Ok(())
}
