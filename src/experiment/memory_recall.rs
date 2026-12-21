//! Paired binary delayed recall with a fixed memory and linear readout budget.

use crate::{
    compute::tensor::attention::KeyValueWindow,
    framework::mechanism::{ExecutionMode, Instance, MultiScaleMemory},
    rng::DeterministicRng,
};
use std::num::NonZeroUsize;

pub const RECALL_AGES: [usize; 6] = [0, 1, 3, 4, 7, 15];
pub const RECALL_SAMPLES_PER_SPLIT: usize = 512;
pub const RECALL_STATE_FLOATS: usize = 8;
const RETENTIONS: [f32; RECALL_STATE_FLOATS] = [0.0, 0.125, 0.25, 0.5, 0.625, 0.75, 0.875, 0.9375];
const RIDGE: [f64; 3] = [0.0, 0.01, 0.1];
const EPOCHS: usize = 48;
const RATE: f64 = 0.5;
const WARMUP: usize = RECALL_AGES[RECALL_AGES.len() - 1];

type Features = [f64; RECALL_STATE_FLOATS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecallMemory {
    KeyValue,
    MultiScale,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecallMetrics {
    pub log_loss: f64,
    pub accuracy: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RecallResult {
    pub memory: RecallMemory,
    pub age: usize,
    pub selected_l2: f64,
    pub validation: RecallMetrics,
    pub test: RecallMetrics,
}

struct Sample {
    window: Features,
    multi_scale: Features,
    labels: [f64; RECALL_AGES.len()],
}

impl Sample {
    fn features(&self, memory: RecallMemory) -> &Features {
        match memory {
            RecallMemory::KeyValue => &self.window,
            RecallMemory::MultiScale => &self.multi_scale,
        }
    }
}

/// Generate disjoint sample positions from one seeded stream. Each split
/// starts from fresh memory state and uses its own warmup and targets.
/// Both memories see identical inputs and use the same decoder fitting
/// procedure, including the validation-only selection of regularization.
pub fn run_memory_recall(seed: u64) -> Result<Vec<RecallResult>, Box<dyn std::error::Error>> {
    let mut rng = DeterministicRng::new(seed);
    let train = split(&mut rng)?;
    let validation = split(&mut rng)?;
    let test = split(&mut rng)?;
    let mut results = Vec::new();
    for memory in [RecallMemory::KeyValue, RecallMemory::MultiScale] {
        for (target, age) in RECALL_AGES.into_iter().enumerate() {
            let (selected_l2, decoder, validation_metrics) = RIDGE
                .into_iter()
                .map(|l2| {
                    let decoder = Decoder::fit(&train, memory, target, l2);
                    let metrics = decoder.evaluate(&validation, memory, target);
                    (l2, decoder, metrics)
                })
                .min_by(|left, right| left.2.log_loss.total_cmp(&right.2.log_loss))
                .expect("at least one regularization candidate");
            results.push(RecallResult {
                memory,
                age,
                selected_l2,
                validation: validation_metrics,
                test: decoder.evaluate(&test, memory, target),
            });
        }
    }
    Ok(results)
}

fn split(rng: &mut DeterministicRng) -> Result<Vec<Sample>, Box<dyn std::error::Error>> {
    let capacity = NonZeroUsize::new(RECALL_STATE_FLOATS / 2).unwrap();
    let mut window = KeyValueWindow::new(capacity, 1, 1)?;
    let memory = MultiScaleMemory::new(NonZeroUsize::MIN, RETENTIONS.to_vec())?;
    let mut memory = Instance::new(&memory, ExecutionMode::TokenInference)?;
    let bits: Vec<f32> = (0..WARMUP + RECALL_SAMPLES_PER_SPLIT)
        .map(|_| if rng.next_u64() >> 63 == 0 { -1.0 } else { 1.0 })
        .collect();
    let mut samples = Vec::with_capacity(RECALL_SAMPLES_PER_SPLIT);
    for (index, &bit) in bits.iter().enumerate() {
        // Positional lookup uses an uninformative constant key. It still
        // occupies one scalar per stored row in the common payload budget.
        window.push(&[0.0], &[bit])?;
        let state = memory.step(&[bit])?;
        if index < WARMUP {
            continue;
        }
        let mut window_features = [0.0; RECALL_STATE_FLOATS];
        for (age, row) in window_features
            .as_chunks_mut::<2>()
            .0
            .iter_mut()
            .enumerate()
        {
            let (key, value) = window.get(age).expect("warmup fills the window");
            row.copy_from_slice(&[f64::from(key[0]), f64::from(value[0])]);
        }
        samples.push(Sample {
            window: window_features,
            multi_scale: std::array::from_fn(|i| f64::from(state.as_ref()[i])),
            labels: RECALL_AGES.map(|age| f64::from(bits[index - age])),
        });
    }
    Ok(samples)
}

#[derive(Default)]
struct Decoder {
    weights: Features,
    bias: f64,
}

impl Decoder {
    fn score(&self, features: &Features) -> f64 {
        self.bias
            + self
                .weights
                .iter()
                .zip(features)
                .map(|(weight, input)| weight * input)
                .sum::<f64>()
    }

    fn fit(samples: &[Sample], memory: RecallMemory, target: usize, l2: f64) -> Self {
        let mut decoder = Self::default();
        for _ in 0..EPOCHS {
            let mut gradient = Self::default();
            for sample in samples {
                let features = sample.features(memory);
                let label = sample.labels[target];
                let residual = -label / (1.0 + (label * decoder.score(features)).exp());
                gradient.bias += residual;
                for (gradient, input) in gradient.weights.iter_mut().zip(features) {
                    *gradient += residual * input;
                }
            }
            let scale = RATE / samples.len() as f64;
            decoder.bias -= scale * gradient.bias;
            for (weight, gradient) in decoder.weights.iter_mut().zip(gradient.weights) {
                *weight -= scale * gradient + RATE * l2 * *weight;
            }
        }
        decoder
    }

    fn evaluate(&self, samples: &[Sample], memory: RecallMemory, target: usize) -> RecallMetrics {
        let mut loss = 0.0;
        let mut correct = 0;
        for sample in samples {
            let score = self.score(sample.features(memory));
            let label = sample.labels[target];
            let margin = -label * score;
            loss += margin.max(0.0) + (-margin.abs()).exp().ln_1p();
            correct += usize::from((score >= 0.0) == (label > 0.0));
        }
        RecallMetrics {
            log_loss: loss / samples.len() as f64,
            accuracy: correct as f64 / samples.len() as f64,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn recall_is_replayable_and_window_retrieves_only_retained_bits() {
        let result = run_memory_recall(7).unwrap();
        assert_eq!(result, run_memory_recall(7).unwrap());
        assert_ne!(result, run_memory_recall(29).unwrap());
        assert_eq!(result.len(), 2 * RECALL_AGES.len());
        for row in result {
            assert!(row.validation.log_loss.is_finite() && row.test.log_loss.is_finite());
            assert!(RIDGE.contains(&row.selected_l2));
            if row.memory == RecallMemory::KeyValue {
                if row.age < RECALL_STATE_FLOATS / 2 {
                    assert_eq!(row.test.accuracy, 1.0);
                } else {
                    assert!((0.4..0.6).contains(&row.test.accuracy));
                }
            }
        }
    }
}
