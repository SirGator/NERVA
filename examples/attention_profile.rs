//! Compares per-query and sequence-wide sliding causal attention forward/backward.
use std::{error::Error, hint::black_box, num::NonZeroUsize, time::Instant};

use nerva::compute::tensor::attention::{Attention, AttentionMask, AttentionRow, TopKAttention};

const WINDOW: NonZeroUsize = NonZeroUsize::new(72).unwrap();
const SAMPLES: usize = 7;

type Result<T> = std::result::Result<T, Box<dyn Error>>;

enum Backend {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda(nerva::compute::CudaCompute),
}

impl Backend {
    fn name(&self) -> &'static str {
        match self {
            Self::Cpu => "cpu",
            #[cfg(feature = "cuda")]
            Self::Cuda(_) => "cuda",
        }
    }

    fn forward_backward(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        width: usize,
        mask: AttentionMask,
        bias: &[f32],
        seed: &[f32],
    ) -> Result<()> {
        match self {
            Self::Cpu => {
                let tape = Attention::forward_with_score_bias(
                    query, key, value, width, width, mask, bias,
                )?;
                black_box(tape.output());
                black_box(tape.backward_with_relative_bias(seed)?);
            }
            #[cfg(feature = "cuda")]
            Self::Cuda(cuda) => {
                let tape =
                    cuda.attention_with_score_bias(query, key, value, width, width, mask, bias)?;
                black_box(tape.output());
                black_box(tape.backward_with_relative_bias(seed)?);
            }
        }
        Ok(())
    }
}

fn profile(backend: &Backend, rows: usize, width: usize) -> Result<()> {
    let len = rows * width;
    let offset = rows / 2;
    let start = offset * width;
    let data = |phase: usize| {
        (0..len)
            .map(|index| ((index * 23 + phase) % 97) as f32 / 48.0 - 1.0)
            .collect::<Vec<_>>()
    };
    let (query, key, value, seed) = (data(7), data(11), data(19), data(41));
    let bias: Vec<_> = (0..WINDOW.get())
        .map(|index| -(index as f32) / 64.0)
        .collect();

    let separate = || -> Result<()> {
        for row in offset..rows {
            let end = row + 1;
            let first = end.saturating_sub(WINDOW.get());
            backend.forward_backward(
                &query[row * width..end * width],
                &key[first * width..end * width],
                &value[first * width..end * width],
                width,
                AttentionMask::Causal {
                    query_offset: end - first - 1,
                },
                &bias,
                &seed[row * width..end * width],
            )?;
        }
        Ok(())
    };
    let sliding = || {
        backend.forward_backward(
            &query[start..],
            &key,
            &value,
            width,
            AttentionMask::SlidingCausal {
                query_offset: offset,
                window: WINDOW,
            },
            &bias,
            &seed[start..],
        )
    };

    let (separate_ms, sliding_ms) = paired_medians(separate, sliding)?;
    println!(
        "{},{rows},{offset},{},{width},{SAMPLES},{:.6},{:.6}",
        backend.name(),
        WINDOW,
        separate_ms,
        sliding_ms,
    );
    Ok(())
}

fn paired_medians(
    dense: impl FnMut() -> Result<()>,
    selected: impl FnMut() -> Result<()>,
) -> Result<(f64, f64)> {
    fn time(run: &mut impl FnMut() -> Result<()>) -> Result<f64> {
        let start = Instant::now();
        run()?;
        Ok(start.elapsed().as_secs_f64() * 1_000.0)
    }
    let (mut dense, mut selected) = (dense, selected);
    dense()?;
    selected()?;
    let (mut dense_ms, mut selected_ms) = ([0.0; SAMPLES], [0.0; SAMPLES]);
    for sample in 0..SAMPLES {
        if sample % 2 == 0 {
            dense_ms[sample] = time(&mut dense)?;
            selected_ms[sample] = time(&mut selected)?;
        } else {
            selected_ms[sample] = time(&mut selected)?;
            dense_ms[sample] = time(&mut dense)?;
        }
    }
    dense_ms.sort_by(f64::total_cmp);
    selected_ms.sort_by(f64::total_cmp);
    Ok((dense_ms[SAMPLES / 2], selected_ms[SAMPLES / 2]))
}

fn profile_top_k(width: usize) -> Result<()> {
    const QUERIES: usize = 256;
    println!("mode,queries,window,k,width,samples,dense_ms,selected_ms");
    for capacity in [32, 128, 512] {
        let window = NonZeroUsize::new(capacity).unwrap();
        let data = |rows, phase| {
            (0..rows * width)
                .map(|index| ((index * 23 + phase) % 97) as f32 / 48.0 - 1.0)
                .collect::<Vec<_>>()
        };
        let query = data(QUERIES, 7);
        let seed = data(QUERIES, 41);
        let key = data(QUERIES + capacity - 1, 11);
        let value = data(QUERIES + capacity - 1, 19);
        let bias: Vec<_> = (0..capacity).map(|index| -(index as f32) / 64.0).collect();
        let mask = AttentionMask::SlidingCausal {
            query_offset: capacity - 1,
            window,
        };

        for count in [1, 4, 16] {
            let keys = NonZeroUsize::new(count).unwrap();
            let dense = || -> Result<()> {
                let tape = Attention::forward_with_score_bias(
                    &query, &key, &value, width, width, mask, &bias,
                )?;
                black_box(tape.output());
                black_box(tape.backward_with_relative_bias(&seed)?);
                Ok(())
            };
            let selected = || -> Result<()> {
                let tape = Attention::forward_top_k(
                    &query,
                    &key,
                    &value,
                    width,
                    width,
                    TopKAttention {
                        keys,
                        mask,
                        relative_bias: &bias,
                    },
                )?;
                black_box(tape.output());
                black_box(tape.backward_with_relative_bias(&seed)?);
                Ok(())
            };
            let (dense_ms, selected_ms) = paired_medians(dense, selected)?;
            println!(
                "forward-backward,{QUERIES},{capacity},{count},{width},{SAMPLES},{dense_ms:.6},{selected_ms:.6}"
            );

            let stream = |selection| {
                let mut scratch = AttentionRow::default();
                let query = &query;
                let key = &key;
                let value = &value;
                let bias = &bias;
                move || -> Result<()> {
                    for (row, projection) in query.chunks_exact(width).enumerate() {
                        let split = (row + capacity / 2) * width;
                        let start = row * width;
                        let end = (row + capacity) * width;
                        let keys_in = [&key[start..split], &key[split..end]];
                        let values = [&value[start..split], &value[split..end]];
                        if let Some(keys) = selection {
                            black_box(
                                scratch.forward_top_k(
                                    projection, keys_in, values, width, bias, keys,
                                )?,
                            );
                        } else {
                            black_box(scratch.forward(projection, keys_in, values, width, bias)?);
                        }
                    }
                    Ok(())
                }
            };
            let (dense_ms, selected_ms) = paired_medians(stream(None), stream(Some(keys)))?;
            println!(
                "streaming,{QUERIES},{capacity},{count},{width},{SAMPLES},{dense_ms:.6},{selected_ms:.6}"
            );
        }
    }
    Ok(())
}

fn profile_top_k_error(width: usize) -> Result<()> {
    const QUERIES: usize = 256;
    println!(
        "seed,queries,window,k,width,bias_decay,mean_omitted_mass,max_omitted_mass,rmse,max_error"
    );
    for seed in [11_u64, 23, 37, 53, 71] {
        let mut state = seed;
        let mut data = |rows| {
            (0..rows * width)
                .map(|_| {
                    state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                    (state >> 40) as f32 / 8_388_608.0 - 1.0
                })
                .collect::<Vec<_>>()
        };
        let query = data(QUERIES);
        // Use the same query, key and value prefixes across window lengths.
        let keys = data(QUERIES + 511);
        let values = data(QUERIES + 511);
        for capacity in [32, 128, 512] {
            let len = (QUERIES + capacity - 1) * width;
            let (key, value) = (&keys[..len], &values[..len]);
            let mask = AttentionMask::SlidingCausal {
                query_offset: capacity - 1,
                window: NonZeroUsize::new(capacity).unwrap(),
            };
            for decay in [0.0, 0.125] {
                let bias: Vec<_> = (0..capacity).map(|row| -(row as f32) * decay).collect();
                let dense = Attention::forward_with_score_bias(
                    &query, key, value, width, width, mask, &bias,
                )?;
                for count in [1, 4, 16, 32] {
                    let keys = NonZeroUsize::new(count).unwrap();
                    let omitted = dense.top_k_discarded_mass(keys).expect("dense trace");
                    let selected = Attention::forward_top_k(
                        &query,
                        key,
                        value,
                        width,
                        width,
                        TopKAttention {
                            keys,
                            mask,
                            relative_bias: &bias,
                        },
                    )?;
                    let mut squared_error = 0.0;
                    let mut max_error = 0.0_f64;
                    for (row, (&full, &truncated)) in
                        dense.output().iter().zip(selected.output()).enumerate()
                    {
                        let error = (f64::from(full) - f64::from(truncated)).abs();
                        // All generated values lie in [-1, 1]. Allow for
                        // rounding of the two f32 readouts.
                        let bound = 2.0 * omitted[row / width];
                        if error > bound + 2.0 * f64::from(f32::EPSILON) {
                            return Err(format!(
                                "truncation bound violated at seed {seed}, row {}",
                                row / width
                            )
                            .into());
                        }
                        squared_error += error * error;
                        max_error = max_error.max(error);
                    }
                    let mean_mass = omitted.iter().sum::<f64>() / QUERIES as f64;
                    let max_mass = omitted.into_iter().fold(0.0_f64, f64::max);
                    let rmse = (squared_error / (QUERIES * width) as f64).sqrt();
                    println!(
                        "{seed},{QUERIES},{capacity},{count},{width},{decay},{mean_mass:.9},{max_mass:.9},{rmse:.9},{max_error:.9}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "cuda")]
fn profile_cuda_selection(
    width: usize,
    (column, selection): (&str, String),
    attend: impl Fn(
        &mut nerva::compute::cuda::CudaAttentionWindow,
        &[f32],
    ) -> std::result::Result<Vec<f32>, nerva::compute::ComputeError>,
) -> Result<()> {
    const QUERIES: usize = 256;
    let cuda = nerva::compute::CudaCompute::new(0)?;
    let data = |phase: usize| {
        (0..width)
            .map(|column| ((column * 23 + phase) % 97) as f32 / 48.0 - 1.0)
            .collect::<Vec<_>>()
    };
    let queries: Vec<_> = (0..QUERIES).map(data).collect();
    println!("queries,window,{column},width,samples,dense_ms,selected_ms");
    for capacity in [32, 128, 512] {
        let bias: Vec<_> = (0..capacity).map(|row| -(row as f32) / 64.0).collect();
        let mut dense = cuda.attention_window(capacity, width, width, &bias)?;
        let mut selected = cuda.attention_window(capacity, width, width, &bias)?;
        for row in 0..=capacity {
            let key = data(row * 7);
            let value = data(row * 11);
            dense.push(&key, &value)?;
            selected.push(&key, &value)?;
        }
        let (dense_ms, selected_ms) = paired_medians(
            || {
                for query in &queries {
                    black_box(dense.attend(query)?);
                }
                Ok(())
            },
            || {
                for query in &queries {
                    black_box(attend(&mut selected, query)?);
                }
                Ok(())
            },
        )?;
        println!(
            "{QUERIES},{capacity},{selection},{width},{SAMPLES},{dense_ms:.6},{selected_ms:.6}"
        );
    }
    Ok(())
}

fn main() -> Result<()> {
    let mode = std::env::args().nth(1);
    let width: NonZeroUsize = std::env::args()
        .nth(2)
        .map_or(Ok(NonZeroUsize::new(24).unwrap()), |width| width.parse())?;
    if width.get() > 512 {
        return Err("select a benchmark width between 1 and 512".into());
    }
    if mode.as_deref() == Some("top-k") {
        return profile_top_k(width.get());
    }
    if mode.as_deref() == Some("top-k-error") {
        return profile_top_k_error(width.get());
    }
    #[cfg(feature = "cuda")]
    if mode.as_deref() == Some("cuda-top-one") {
        return profile_cuda_selection(width.get(), ("k", "1".into()), |window, query| {
            window.attend_top_one(query)
        });
    }
    #[cfg(feature = "cuda")]
    if mode.as_deref() == Some("cuda-top-k") {
        let keys = std::env::args()
            .nth(3)
            .map_or(Ok(NonZeroUsize::new(4).unwrap()), |keys| keys.parse())?;
        return profile_cuda_selection(width.get(), ("k", keys.to_string()), |window, query| {
            window.attend_top_k(query, keys)
        });
    }
    #[cfg(feature = "cuda")]
    if mode.as_deref() == Some("cuda-mass") {
        use nerva::compute::tensor::attention::DiscardedMassBudget;

        let limit = std::env::args()
            .nth(3)
            .map_or(Ok(0.1), |limit| limit.parse())?;
        let budget = DiscardedMassBudget::new(limit).ok_or("select a discarded mass in [0, 1]")?;
        return profile_cuda_selection(
            width.get(),
            ("mass_budget", limit.to_string()),
            |window, query| window.attend_with_mass_budget(query, budget),
        );
    }
    let backend =
        match mode.as_deref() {
            None | Some("cpu") => Backend::Cpu,
            #[cfg(feature = "cuda")]
            Some("cuda") => Backend::Cuda(nerva::compute::CudaCompute::new(0)?),
            _ => return Err(
                "select cpu, top-k, top-k-error, or build with the cuda feature to select cuda, cuda-top-one, cuda-top-k, or cuda-mass"
                    .into(),
            ),
        };
    println!("backend,rows,query_offset,window,width,samples,separate_ms,sliding_ms");
    for rows in [128, 512, 2048] {
        profile(&backend, rows, width.get())?;
    }
    Ok(())
}
