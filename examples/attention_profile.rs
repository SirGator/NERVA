//! Compares per-query and sequence-wide sliding causal attention forward/backward.
use std::{error::Error, hint::black_box, num::NonZeroUsize, time::Instant};

use nerva::compute::tensor::attention::{Attention, AttentionMask};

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

    separate()?;
    sliding()?;
    let time = |run: &dyn Fn() -> Result<()>| -> Result<f64> {
        let start = Instant::now();
        run()?;
        Ok(start.elapsed().as_secs_f64() * 1_000.0)
    };
    let mut separate_ms = Vec::with_capacity(SAMPLES);
    let mut sliding_ms = Vec::with_capacity(SAMPLES);
    for sample in 0..SAMPLES {
        if sample % 2 == 0 {
            separate_ms.push(time(&separate)?);
            sliding_ms.push(time(&sliding)?);
        } else {
            sliding_ms.push(time(&sliding)?);
            separate_ms.push(time(&separate)?);
        }
    }
    separate_ms.sort_by(f64::total_cmp);
    sliding_ms.sort_by(f64::total_cmp);
    println!(
        "{},{rows},{offset},{},{width},{SAMPLES},{:.6},{:.6}",
        backend.name(),
        WINDOW,
        separate_ms[SAMPLES / 2],
        sliding_ms[SAMPLES / 2],
    );
    Ok(())
}

fn main() -> Result<()> {
    let backend = match std::env::args().nth(1).as_deref() {
        None | Some("cpu") => Backend::Cpu,
        #[cfg(feature = "cuda")]
        Some("cuda") => Backend::Cuda(nerva::compute::CudaCompute::new(0)?),
        _ => return Err("select cpu or build with the cuda feature to select cuda".into()),
    };
    let width: NonZeroUsize = std::env::args()
        .nth(2)
        .map_or(Ok(NonZeroUsize::new(24).unwrap()), |width| width.parse())?;
    if width.get() > 512 {
        return Err("select a benchmark width between 1 and 512".into());
    }
    println!("backend,rows,query_offset,window,width,samples,separate_ms,sliding_ms");
    for rows in [128, 512, 2048] {
        profile(&backend, rows, width.get())?;
    }
    Ok(())
}
