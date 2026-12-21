use std::num::NonZeroUsize;

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use super::{ComputeError, CudaCompute, failure};
use crate::compute::tensor::attention::{AttentionGradients, AttentionMask, DiscardedMassBudget, finite, validate};

fn warp_rows(rows: u32) -> LaunchConfig {
    const WARPS_PER_BLOCK: u32 = 4;
    LaunchConfig {
        grid_dim: (rows.div_ceil(WARPS_PER_BLOCK), 1, 1),
        block_dim: (32 * WARPS_PER_BLOCK, 1, 1),
        shared_mem_bytes: 0,
    }
}

/// CUDA forward record. Projections and probabilities stay on the device for
/// backpropagation. The output is also available on the host.
pub struct CudaAttention {
    backend: CudaCompute,
    device: Option<DeviceTape>,
    output: Vec<f32>,
    nq: u32,
    nk: u32,
    stride: u32,
    d: u32,
    dv: u32,
    causal: u32,
    offset: u32,
    scale: f64,
    relative_bias_len: u32,
}

struct DeviceTape {
    query: CudaSlice<f32>,
    key: CudaSlice<f32>,
    value: CudaSlice<f32>,
    probabilities: CudaSlice<f64>,
}

impl CudaCompute {
    /// Evaluates full or causal scaled dot-product attention on CUDA.
    pub fn attention(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        query_width: usize,
        value_width: usize,
        mask: AttentionMask,
    ) -> Result<CudaAttention, ComputeError> {
        self.attention_with_score_bias(query, key, value, query_width, value_width, mask, &[])
    }

    /// Evaluates causal attention with the same distance bins as the CPU operation.
    pub fn attention_with_relative_bias(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        query_width: usize,
        value_width: usize,
        query_offset: usize,
        relative_bias: &[f32],
    ) -> Result<CudaAttention, ComputeError> {
        if relative_bias.is_empty() {
            return Err(ComputeError::InvalidBatch {
                reason: "attention relative bias must contain at least one entry",
            });
        }
        self.attention_with_score_bias(
            query,
            key,
            value,
            query_width,
            value_width,
            AttentionMask::Causal { query_offset },
            relative_bias,
        )
    }

    /// Evaluates full or causal attention with optional causal distance biases.
    pub fn attention_with_score_bias(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        query_width: usize,
        value_width: usize,
        mask: AttentionMask,
        relative_bias: &[f32],
    ) -> Result<CudaAttention, ComputeError> {
        self.attention_forward(query, key, value, query_width, value_width, mask, relative_bias, 0)
    }

    /// Evaluates a query at the newest position of a row-major ring window.
    /// `oldest` is the physical row index of the first chronological key.
    pub fn attention_ring_row(
        &self,
        query: &[f32],
        keys: &[f32],
        values: &[f32],
        value_width: usize,
        oldest: usize,
        relative_bias: &[f32],
    ) -> Result<Vec<f32>, ComputeError> {
        let rows = keys.len().checked_div(query.len()).unwrap_or_default();
        if oldest >= rows {
            return Err(ComputeError::InvalidBatch {
                reason: "attention ring starts outside its key rows",
            });
        }
        let record = self.attention_forward(
            query, keys, values, query.len(), value_width,
            AttentionMask::Causal { query_offset: rows - 1 }, relative_bias, oldest,
        )?;
        Ok(record.output)
    }

    fn attention_forward(
        &self,
        query: &[f32],
        key: &[f32],
        value: &[f32],
        query_width: usize,
        value_width: usize,
        mask: AttentionMask,
        relative_bias: &[f32],
        oldest: usize,
    ) -> Result<CudaAttention, ComputeError> {
        mask.validate_bias(relative_bias)
            .map_err(|e| failure("attention bias validation", e))?;
        let (nq, nk, output_len) = validate(query, key, value, query_width, value_width, mask)
            .map_err(|e| failure("attention validation", e))?;
        let indexing = |_| ComputeError::InvalidBatch {
            reason: "attention exceeds CUDA indexing range",
        };
        for len in [query.len(), key.len(), value.len(), output_len] {
            u32::try_from(len).map_err(indexing)?;
        }
        let nq = u32::try_from(nq).map_err(indexing)?;
        let nk = u32::try_from(nk).map_err(indexing)?;
        let d = u32::try_from(query_width).map_err(indexing)?;
        let dv = u32::try_from(value_width).map_err(indexing)?;
        let oldest = u32::try_from(oldest).map_err(indexing)?;
        let (causal, offset, stride) = match mask {
            AttentionMask::Full => (0, 0, nk),
            AttentionMask::Causal { query_offset } => {
                (1, u32::try_from(query_offset).map_err(indexing)?, nk)
            }
            AttentionMask::SlidingCausal {
                query_offset,
                window,
            } => (
                1,
                u32::try_from(query_offset).map_err(indexing)?,
                window.get().min(nk as usize) as u32,
            ),
        };
        let count = nq.checked_mul(stride).ok_or(ComputeError::InvalidBatch {
            reason: "attention probabilities exceed CUDA indexing range",
        })?;
        let scale = f64::from(d).sqrt().recip();
        let mut record = CudaAttention {
            backend: self.clone(),
            device: None,
            output: Vec::new(),
            nq,
            nk,
            stride,
            d,
            dv,
            causal,
            offset,
            scale,
            relative_bias_len: u32::try_from(relative_bias.len()).map_err(indexing)?,
        };
        if nq == 0 {
            return Ok(record);
        }

        let upload = |e| failure("attention upload", e);
        let q = self.stream.clone_htod(query).map_err(upload)?;
        let k = self.stream.clone_htod(key).map_err(upload)?;
        let v = self.stream.clone_htod(value).map_err(upload)?;
        let bias = if relative_bias.is_empty() {
            None
        } else {
            Some(self.stream.clone_htod(relative_bias).map_err(upload)?)
        };
        let mut p = self
            .stream
            .alloc_zeros::<f64>(count as usize)
            .map_err(|e| failure("attention allocation", e))?;
        let mut out = self
            .stream
            .alloc_zeros::<f32>(output_len)
            .map_err(|e| failure("attention allocation", e))?;
        self.launch_attention_forward(
            &q, &k, &v, &mut p, &mut out, bias.as_ref().unwrap_or(&q),
            ForwardLayout { nq, nk, stride, d, dv, causal, offset, scale,
                bias_len: record.relative_bias_len, oldest, scores_ready: 0 },
        )?;
        record.output = self
            .stream
            .clone_dtoh(&out)
            .map_err(|e| failure("attention download", e))?;
        self.stream
            .synchronize()
            .map_err(|e| failure("attention synchronize", e))?;
        finite(&record.output).map_err(|e| failure("attention result", e))?;
        record.device = Some(DeviceTape {
            query: q,
            key: k,
            value: v,
            probabilities: p,
        });
        Ok(record)
    }
    fn launch_attention_forward(
        &self,
        q: &CudaSlice<f32>,
        k: &CudaSlice<f32>,
        v: &CudaSlice<f32>,
        p: &mut CudaSlice<f64>,
        out: &mut CudaSlice<f32>,
        bias: &CudaSlice<f32>,
        layout: ForwardLayout,
    ) -> Result<(), ComputeError> {
        let ForwardLayout { nq, nk, stride, d, dv, causal, offset, scale, bias_len, oldest, scores_ready } = layout;
        let mut launch = self.stream.launch_builder(&self.attention);
        launch
            .arg(q)
            .arg(k)
            .arg(v)
            .arg(p)
            .arg(out)
            .arg(&nq)
            .arg(&nk)
            .arg(&stride)
            .arg(&d)
            .arg(&dv)
            .arg(&causal)
            .arg(&offset)
            .arg(&scale)
            .arg(bias)
            .arg(&bias_len)
            .arg(&oldest)
            .arg(&scores_ready);
        // SAFETY: all buffer products fit u32. The validated mask keeps
        // visible key counts inside each row, and each warp owns its row.
        unsafe { launch.launch(warp_rows(nq)) }.map_err(|e| failure("attention launch", e))?;
        Ok(())
    }

}

struct ForwardLayout {
    nq: u32,
    nk: u32,
    stride: u32,
    d: u32,
    dv: u32,
    causal: u32,
    offset: u32,
    scale: f64,
    bias_len: u32,
    oldest: u32,
    scores_ready: u32,
}

/// Device-resident key/value ring for a single causal inference session.
pub struct CudaAttentionWindow {
    backend: CudaCompute,
    keys: CudaSlice<f32>,
    values: CudaSlice<f32>,
    query: CudaSlice<f32>,
    bias: Option<CudaSlice<f32>>,
    probabilities: CudaSlice<f64>,
    output: CudaSlice<f32>,
    width: u32,
    value_width: u32,
    capacity: u32,
    bias_len: u32,
    len: u32,
    next_slot: u32,
}

impl CudaCompute {
    /// Creates a device window with a fixed maximum size and growing storage.
    pub fn attention_window(
        &self,
        capacity: usize,
        width: usize,
        value_width: usize,
        relative_bias: &[f32],
    ) -> Result<CudaAttentionWindow, ComputeError> {
        let invalid = || ComputeError::InvalidBatch {
            reason: "attention window dimensions exceed CUDA indexing range or are zero",
        };
        let product = |width: usize| {
            capacity.checked_mul(width).filter(|&n| n > 0 && u32::try_from(n).is_ok())
        };
        product(width).ok_or_else(invalid)?;
        product(value_width).ok_or_else(invalid)?;
        let bias_len = u32::try_from(relative_bias.len()).map_err(|_| invalid())?;
        let initial_rows = capacity.min(16);
        finite(relative_bias).map_err(|e| failure("attention bias validation", e))?;
        let allocate = |e| failure("attention window allocation", e);
        let bias = if relative_bias.is_empty() {
            None
        } else {
            Some(self.stream.clone_htod(relative_bias).map_err(|e| failure("attention bias upload", e))?)
        };
        Ok(CudaAttentionWindow {
            backend: self.clone(),
            keys: self.stream.alloc_zeros(initial_rows * width).map_err(allocate)?,
            values: self.stream.alloc_zeros(initial_rows * value_width).map_err(allocate)?,
            query: self.stream.alloc_zeros(width).map_err(allocate)?,
            bias,
            probabilities: self.stream.alloc_zeros(initial_rows).map_err(allocate)?,
            output: self.stream.alloc_zeros(value_width).map_err(allocate)?,
            width: width as u32,
            value_width: value_width as u32,
            capacity: capacity as u32,
            bias_len,
            len: 0,
            next_slot: 0,
        })
    }
}

impl CudaAttentionWindow {
    /// Number of rows currently reserved on the device.
    pub fn allocated_rows(&self) -> usize {
        self.probabilities.len()
    }

    fn grow(&mut self) -> Result<(), ComputeError> {
        let old_rows = self.allocated_rows();
        let new_rows = old_rows.saturating_mul(2).min(self.capacity as usize);
        let stream = &self.backend.stream;
        let allocate = |e| failure("attention window growth allocation", e);
        let mut keys = stream.alloc_zeros(new_rows * self.width as usize).map_err(allocate)?;
        let mut values = stream.alloc_zeros(new_rows * self.value_width as usize).map_err(allocate)?;
        let probabilities = stream.alloc_zeros(new_rows).map_err(allocate)?;
        let copy = |e| failure("attention window growth copy", e);
        // Growth occurs before the first wrap, so the existing physical
        // order also gives the correct layout in the new buffers.
        stream.memcpy_dtod(&self.keys, &mut keys.slice_mut(..self.keys.len())).map_err(copy)?;
        stream.memcpy_dtod(&self.values, &mut values.slice_mut(..self.values.len())).map_err(copy)?;
        self.keys = keys;
        self.values = values;
        self.probabilities = probabilities;
        Ok(())
    }

    /// Inserts the newest projection, replacing the oldest row when full.
    pub fn push(&mut self, key: &[f32], value: &[f32]) -> Result<(), ComputeError> {
        if key.len() != self.width as usize || value.len() != self.value_width as usize {
            return Err(ComputeError::InvalidBatch { reason: "attention window row width mismatch" });
        }
        finite(key).and_then(|_| finite(value)).map_err(|e| failure("attention window row validation", e))?;
        if self.next_slot as usize == self.allocated_rows() {
            self.grow()?;
        }
        let key_start = self.next_slot as usize * key.len();
        let value_start = self.next_slot as usize * value.len();
        let stream = &self.backend.stream;
        let upload = |e| failure("attention window row upload", e);
        let result = stream.memcpy_htod(key, &mut self.keys.slice_mut(key_start..key_start + key.len()))
            .and_then(|_| stream.memcpy_htod(
                value, &mut self.values.slice_mut(value_start..value_start + value.len()),
            ));
        if let Err(error) = result {
            // A partial copy can leave the replaced row inconsistent.
            self.len = 0;
            self.next_slot = 0;
            return Err(upload(error));
        }
        self.next_slot = (self.next_slot + 1) % self.capacity;
        self.len = self.len.saturating_add(1).min(self.capacity);
        Ok(())
    }

    /// Largest sparse selection supported by the device kernel.
    pub const MAX_TOP_K: usize = 32;

    /// Largest visible window for device-side mass-budget selection.
    pub const MAX_MASS_WINDOW: usize = 512;

    /// Attends to all cached rows from the newest position.
    pub fn attend(&mut self, query: &[f32]) -> Result<Vec<f32>, ComputeError> {
        self.attend_selected(query, 0, None)
    }

    /// Return the value of the highest scoring key in the causal window.
    pub fn attend_top_one(&mut self, query: &[f32]) -> Result<Vec<f32>, ComputeError> {
        self.attend_selected(query, 1, None)
    }

    /// Attends to the highest scoring visible keys, up to MAX_TOP_K.
    pub fn attend_top_k(
        &mut self,
        query: &[f32],
        keys: NonZeroUsize,
    ) -> Result<Vec<f32>, ComputeError> {
        if keys.get() >= self.len as usize {
            return self.attend(query);
        }
        if keys.get() > Self::MAX_TOP_K {
            return Err(ComputeError::InvalidBatch {
                reason: "sparse CUDA attention exceeds the supported selection size",
            });
        }
        self.attend_selected(query, keys.get() as u32, None)
    }

    /// Selects the smallest nonempty score-ranked prefix meeting the budget.
    pub fn attend_with_mass_budget(
        &mut self,
        query: &[f32],
        budget: DiscardedMassBudget,
    ) -> Result<Vec<f32>, ComputeError> {
        let limit = budget.max_discarded();
        if limit == 0.0 {
            return self.attend(query);
        }
        if limit == 1.0 {
            return self.attend_top_one(query);
        }
        if self.len as usize > Self::MAX_MASS_WINDOW {
            return Err(ComputeError::InvalidBatch {
                reason: "CUDA mass-budget attention exceeds the supported window size",
            });
        }
        self.attend_selected(query, 0, Some(limit))
    }

    fn attend_selected(
        &mut self,
        query: &[f32],
        selection: u32,
        mass_budget: Option<f64>,
    ) -> Result<Vec<f32>, ComputeError> {
        if query.len() != self.width as usize || self.len == 0 {
            return Err(ComputeError::InvalidBatch { reason: "attention window requires a query and cached rows" });
        }
        finite(query).map_err(|e| failure("attention query validation", e))?;
        let stream = &self.backend.stream;
        stream.memcpy_htod(query, &mut self.query)
            .map_err(|e| failure("attention query upload", e))?;
        let oldest = if self.len == self.capacity { self.next_slot } else { 0 };
        let bias = self.bias.as_ref().unwrap_or(&self.query);
        let scale = f64::from(self.width).sqrt().recip();
        // Short windows stay on the single-launch path.
        let scores_ready = u32::from(self.len >= 128 || selection > 1 || mass_budget.is_some());
        if scores_ready != 0 {
            let mut launch = stream.launch_builder(&self.backend.attention_ring_scores);
            launch.arg(&self.query).arg(&self.keys).arg(&mut self.probabilities)
                .arg(&self.len).arg(&self.width).arg(&oldest).arg(&scale)
                .arg(bias).arg(&self.bias_len);
            let config = LaunchConfig {
                grid_dim: (self.len.div_ceil(128), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            // SAFETY: the ring's allocated key rows and score entries cover
            // len, and the kernel checks its logical row before indexing.
            unsafe { launch.launch(config) }
                .map_err(|e| failure("attention ring scores launch", e))?;
        }
        if selection == 1 {
            let mut launch = stream.launch_builder(&self.backend.attention_ring_top_one);
            launch.arg(&self.query).arg(&self.keys).arg(&self.values)
                .arg(&self.probabilities).arg(&mut self.output)
                .arg(&self.len).arg(&self.width).arg(&self.value_width).arg(&oldest)
                .arg(&scale).arg(bias).arg(&self.bias_len).arg(&scores_ready);
            // SAFETY: this kernel requires one complete warp. All logical
            // rows and the output width fit their allocated buffers.
            unsafe { launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0,
            }) }.map_err(|e| failure("attention Top-1 launch", e))?;
        } else if mass_budget.is_some() || (selection >= 8 && self.len <= 512) {
            let padded = self.len.next_power_of_two().max(32);
            let budget = mass_budget.unwrap_or(-1.0);
            let mut launch = stream.launch_builder(&self.backend.attention_ring_top_k_sorted);
            launch.arg(&self.values).arg(&self.probabilities).arg(&mut self.output)
                .arg(&self.len).arg(&self.value_width).arg(&oldest).arg(&selection)
                .arg(&padded).arg(&budget);
            // SAFETY: scores cover len and shared storage fits padded
            // doubles and indices. The block contains a complete warp.
            unsafe { launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: ((padded / 2).max(32), 1, 1),
                shared_mem_bytes: padded * (size_of::<f64>() + size_of::<u32>()) as u32,
            }) }.map_err(|e| failure("sorted attention Top-k launch", e))?;
        } else if selection > 1 {
            let mut launch = stream.launch_builder(&self.backend.attention_ring_top_k);
            launch.arg(&self.values).arg(&mut self.probabilities).arg(&mut self.output)
                .arg(&self.len).arg(&self.value_width).arg(&oldest).arg(&selection);
            // SAFETY: scores are initialized above and selection is bounded
            // by both the shared array capacity and the visible row count.
            unsafe { launch.launch(LaunchConfig {
                grid_dim: (1, 1, 1), block_dim: (32, 1, 1), shared_mem_bytes: 0,
            }) }.map_err(|e| failure("attention Top-k launch", e))?;
        } else {
            self.backend.launch_attention_forward(
                &self.query, &self.keys, &self.values, &mut self.probabilities, &mut self.output,
                bias,
                ForwardLayout {
                    nq: 1, nk: self.len, stride: self.len, d: self.width, dv: self.value_width,
                    causal: 1, offset: self.len - 1, scale,
                    bias_len: self.bias_len, oldest, scores_ready,
                },
            )?;
        }
        let output = stream.clone_dtoh(&self.output).map_err(|e| failure("attention download", e))?;
        stream.synchronize().map_err(|e| failure("attention synchronize", e))?;
        finite(&output).map_err(|e| failure("attention result", e))?;
        Ok(output)
    }
}

impl CudaAttention {
    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// Differentiates attention on the GPU with an ordered reduction per row.
    pub fn backward(&self, seed: &[f32]) -> Result<AttentionGradients, ComputeError> {
        self.backward_impl(seed, false)
            .map(|(gradients, _)| gradients)
    }

    /// Differentiates attention and reduces gradients for shared distance bins.
    pub fn backward_with_relative_bias(
        &self,
        seed: &[f32],
    ) -> Result<(AttentionGradients, Vec<f32>), ComputeError> {
        self.backward_impl(seed, true)
    }

    fn backward_impl(
        &self,
        seed: &[f32],
        include_bias: bool,
    ) -> Result<(AttentionGradients, Vec<f32>), ComputeError> {
        let bias_len = if include_bias {
            self.relative_bias_len
        } else {
            0
        };
        if seed.len() != self.output.len() {
            return Err(ComputeError::InvalidBatch {
                reason: "attention seed length mismatch",
            });
        }
        finite(seed).map_err(|e| failure("attention seed validation", e))?;
        let Some(tape) = &self.device else {
            return Ok((
                AttentionGradients {
                    query: Vec::new(),
                    key: vec![0.0; (self.nk * self.d) as usize],
                    value: vec![0.0; (self.nk * self.dv) as usize],
                },
                vec![0.0; bias_len as usize],
            ));
        };
        let stream = &self.backend.stream;
        let seed = stream
            .clone_htod(seed)
            .map_err(|e| failure("attention seed upload", e))?;
        let alloc = |e| failure("attention gradient allocation", e);
        let mut score = stream
            .alloc_zeros::<f64>((self.nq * self.stride) as usize)
            .map_err(alloc)?;
        let mut dq = stream
            .alloc_zeros::<f32>((self.nq * self.d) as usize)
            .map_err(alloc)?;
        let mut dk = stream
            .alloc_zeros::<f32>((self.nk * self.d) as usize)
            .map_err(alloc)?;
        let mut dv = stream
            .alloc_zeros::<f32>((self.nk * self.dv) as usize)
            .map_err(alloc)?;
        let mut launch = stream.launch_builder(&self.backend.attention_query);
        launch
            .arg(&tape.key)
            .arg(&tape.value)
            .arg(&tape.probabilities)
            .arg(&seed)
            .arg(&mut score)
            .arg(&mut dq)
            .arg(&self.nq)
            .arg(&self.nk)
            .arg(&self.stride)
            .arg(&self.d)
            .arg(&self.dv)
            .arg(&self.causal)
            .arg(&self.offset)
            .arg(&self.scale);
        // SAFETY: the saved forward layout bounds all reads; each query
        // warp writes its own score and gradient rows.
        unsafe { launch.launch(warp_rows(self.nq)) }
            .map_err(|e| failure("attention query backward", e))?;
        let mut launch = stream.launch_builder(&self.backend.attention_key_value);
        launch
            .arg(&tape.query)
            .arg(&tape.probabilities)
            .arg(&score)
            .arg(&seed)
            .arg(&mut dk)
            .arg(&mut dv)
            .arg(&self.nq)
            .arg(&self.nk)
            .arg(&self.stride)
            .arg(&self.d)
            .arg(&self.dv)
            .arg(&self.causal)
            .arg(&self.offset);
        // SAFETY: the same stream orders the score producer before this
        // kernel, and each warp writes a distinct key/value row.
        unsafe { launch.launch(warp_rows(self.nk)) }
            .map_err(|e| failure("attention key/value backward", e))?;
        let download = |e| failure("attention gradient download", e);
        let gradients = AttentionGradients {
            query: stream.clone_dtoh(&dq).map_err(download)?,
            key: stream.clone_dtoh(&dk).map_err(download)?,
            value: stream.clone_dtoh(&dv).map_err(download)?,
        };
        let bias_gradient = if bias_len > 0 {
            let mut bias = stream
                .alloc_zeros::<f32>(bias_len as usize)
                .map_err(alloc)?;
            let mut launch = stream.launch_builder(&self.backend.attention_bias);
            launch
                .arg(&score)
                .arg(&mut bias)
                .arg(&self.nq)
                .arg(&self.stride)
                .arg(&self.offset)
                .arg(&self.scale)
                .arg(&bias_len);
            // SAFETY: the causal mask bounds the score reads and each thread
            // owns the gradient of one bin.
            unsafe { launch.launch(LaunchConfig::for_num_elems(bias_len)) }
                .map_err(|e| failure("attention bias backward", e))?;
            stream.clone_dtoh(&bias).map_err(download)?
        } else {
            Vec::new()
        };
        stream
            .synchronize()
            .map_err(|e| failure("attention backward synchronize", e))?;
        for gradient in [
            &gradients.query,
            &gradients.key,
            &gradients.value,
            &bias_gradient,
        ] {
            finite(gradient).map_err(|e| failure("attention gradient", e))?;
        }
        Ok((gradients, bias_gradient))
    }
}
