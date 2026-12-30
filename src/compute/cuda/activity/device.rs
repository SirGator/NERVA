use super::{ComputeError, CudaActivityGradient, CudaActivityTape, GATED, SLOW, failure, invalid};
use cudarc::driver::{LaunchConfig, PushKernelArg};

impl CudaActivityTape<'_> {
    /// Independent samples of each neuron occupy adjacent slots.
    /// No padding, no changes to any public sample order.
    pub fn interleaved_edges(&self) -> bool {
        let k = &self.backend.activity;
        matches!(self.shape.batch, 8 | 16 | 32 | 64)
            && k.interleave
            && k.row_threads.is_none()
            && k.row_lanes.is_none()
    }

    // Zero retains the original recording order in every CUDA kernel.
    fn sample_shift(&self) -> u32 {
        if self.interleaved_edges() {
            self.shape.batch.trailing_zeros()
        } else {
            0
        }
    }

    fn cells(&self) -> LaunchConfig {
        let count = (self.shape.batch * self.shape.n) as u32;
        if self.interleaved_edges() {
            // Share a row between threads only for batches smaller than a warp.
            // Keep these widths in sync with tape_rows() in activity.cu.
            let lanes = match self.shape.batch {
                8 => 8,
                16 => 4,
                _ => 1,
            };
            let rows = 128 / lanes;
            return LaunchConfig {
                block_dim: (lanes, rows, 1),
                grid_dim: (count.div_ceil(rows), 1, 1),
                shared_mem_bytes: 0,
            };
        }
        self.backend
            .activity
            .rows(count, (self.shape.batch * self.shape.m) as u32)
    }

    fn edges(&self) -> LaunchConfig {
        LaunchConfig::for_num_elems((self.shape.batch * self.shape.m) as u32)
    }

    /// The observed activities in sample, period, port order.
    pub fn observations(&self) -> &[f32] {
        &self.observed
    }

    /// Number of individual float slots in the trace checkpoints and replay block.
    pub fn trace_slots(&self) -> usize {
        self.shape.traces
    }

    // One scratch row suffices. Formation and diagnostics observe the
    // same order as the scalar backend even with a long recording.
    fn sample_order<T: Copy>(&self, mut data: Vec<T>, width: usize) -> Vec<T> {
        if self.interleaved_edges() {
            let b = self.shape.batch;
            let mut scratch = Vec::with_capacity(width * b);
            for tick in data.chunks_exact_mut(width * b) {
                scratch.clear();
                scratch.extend_from_slice(tick);
                for (i, column) in scratch.chunks_exact(b).enumerate() {
                    for (j, &v) in column.iter().enumerate() {
                        tick[j * width + i] = v;
                    }
                }
            }
        }
        data
    }

    /// Diagnostic copy in tick, sample, cell order including initial rest.
    pub fn states(&self) -> Result<Vec<f32>, ComputeError> {
        self.backend
            .stream
            .clone_dtoh(&self.states)
            .map(|v| self.sample_order(v, self.shape.n))
            .map_err(|e| failure("activity states download", e))
    }

    /// Same layout as [Self::states]. Empty if the second state is off.
    pub fn slow_states(&self) -> Result<Vec<f32>, ComputeError> {
        if self.graph.cell_flags & SLOW == 0 {
            return Ok(Vec::new());
        }
        self.backend
            .stream
            .clone_dtoh(&self.slow)
            .map_err(|e| failure("activity slow states download", e))
    }

    /// Previous release tick for each firing source, or u32::MAX. Excludes
    /// the initial state. The order is tick, sample, cell.
    pub fn release_origins(&self) -> Result<Vec<u32>, ComputeError> {
        let start = self.shape.n * self.shape.batch;
        self.backend
            .stream
            .clone_dtoh(&self.origins.slice(start..))
            .map(|v| self.sample_order(v, self.shape.n))
            .map_err(|e| failure("activity origins download", e))
    }

    /// Diagnostic copy of the last trace vector, in sample, edge order.
    pub fn terminal_traces(&self) -> Result<Vec<f32>, ComputeError> {
        let s = self.shape;
        let width = s.m * s.batch;
        let offset = (s.tick / s.stride + s.tick % s.stride) as usize * width;
        let values = self
            .backend
            .stream
            .clone_dtoh(&self.traces.slice(offset..offset + width))
            .map_err(|e| failure("activity trace download", e))?;
        Ok(self.sample_order(values, s.m))
    }

    fn writes(&mut self, first: u32, end: u32) -> Result<(), ComputeError> {
        let grid = self.edges();
        let shift = self.sample_shift();
        let mut call = self
            .backend
            .stream
            .launch_builder(&self.backend.activity.writes);
        call.arg(&self.graph.dims)
            .arg(&self.graph.params)
            .arg(&self.graph.layout.sources)
            .arg(&self.graph.layout.targets)
            .arg(&self.graph.layout.signs)
            .arg(&self.states)
            .arg(&self.origins)
            .arg(&mut self.traces)
            .arg(&first)
            .arg(&end)
            .arg(&shift);
        // SAFETY: Each edge of a sample has a unique slot at each tick
        // inside this block. Only completed cell rows and origins are read.
        unsafe { call.launch(grid) }.map_err(|e| failure("activity writes", e))?;
        Ok(())
    }

    pub(super) fn record(&mut self, drives: &[u32]) -> Result<(), ComputeError> {
        let stream = &self.backend.stream;
        let s = self.shape;
        let grid = self.cells();
        let shift = self.sample_shift();
        let n = s.batch * s.n;
        let staging = |e| failure("activity recording buffers", e);
        let inputs = stream.clone_htod(drives).map_err(staging)?;
        let mut output = stream.alloc_zeros::<f32>(s.signals).map_err(staging)?;
        let mut last = stream.alloc_zeros::<u32>(n).map_err(staging)?;
        let mut peak = stream.alloc_zeros::<f32>(n).map_err(staging)?;
        let mut armed = stream.alloc_zeros::<u32>(n).map_err(staging)?;
        for tick in 1..=s.tick {
            let mut call = stream.launch_builder(&self.backend.activity.cells);
            call.arg(&self.graph.dims)
                .arg(&self.graph.params)
                .arg(&self.graph.layout.incoming.offsets)
                .arg(&self.graph.layout.incoming.edges)
                .arg(&self.graph.layout.sources)
                .arg(&self.graph.amplitudes)
                .arg(&inputs)
                .arg(&self.graph.ports)
                .arg(&self.traces)
                .arg(&mut self.states)
                .arg(&mut self.origins)
                .arg(&mut last)
                .arg(&mut peak)
                .arg(&mut armed)
                .arg(&mut output)
                .arg(&self.graph.cell_flags)
                .arg(&mut self.currents)
                .arg(&mut self.slow)
                .arg(&tick)
                .arg(&shift);
            // SAFETY: Each row reads the preceding time slice and owns the
            // next one. Ports are distinct, and input and graph indices were
            // checked before upload. All launches use the same stream.
            unsafe { call.launch(grid) }.map_err(|e| failure("activity cells", e))?;
            self.writes(tick, tick + 1)?;
        }
        self.observed = stream.clone_dtoh(&output).map_err(staging)?;
        stream.synchronize().map_err(staging)?;
        if self.observed.iter().any(|a| !a.is_finite()) {
            return Err(invalid("non-finite CUDA activity observation"));
        }
        Ok(())
    }

    pub(super) fn oja_sums(&self, periods: &[u32]) -> Result<Vec<f64>, ComputeError> {
        let stream = &self.backend.stream;
        let staging = |e| failure("activity Oja buffers", e);
        let valid = stream.clone_htod(periods).map_err(staging)?;
        let mut sums = stream.alloc_zeros::<f64>(self.shape.m).map_err(staging)?;
        let shift = self.sample_shift();
        let mut call = stream.launch_builder(&self.backend.activity.oja);
        call.arg(&self.graph.dims)
            .arg(&self.graph.params)
            .arg(&self.graph.layout.sources)
            .arg(&self.graph.layout.targets)
            .arg(&self.graph.amplitudes)
            .arg(&self.graph.layout.signs)
            .arg(&self.states)
            .arg(&valid)
            .arg(&mut sums)
            .arg(&shift);
        // SAFETY: One validated prefix length per sample, at most the recorded
        // period count. Each edge owns one f64 and reads only completed rows within
        // the validated sample and tick dimensions. The tape stays immutable.
        unsafe { call.launch(LaunchConfig::for_num_elems(self.shape.m as u32)) }
            .map_err(|e| failure("activity Oja sums", e))?;
        let result = stream.clone_dtoh(&sums).map_err(staging)?;
        stream.synchronize().map_err(staging)?;
        Ok(result)
    }

    /// Reverse through the recurrent trajectory and trace reads and writes.
    /// The discrete release pattern is fixed. The seed shape and order are
    /// those of [Self::observations]. This consumes the replay scratch.
    pub fn backward(self, seeds: &[f32]) -> Result<CudaActivityGradient, ComputeError> {
        let batch = self.shape.batch;
        let mut results = self.backward_groups(seeds, &[batch])?;
        Ok(results.pop().unwrap())
    }

    /// Run one reverse pass and sum each contiguous group independently.
    /// This keeps the original FP32 reduction boundaries when packing
    /// several independent mini-batches into a larger recording. Each
    /// positive entry counts samples, not ticks. The counts must partition
    /// the complete recording in order.
    pub fn backward_groups(
        mut self,
        seeds: &[f32],
        groups: &[usize],
    ) -> Result<Vec<CudaActivityGradient>, ComputeError> {
        let s = self.shape;
        if groups.contains(&0)
            || groups.iter().try_fold(0usize, |n, &v| n.checked_add(v)) != Some(s.batch)
        {
            return Err(invalid("invalid activity gradient groups"));
        }
        if seeds.len() != s.signals || seeds.iter().any(|v| !v.is_finite()) {
            return Err(invalid(
                "expected one finite gradient per CUDA activity observation",
            ));
        }
        let stream = &self.backend.stream;
        let kernels = &self.backend.activity;
        let layout = self.graph.layout.clone();
        let outgoing = layout
            .outgoing
            .as_ref()
            .ok_or_else(|| invalid("missing CUDA outgoing training index"))?;
        let (cells, edges) = (self.cells(), self.edges());
        let shift = self.sample_shift();
        let staging = |e| failure("activity backward buffers", e);
        let mut adj = stream.alloc_zeros::<f32>(s.samples).map_err(staging)?;
        let mut ds = stream.alloc_zeros::<f32>(s.batch * s.m).map_err(staging)?;
        let mut dw = stream.alloc_zeros::<f32>(s.batch * s.m).map_err(staging)?;
        let mut pair = stream.alloc_zeros::<f32>(s.batch * s.m).map_err(staging)?;
        let mut db = stream.alloc_zeros::<f32>(s.batch * s.n).map_err(staging)?;
        let mut dm = stream.alloc_zeros::<f32>(s.batch * s.n).map_err(staging)?;
        let gated = self.graph.cell_flags & GATED != 0;
        let slow = self.graph.cell_flags & SLOW != 0;
        let count = |enabled, width| if enabled { width * s.batch * s.n } else { 1 };
        let mut dg = stream
            .alloc_zeros::<f32>(count(gated, 3))
            .map_err(staging)?;
        // One running adjoint per row, independent of tape length.
        let mut dslow = stream.alloc_zeros::<f32>(count(slow, 1)).map_err(staging)?;
        let mut dparams = stream.alloc_zeros::<f32>(count(slow, 3)).map_err(staging)?;
        let seed_input = stream.clone_htod(seeds).map_err(staging)?;
        let mut call = stream.launch_builder(&kernels.seeds);
        call.arg(&self.graph.dims)
            .arg(&self.graph.ports)
            .arg(&seed_input)
            .arg(&mut adj)
            .arg(&shift);
        // SAFETY: The validated port mapping is injective within each
        // sample. Only observation ticks are initialized in the zero tape.
        let seed_grid = LaunchConfig::for_num_elems((s.batch * s.n) as u32);
        unsafe { call.launch(seed_grid) }.map_err(|e| failure("activity adjoint seeds", e))?;

        for tick in (1..=s.tick).rev() {
            if tick < s.tick && s.stride > 1 && tick.is_multiple_of(s.stride) {
                self.writes(tick - s.stride + 1, tick)?;
            }
            let mut write = stream.launch_builder(&kernels.reverse_write);
            write
                .arg(&self.graph.dims)
                .arg(&self.graph.params)
                .arg(&self.graph.layout.sources)
                .arg(&self.graph.layout.targets)
                .arg(&self.graph.layout.signs)
                .arg(&self.states)
                .arg(&self.origins)
                .arg(&self.traces)
                .arg(&mut ds)
                .arg(&mut pair)
                .arg(&tick)
                .arg(&shift);
            // SAFETY: Each thread writes its own edge contribution, reading
            // either two checkpoints or the just reconstructed interior.
            unsafe { write.launch(edges) }.map_err(|e| failure("activity write gradient", e))?;

            let mut cell = stream.launch_builder(&kernels.reverse_cell);
            cell.arg(&self.graph.dims)
                .arg(&self.graph.layout.incoming.offsets)
                .arg(&self.graph.layout.incoming.edges)
                .arg(&self.graph.layout.sources)
                .arg(&self.states)
                .arg(&self.origins)
                .arg(&pair)
                .arg(&mut adj)
                .arg(&mut db)
                .arg(&mut dm)
                .arg(&self.graph.params)
                .arg(&self.graph.cell_flags)
                .arg(&mut self.currents)
                .arg(&mut dg)
                .arg(&self.slow)
                .arg(&mut dslow)
                .arg(&mut dparams)
                .arg(&tick)
                .arg(&shift);
            // SAFETY: The receiver owns its row and gathers incident pairs.
            // Nonzero pairs only refer to releases with an earlier origin.
            unsafe { cell.launch(cells) }.map_err(|e| failure("activity cell gradient", e))?;

            let mut source = stream.launch_builder(&kernels.reverse_source);
            source
                .arg(&self.graph.dims)
                .arg(&self.graph.params)
                .arg(&outgoing.offsets)
                .arg(&outgoing.edges)
                .arg(&self.graph.layout.targets)
                .arg(&self.graph.amplitudes)
                .arg(&self.graph.layout.signs)
                .arg(&self.states)
                .arg(&self.origins)
                .arg(&self.traces)
                .arg(&pair)
                .arg(&mut adj)
                .arg(&mut ds)
                .arg(&mut dw)
                .arg(&self.graph.cell_flags)
                .arg(&self.currents)
                .arg(&tick)
                .arg(&shift);
            // SAFETY: Every source owns its outgoing edges and all earlier
            // adjoints of that cell. Adjoints at this tick are read-only.
            unsafe { source.launch(cells) }.map_err(|e| failure("activity source gradient", e))?;
        }
        let reduce = |device, count, rows| -> Result<Vec<Vec<f32>>, ComputeError> {
            let values: Vec<f32> = stream.clone_dtoh(device).map_err(staging)?;
            let mut rest = &values[..];
            groups
                .iter()
                .map(|&n| {
                    let (group, tail) = rest.split_at(n * rows * count);
                    rest = tail;
                    let mut total = vec![0.0f32; count];
                    for sample in group.chunks_exact(count) {
                        for (sum, &v) in total.iter_mut().zip(sample) {
                            *sum += v;
                        }
                    }
                    if total.iter().any(|v| !v.is_finite()) {
                        return Err(invalid("non-finite CUDA activity gradient"));
                    }
                    Ok(total)
                })
                .collect()
        };
        let weights = if self.interleaved_edges() {
            // The final source kernel consumed all trace adjoints. Reuse
            // that storage for one ordered gradient per group and edge.
            let ends = groups
                .iter()
                .scan(0u32, |end, &n| {
                    *end += n as u32;
                    Some(*end)
                })
                .collect::<Vec<_>>();
            let ends = stream.clone_htod(&ends).map_err(staging)?;
            let group_count = groups.len() as u32;
            let mut reduce_edges = stream.launch_builder(&kernels.weight_sums);
            reduce_edges
                .arg(&self.graph.dims)
                .arg(&ends)
                .arg(&group_count)
                .arg(&dw)
                .arg(&mut ds);
            // SAFETY: Group sizes are positive and partition the batch.
            // Both the interleaved inputs and the group-major outputs fit
            // batch * m. Each of the m threads owns one edge in every group.
            unsafe { reduce_edges.launch(LaunchConfig::for_num_elems(s.m as u32)) }
                .map_err(|e| failure("activity weight reduction", e))?;
            let values = stream
                .clone_dtoh(&ds.slice(..groups.len() * s.m))
                .map_err(staging)?;
            if values.iter().any(|v| !v.is_finite()) {
                return Err(invalid("non-finite CUDA activity gradient"));
            }
            values.chunks_exact(s.m).map(<[_]>::to_vec).collect()
        } else {
            reduce(&dw, s.m, 1usize)?
        };
        let biases = reduce(&db, s.n, 1)?;
        let memories = reduce(&dm, s.n, 1)?;
        let shared = |active, gradient| -> Result<Vec<[f32; 3]>, ComputeError> {
            if active {
                Ok(reduce(gradient, 3, s.n)?
                    .into_iter()
                    .map(|v| [v[0], v[1], v[2]])
                    .collect())
            } else {
                Ok(vec![[0.; 3]; groups.len()])
            }
        };
        let gates = shared(gated, &dg)?;
        let slows = shared(slow, &dparams)?;
        stream.synchronize().map_err(staging)?;
        Ok(weights
            .into_iter()
            .zip(biases)
            .zip(memories)
            .zip(gates)
            .zip(slows)
            .map(
                |((((weights, biases), memories), update_gate), slow)| CudaActivityGradient {
                    weights,
                    biases,
                    memories,
                    update_gate,
                    slow,
                },
            )
            .collect())
    }
}
