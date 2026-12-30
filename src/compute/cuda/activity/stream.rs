use super::{
    ActivityReleaseConfig, ComputeError, CudaActivityInput, CudaCompute, CudaSlice, DeviceGraph,
    IterativeExecution, NeuronId, SLOW, Shape, SynapticWriteGate, failure, invalid,
};
use cudarc::driver::{LaunchConfig, PushKernelArg};
use std::sync::Arc;

/// Configuration shared across all steps in an independent stream.
#[derive(Clone, Copy, Debug)]
pub struct CudaActivityStreamConfig<'a> {
    pub amplitude: f32,
    pub observe: &'a [NeuronId],
    pub release: ActivityReleaseConfig,
    pub gate: SynapticWriteGate,
    pub write_scale: f32,
}

/// Independent recurrent state on one CUDA stream. The host graph is
/// borrowed immutably, so weights and stable identities cannot change.
/// The optional slow state adds one float per cell. Neither the cell
/// state nor the trace vector grows with the number of stimuli.
pub struct CudaActivityStream<'a> {
    owner: Arc<()>,
    backend: &'a CudaCompute,
    lane: &'a IterativeExecution,
    graph: DeviceGraph,
    previous: CudaSlice<f32>,
    current: CudaSlice<f32>,
    // Detector peaks followed by one optional slow state per cell.
    // These have the same lifetime, reset behavior and point ownership.
    peak_and_slow: CudaSlice<f32>,
    armed: CudaSlice<u32>,
    held: CudaSlice<f32>,
    released: CudaSlice<f32>,
    trace: CudaSlice<f32>,
    observed: CudaSlice<f32>,
    ticks: u64,
    failed: bool,
}

/// A diagnostic branch point owned by a single live stream. All copied
/// data stays on the GPU. Static parameters are neither copied nor changed.
/// The next cell kernel overwrites both scratch rows (previous and
/// released) before any code reads them.
pub struct CudaActivityPoint {
    owner: Arc<()>,
    current: CudaSlice<f32>,
    // Detector peaks followed by one optional slow state per cell.
    // These have the same lifetime, reset behavior and point ownership.
    peak_and_slow: CudaSlice<f32>,
    armed: CudaSlice<u32>,
    held: CudaSlice<f32>,
    trace: CudaSlice<f32>,
    observed: CudaSlice<f32>,
    ticks: u64,
}

impl CudaActivityPoint {
    /// Array payload excluding the allocator and driver.
    pub fn device_bytes(&self) -> usize {
        4 * (self.current.len()
            + self.peak_and_slow.len()
            + self.armed.len()
            + self.held.len()
            + self.trace.len()
            + self.observed.len())
    }
}

impl CudaCompute {
    /// Start a new independent trajectory from rest. The lane supplies only
    /// the graph and trained parameters. All live state belongs to the stream.
    pub fn activity_stream<'a>(
        &'a self,
        lane: &'a IterativeExecution,
        config: CudaActivityStreamConfig<'_>,
    ) -> Result<CudaActivityStream<'a>, ComputeError> {
        let n = lane.edges().rows();
        let m = lane.edges().len();
        let shape = Shape::new(n, m, 1, 1, 1, config.observe.len())?;
        self.activity_stream_for_shape(lane, config, shape)
    }

    /// Score independent, equal-length inputs from rest. Uses the same
    /// ongoing dynamics as the streaming API with one recurrent state per
    /// sample. Only the input schedule and requested output table grow with
    /// the number of periods. Results use the order of tape observations.
    pub fn observe_activity(
        &self,
        lane: &IterativeExecution,
        input: CudaActivityInput<'_>,
    ) -> Result<Vec<f32>, ComputeError> {
        let (shape, drives) = input.prepare(lane)?;
        let mut state = self.activity_stream_for_shape(lane, input.config(), shape)?;
        let schedule = self
            .stream
            .clone_htod(&drives)
            .map_err(|e| failure("activity observation schedule", e))?;
        for event in 0..input.periods as u32 {
            for _ in 0..input.ticks_per_period {
                state.advance(u32::MAX, Some((&schedule, event)), true)?;
            }
        }
        state.observe()
    }

    fn activity_stream_for_shape<'a>(
        &'a self,
        lane: &'a IterativeExecution,
        config: CudaActivityStreamConfig<'_>,
        shape: Shape,
    ) -> Result<CudaActivityStream<'a>, ComputeError> {
        let n = shape.batch * shape.n;
        let m = shape.batch * shape.m;
        let alloc = |e| failure("activity stream allocation", e);
        let graph = self.activity_graph(lane, shape, config, false)?;
        let state_rows = if graph.cell_flags & SLOW == 0 { 1 } else { 2 };
        Ok(CudaActivityStream {
            owner: Arc::new(()),
            backend: self,
            lane,
            graph,
            previous: self.stream.alloc_zeros(n).map_err(alloc)?,
            current: self.stream.alloc_zeros(n).map_err(alloc)?,
            peak_and_slow: self.stream.alloc_zeros(n * state_rows).map_err(alloc)?,
            armed: self.stream.alloc_zeros(n).map_err(alloc)?,
            held: self.stream.alloc_zeros(n).map_err(alloc)?,
            released: self.stream.alloc_zeros(n).map_err(alloc)?,
            trace: self.stream.alloc_zeros(m).map_err(alloc)?,
            observed: self.stream.alloc_zeros(shape.signals).map_err(alloc)?,
            ticks: 0,
            failed: false,
        })
    }
}

impl CudaActivityStream<'_> {
    /// Number of successfully submitted physical steps since the last reset.
    pub fn ticks(&self) -> u64 {
        self.ticks
    }

    /// Capture the state at this tick for counterfactual continuations.
    /// All copies are ordered on the same CUDA stream as the kernels.
    pub fn point(&self) -> Result<CudaActivityPoint, ComputeError> {
        if self.failed {
            return Err(invalid("reset the failed activity stream"));
        }
        let copy = |e| failure("activity point capture", e);
        Ok(CudaActivityPoint {
            owner: Arc::clone(&self.owner),
            current: self.current.try_clone().map_err(copy)?,
            peak_and_slow: self.peak_and_slow.try_clone().map_err(copy)?,
            armed: self.armed.try_clone().map_err(copy)?,
            held: self.held.try_clone().map_err(copy)?,
            trace: self.trace.try_clone().map_err(copy)?,
            observed: self.observed.try_clone().map_err(copy)?,
            ticks: self.ticks,
        })
    }

    /// Restore a point from this exact stream. A point may be reused after
    /// intervening ticks and resets. A failed transfer requires a full reset.
    pub fn restore_point(&mut self, point: &CudaActivityPoint) -> Result<(), ComputeError> {
        if self.failed || !Arc::ptr_eq(&self.owner, &point.owner) {
            return Err(invalid(
                "point requires its original healthy activity stream",
            ));
        }
        self.failed = true;
        let copy = |e| failure("activity point restore", e);
        let stream = &self.backend.stream;
        for (src, dst) in [
            (&point.current, &mut self.current),
            (&point.peak_and_slow, &mut self.peak_and_slow),
            (&point.held, &mut self.held),
            (&point.trace, &mut self.trace),
            (&point.observed, &mut self.observed),
        ] {
            stream.memcpy_dtod(src, dst).map_err(copy)?;
        }
        stream
            .memcpy_dtod(&point.armed, &mut self.armed)
            .map_err(copy)?;
        self.ticks = point.ticks;
        self.failed = false;
        Ok(())
    }

    /// Substitute selected fast and optional slow cells from an aligned
    /// branch of this stream. The mask follows `lane.neuron_ids()`. Keep
    /// every release detector, held sample, synaptic trace and clock value.
    /// The donor stays reusable. This operation is for diagnostics only.
    pub fn copy_cells_from(
        &mut self,
        donor: &CudaActivityPoint,
        selected: &[bool],
    ) -> Result<(), ComputeError> {
        let n = self.lane.edges().rows();
        if self.failed
            || !Arc::ptr_eq(&self.owner, &donor.owner)
            || donor.ticks != self.ticks
            || selected.len() != n
            || self.current.len() != n
        {
            return Err(invalid(
                "cell transfer needs aligned points of one healthy stream and one selection per neuron",
            ));
        }
        if !selected.iter().any(|&v| v) {
            return Ok(());
        }
        let stream = &self.backend.stream;
        let mask: Vec<u8> = selected.iter().copied().map(u8::from).collect();
        let take = stream
            .clone_htod(&mask)
            .map_err(|e| failure("activity selection", e))?;
        let n = n as u32;
        let mut transfer = stream.launch_builder(&self.backend.activity.stream_transfer);
        transfer
            .arg(&n)
            .arg(&self.graph.cell_flags)
            .arg(&self.graph.ports)
            .arg(&take)
            .arg(&donor.current)
            .arg(&donor.peak_and_slow)
            .arg(&mut self.current)
            .arg(&mut self.peak_and_slow)
            .arg(&mut self.observed);
        self.failed = true;
        // SAFETY: Both points belong to the same immutable single-sample
        // graph. Shape bounds n, and the optional slow row has n elements.
        // Each thread writes one cell and at most one unique observed port.
        unsafe { transfer.launch(LaunchConfig::for_num_elems(n)) }
            .map_err(|e| failure("activity cell transfer", e))?;
        self.failed = false;
        Ok(())
    }

    /// Array payload bytes on the device, including graph indices and
    /// coefficients. Driver, compilation, allocation padding and host
    /// memory are excluded.
    pub fn device_bytes(&self) -> usize {
        let g = &self.graph;
        g.layout.bytes()
            + 4 * (g.dims.len()
                + g.params.len()
                + g.amplitudes.len()
                + g.ports.len()
                + self.previous.len()
                + self.current.len()
                + self.peak_and_slow.len()
                + self.armed.len()
                + self.held.len()
                + self.released.len()
                + self.trace.len()
                + self.observed.len())
    }

    /// Read the configured cells without a tick or a change to any detector.
    pub fn observe(&self) -> Result<Vec<f32>, ComputeError> {
        if self.failed {
            return Err(invalid("reset the failed activity stream"));
        }
        let download = |e| failure("activity stream observation", e);
        let y = self
            .backend
            .stream
            .clone_dtoh(&self.observed)
            .map_err(download)?;
        self.backend.stream.synchronize().map_err(download)?;
        if y.iter().any(|v| !v.is_finite()) {
            return Err(invalid("non-finite CUDA stream observation"));
        }
        Ok(y)
    }

    /// Start a new sequence while keeping the same device graph.
    pub fn reset(&mut self) -> Result<(), ComputeError> {
        self.clear_state(true, true)?;
        self.ticks = 0;
        Ok(())
    }

    /// Diagnostic intervention at the current clock. Clear cellular
    /// activity and release detectors, retaining the synaptic traces.
    pub fn reset_activity_keep_trace(&mut self) -> Result<(), ComputeError> {
        self.clear_state(true, false)
    }

    /// Clear only the synaptic traces. The latest observations and release
    /// detector histories remain available and no physical tick is taken.
    pub fn clear_synaptic_trace(&mut self) -> Result<(), ComputeError> {
        self.clear_state(false, true)
    }

    /// Paired intervention on two synchronized trajectories. The streams
    /// must use the same backend so that all prior and subsequent launches
    /// remain ordered on a single CUDA stream. The host swaps handles only.
    pub fn exchange_synaptic_traces(
        &mut self,
        other: &mut CudaActivityStream<'_>,
    ) -> Result<(), ComputeError> {
        if self.failed
            || other.failed
            || self.ticks != other.ticks
            || !std::ptr::eq(self.backend, other.backend)
            || !self.lane.matches_trace_layout(other.lane)
        {
            return Err(invalid(
                "trace exchange needs aligned streams on one backend",
            ));
        }
        std::mem::swap(&mut self.trace, &mut other.trace);
        Ok(())
    }

    fn clear_state(&mut self, cells: bool, traces: bool) -> Result<(), ComputeError> {
        if self.failed && !(cells && traces) {
            return Err(invalid("reset the failed activity stream"));
        }
        self.failed = true;
        let stream = &self.backend.stream;
        let clear = |e| failure("activity stream reset", e);
        if cells {
            for slot in [
                &mut self.previous,
                &mut self.current,
                &mut self.peak_and_slow,
                &mut self.held,
                &mut self.released,
                &mut self.observed,
            ] {
                stream.memset_zeros(slot).map_err(clear)?;
            }
            stream.memset_zeros(&mut self.armed).map_err(clear)?;
        }
        if traces {
            stream.memset_zeros(&mut self.trace).map_err(clear)?;
        }
        stream.synchronize().map_err(clear)?;
        self.failed = false;
        Ok(())
    }

    /// Submit one step with an optional external stimulus. Kernels and
    /// observations are ordered on the backend's stream. An unknown ID is
    /// rejected before either kernel can run.
    pub fn tick(&mut self, stimulus: Option<NeuronId>) -> Result<(), ComputeError> {
        self.submit(stimulus, true)
    }

    /// Diagnostic ablation for one physical tick. Keep every existing edge
    /// trace, including its effect on transmission. The usual cell, detector,
    /// release history and clock updates still run.
    pub fn tick_without_trace_writes(
        &mut self,
        stimulus: Option<NeuronId>,
    ) -> Result<(), ComputeError> {
        self.submit(stimulus, false)
    }

    fn submit(&mut self, stimulus: Option<NeuronId>, write: bool) -> Result<(), ComputeError> {
        if self.failed {
            return Err(invalid("reset the failed activity stream"));
        }
        let input = match stimulus {
            None => u32::MAX,
            Some(id) => self
                .lane
                .edges()
                .row_of(id)
                .ok_or_else(|| invalid("unknown activity port"))? as u32,
        };
        self.advance(input, None, write)
    }

    fn advance(
        &mut self,
        input: u32,
        schedule: Option<(&CudaSlice<u32>, u32)>,
        write: bool,
    ) -> Result<(), ComputeError> {
        let tick = self
            .ticks
            .checked_add(1)
            .ok_or_else(|| invalid("activity stream time overflow"))?;
        let g = &self.graph;
        let stream = &self.backend.stream;
        // The scalar path ignores the schedule pointer when event == MAX.
        let (drives, event) = schedule.unwrap_or((&g.dims, u32::MAX));
        self.failed = true;
        let mut cell = stream.launch_builder(&self.backend.activity.stream_cells);
        cell.arg(&g.dims)
            .arg(&g.params)
            .arg(&g.layout.incoming.offsets)
            .arg(&g.layout.incoming.edges)
            .arg(&g.layout.sources)
            .arg(&g.amplitudes)
            .arg(&g.ports)
            .arg(&self.trace)
            .arg(&self.current)
            .arg(&mut self.previous)
            .arg(&mut self.held)
            .arg(&mut self.released)
            .arg(&mut self.peak_and_slow)
            .arg(&mut self.armed)
            .arg(&mut self.observed)
            .arg(&input)
            .arg(drives)
            .arg(&g.cell_flags)
            .arg(&event);
        // SAFETY: Each row reads only its sample and writes its own output,
        // detector and unique port. The scalar path has one sample and one
        // observation. The batch path validates all drives and offsets via
        // Shape and uploads the complete schedule before the first tick.
        let edges = self.trace.len() as u32;
        unsafe { cell.launch(self.backend.activity.rows(self.current.len() as u32, edges)) }
            .map_err(|e| failure("activity stream cells", e))?;
        if write {
            let mut write = stream.launch_builder(&self.backend.activity.stream_writes);
            write
                .arg(&g.dims)
                .arg(&g.params)
                .arg(&g.layout.sources)
                .arg(&g.layout.targets)
                .arg(&g.layout.signs)
                .arg(&self.previous)
                .arg(&self.released)
                .arg(&mut self.trace);
            // SAFETY: All source and target indices come from the validated
            // edge table. Each thread owns one trace and reads completed cells.
            unsafe { write.launch(LaunchConfig::for_num_elems(edges)) }
                .map_err(|e| failure("activity stream writes", e))?;
        }
        std::mem::swap(&mut self.previous, &mut self.current);
        self.ticks = tick;
        self.failed = false;
        Ok(())
    }
}
