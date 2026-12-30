//! Resident CUDA recording and differentiation of independent activity trajectories.
//! The existing sparse iterative lane supplies identities, coefficients, channel
//! polarities and weights. The lane itself is never reset or advanced here.
use super::{ComputeError, CudaCompute, CudaFunction, CudaSlice, failure};
use crate::{
    core::{NeuronId, continuous::Activation},
    learning::ActivityReleaseConfig,
    runtime::iterative::{IterativeExecution, SynapticWriteGate, WriteDamping},
};
use cudarc::driver::{CudaModule, LaunchConfig};
use std::sync::Arc;

mod device;
mod indices;
mod stream;
pub use indices::CudaActivityIndexStats;
use indices::{IndexCache, Layout};
pub use stream::{CudaActivityPoint, CudaActivityStream, CudaActivityStreamConfig};

#[derive(Clone)]
pub(super) struct Kernels {
    row_threads: Option<u32>,
    row_lanes: Option<u32>,
    interleave: bool,
    indices: Option<Arc<std::sync::Mutex<IndexCache>>>,
    stream_cells: CudaFunction,
    stream_transfer: CudaFunction,
    stream_writes: CudaFunction,
    cells: CudaFunction,
    writes: CudaFunction,
    oja: CudaFunction,
    seeds: CudaFunction,
    reverse_write: CudaFunction,
    reverse_cell: CudaFunction,
    reverse_source: CudaFunction,
    weight_sums: CudaFunction,
}

impl CudaCompute {
    /// Store the independent states of 8, 16, 32 or 64 recordings side by side.
    /// Cooperative row products are accumulated in their original order.
    /// Other batch sizes, explicit row launch overrides and streaming keep
    /// their original implementation. This only changes tape execution.
    pub fn with_activity_interleaved_edges(mut self) -> Self {
        self.activity.interleave = true;
        self
    }

    /// Override the CUDA block size of single-writer activity row kernels.
    /// Clones may use different layouts on the same stream. Edge kernels and
    /// the order of every row's accumulation are independent of this choice.
    /// Setting either override disables automatic sizing. The other setting
    /// keeps its original explicit-mode default of 1024 threads or one lane.
    pub fn with_activity_block_threads(mut self, threads: u32) -> Result<Self, ComputeError> {
        if !(32..=1024).contains(&threads) || !threads.is_power_of_two() {
            return Err(invalid(
                "expected a power of two from 32 to 1024 CUDA threads per block",
            ));
        }
        self.activity.row_threads = Some(threads);
        Ok(self)
    }

    /// Parallelize incident-edge products within a CUDA warp. The group
    /// accumulates them in original CSR order, even for incomplete groups.
    /// Use one lane to compute all products on the owning thread.
    pub fn with_activity_row_lanes(mut self, lanes: u32) -> Result<Self, ComputeError> {
        if lanes > 32 || !lanes.is_power_of_two() {
            return Err(invalid(
                "expected a power of two from 1 to 32 CUDA lanes per row",
            ));
        }
        self.activity.row_lanes = Some(lanes);
        Ok(self)
    }
}

// The row count includes all independent samples. Keep the scalar
// baseline outside the range covered by the launch study. An explicit
// single override keeps its previous meaning even on a measured shape.
fn row_launch(count: u32, edges: u32, threads: Option<u32>, lanes: Option<u32>) -> LaunchConfig {
    let (threads, lanes) = match (threads, lanes) {
        (None, None)
            if (512..=40_000).contains(&count) && (16 * count..=64 * count).contains(&edges) =>
        {
            (
                128,
                if count <= 2048 || edges >= 32 * count {
                    16
                } else {
                    8
                },
            )
        }
        _ => (threads.unwrap_or(1024), lanes.unwrap_or(1)),
    };
    // A whole group can exit on a padded row without removing any
    // participating lanes from a neighboring warp-local gather.
    let rows = threads / lanes;
    LaunchConfig {
        block_dim: (lanes, rows, 1),
        grid_dim: (count.div_ceil(rows), 1, 1),
        shared_mem_bytes: 0,
    }
}

impl Kernels {
    fn rows(&self, count: u32, edges: u32) -> LaunchConfig {
        row_launch(count, edges, self.row_threads, self.row_lanes)
    }

    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, ComputeError> {
        let kernel = |name| {
            module
                .load_function(name)
                .map_err(|e| failure("activity kernel load", e))
        };
        Ok(Self {
            row_threads: None,
            row_lanes: None,
            interleave: false,
            indices: None,
            stream_cells: kernel("nerva_activity_stream_cells")?,
            stream_transfer: kernel("nerva_activity_stream_transfer")?,
            stream_writes: kernel("nerva_activity_stream_writes")?,
            cells: kernel("nerva_activity_cells")?,
            writes: kernel("nerva_activity_writes")?,
            oja: kernel("nerva_activity_oja")?,
            seeds: kernel("nerva_activity_seeds")?,
            reverse_write: kernel("nerva_activity_reverse_write")?,
            reverse_cell: kernel("nerva_activity_reverse_cell")?,
            reverse_source: kernel("nerva_activity_reverse_source")?,
            weight_sums: kernel("nerva_activity_weight_sums")?,
        })
    }
}

/// Equal-length independent trajectories, flattened in sample-major order.
/// A drive is held constant for one period. None lets the recurrent network
/// evolve in the absence of an external stimulus. Each sample starts from rest.
/// The observer reads raw cell activities at the end of each period.
#[derive(Clone, Copy, Debug)]
pub struct CudaActivityInput<'a> {
    pub periods: usize,
    pub ticks_per_period: usize,
    pub drives: &'a [Option<NeuronId>],
    pub amplitude: f32,
    pub observe: &'a [NeuronId],
    pub release: ActivityReleaseConfig,
    pub gate: SynapticWriteGate,
    pub write_scale: f32,
}

/// Derivative of the sum of injected observation objectives, without
/// averaging, clipping or optimizer updates. The vectors follow the lane's
/// stable edge and cell order. Each cell has its own bias and memory entry.
#[derive(Debug)]
pub struct CudaActivityGradient {
    pub weights: Vec<f32>,
    pub biases: Vec<f32>,
    pub memories: Vec<f32>,
    /// Sum over samples, ticks and cells, in recurrent / input / bias order.
    /// Zero for a graph without a cell update gate.
    pub update_gate: [f32; 3],
    /// Sum over samples, ticks and cells, in retention / input gain /
    /// coupling order. Zero for a graph without the second state.
    pub slow: [f32; 3],
}

fn invalid(reason: &'static str) -> ComputeError {
    ComputeError::InvalidBatch { reason }
}

#[derive(Clone, Copy)]
struct Shape {
    n: usize,
    m: usize,
    batch: usize,
    tick: u32,
    stride: u32,
    dims: [u32; 7],
    signals: usize,
    samples: usize,
    traces: usize,
}

impl Shape {
    fn new(
        n: usize,
        m: usize,
        events: usize,
        period: usize,
        drives: usize,
        width: usize,
    ) -> Result<Self, ComputeError> {
        if n == 0
            || m == 0
            || events == 0
            || period == 0
            || width == 0
            || width > n
            || drives == 0
            || !drives.is_multiple_of(events)
        {
            return Err(invalid("invalid activity trajectory shape"));
        }
        let batch = drives / events;
        let overflow = || invalid("CUDA activity indexing range exceeded");
        let ticks = events.checked_mul(period).ok_or_else(overflow)?;
        // Kernels use 32-bit row/edge work-item indices, 64-bit time offsets,
        // and reserve UINT_MAX for silence and for absent source releases.
        if n.checked_mul(batch).ok_or_else(overflow)? > i32::MAX as usize - 16
            || m.checked_mul(batch).ok_or_else(overflow)? > i32::MAX as usize
            || ticks >= u32::MAX as usize
            || drives > u32::MAX as usize
        {
            return Err(overflow());
        }
        let tick = ticks as u32;
        let stride = tick.isqrt();
        let size = |a: usize, b: usize| {
            a.checked_mul(b)
                .filter(|&v| v <= isize::MAX as usize / 4)
                .ok_or_else(overflow)
        };
        let signals = size(drives, width)?;
        let samples = size(batch * n, ticks + 1)?;
        let traces = size(batch * m, (tick / stride + stride) as usize)?;
        Ok(Self {
            n,
            m,
            batch,
            tick,
            stride,
            signals,
            samples,
            traces,
            dims: [
                n as u32,
                m as u32,
                batch as u32,
                period as u32,
                events as u32,
                width as u32,
                stride,
            ],
        })
    }
}

/// A forward recording and its sparse graph on a single device. The host
/// only receives the observed cells until gradients or diagnostics are requested.
pub struct CudaActivityTape<'a> {
    backend: &'a CudaCompute,
    shape: Shape,
    graph: DeviceGraph,
    states: CudaSlice<f32>,
    origins: CudaSlice<u32>,
    // The gate and slow state need the current before intrinsic bias.
    // Disabled buffers hold one dummy element, never read by the kernels.
    currents: CudaSlice<f32>,
    slow: CudaSlice<f32>,
    traces: CudaSlice<f32>,
    observed: Vec<f32>,
}

// Keep in sync with the parameter layout and flags in activity.cu.
const GATED: u32 = 1;
const SLOW: u32 = 2;

struct DeviceGraph {
    cell_flags: u32,
    dims: CudaSlice<u32>,
    params: CudaSlice<f32>,
    layout: Arc<Layout>,
    amplitudes: CudaSlice<f32>,
    ports: CudaSlice<u32>,
}

struct Index {
    offsets: CudaSlice<u32>,
    edges: CudaSlice<u32>,
}

/// Each edge occurs exactly once. Stable insertion order matches CPU reductions.
fn ordered_indices(n: usize, rows: &[u32]) -> (Vec<u32>, Vec<u32>) {
    let mut offsets = vec![0u32; n + 1];
    let mut edges = vec![0u32; rows.len()];
    for &row in rows {
        offsets[row as usize + 1] += 1;
    }
    for i in 0..n {
        offsets[i + 1] += offsets[i];
    }
    let mut cursors = offsets[..n].to_vec();
    for (edge, &row) in rows.iter().enumerate() {
        let at = &mut cursors[row as usize];
        edges[*at as usize] = edge as u32;
        *at += 1;
    }
    (offsets, edges)
}

impl<'a> CudaActivityInput<'a> {
    fn prepare(self, lane: &IterativeExecution) -> Result<(Shape, Vec<u32>), ComputeError> {
        let edges = lane.edges();
        let shape = Shape::new(
            edges.rows(),
            edges.len(),
            self.periods,
            self.ticks_per_period,
            self.drives.len(),
            self.observe.len(),
        )?;
        let row = |id| {
            edges
                .row_of(id)
                .map(|r| r as u32)
                .ok_or_else(|| invalid("unknown activity port"))
        };
        let drives = self
            .drives
            .iter()
            .map(|id| id.map_or(Ok(u32::MAX), row))
            .collect::<Result<Vec<_>, _>>()?;
        Ok((shape, drives))
    }

    fn config(self) -> CudaActivityStreamConfig<'a> {
        CudaActivityStreamConfig {
            amplitude: self.amplitude,
            observe: self.observe,
            release: self.release,
            gate: self.gate,
            write_scale: self.write_scale,
        }
    }
}

impl CudaCompute {
    /// Record a batch from rest for fixed source routing, tanh cells and local
    /// activity-triggered writes. No dense graph or learned projection.
    pub fn record_activity(
        &self,
        lane: &IterativeExecution,
        spec: CudaActivityInput<'_>,
    ) -> Result<CudaActivityTape<'_>, ComputeError> {
        let (shape, drives) = spec.prepare(lane)?;
        let upload = |e| failure("activity tape allocation", e);
        let graph = self.activity_graph(lane, shape, spec.config(), true)?;
        let currents = if graph.cell_flags == 0 {
            1
        } else {
            shape.samples
        };
        let slow = if graph.cell_flags & SLOW == 0 {
            1
        } else {
            shape.samples
        };
        let mut tape = CudaActivityTape {
            backend: self,
            shape,
            graph,
            currents: self.stream.alloc_zeros(currents).map_err(upload)?,
            slow: self.stream.alloc_zeros(slow).map_err(upload)?,
            states: self.stream.alloc_zeros(shape.samples).map_err(upload)?,
            origins: self.stream.alloc_zeros(shape.samples).map_err(upload)?,
            traces: self.stream.alloc_zeros(shape.traces).map_err(upload)?,
            observed: Vec::new(),
        };
        tape.record(&drives)?;
        Ok(tape)
    }

    /// Compute the same gate-aware local Oja sums as the CPU training tape.
    /// Each recording starts at rest. Only the edge sums return to the host.
    /// The caller can still backpropagate through the original recording.
    pub fn record_activity_with_oja(
        &self,
        lane: &IterativeExecution,
        spec: CudaActivityInput<'_>,
        rule: crate::training::LocalOja,
    ) -> Result<(CudaActivityTape<'_>, crate::training::LocalUpdates), ComputeError> {
        if spec.periods == 0 {
            return Err(invalid("invalid activity trajectory shape"));
        }
        let lengths = vec![spec.periods; spec.drives.len() / spec.periods];
        self.record_activity_with_oja_prefixes(lane, spec, rule, &lengths)
    }

    /// Keep a rectangular tape for differentiation but apply local Oja
    /// learning only to each sample's real periods. Lengths count complete
    /// periods, including meaningful silence. The caller must seed unused
    /// observations with zero and apply the same limits to other observers.
    pub fn record_activity_with_oja_prefixes(
        &self,
        lane: &IterativeExecution,
        spec: CudaActivityInput<'_>,
        rule: crate::training::LocalOja,
        periods: &[usize],
    ) -> Result<(CudaActivityTape<'_>, crate::training::LocalUpdates), ComputeError> {
        if spec.periods == 0
            || periods.len().checked_mul(spec.periods) != Some(spec.drives.len())
            || periods.iter().any(|&v| v == 0 || v > spec.periods)
        {
            return Err(invalid("expected a positive recorded prefix per sample"));
        }
        let local = crate::training::LocalUpdates::new(rule, lane)
            .map_err(|_| invalid("invalid local learning rate or edge layout"))?;
        let tape = self.record_activity(lane, spec)?;
        // Shape::new checked period * ticks and the full batch tape bounds.
        let lengths = periods.iter().map(|&v| v as u32).collect::<Vec<_>>();
        let sums = tape.oja_sums(&lengths)?;
        let steps = periods.iter().sum::<usize>() * spec.ticks_per_period;
        let local = local
            .with_recorded_sums(sums, steps)
            .map_err(|_| invalid("invalid CUDA activity learning signals"))?;
        Ok((tape, local))
    }

    fn activity_index(&self, n: usize, rows: &[u32]) -> Result<Index, ComputeError> {
        let upload = |e| failure("activity index upload", e);
        let (offsets, order) = ordered_indices(n, rows);
        Ok(Index {
            offsets: self.stream.clone_htod(&offsets).map_err(upload)?,
            edges: self.stream.clone_htod(&order).map_err(upload)?,
        })
    }

    fn activity_graph(
        &self,
        lane: &IterativeExecution,
        shape: Shape,
        spec: CudaActivityStreamConfig<'_>,
        training: bool,
    ) -> Result<DeviceGraph, ComputeError> {
        let edges = lane.edges();
        let p = lane
            .continuous_params()
            .ok_or_else(|| invalid("activity recording requires continuous cells"))?;
        let delivery = lane.config().routing.fixed_source_gate().ok_or_else(|| {
            invalid("activity recording requires a fixed source sigmoid or cutoff")
        })?;
        if p.activation != Activation::Tanh
            || !p.is_valid()
            || p.noise.is_some()
            || !lane.continuous_slow_retention_offsets().is_empty()
            || lane.config().decay_length.is_some()
            || !lane.channel_overrides().is_empty()
            || lane.transmission_dynamics().is_some()
            || lane.synaptic_read_gate().is_some()
            || edges.enabled().contains(&false)
            || edges.compact_amplitude_layout().is_some()
            || edges.channels().iter().any(|c| !c.carries_amplitude())
            || spec.gate.damping() != WriteDamping::Off
            || !spec.amplitude.is_finite()
            || !(0.0..=1.0).contains(&spec.write_scale)
        {
            return Err(invalid(
                "expected deterministic tanh cells with shared slow parameters, FP32 amplitude edges, fixed source routing and immediate gated writes",
            ));
        }
        let [retention, threshold, fraction] = spec
            .release
            .immediate_parameters()
            .ok_or_else(|| invalid("delayed activity release is unsupported"))?;
        let mut params = vec![
            spec.amplitude,
            retention,
            threshold,
            fraction,
            spec.write_scale,
        ];
        params.extend(spec.gate.coefficients());
        // p[9..12] is shared by delivery, its source derivative and Oja.
        params.extend(delivery.coefficients());
        for (base, offsets) in [
            (p.bias, lane.continuous_bias_offsets()),
            (p.memory, lane.continuous_memory_offsets()),
        ] {
            params.extend(
                edges
                    .neuron_ids()
                    .iter()
                    .map(|id| base + offsets.get(id).copied().unwrap_or_default()),
            );
        }
        if let Some(gate) = p.gate {
            params.extend([gate.recurrent, gate.input, gate.bias]);
        }
        if let Some(slow) = p.slow {
            params.extend([slow.retention, slow.input_gain, slow.coupling]);
        }
        let row = |id| {
            edges
                .row_of(id)
                .map(|r| r as u32)
                .ok_or_else(|| invalid("unknown activity port"))
        };
        let mut ports = vec![u32::MAX; shape.n];
        for (i, &id) in spec.observe.iter().enumerate() {
            let at = &mut ports[row(id)? as usize];
            if *at != u32::MAX {
                return Err(invalid("duplicate activity observation port"));
            }
            *at = i as u32;
        }
        let upload = |e| failure("activity graph upload", e);
        Ok(DeviceGraph {
            cell_flags: (u32::from(p.gate.is_some()) * GATED)
                | (u32::from(p.slow.is_some()) * SLOW),
            dims: self.stream.clone_htod(&shape.dims).map_err(upload)?,
            params: self.stream.clone_htod(&params).map_err(upload)?,
            layout: self.activity_layout(edges, training)?,
            amplitudes: self.stream.clone_htod(edges.amplitudes()).map_err(upload)?,
            ports: self.stream.clone_htod(&ports).map_err(upload)?,
        })
    }
}

#[cfg(test)]
mod row_tests {
    use super::row_launch;

    #[test]
    fn bounded_automatic_launch_keeps_fixed_overrides_and_covers_partial_rows() {
        for (n, m, expected) in [
            (526, 32_000, (16, 8, 1)),
            (4 * 526, 4 * 32_000, (16, 8, 1)),
            (1_000, 16_000, (16, 8, 1)),
            (4_000, 64_000, (8, 16, 1)),
            (4 * 1_730, 4 * 32_000, (8, 16, 1)),
            (40_000, 640_000, (8, 16, 1)),
            (511, 16_000, (1, 1024, 1)),
            (40_001, 640_016, (1, 1024, 1)),
            (1_000, 15_999, (1, 1024, 1)),
            (1_000, 64_001, (1, 1024, 1)),
            (1_000_000, 16_000_000, (1, 1024, 1)),
            (i32::MAX as u32 - 16, i32::MAX as u32, (1, 1024, 1)),
        ] {
            let config = row_launch(n, m, None, None);
            assert_eq!(config.block_dim, expected);
            assert_eq!(config.grid_dim.0, n.div_ceil(expected.1));
            assert_eq!(row_launch(n, m, Some(128), None).block_dim, (1, 128, 1));
            assert_eq!(row_launch(n, m, None, Some(4)).block_dim, (4, 256, 1));
            assert_eq!(row_launch(n, m, Some(64), Some(4)).block_dim, (4, 16, 1));
        }
    }
}
