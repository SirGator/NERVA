//! Resident CUDA recording and differentiation of independent activity trajectories.
//! The existing sparse iterative lane supplies identities, coefficients, channel
//! polarities and weights. The lane itself is never reset or advanced here.
use super::{ComputeError, CudaCompute, CudaFunction, CudaSlice, failure};
use crate::{
    core::{NeuronId, continuous::Activation},
    learning::ActivityReleaseConfig,
    runtime::iterative::{IterativeExecution, RoutingConfig, SynapticWriteGate, WriteDamping},
};
use cudarc::driver::CudaModule;
use std::sync::Arc;

mod device;

#[derive(Clone)]
pub(super) struct Kernels {
    cells: CudaFunction,
    writes: CudaFunction,
    seeds: CudaFunction,
    reverse_write: CudaFunction,
    reverse_cell: CudaFunction,
    reverse_source: CudaFunction,
}

impl Kernels {
    pub(super) fn load(module: &Arc<CudaModule>) -> Result<Self, ComputeError> {
        let kernel = |name| {
            module
                .load_function(name)
                .map_err(|e| failure("activity kernel load", e))
        };
        Ok(Self {
            cells: kernel("nerva_activity_cells")?,
            writes: kernel("nerva_activity_writes")?,
            seeds: kernel("nerva_activity_seeds")?,
            reverse_write: kernel("nerva_activity_reverse_write")?,
            reverse_cell: kernel("nerva_activity_reverse_cell")?,
            reverse_source: kernel("nerva_activity_reverse_source")?,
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
    fn new(n: usize, m: usize, spec: CudaActivityInput<'_>) -> Result<Self, ComputeError> {
        let events = spec.periods;
        let width = spec.observe.len();
        if n == 0
            || m == 0
            || events == 0
            || spec.ticks_per_period == 0
            || width == 0
            || width > n
            || spec.drives.is_empty()
            || !spec.drives.len().is_multiple_of(events)
        {
            return Err(invalid("invalid activity trajectory shape"));
        }
        let batch = spec.drives.len() / events;
        let overflow = || invalid("CUDA activity indexing range exceeded");
        let ticks = events
            .checked_mul(spec.ticks_per_period)
            .ok_or_else(overflow)?;
        // Kernels use 32-bit row/edge work-item indices, 64-bit time offsets,
        // and reserve UINT_MAX for silence and for absent source releases.
        if n.checked_mul(batch).ok_or_else(overflow)? > i32::MAX as usize - 16
            || m.checked_mul(batch).ok_or_else(overflow)? > i32::MAX as usize
            || ticks >= u32::MAX as usize
            || spec.drives.len() > u32::MAX as usize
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
        let signals = size(spec.drives.len(), width)?;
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
                spec.ticks_per_period as u32,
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
    dims: CudaSlice<u32>,
    params: CudaSlice<f32>,
    sources: CudaSlice<u32>,
    targets: CudaSlice<u32>,
    amplitudes: CudaSlice<f32>,
    signs: CudaSlice<f32>,
    incoming: Index,
    outgoing: Index,
    ports: CudaSlice<u32>,
    states: CudaSlice<f32>,
    origins: CudaSlice<u32>,
    traces: CudaSlice<f32>,
    observed: Vec<f32>,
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

impl CudaCompute {
    /// Record a batch from rest for soft routing, tanh cells and local
    /// activity-triggered writes. No dense graph or learned projection.
    pub fn record_activity(
        &self,
        lane: &IterativeExecution,
        spec: CudaActivityInput<'_>,
    ) -> Result<CudaActivityTape<'_>, ComputeError> {
        let edges = lane.edges();
        let shape = Shape::new(edges.rows(), edges.len(), spec)?;
        let p = lane
            .continuous_params()
            .ok_or_else(|| invalid("activity recording requires continuous cells"))?;
        if p.activation != Activation::Tanh
            || p.gate.is_some()
            || p.noise.is_some()
            || p.slow.is_some()
            || lane.config().routing != RoutingConfig::soft(0.0, 0.5)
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
                "expected plain tanh cells, FP32 amplitude edges, soft routing and immediate gated writes",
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
        let row = |id| {
            edges
                .row_of(id)
                .map(|r| r as u32)
                .ok_or_else(|| invalid("unknown activity port"))
        };
        let drives = spec
            .drives
            .iter()
            .map(|id| id.map_or(Ok(u32::MAX), row))
            .collect::<Result<Vec<_>, _>>()?;
        let mut ports = vec![u32::MAX; shape.n];
        for (i, &id) in spec.observe.iter().enumerate() {
            let at = &mut ports[row(id)? as usize];
            if *at != u32::MAX {
                return Err(invalid("duplicate activity observation port"));
            }
            *at = i as u32;
        }
        let upload = |e| failure("activity graph upload", e);
        let index = |rows| {
            let (offsets, order) = ordered_indices(shape.n, rows);
            Ok::<_, ComputeError>(Index {
                offsets: self.stream.clone_htod(&offsets).map_err(upload)?,
                edges: self.stream.clone_htod(&order).map_err(upload)?,
            })
        };
        let mut tape = CudaActivityTape {
            backend: self,
            shape,
            dims: self.stream.clone_htod(&shape.dims).map_err(upload)?,
            params: self.stream.clone_htod(&params).map_err(upload)?,
            sources: self.stream.clone_htod(edges.sources()).map_err(upload)?,
            targets: self.stream.clone_htod(edges.targets()).map_err(upload)?,
            amplitudes: self.stream.clone_htod(edges.amplitudes()).map_err(upload)?,
            signs: self
                .stream
                .clone_htod(edges.weight_sensitivities())
                .map_err(upload)?,
            incoming: index(edges.targets())?,
            outgoing: index(edges.sources())?,
            ports: self.stream.clone_htod(&ports).map_err(upload)?,
            states: self.stream.alloc_zeros(shape.samples).map_err(upload)?,
            origins: self.stream.alloc_zeros(shape.samples).map_err(upload)?,
            traces: self.stream.alloc_zeros(shape.traces).map_err(upload)?,
            observed: Vec::new(),
        };
        tape.record(&drives)?;
        Ok(tape)
    }
}
