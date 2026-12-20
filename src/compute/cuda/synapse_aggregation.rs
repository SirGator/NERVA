use std::sync::{Arc, Weak};

use cudarc::driver::{CudaSlice, LaunchConfig, PushKernelArg};

use crate::{
    core::continuous::{ContinuousInput, ContinuousParams, ContinuousStep},
    runtime::iterative::EdgeTable,
};

use super::{
    ComputeError, CudaCompute, continuous_coefficients, failure, validate_continuous_offsets,
};

pub(super) struct DeviceGraph {
    owner: Weak<EdgeTable>,
    offsets: CudaSlice<u32>,
    incoming: CudaSlice<u32>,
    sources: CudaSlice<u32>,
    codes: CudaSlice<i8>,
    scales: CudaSlice<f32>,
    sensitivities: CudaSlice<f32>,
    inputs: CudaSlice<f32>,
    gates: CudaSlice<f32>,
    external_offsets: CudaSlice<u32>,
    external: CudaSlice<f32>,
    coefficients: CudaSlice<f32>,
    results: CudaSlice<f32>,
    counts: CudaSlice<u32>,
}

impl CudaCompute {
    /// Enables device aggregation for compact continuous inference graphs.
    /// Routing and recorded training steps continue to use host arithmetic.
    pub fn with_compact_synapse_aggregation(mut self) -> Self {
        self.compact_synapse_scratch = Some(Arc::default());
        self
    }

    pub(super) fn fused_compact_step(
        &self,
        edges: &Arc<EdgeTable>,
        params: ContinuousParams,
        inputs: &[ContinuousInput],
        gates: &[f32],
        external: &[(usize, f32)],
        bias_offsets: &[f32],
        memory_offsets: &[f32],
    ) -> Result<Option<(Vec<ContinuousStep>, usize)>, ComputeError> {
        let (Some(scratch), Some((codes, scales, offsets, incoming))) = (
            &self.compact_synapse_scratch,
            edges.compact_amplitude_layout(),
        ) else {
            return Ok(None);
        };
        if inputs.len() != edges.rows()
            || gates.len() != edges.len()
            || external.iter().any(|&(row, _)| row >= edges.rows())
        {
            return Err(ComputeError::InvalidBatch {
                reason: "compact CUDA step received mismatched inputs",
            });
        }
        if edges.is_empty() {
            return Ok(None);
        }
        validate_continuous_offsets(params, inputs.len(), bias_offsets, memory_offsets)?;
        let indexing = |_| ComputeError::InvalidBatch {
            reason: "compact CUDA step exceeds device indexing range",
        };
        let rows = u32::try_from(edges.rows()).map_err(indexing)?;
        if rows.checked_mul(6).is_none() {
            return Err(ComputeError::InvalidBatch {
                reason: "compact CUDA row limit exceeded",
            });
        }
        u32::try_from(external.len()).map_err(indexing)?;
        let mut scratch = scratch
            .lock()
            .map_err(|e| failure("compact synapse staging lock", e))?;
        let owner = Arc::downgrade(edges);
        if scratch
            .as_ref()
            .is_none_or(|graph| !graph.owner.ptr_eq(&owner))
        {
            let offsets: Vec<_> = offsets
                .iter()
                .copied()
                .map(u32::try_from)
                .collect::<Result<_, _>>()
                .map_err(indexing)?;
            let incoming: Vec<_> = incoming
                .iter()
                .copied()
                .map(u32::try_from)
                .collect::<Result<_, _>>()
                .map_err(indexing)?;
            // The kernel never reads an entry when all rows are empty.
            let incoming: &[u32] = if incoming.is_empty() { &[0] } else { &incoming };
            let upload = |e| failure("compact synapse graph upload", e);
            *scratch = Some(DeviceGraph {
                owner,
                offsets: self.stream.clone_htod(&offsets).map_err(upload)?,
                incoming: self.stream.clone_htod(incoming).map_err(upload)?,
                sources: self.stream.clone_htod(edges.sources()).map_err(upload)?,
                codes: self.stream.clone_htod(codes).map_err(upload)?,
                scales: self.stream.clone_htod(scales).map_err(upload)?,
                sensitivities: self
                    .stream
                    .clone_htod(edges.weight_sensitivities())
                    .map_err(upload)?,
                inputs: self
                    .stream
                    .alloc_zeros::<f32>(edges.rows() * 6)
                    .map_err(upload)?,
                gates: self
                    .stream
                    .alloc_zeros::<f32>(edges.len())
                    .map_err(upload)?,
                external_offsets: self
                    .stream
                    .alloc_zeros::<u32>(edges.rows() + 1)
                    .map_err(upload)?,
                external: self
                    .stream
                    .alloc_zeros::<f32>(external.len().max(1))
                    .map_err(upload)?,
                coefficients: self.stream.alloc_zeros::<f32>(9).map_err(upload)?,
                results: self
                    .stream
                    .alloc_zeros::<f32>(edges.rows() * 5)
                    .map_err(upload)?,
                counts: self
                    .stream
                    .alloc_zeros::<u32>(edges.rows())
                    .map_err(upload)?,
            });
        }
        let graph = scratch.as_mut().expect("compact graph initialized");
        let upload = |e| failure("compact inference input upload", e);
        let mut host_inputs =
            Vec::with_capacity(inputs.len() * 4 + bias_offsets.len() + memory_offsets.len());
        host_inputs.extend(
            inputs
                .iter()
                .flat_map(|row| [row.previous, row.previous_slow, 0.0, row.noise_sample]),
        );
        host_inputs.extend_from_slice(bias_offsets);
        host_inputs.extend_from_slice(memory_offsets);
        let mut external_rows = external.to_vec();
        external_rows.sort_by_key(|&(row, _)| row);
        let mut external_offsets = vec![0_u32; inputs.len() + 1];
        for &(row, _) in &external_rows {
            external_offsets[row + 1] += 1;
        }
        for row in 0..inputs.len() {
            external_offsets[row + 1] += external_offsets[row];
        }
        let external: Vec<_> = external_rows
            .into_iter()
            .map(|(_, amplitude)| amplitude)
            .collect();
        if graph.external.len() < external.len() {
            graph.external = self.stream.alloc_zeros(external.len()).map_err(upload)?;
        }
        if !external.is_empty() {
            self.stream
                .memcpy_htod(&external, &mut graph.external)
                .map_err(upload)?;
        }
        let (coefficients, activation, options) =
            continuous_coefficients(params, !bias_offsets.is_empty(), !memory_offsets.is_empty());
        self.stream
            .memcpy_htod(&host_inputs, &mut graph.inputs)
            .map_err(upload)?;
        self.stream
            .memcpy_htod(gates, &mut graph.gates)
            .map_err(upload)?;
        self.stream
            .memcpy_htod(&external_offsets, &mut graph.external_offsets)
            .map_err(upload)?;
        self.stream
            .memcpy_htod(&coefficients, &mut graph.coefficients)
            .map_err(upload)?;
        let mut launch = self.stream.launch_builder(&self.compact_synapse_kernel);
        launch
            .arg(&graph.offsets)
            .arg(&graph.incoming)
            .arg(&graph.sources)
            .arg(&graph.codes)
            .arg(&graph.scales)
            .arg(&graph.sensitivities)
            .arg(&graph.inputs)
            .arg(&graph.gates)
            .arg(&graph.external_offsets)
            .arg(&graph.external)
            .arg(&graph.coefficients)
            .arg(&mut graph.results)
            .arg(&mut graph.counts)
            .arg(&rows)
            .arg(&activation)
            .arg(&options);
        // SAFETY: immutable synaptic indices are validated by the EdgeTable.
        // External indices are checked above. Each thread owns its result row.
        unsafe { launch.launch(LaunchConfig::for_num_elems(rows)) }
            .map_err(|e| failure("compact continuous launch", e))?;
        let download = |e| failure("compact continuous result download", e);
        let results = self.stream.clone_dtoh(&graph.results).map_err(download)?;
        let counts = self.stream.clone_dtoh(&graph.counts).map_err(download)?;
        self.stream.synchronize().map_err(download)?;
        let transitions = inputs
            .iter()
            .zip(results.chunks_exact(5))
            .enumerate()
            .map(|(index, (&row, result))| {
                ContinuousStep::from_device(
                    ContinuousInput {
                        input: result[4],
                        ..row
                    },
                    [result[0], result[1], result[2], result[3]],
                    ContinuousParams {
                        memory: params.memory
                            + memory_offsets.get(index).copied().unwrap_or_default(),
                        ..params
                    },
                )
            })
            .collect();
        Ok(Some((
            transitions,
            counts.into_iter().map(|value| value as usize).sum(),
        )))
    }
}
