use std::{num::NonZeroUsize, sync::Arc};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{ComputeError, CudaCompute, failure};

/// Device-resident affine projection with reusable batch buffers.
pub struct CudaProjection {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    weights: CudaSlice<f32>,
    bias: CudaSlice<f32>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    width: u32,
    columns: u32,
    capacity: usize,
}

impl CudaCompute {
    /// Uploads immutable row-major weights and bias once for repeated projections.
    pub fn prepare_projection(
        &self,
        weights: &[f32],
        bias: &[f32],
        width: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Result<CudaProjection, ComputeError> {
        let width = width.get();
        let columns = bias.len();
        let capacity = capacity.get();
        let invalid = || ComputeError::InvalidBatch {
            reason: "invalid CUDA projection dimensions or values",
        };
        let elements = |rows, columns| {
            usize::checked_mul(rows, columns)
                .filter(|&count| u32::try_from(count).is_ok())
                .ok_or_else(invalid)
        };
        if columns == 0
            || elements(width, columns)? != weights.len()
            || weights.iter().chain(bias).any(|value| !value.is_finite())
        {
            return Err(invalid());
        }
        let input_len = elements(capacity, width)?;
        let output_len = elements(capacity, columns)?;

        // Consecutive CUDA lanes read adjacent vocabulary weights.
        let mut transposed = vec![0.0; weights.len()];
        for (column, row) in weights.chunks_exact(width).enumerate() {
            for (feature, &weight) in row.iter().enumerate() {
                transposed[feature * columns + column] = weight;
            }
        }
        let upload = |error| failure("projection upload", error);
        let allocate = |error| failure("projection allocation", error);
        Ok(CudaProjection {
            stream: self.stream.clone(),
            kernel: self.projection.clone(),
            weights: self.stream.clone_htod(&transposed).map_err(upload)?,
            bias: self.stream.clone_htod(bias).map_err(upload)?,
            input: self.stream.alloc_zeros(input_len).map_err(allocate)?,
            output: self.stream.alloc_zeros(output_len).map_err(allocate)?,
            width: width as u32,
            columns: columns as u32,
            capacity,
        })
    }
}

impl CudaProjection {
    /// Produces vocabulary-order scores for each input row.
    pub fn project(&mut self, input: &[f32]) -> Result<Vec<f32>, ComputeError> {
        let width = self.width as usize;
        if !input.len().is_multiple_of(width)
            || input.len() / width > self.capacity
            || input.iter().any(|value| !value.is_finite())
        {
            return Err(ComputeError::InvalidBatch {
                reason: "invalid CUDA projection input",
            });
        }
        if input.is_empty() {
            return Ok(Vec::new());
        }
        let count = (input.len() / width) as u32 * self.columns;
        self.stream
            .memcpy_htod(input, &mut self.input.slice_mut(..input.len()))
            .map_err(|error| failure("projection input upload", error))?;
        let mut launch = self.stream.launch_builder(&self.kernel);
        launch
            .arg(&self.weights)
            .arg(&self.bias)
            .arg(&self.input)
            .arg(&mut self.output)
            .arg(&self.width)
            .arg(&self.columns)
            .arg(&count);
        // SAFETY: the checked dimensions fit all retained buffers. The kernel
        // writes one element per thread, and the stream orders copy and launch.
        unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|error| failure("projection launch", error))?;
        self.stream
            .clone_dtoh(&self.output.slice(..count as usize))
            .map_err(|error| failure("projection download", error))
    }
}
