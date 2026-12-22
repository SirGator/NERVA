use std::{num::NonZeroUsize, sync::Arc};

use cudarc::driver::{CudaFunction, CudaSlice, CudaStream, LaunchConfig, PushKernelArg};

use super::{ComputeError, CudaCompute, failure};

/// Device-resident affine projection without a backward weight buffer.
pub struct CudaInferenceProjection(CudaProjection);

impl CudaInferenceProjection {
    /// Produces vocabulary-order scores for each input row.
    pub fn project(&mut self, input: &[f32]) -> Result<Vec<f32>, ComputeError> {
        self.0.project(input)
    }
}

/// Device-resident affine projection with reusable batch buffers.
pub struct CudaProjection {
    stream: Arc<CudaStream>,
    kernel: CudaFunction,
    input_gradient_kernel: CudaFunction,
    weight_gradient_kernel: CudaFunction,
    ordered_weight_gradient_kernel: CudaFunction,
    weight_gradients: Option<WeightGradientBuffers>,
    weights: CudaSlice<f32>,
    input_gradient_weights: Option<CudaSlice<f32>>,
    bias: CudaSlice<f32>,
    input: CudaSlice<f32>,
    output: CudaSlice<f32>,
    width: u32,
    columns: u32,
    capacity: usize,
    weight_slots: usize,
}

struct WeightGradientBuffers {
    slots: CudaSlice<u32>,
    values: CudaSlice<f32>,
}

impl CudaCompute {
    /// Uploads immutable weights and bias once for repeated projections.
    /// Each direction keeps a layout with contiguous reads across CUDA lanes.
    pub fn prepare_projection(
        &self,
        weights: &[f32],
        bias: &[f32],
        width: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Result<CudaProjection, ComputeError> {
        self.prepare_projection_with_weight_slots(weights, bias, width, capacity, capacity)
    }

    /// Upload weights once and size the forward and input-gradient batch
    /// independently of the persistent weight-gradient accumulation slots.
    pub fn prepare_projection_with_weight_slots(
        &self,
        weights: &[f32],
        bias: &[f32],
        width: NonZeroUsize,
        capacity: NonZeroUsize,
        weight_slots: NonZeroUsize,
    ) -> Result<CudaProjection, ComputeError> {
        self.prepare_projection_buffers(weights, bias, width, capacity, Some(weight_slots))
    }

    /// Uploads weights only in the layout used by the forward kernel.
    pub fn prepare_inference_projection(
        &self,
        weights: &[f32],
        bias: &[f32],
        width: NonZeroUsize,
        capacity: NonZeroUsize,
    ) -> Result<CudaInferenceProjection, ComputeError> {
        self.prepare_projection_buffers(weights, bias, width, capacity, None)
            .map(CudaInferenceProjection)
    }

    fn prepare_projection_buffers(
        &self,
        weights: &[f32],
        bias: &[f32],
        width: NonZeroUsize,
        capacity: NonZeroUsize,
        weight_slots: Option<NonZeroUsize>,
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
            input_gradient_kernel: self.projection_input_gradients.clone(),
            weight_gradient_kernel: self.projection_weight_gradients.clone(),
            ordered_weight_gradient_kernel: self.projection_weight_gradients_in_order.clone(),
            weight_gradients: None,
            weights: self.stream.clone_htod(&transposed).map_err(upload)?,
            input_gradient_weights: weight_slots
                .map(|_| self.stream.clone_htod(weights).map_err(upload))
                .transpose()?,
            bias: self.stream.clone_htod(bias).map_err(upload)?,
            input: self.stream.alloc_zeros(input_len).map_err(allocate)?,
            output: self.stream.alloc_zeros(output_len).map_err(allocate)?,
            width: width as u32,
            columns: columns as u32,
            capacity,
            weight_slots: weight_slots.map_or(0, NonZeroUsize::get),
        })
    }
}

impl CudaProjection {
    /// Produces vocabulary-order scores for each input row.
    pub fn project(&mut self, input: &[f32]) -> Result<Vec<f32>, ComputeError> {
        let rows = self.validate_rows(input, self.width)?;
        if rows == 0 {
            return Ok(Vec::new());
        }
        let count = rows * self.columns;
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

    /// Applies the transpose of the projection to each output gradient row.
    pub fn input_gradients(&mut self, seed: &[f32]) -> Result<Vec<f32>, ComputeError> {
        let rows = self.validate_rows(seed, self.columns)?;
        if rows == 0 {
            return Ok(Vec::new());
        }
        self.stream
            .memcpy_htod(seed, &mut self.output.slice_mut(..seed.len()))
            .map_err(|error| failure("projection seed upload", error))?;
        self.input_gradients_from_uploaded_seed(rows)
    }

    fn input_gradients_from_uploaded_seed(&mut self, rows: u32) -> Result<Vec<f32>, ComputeError> {
        let count = rows * self.width;
        let mut launch = self.stream.launch_builder(&self.input_gradient_kernel);
        launch
            .arg(
                self.input_gradient_weights
                    .as_ref()
                    .expect("training projection"),
            )
            .arg(&self.output)
            .arg(&mut self.input)
            .arg(&self.width)
            .arg(&self.columns)
            .arg(&count);
        // SAFETY: the checked dimensions fit all retained buffers. The kernel
        // writes one element per thread, and the stream orders copy and launch.
        unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|error| failure("projection input gradient launch", error))?;
        self.stream
            .clone_dtoh(&self.input.slice(..count as usize))
            .map_err(|error| failure("projection input gradient download", error))
    }

    /// Accumulates one outer product per distinct persistent lane slot.
    /// Slots remain valid across calls with different active rows.
    pub fn accumulate_weight_gradients(
        &mut self,
        input: &[f32],
        seed: &[f32],
        slots: &[usize],
    ) -> Result<(), ComputeError> {
        let rows = self.validate_rows(input, self.width)?;
        if self.validate_rows(seed, self.columns)? != rows
            || slots.len() != rows as usize
            || slots
                .iter()
                .enumerate()
                .any(|(index, slot)| *slot >= self.weight_slots || slots[..index].contains(slot))
        {
            return Err(ComputeError::InvalidBatch {
                reason: "invalid CUDA projection gradient rows or slots",
            });
        }
        if rows == 0 {
            return Ok(());
        }
        let matrix_size = self.width * self.columns;
        self.push_weight_gradient_rows(input, seed)?;
        let buffers = self.weight_gradients.as_mut().unwrap();
        let slots: Vec<_> = slots.iter().map(|&slot| slot as u32).collect();
        let upload = |error| failure("projection weight gradient upload", error);
        self.stream
            .memcpy_htod(&slots, &mut buffers.slots.slice_mut(..slots.len()))
            .map_err(upload)?;
        let count = rows * matrix_size;
        let mut launch = self.stream.launch_builder(&self.weight_gradient_kernel);
        launch
            .arg(&self.input)
            .arg(&self.output)
            .arg(&buffers.slots)
            .arg(&mut buffers.values)
            .arg(&self.width)
            .arg(&self.columns)
            .arg(&count);
        // SAFETY: checked dimensions fit all retained buffers. Distinct slots
        // ensure unique writes and the stream orders successive accumulations.
        unsafe { launch.launch(LaunchConfig::for_num_elems(count)) }
            .map_err(|error| failure("projection weight gradient launch", error))?;
        Ok(())
    }

    /// Accumulate multiple rows into one persistent slot in their original order.
    /// Each coefficient rounds after every outer product, as in successive one-row calls.
    pub fn accumulate_weight_gradients_in_order(
        &mut self,
        input: &[f32],
        seed: &[f32],
        slot: usize,
    ) -> Result<(), ComputeError> {
        let rows = self.validate_rows(input, self.width)?;
        if self.validate_rows(seed, self.columns)? != rows || slot >= self.weight_slots {
            return Err(ComputeError::InvalidBatch {
                reason: "invalid CUDA projection gradient rows or slots",
            });
        }
        if rows == 0 {
            return Ok(());
        }
        self.push_weight_gradient_rows(input, seed)?;
        let buffers = self.weight_gradients.as_mut().unwrap();
        let matrix_size = self.width * self.columns;
        let slot = slot as u32;
        let mut launch = self
            .stream
            .launch_builder(&self.ordered_weight_gradient_kernel);
        launch
            .arg(&self.input)
            .arg(&self.output)
            .arg(&mut buffers.values)
            .arg(&self.width)
            .arg(&self.columns)
            .arg(&rows)
            .arg(&slot)
            .arg(&matrix_size);
        // SAFETY: gradient storage, the slot and the input rows were checked.
        // Each thread owns one coefficient and visits the rows in order.
        unsafe { launch.launch(LaunchConfig::for_num_elems(matrix_size)) }
            .map_err(|error| failure("ordered projection weight gradient launch", error))?;
        Ok(())
    }

    fn push_weight_gradient_rows(
        &mut self,
        input: &[f32],
        seed: &[f32],
    ) -> Result<(), ComputeError> {
        if self.weight_gradients.is_none() {
            let matrix_size = self.width * self.columns;
            let count = u32::try_from(self.weight_slots)
                .ok()
                .and_then(|slots| matrix_size.checked_mul(slots))
                .ok_or(ComputeError::InvalidBatch {
                    reason: "projection weight gradients exceed CUDA indexing range",
                })?;
            let allocate = |error| failure("projection weight gradient allocation", error);
            self.weight_gradients = Some(WeightGradientBuffers {
                slots: self
                    .stream
                    .alloc_zeros(self.weight_slots)
                    .map_err(allocate)?,
                values: self.stream.alloc_zeros(count as usize).map_err(allocate)?,
            });
        }
        let upload = |error| failure("projection weight gradient upload", error);
        self.stream
            .memcpy_htod(input, &mut self.input.slice_mut(..input.len()))
            .map_err(upload)?;
        self.stream
            .memcpy_htod(seed, &mut self.output.slice_mut(..seed.len()))
            .map_err(upload)?;
        Ok(())
    }

    /// Downloads accumulated row-major gradients in persistent slot order.
    /// Returns None until a nonempty accumulation succeeds.
    pub fn weight_gradients(&self) -> Result<Option<Vec<f32>>, ComputeError> {
        self.weight_gradients
            .as_ref()
            .map(|buffers| {
                self.stream
                    .clone_dtoh(&buffers.values)
                    .map_err(|error| failure("projection weight gradient download", error))
            })
            .transpose()
    }

    /// Accumulates weight gradients and returns input gradients for the same
    /// rows. The output-gradient rows are uploaded only once.
    pub fn backward(
        &mut self,
        input: &[f32],
        seed: &[f32],
        slots: &[usize],
    ) -> Result<Vec<f32>, ComputeError> {
        self.accumulate_weight_gradients(input, seed, slots)?;
        if slots.is_empty() {
            return Ok(Vec::new());
        }
        self.input_gradients_from_uploaded_seed(slots.len() as u32)
    }

    fn validate_rows(&self, values: &[f32], width: u32) -> Result<u32, ComputeError> {
        let width = width as usize;
        let rows = values.len() / width;
        if !values.len().is_multiple_of(width)
            || rows > self.capacity
            || values.iter().any(|value| !value.is_finite())
        {
            return Err(ComputeError::InvalidBatch {
                reason: "invalid CUDA projection input",
            });
        }
        Ok(rows as u32)
    }
}
