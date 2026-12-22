use std::sync::Arc;

use cudarc::{
    cublas::{
        CudaBlas, Gemm, GemmConfig,
        sys::{self, cublasOperation_t::CUBLAS_OP_N, cublasOperation_t::CUBLAS_OP_T},
    },
    driver::{CudaContext, CudaStream},
};

use super::{ComputeError, failure};

/// Batched FP32 linear projections backed by cuBLAS.
/// Inputs, weights, and gradients use row-major host storage.
pub struct CudaLinear {
    blas: CudaBlas,
    stream: Arc<CudaStream>,
}

impl CudaLinear {
    pub fn new(ordinal: usize) -> Result<Self, ComputeError> {
        // SAFETY: this probes CUDA library names without any caller-provided pointers.
        if !unsafe { cudarc::driver::sys::is_culib_present() && sys::is_culib_present() } {
            return Err(failure(
                "linear initialization",
                "NVIDIA driver and cuBLAS are required",
            ));
        }
        let context =
            CudaContext::new(ordinal).map_err(|error| failure("linear context", error))?;
        let stream = context
            .new_stream()
            .map_err(|error| failure("linear stream", error))?;
        let blas = CudaBlas::new(Arc::clone(&stream))
            .map_err(|error| failure("linear cuBLAS handle", error))?;
        Ok(Self { blas, stream })
    }

    /// Computes `input × weightsᵀ`. Each weight row defines one output feature.
    pub fn forward(
        &self,
        input: &[f32],
        weights: &[f32],
        width: usize,
    ) -> Result<Vec<f32>, ComputeError> {
        let shape = Shape::new(input, weights, width)?;
        let upload = |error| failure("linear upload", error);
        let input = self.stream.clone_htod(input).map_err(upload)?;
        let weights = self.stream.clone_htod(weights).map_err(upload)?;
        let mut output = self
            .stream
            .alloc_zeros(shape.output_len)
            .map_err(|error| failure("linear allocation", error))?;
        // SAFETY: row-major X and W are viewed as column-major Xᵀ and Wᵀ.
        // The output allocation is exactly columns × rows in column-major order.
        unsafe {
            self.blas.gemm(
                GemmConfig {
                    transa: CUBLAS_OP_T,
                    transb: CUBLAS_OP_N,
                    m: shape.columns,
                    n: shape.rows,
                    k: shape.width,
                    alpha: 1.0,
                    lda: shape.width,
                    ldb: shape.width,
                    beta: 0.0,
                    ldc: shape.columns,
                },
                &weights,
                &input,
                &mut output,
            )
        }
        .map_err(|error| failure("linear projection", error))?;
        self.stream
            .clone_dtoh(&output)
            .map_err(|error| failure("linear download", error))
    }

    /// Returns input gradients and adds the batch's weight gradients into `gradient`.
    pub fn backward(
        &self,
        input: &[f32],
        weights: &[f32],
        width: usize,
        seed: &[f32],
        gradient: &mut [f32],
    ) -> Result<Vec<f32>, ComputeError> {
        let shape = Shape::new(input, weights, width)?;
        if seed.len() != shape.output_len || gradient.len() != weights.len() {
            return Err(ComputeError::InvalidBatch {
                reason: "invalid CUDA linear gradient lengths",
            });
        }
        let upload = |error| failure("linear gradient upload", error);
        let allocate = |error| failure("linear gradient allocation", error);
        let download = |error| failure("linear gradient download", error);
        let mut input_seed = self.stream.alloc_zeros(input.len()).map_err(allocate)?;
        let mut weight_seed = self.stream.alloc_zeros(weights.len()).map_err(allocate)?;
        let input = self.stream.clone_htod(input).map_err(upload)?;
        let weights = self.stream.clone_htod(weights).map_err(upload)?;
        let seed = self.stream.clone_htod(seed).map_err(upload)?;
        // SAFETY: all buffers cover their checked shapes. Column-major dXᵀ = Wᵀ dYᵀ
        // and dWᵀ = Xᵀ dY correspond to the caller's row-major input and weight gradients.
        unsafe {
            self.blas
                .gemm(
                    GemmConfig {
                        transa: CUBLAS_OP_N,
                        transb: CUBLAS_OP_N,
                        m: shape.width,
                        n: shape.rows,
                        k: shape.columns,
                        alpha: 1.0,
                        lda: shape.width,
                        ldb: shape.columns,
                        beta: 0.0,
                        ldc: shape.width,
                    },
                    &weights,
                    &seed,
                    &mut input_seed,
                )
                .map_err(|error| failure("linear input gradients", error))?;
            self.blas
                .gemm(
                    GemmConfig {
                        transa: CUBLAS_OP_N,
                        transb: CUBLAS_OP_T,
                        m: shape.width,
                        n: shape.columns,
                        k: shape.rows,
                        alpha: 1.0,
                        lda: shape.width,
                        ldb: shape.columns,
                        beta: 0.0,
                        ldc: shape.width,
                    },
                    &input,
                    &seed,
                    &mut weight_seed,
                )
                .map_err(|error| failure("linear weight gradients", error))?;
        }
        let input_seed = self.stream.clone_dtoh(&input_seed).map_err(download)?;
        for (total, delta) in gradient
            .iter_mut()
            .zip(self.stream.clone_dtoh(&weight_seed).map_err(download)?)
        {
            *total += delta;
        }
        Ok(input_seed)
    }
}

struct Shape {
    width: i32,
    rows: i32,
    columns: i32,
    output_len: usize,
}

impl Shape {
    fn new(input: &[f32], weights: &[f32], width: usize) -> Result<Self, ComputeError> {
        let invalid = || ComputeError::InvalidBatch {
            reason: "invalid CUDA linear dimensions",
        };
        if width == 0
            || input.is_empty()
            || weights.is_empty()
            || !input.len().is_multiple_of(width)
            || !weights.len().is_multiple_of(width)
        {
            return Err(invalid());
        }
        let rows = input.len() / width;
        let columns = weights.len() / width;
        let output_len = rows
            .checked_mul(columns)
            .filter(|&count| count <= isize::MAX as usize / size_of::<f32>())
            .ok_or_else(invalid)?;
        Ok(Self {
            width: i32::try_from(width).map_err(|_| invalid())?,
            rows: i32::try_from(rows).map_err(|_| invalid())?,
            columns: i32::try_from(columns).map_err(|_| invalid())?,
            output_len,
        })
    }
}
