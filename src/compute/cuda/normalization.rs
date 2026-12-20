use cudarc::driver::{LaunchConfig, PushKernelArg};

use super::{ComputeError, CudaCompute, failure};
use crate::compute::tensor::normalization::{
    Normalization, NormalizationGradients, check_finite, validate,
};

impl CudaCompute {
    /// Evaluates affine RMSNorm or LayerNorm on CUDA.
    pub fn normalize(
        &self,
        kind: Normalization,
        input: &[f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
    ) -> Result<Vec<f32>, ComputeError> {
        Ok(self
            .normalization_pass(kind, input, scale, bias, epsilon, None)?
            .input)
    }

    /// Differentiates the same CUDA normalization for input, scale and bias.
    pub fn normalize_backward(
        &self,
        kind: Normalization,
        input: &[f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
        seed: &[f32],
    ) -> Result<NormalizationGradients, ComputeError> {
        self.normalization_pass(kind, input, scale, bias, epsilon, Some(seed))
    }

    fn normalization_pass(
        &self,
        kind: Normalization,
        input: &[f32],
        scale: &[f32],
        bias: Option<&[f32]>,
        epsilon: f32,
        seed: Option<&[f32]>,
    ) -> Result<NormalizationGradients, ComputeError> {
        let invalid = |e| failure("normalization validation", e);
        validate(input, scale, bias, epsilon).map_err(invalid)?;
        if let Some(seed) = seed {
            if seed.len() != input.len() {
                return Err(ComputeError::InvalidBatch {
                    reason: "normalization seed length mismatch",
                });
            }
            check_finite(seed).map_err(invalid)?;
        }
        if input.is_empty() {
            return Ok(NormalizationGradients {
                input: Vec::new(),
                scale: if seed.is_some() {
                    vec![0.0; scale.len()]
                } else {
                    Vec::new()
                },
                bias: if seed.is_some() {
                    bias.map(|bias| vec![0.0; bias.len()])
                } else {
                    None
                },
            });
        }
        let indexing = |_| ComputeError::InvalidBatch {
            reason: "normalization exceeds CUDA indexing range",
        };
        u32::try_from(input.len()).map_err(indexing)?;
        let rows = u32::try_from(input.len() / scale.len()).map_err(indexing)?;
        rows.checked_mul(2).ok_or(ComputeError::InvalidBatch {
            reason: "normalization stats exceed CUDA indexing range",
        })?;
        let width = u32::try_from(scale.len()).map_err(indexing)?;
        let centered = u32::from(kind == Normalization::LayerNorm);
        let has_bias = u32::from(bias.is_some());
        let backward = u32::from(seed.is_some());

        let upload = |error| failure("normalization upload", error);
        let di = self.stream.clone_htod(input).map_err(upload)?;
        let ds = self.stream.clone_htod(scale).map_err(upload)?;
        let db = self
            .stream
            .clone_htod(bias.unwrap_or(&[0.0]))
            .map_err(upload)?;
        let dy = self
            .stream
            .clone_htod(seed.unwrap_or(&[0.0]))
            .map_err(upload)?;
        let allocate = |error| failure("normalization allocation", error);
        let mut output = self
            .stream
            .alloc_zeros::<f32>(input.len())
            .map_err(allocate)?;
        let mut stats = self
            .stream
            .alloc_zeros::<f64>(if backward == 1 { rows as usize * 2 } else { 1 })
            .map_err(allocate)?;
        let mut launch = self.stream.launch_builder(&self.normalize);
        launch
            .arg(&di)
            .arg(&ds)
            .arg(&db)
            .arg(&dy)
            .arg(&mut output)
            .arg(&mut stats)
            .arg(&rows)
            .arg(&width)
            .arg(&epsilon)
            .arg(&centered)
            .arg(&has_bias)
            .arg(&backward);
        // SAFETY: Each row addresses width elements. Placeholder buffers are
        // read only when the corresponding feature flag is set.
        unsafe { launch.launch(LaunchConfig::for_num_elems(rows)) }
            .map_err(|e| failure("normalization launch", e))?;

        let download = |error| failure("normalization download", error);
        let mut scale_gradient = Vec::new();
        let mut bias_gradient = None;
        if backward == 1 {
            let mut dg = self
                .stream
                .alloc_zeros::<f32>(width as usize)
                .map_err(allocate)?;
            let mut dz = self
                .stream
                .alloc_zeros::<f32>(if has_bias == 1 { width as usize } else { 1 })
                .map_err(allocate)?;
            let mut launch = self.stream.launch_builder(&self.normalize_affine);
            launch
                .arg(&di)
                .arg(&dy)
                .arg(&stats)
                .arg(&mut dg)
                .arg(&mut dz)
                .arg(&rows)
                .arg(&width)
                .arg(&has_bias);
            // SAFETY: The first launch populated two stats per row. Each
            // thread writes its own feature; the bias buffer is optional.
            unsafe { launch.launch(LaunchConfig::for_num_elems(width)) }
                .map_err(|e| failure("normalization affine launch", e))?;
            scale_gradient = self.stream.clone_dtoh(&dg).map_err(download)?;
            if has_bias == 1 {
                bias_gradient = Some(self.stream.clone_dtoh(&dz).map_err(download)?);
            }
        }
        let input = self.stream.clone_dtoh(&output).map_err(download)?;
        self.stream
            .synchronize()
            .map_err(|e| failure("normalization synchronize", e))?;
        check_finite(&input).map_err(invalid)?;
        check_finite(&scale_gradient).map_err(invalid)?;
        if let Some(bias) = &bias_gradient {
            check_finite(bias).map_err(invalid)?;
        }
        Ok(NormalizationGradients {
            input,
            scale: scale_gradient,
            bias: bias_gradient,
        })
    }
}
