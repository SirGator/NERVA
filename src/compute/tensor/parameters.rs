//! Flat immutable parameter arrays.
//!
//! Parameters are exported once and never mutated by execution, mirroring the
//! [`DenseNeuronBatch`](crate::compute::DenseNeuronBatch) contract. The
//! refractory duration stays in its own `u64` array because it is an exact
//! microsecond count, not a real-valued quantity.

use crate::core::NeuronDynamicsParams;

use super::super::ComputeError;

/// Number of `f32` parameter fields per row.
pub const PARAM_FLOAT_FIELDS: usize = 14;

/// Index of `resting_potential`.
pub const RESTING_POTENTIAL: usize = 0;
/// Index of `reset_potential`.
pub const RESET_POTENTIAL: usize = 1;
/// Index of the configured `threshold`.
pub const CONFIGURED_THRESHOLD: usize = 2;
/// Index of `membrane_tau_us`.
pub const MEMBRANE_TAU_US: usize = 3;
/// Index of `activity_trace_tau_us`.
pub const ACTIVITY_TRACE_TAU_US: usize = 4;
/// Index of `intrinsic_drive`.
pub const INTRINSIC_DRIVE: usize = 5;
/// Index of `burst_gain`.
pub const BURST_GAIN: usize = 6;
/// Index of `burst_tau_us`.
pub const BURST_TAU_US: usize = 7;
/// Index of `adaptation_gain`.
pub const ADAPTATION_GAIN: usize = 8;
/// Index of `adaptation_tau_us`.
pub const ADAPTATION_TAU_US: usize = 9;
/// Index of `threshold_adaptation_gain`.
pub const THRESHOLD_ADAPTATION_GAIN: usize = 10;
/// Index of `threshold_adaptation_tau_us`.
pub const THRESHOLD_ADAPTATION_TAU_US: usize = 11;
/// Index of `rebound_gain`.
pub const REBOUND_GAIN: usize = 12;
/// Index of `rebound_tau_us`.
pub const REBOUND_TAU_US: usize = 13;

/// Number of float parameter fields per row, for kernel authors.
pub const fn parameter_field_count() -> usize {
    PARAM_FLOAT_FIELDS
}

/// Flat `[rows, fields]` mirror of immutable cell parameters.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ParameterTensor {
    rows: usize,
    floats: Vec<f32>,
    refractory_periods: Vec<u64>,
}

impl ParameterTensor {
    /// Mirrors a slice of parameters without changing any value.
    pub fn from_params(params: &[NeuronDynamicsParams]) -> Self {
        let mut tensor = Self {
            rows: params.len(),
            floats: Vec::with_capacity(params.len() * PARAM_FLOAT_FIELDS),
            refractory_periods: Vec::with_capacity(params.len()),
        };
        for params in params {
            tensor.floats.extend_from_slice(&[
                params.resting_potential,
                params.reset_potential,
                params.threshold,
                params.membrane_tau_us,
                params.activity_trace_tau_us,
                params.intrinsic_drive,
                params.burst_gain,
                params.burst_tau_us,
                params.adaptation_gain,
                params.adaptation_tau_us,
                params.threshold_adaptation_gain,
                params.threshold_adaptation_tau_us,
                params.rebound_gain,
                params.rebound_tau_us,
            ]);
            tensor.refractory_periods.push(params.refractory_period_us);
        }
        tensor
    }

    /// Rebuilds the parameter records, preserving order and every bit.
    pub fn to_params(&self) -> Vec<NeuronDynamicsParams> {
        (0..self.rows)
            .map(|row| self.params(row).expect("row index is inside the tensor"))
            .collect()
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Whether the tensor holds no rows.
    pub fn is_empty(&self) -> bool {
        self.rows == 0
    }

    /// All float fields in row-major order.
    pub fn floats(&self) -> &[f32] {
        &self.floats
    }

    /// Exact refractory durations in microseconds.
    pub fn refractory_periods(&self) -> &[u64] {
        &self.refractory_periods
    }

    /// One float field of one row.
    pub fn float(&self, row: usize, field: usize) -> Option<f32> {
        self.floats.get(row * PARAM_FLOAT_FIELDS + field).copied()
    }

    /// The parameters of one row.
    pub fn params(&self, row: usize) -> Option<NeuronDynamicsParams> {
        if row >= self.rows {
            return None;
        }
        let floats = &self.floats[row * PARAM_FLOAT_FIELDS..(row + 1) * PARAM_FLOAT_FIELDS];
        Some(NeuronDynamicsParams {
            resting_potential: floats[RESTING_POTENTIAL],
            reset_potential: floats[RESET_POTENTIAL],
            threshold: floats[CONFIGURED_THRESHOLD],
            membrane_tau_us: floats[MEMBRANE_TAU_US],
            refractory_period_us: self.refractory_periods[row],
            activity_trace_tau_us: floats[ACTIVITY_TRACE_TAU_US],
            intrinsic_drive: floats[INTRINSIC_DRIVE],
            burst_gain: floats[BURST_GAIN],
            burst_tau_us: floats[BURST_TAU_US],
            adaptation_gain: floats[ADAPTATION_GAIN],
            adaptation_tau_us: floats[ADAPTATION_TAU_US],
            threshold_adaptation_gain: floats[THRESHOLD_ADAPTATION_GAIN],
            threshold_adaptation_tau_us: floats[THRESHOLD_ADAPTATION_TAU_US],
            rebound_gain: floats[REBOUND_GAIN],
            rebound_tau_us: floats[REBOUND_TAU_US],
        })
    }

    /// Checks that a state tensor matches these parameter rows.
    pub fn validate_states(
        &self,
        states: &super::state::StateTensor,
    ) -> Result<(), ComputeError> {
        states.validate(&self.to_params())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{IntrinsicDynamicsConfig, NeuronConfig};

    #[test]
    fn round_trips_parameters_bit_for_bit() {
        let params = [
            NeuronDynamicsParams::from(&NeuronConfig::default()),
            NeuronDynamicsParams::from(&NeuronConfig {
                refractory_period_us: 4_000,
                intrinsic: IntrinsicDynamicsConfig {
                    burst_gain: 0.5,
                    ..IntrinsicDynamicsConfig::default()
                },
                ..NeuronConfig::default()
            }),
        ];
        let tensor = ParameterTensor::from_params(&params);

        assert_eq!(tensor.rows(), 2);
        assert_eq!(tensor.floats().len(), 2 * PARAM_FLOAT_FIELDS);
        assert_eq!(tensor.refractory_periods(), [2_000, 4_000]);
        assert_eq!(tensor.to_params(), params);
    }

    #[test]
    fn rows_outside_the_tensor_are_absent() {
        let tensor = ParameterTensor::from_params(&[NeuronDynamicsParams::from(
            &NeuronConfig::default(),
        )]);

        assert!(tensor.params(1).is_none());
        assert!(tensor.float(0, PARAM_FLOAT_FIELDS).is_none());
    }
}
