//! Flat struct-of-arrays mirror of the numerical cell state.
//!
//! The layout is a pure transport form: [`StateTensor::from_states`] and
//! [`StateTensor::to_states`] round-trip every field of
//! [`NeuronDynamicsState`] bit-for-bit, so a device buffer and the authoritative
//! record cannot drift apart. Integer fields keep their own arrays; narrowing
//! them into `f32` would silently lose exact microsecond timestamps.

use crate::core::NeuronDynamicsState;
use crate::primitives::SimTime;

use super::super::ComputeError;

/// Number of `f32` fields per row.
pub const FLOAT_FIELDS: usize = 12;
/// Number of exact-microsecond timestamp fields per row.
pub const TIME_FIELDS: usize = 3;
/// Number of `u64` counter fields per row.
pub const COUNTER_FIELDS: usize = 2;

/// Index of `membrane_potential` inside the float array.
pub const MEMBRANE_POTENTIAL: usize = 0;
/// Index of `activity_trace` inside the float array.
pub const ACTIVITY_TRACE: usize = 1;
/// Index of `input_trace` inside the float array.
pub const INPUT_TRACE: usize = 2;
/// Index of the mutable base `threshold` inside the float array.
pub const THRESHOLD: usize = 3;
/// Index of `threshold_modulation` inside the float array.
pub const THRESHOLD_MODULATION: usize = 4;
/// Index of `current_modulation` inside the float array.
pub const CURRENT_MODULATION: usize = 5;
/// Index of `burst_drive` inside the float array.
pub const BURST_DRIVE: usize = 6;
/// Index of `adaptation_drive` inside the float array.
pub const ADAPTATION_DRIVE: usize = 7;
/// Index of `rebound_drive` inside the float array.
pub const REBOUND_DRIVE: usize = 8;
/// Index of `threshold_adaptation` inside the float array.
pub const THRESHOLD_ADAPTATION: usize = 9;
/// Index of `intrinsic_current` inside the float array.
pub const INTRINSIC_CURRENT: usize = 10;
/// Index of `structural_drive` inside the float array.
pub const STRUCTURAL_DRIVE: usize = 11;

/// Index of `last_update` inside the timestamp array.
pub const LAST_UPDATE: usize = 0;
/// Index of `refractory_until` inside the timestamp array.
pub const REFRACTORY_UNTIL: usize = 1;
/// Index of `last_homeostasis_update` inside the timestamp array.
pub const LAST_HOMEOSTASIS_UPDATE: usize = 2;

/// Index of `last_spike_time` inside the counter array.
pub const LAST_SPIKE_TIME: usize = 0;
/// Index of `spike_count` inside the counter array.
pub const SPIKE_COUNT: usize = 1;

/// Number of float fields per row, for kernel authors.
pub const fn float_field_count() -> usize {
    FLOAT_FIELDS
}

/// Number of timestamp fields per row, for kernel authors.
pub const fn time_field_count() -> usize {
    TIME_FIELDS
}

/// Flat `[rows, fields]` mirror of one or more numerical cell states.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct StateTensor {
    rows: usize,
    floats: Vec<f32>,
    times: Vec<u64>,
    counters: Vec<u64>,
    spike_valid: Vec<u32>,
}

impl StateTensor {
    /// Mirrors a slice of records without changing any value.
    pub fn from_states(states: &[NeuronDynamicsState]) -> Self {
        let mut tensor = Self {
            rows: 0,
            floats: Vec::with_capacity(states.len() * FLOAT_FIELDS),
            times: Vec::with_capacity(states.len() * TIME_FIELDS),
            counters: Vec::with_capacity(states.len() * COUNTER_FIELDS),
            spike_valid: Vec::with_capacity(states.len()),
        };
        for state in states {
            tensor.push(state);
        }
        tensor
    }

    /// Rebuilds the records, preserving order and every bit.
    pub fn to_states(&self) -> Vec<NeuronDynamicsState> {
        (0..self.rows)
            .map(|row| self.state(row).expect("row index is inside the tensor"))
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

    /// Mutable float fields in row-major order.
    pub fn floats_mut(&mut self) -> &mut [f32] {
        &mut self.floats
    }

    /// All timestamp fields in row-major order.
    pub fn times(&self) -> &[u64] {
        &self.times
    }

    /// Mutable timestamp fields in row-major order.
    pub fn times_mut(&mut self) -> &mut [u64] {
        &mut self.times
    }

    /// All counter fields in row-major order.
    pub fn counters(&self) -> &[u64] {
        &self.counters
    }

    /// Mutable counter fields in row-major order.
    pub fn counters_mut(&mut self) -> &mut [u64] {
        &mut self.counters
    }

    /// The `last_spike_valid` flag of every row.
    pub fn spike_valid(&self) -> &[u32] {
        &self.spike_valid
    }

    /// Mutable `last_spike_valid` flags.
    pub fn spike_valid_mut(&mut self) -> &mut [u32] {
        &mut self.spike_valid
    }

    /// One float field of one row.
    pub fn float(&self, row: usize, field: usize) -> Option<f32> {
        self.floats.get(row * FLOAT_FIELDS + field).copied()
    }

    /// The record of one row.
    pub fn state(&self, row: usize) -> Option<NeuronDynamicsState> {
        if row >= self.rows {
            return None;
        }
        let floats = &self.floats[row * FLOAT_FIELDS..(row + 1) * FLOAT_FIELDS];
        let times = &self.times[row * TIME_FIELDS..(row + 1) * TIME_FIELDS];
        let counters = &self.counters[row * COUNTER_FIELDS..(row + 1) * COUNTER_FIELDS];
        Some(NeuronDynamicsState {
            membrane_potential: floats[MEMBRANE_POTENTIAL],
            last_update: SimTime::from_micros(times[LAST_UPDATE]),
            refractory_until: SimTime::from_micros(times[REFRACTORY_UNTIL]),
            activity_trace: floats[ACTIVITY_TRACE],
            input_trace: floats[INPUT_TRACE],
            last_spike_time: counters[LAST_SPIKE_TIME],
            last_spike_valid: self.spike_valid[row],
            spike_count: counters[SPIKE_COUNT],
            threshold: floats[THRESHOLD],
            threshold_modulation: floats[THRESHOLD_MODULATION],
            current_modulation: floats[CURRENT_MODULATION],
            burst_drive: floats[BURST_DRIVE],
            adaptation_drive: floats[ADAPTATION_DRIVE],
            rebound_drive: floats[REBOUND_DRIVE],
            threshold_adaptation: floats[THRESHOLD_ADAPTATION],
            intrinsic_current: floats[INTRINSIC_CURRENT],
            structural_drive: floats[STRUCTURAL_DRIVE],
            last_homeostasis_update: SimTime::from_micros(times[LAST_HOMEOSTASIS_UPDATE]),
        })
    }

    /// Overwrites one row with a complete record.
    pub fn set_state(
        &mut self,
        row: usize,
        state: &NeuronDynamicsState,
    ) -> Result<(), ComputeError> {
        if row >= self.rows {
            return Err(ComputeError::InvalidBatch {
                reason: "state row is outside the tensor",
            });
        }
        let floats = row * FLOAT_FIELDS;
        self.floats[floats..floats + FLOAT_FIELDS].copy_from_slice(&[
            state.membrane_potential,
            state.activity_trace,
            state.input_trace,
            state.threshold,
            state.threshold_modulation,
            state.current_modulation,
            state.burst_drive,
            state.adaptation_drive,
            state.rebound_drive,
            state.threshold_adaptation,
            state.intrinsic_current,
            state.structural_drive,
        ]);
        let times = row * TIME_FIELDS;
        self.times[times..times + TIME_FIELDS].copy_from_slice(&[
            state.last_update.as_micros(),
            state.refractory_until.as_micros(),
            state.last_homeostasis_update.as_micros(),
        ]);
        let counters = row * COUNTER_FIELDS;
        self.counters[counters..counters + COUNTER_FIELDS]
            .copy_from_slice(&[state.last_spike_time, state.spike_count]);
        self.spike_valid[row] = state.last_spike_valid;
        Ok(())
    }

    /// Checks every rebuilt record against its parameters.
    ///
    /// This is the same validation the authoritative neuron applies before
    /// publishing a state, so a device buffer cannot smuggle an invalid record
    /// back into the graph.
    pub fn validate(
        &self,
        params: &[crate::core::NeuronDynamicsParams],
    ) -> Result<(), ComputeError> {
        if params.len() != self.rows {
            return Err(ComputeError::InvalidBatch {
                reason: "parameter count differs from state rows",
            });
        }
        for (row, params) in params.iter().enumerate() {
            self.state(row)
                .expect("row index is inside the tensor")
                .validate(params)?;
        }
        Ok(())
    }

    fn push(&mut self, state: &NeuronDynamicsState) {
        self.floats.extend_from_slice(&[
            state.membrane_potential,
            state.activity_trace,
            state.input_trace,
            state.threshold,
            state.threshold_modulation,
            state.current_modulation,
            state.burst_drive,
            state.adaptation_drive,
            state.rebound_drive,
            state.threshold_adaptation,
            state.intrinsic_current,
            state.structural_drive,
        ]);
        self.times.extend_from_slice(&[
            state.last_update.as_micros(),
            state.refractory_until.as_micros(),
            state.last_homeostasis_update.as_micros(),
        ]);
        self.counters
            .extend_from_slice(&[state.last_spike_time, state.spike_count]);
        self.spike_valid.push(state.last_spike_valid);
        self.rows += 1;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::NeuronConfig;
    use crate::core::NeuronDynamicsParams;

    fn resting_state() -> NeuronDynamicsState {
        let params = NeuronDynamicsParams::from(&NeuronConfig::default());
        let mut state = NeuronDynamicsState {
            membrane_potential: params.resting_potential,
            last_update: SimTime::from_micros(7),
            refractory_until: SimTime::from_micros(9),
            activity_trace: 0.25,
            input_trace: 0.5,
            last_spike_time: 3,
            last_spike_valid: 1,
            spike_count: 2,
            threshold: params.threshold,
            threshold_modulation: 0.0,
            current_modulation: 0.0,
            burst_drive: 0.125,
            adaptation_drive: 0.0,
            rebound_drive: 0.0,
            threshold_adaptation: 0.0,
            intrinsic_current: 0.0,
            structural_drive: 0.0,
            last_homeostasis_update: SimTime::from_micros(7),
        };
        state.last_update = SimTime::from_micros(7);
        state
    }

    #[test]
    fn round_trips_every_field_bit_for_bit() {
        let states = [resting_state(), resting_state()];
        let tensor = StateTensor::from_states(&states);

        assert_eq!(tensor.rows(), 2);
        assert_eq!(tensor.floats().len(), 2 * FLOAT_FIELDS);
        assert_eq!(tensor.to_states(), states);
    }

    #[test]
    fn single_row_overwrite_keeps_other_rows() {
        let mut tensor = StateTensor::from_states(&[resting_state(), resting_state()]);
        let mut updated = resting_state();
        updated.membrane_potential = -42.5;

        tensor.set_state(1, &updated).expect("row exists");

        assert_eq!(tensor.state(0), Some(resting_state()));
        assert_eq!(tensor.state(1), Some(updated));
    }

    #[test]
    fn rejects_rows_outside_the_tensor() {
        let mut tensor = StateTensor::from_states(&[resting_state()]);

        assert!(tensor.set_state(4, &resting_state()).is_err());
        assert!(tensor.state(1).is_none());
    }

    #[test]
    fn validation_matches_the_authoritative_record_check() {
        let params = NeuronDynamicsParams::from(&NeuronConfig::default());
        let tensor = StateTensor::from_states(&[resting_state()]);

        assert!(tensor.validate(&[params]).is_ok());

        let mut broken = resting_state();
        broken.membrane_potential = f32::NAN;
        assert!(
            StateTensor::from_states(&[broken])
                .validate(&[params])
                .is_err()
        );
    }
}
