//! Bounded transport of overlapping pulses from indexed receptors.
use super::NeuronDrive;
use std::{error::Error, fmt, mem::size_of_val};

/// Rejected pulse kernel or newly arriving stimulus.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SparseNeuronPulseError {
    InvalidKernel,
    Overflow,
}

impl fmt::Display for SparseNeuronPulseError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(match self {
            Self::InvalidKernel => "expected a finite nonnegative impulse response",
            Self::Overflow => "event would overflow the pending drive",
        })
    }
}

impl Error for SparseNeuronPulseError {}

/// Causal finite impulse response with at most one new stimulus per tick.
/// Only currently active targets occupy storage, bounded by the kernel length.
/// The caller controls the clock and owns the neural state.
pub struct SparseNeuronPulse {
    kernel: Vec<f32>,
    history: Vec<Option<NeuronDrive>>,
    row: Vec<NeuronDrive>,
    slot: usize,
}

// The delivered row is scratch. Retain the reserved bound even when
// the most recent pulse happened to touch fewer targets.
impl Clone for SparseNeuronPulse {
    fn clone(&self) -> Self {
        Self {
            kernel: self.kernel.clone(),
            history: self.history.clone(),
            row: Vec::with_capacity(self.kernel.len()),
            slot: self.slot,
        }
    }

    fn clone_from(&mut self, source: &Self) {
        self.kernel.clone_from(&source.kernel);
        self.history.clone_from(&source.history);
        self.row.clear();
        self.row.reserve(self.kernel.len());
        self.slot = source.slot;
    }
}

impl SparseNeuronPulse {
    /// Create an empty pulse line with finite, nonnegative coefficients.
    pub fn new(kernel: &[f32]) -> Result<Self, SparseNeuronPulseError> {
        if kernel.is_empty() || kernel.iter().any(|gain| !gain.is_finite() || *gain < 0.0) {
            return Err(SparseNeuronPulseError::InvalidKernel);
        }
        Ok(Self {
            kernel: kernel.to_vec(),
            history: vec![None; kernel.len()],
            row: Vec::with_capacity(kernel.len()),
            slot: 0,
        })
    }

    /// Discard pending stimuli between independent trajectories, keeping
    /// the impulse response and all reserved storage.
    pub fn reset(&mut self) {
        self.history.fill(None);
        self.row.clear();
        self.slot = 0;
    }

    /// Deliver the next sparse input row. Overlapping pulses to the same neuron
    /// are added oldest first. A rejected input or delivery leaves pending pulses
    /// and the pulse clock unchanged.
    pub fn try_tick<E: From<SparseNeuronPulseError>>(
        &mut self,
        input: Option<NeuronDrive>,
        deliver: impl FnOnce(&[NeuronDrive]) -> Result<(), E>,
    ) -> Result<(), E> {
        let len = self.kernel.len();
        let slot = self.slot;
        let at = |age| (slot + len - age) % len;
        // Check the entire remaining pulse before delivering the first sample.
        if let Some((id, amplitude)) = input {
            for (lag, &gain) in self.kernel.iter().enumerate() {
                let mut sum = 0.0;
                for age in (1..len - lag).rev() {
                    if let Some((source, prior)) = self.history[at(age)]
                        && source == id
                    {
                        sum += self.kernel[lag + age] * prior;
                    }
                }
                if !(sum + gain * amplitude).is_finite() {
                    return Err(SparseNeuronPulseError::Overflow.into());
                }
            }
        }
        let previous = std::mem::replace(&mut self.history[slot], input);
        self.row.clear();
        for age in (0..len).rev() {
            if let Some((id, amplitude)) = self.history[at(age)] {
                let value = self.kernel[age] * amplitude;
                if value != 0.0 {
                    if let Some(existing) = self.row.iter_mut().find(|entry| entry.0 == id) {
                        existing.1 += value;
                    } else {
                        self.row.push((id, value));
                    }
                }
            }
        }
        if let Err(error) = deliver(&self.row) {
            self.history[slot] = previous;
            return Err(error);
        }
        self.slot = (slot + 1) % len;
        Ok(())
    }

    /// Pulse buffer payload excluding vector headers.
    pub fn buffer_bytes(&self) -> usize {
        size_of_val(self.kernel.as_slice())
            + size_of_val(self.history.as_slice())
            + self.row.capacity() * std::mem::size_of::<NeuronDrive>()
    }
}
