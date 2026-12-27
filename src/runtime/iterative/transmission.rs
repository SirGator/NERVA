//! Optional local transmission dynamics for continuous forward inference.

use super::{EdgeTable, IterativeError, SignalChannel};

/// Strengths in order: presynaptic inhibition, receptor gain, target
/// modulation, recurrent soft threshold. All four strengths lie in [0, 1].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransmissionDynamics {
    coefficients: [f32; 4],
    instantaneous: bool,
}

impl TransmissionDynamics {
    /// Begin with the history-dependent version of each mechanism.
    pub fn new(coefficients: [f32; 4]) -> Result<Self, IterativeError> {
        if coefficients.iter().any(|c| !(0.0..=1.0).contains(c)) {
            return Err(IterativeError::Config("invalid transmission strengths"));
        }
        Ok(Self {
            coefficients,
            instantaneous: false,
        })
    }

    /// Use each mechanism's equilibrium at the current activities, removing
    /// its own temporal memory while keeping the same strengths.
    pub fn instantaneous(mut self) -> Self {
        self.instantaneous = true;
        self
    }

    /// Returns the four strengths in feature order.
    pub fn coefficients(self) -> [f32; 4] {
        self.coefficients
    }
}

#[derive(Clone, Copy, Default)]
struct Row {
    inhibition: f32,
    modulation: f32,
    drive: f32,
}

#[derive(Clone)]
pub(super) struct TransmissionState {
    pub(super) config: TransmissionDynamics,
    rows: Vec<Row>,
    receptors: Vec<f32>,
}

impl TransmissionState {
    pub(super) fn remap(&mut self, old: &EdgeTable, new: &EdgeTable) {
        self.rows = new.remap_rows(old, &self.rows);
        self.receptors = new.remap_contacts(old, &self.receptors);
    }

    pub(super) fn zero(config: TransmissionDynamics, edges: &EdgeTable) -> Box<Self> {
        Box::new(Self {
            config,
            rows: vec![Row::default(); edges.rows()],
            receptors: vec![0.0; edges.len()],
        })
    }

    /// Stage a whole step from the same boundary. A failed aggregation or
    /// backend step must leave the previous state available for retry.
    pub(super) fn next(&self, edges: &EdgeTable, outputs: &[f32]) -> Box<Self> {
        let mut next = Self::zero(self.config, edges);
        let instant = self.config.instantaneous;
        // Incoming rows include enabled excitatory and inhibitory edges only.
        for (target, incoming) in edges.incoming_amplitude_rows().enumerate() {
            let post = outputs[target].abs().min(1.0);
            let mut total = 0.0;
            let mut inhibitory = 0.0;
            let mut count = 0;
            for &edge in incoming {
                let pre = outputs[edges.sources()[edge] as usize].abs().min(1.0);
                total += pre;
                if edges.channels()[edge] == SignalChannel::Inhibitory {
                    inhibitory += pre;
                    count += 1;
                }
                next.receptors[edge] = if instant {
                    0.5 * pre * (1.0 + post)
                } else {
                    0.5 * self.receptors[edge] + 0.25 * pre * (1.0 + post)
                };
            }
            let drive = total / incoming.len().max(1) as f32;
            let mean_inhibition = inhibitory / count.max(1) as f32;
            let previous = self.rows[target];
            next.rows[target] = Row {
                inhibition: if instant {
                    mean_inhibition
                } else {
                    0.5 * previous.inhibition + 0.5 * mean_inhibition
                },
                modulation: if instant {
                    drive - post
                } else {
                    0.75 * previous.modulation + 0.25 * (drive - post)
                },
                drive,
            };
        }
        next
    }

    pub(super) fn gain(&self, edge: usize, source: usize, target: usize) -> f32 {
        let [c, d, e, _] = self.config.coefficients;
        (1.0 + d * self.receptors[edge])
            * (1.0 - c * self.rows[source].inhibition)
            * (1.0 + e * self.rows[target].modulation)
    }

    pub(super) fn compete(&self, sums: &mut [f32]) {
        let threshold = self.config.coefficients[3];
        if threshold != 0.0 {
            for (sum, row) in sums.iter_mut().zip(&self.rows) {
                *sum = (sum.abs() - threshold * row.drive).max(0.0).copysign(*sum);
            }
        }
    }
}
