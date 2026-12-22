//! Symmetric, per-row signed INT8 weights for CPU inference.

use std::{error::Error, fmt};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum QuantizationError {
    Shape,
    InvalidValue,
}

impl fmt::Display for QuantizationError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "invalid INT8 tensor dimensions",
            Self::InvalidValue => "invalid INT8 tensor value, scale or projection",
        })
    }
}

impl Error for QuantizationError {}

/// Storage cost for incoming synapse magnitudes, excluding topology metadata.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SynapseQuantization {
    pub fp32_bytes: usize,
    pub int8_bytes: usize,
}

/// Encodes magnitudes in synapse-ID order with scales in target-ID order.
/// The network topology supplies the correspondence between both arrays.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedSynapses {
    values: Vec<i8>,
    scales: Vec<f32>,
}

impl QuantizedSynapses {
    pub fn from_network(network: &crate::core::Network) -> Result<Self, QuantizationError> {
        let mut groups = std::collections::BTreeMap::<_, Vec<_>>::new();
        for synapse in network.synapses() {
            groups
                .entry(synapse.post())
                .or_default()
                .push((synapse.id(), synapse.weight().get()));
        }
        let mut scales = Vec::with_capacity(groups.len());
        let mut codes = std::collections::BTreeMap::new();
        for row in groups.into_values() {
            let weights: Vec<_> = row.iter().map(|(_, weight)| *weight).collect();
            let maximum = weights.iter().copied().fold(0.0, f32::max);
            let mut encoded = QuantizedRows::new(&weights, weights.len())?;
            let scale = &mut encoded.scales[0];
            // Keep the reconstructed row maximum within the source range.
            if *scale > f32::from_bits(1) && (f64::from(*scale) * 127.0) as f32 > maximum {
                *scale = scale.next_down();
            }
            scales.push(*scale);
            codes.extend(
                row.into_iter()
                    .zip(encoded.values)
                    .map(|((id, _), code)| (id, code)),
            );
        }
        Ok(Self {
            values: codes.into_values().collect(),
            scales,
        })
    }

    pub fn report(&self) -> SynapseQuantization {
        SynapseQuantization {
            fp32_bytes: self.values.len() * size_of::<f32>(),
            int8_bytes: self.values.len() + self.scales.len() * size_of::<f32>(),
        }
    }

    /// Returns codes in synapse order and scales in neuron order.
    /// Neurons with no incoming synapses receive a zero scale.
    pub(crate) fn runtime_rows(
        &self,
        network: &crate::core::Network,
    ) -> Result<(&[i8], Vec<f32>), QuantizationError> {
        let expanded = self.expand(network)?;
        if network
            .synapses()
            .zip(expanded)
            .any(|(synapse, value)| synapse.weight().get() != value)
        {
            return Err(QuantizationError::InvalidValue);
        }
        let targets = network
            .synapses()
            .map(|synapse| synapse.post())
            .collect::<std::collections::BTreeSet<_>>();
        let mut scales = self.scales.iter().copied();
        let rows = network
            .neuron_ids()
            .map(|id| {
                if targets.contains(&id) {
                    scales.next().unwrap_or(0.0)
                } else {
                    0.0
                }
            })
            .collect();
        Ok((&self.values, rows))
    }

    /// Expands magnitudes in the topology's synapse-ID order.
    pub fn expand(&self, network: &crate::core::Network) -> Result<Vec<f32>, QuantizationError> {
        let targets = network
            .synapses()
            .map(|synapse| synapse.post())
            .collect::<std::collections::BTreeSet<_>>();
        if network.synapse_count() != self.values.len() || targets.len() != self.scales.len() {
            return Err(QuantizationError::Shape);
        }
        if self.values.iter().any(|&value| value < 0)
            || self
                .scales
                .iter()
                .any(|&scale| !scale.is_finite() || scale < 0.0)
        {
            return Err(QuantizationError::InvalidValue);
        }
        let scales: std::collections::BTreeMap<_, _> = targets
            .into_iter()
            .zip(self.scales.iter().copied())
            .collect();
        network
            .synapses()
            .zip(&self.values)
            .map(|(synapse, &code)| {
                let scale = scales[&synapse.post()];
                let weight = (f64::from(code) * f64::from(scale)) as f32;
                if !weight.is_finite() || (scale == 0.0 && code != 0) {
                    return Err(QuantizationError::InvalidValue);
                }
                Ok(weight)
            })
            .collect()
    }
}

/// Rounds magnitudes through INT8, retaining FP32 execution storage.
pub fn round_incoming_synapses_int8(
    network: &mut crate::core::Network,
) -> Result<SynapseQuantization, QuantizationError> {
    use crate::primitives::Weight;

    let encoded = QuantizedSynapses::from_network(network)?;
    let expanded = encoded.expand(network)?;
    for (synapse, value) in network.synapses_mut().zip(expanded) {
        let weight = Weight::new(value).map_err(|_| QuantizationError::InvalidValue)?;
        synapse
            .set_weight(weight)
            .map_err(|_| QuantizationError::InvalidValue)?;
    }
    Ok(encoded.report())
}

/// Row-major INT8 values and one FP32 reconstruction scale per row.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct QuantizedRows {
    width: usize,
    values: Vec<i8>,
    scales: Vec<f32>,
}

impl QuantizedRows {
    /// Quantizes rows with a symmetric zero point and nearest rounding.
    pub fn new(input: &[f32], width: usize) -> Result<Self, QuantizationError> {
        if width == 0 || !input.len().is_multiple_of(width) {
            return Err(QuantizationError::Shape);
        }
        let mut values = Vec::with_capacity(input.len());
        let mut scales = Vec::with_capacity(input.len() / width);
        for row in input.chunks_exact(width) {
            if !row.iter().all(|value| value.is_finite()) {
                return Err(QuantizationError::InvalidValue);
            }
            let maximum = row.iter().map(|value| value.abs()).fold(0.0_f32, f32::max);
            // Retain a positive scale for subnormal nonzero weights.
            let scale = if maximum == 0.0 {
                0.0
            } else {
                (maximum / 127.0).max(f32::from_bits(1))
            };
            scales.push(scale);
            values.extend(row.iter().map(|&value| {
                if scale == 0.0 {
                    0
                } else {
                    (f64::from(value) / f64::from(scale))
                        .round()
                        .clamp(-127.0, 127.0) as i8
                }
            }));
        }
        Ok(Self {
            width,
            values,
            scales,
        })
    }

    /// Checks dimensions and scales when a tensor is loaded from storage.
    pub fn validate(&self, rows: usize, width: usize) -> Result<(), QuantizationError> {
        if width == 0
            || self.width != width
            || self.scales.len() != rows
            || rows.checked_mul(width) != Some(self.values.len())
        {
            return Err(QuantizationError::Shape);
        }
        if self
            .scales
            .iter()
            .any(|scale| !scale.is_finite() || *scale < 0.0)
            || self.values.contains(&i8::MIN)
        {
            return Err(QuantizationError::InvalidValue);
        }
        Ok(())
    }

    /// Bytes of matrix values and row scales, excluding container overhead.
    pub fn value_bytes(&self) -> usize {
        self.values.len() + self.scales.len() * size_of::<f32>()
    }

    /// Dequantizes one row on demand, for example an embedding lookup.
    pub fn expand_row(&self, row: usize) -> Result<Vec<f32>, QuantizationError> {
        let scale = *self.scales.get(row).ok_or(QuantizationError::Shape)?;
        let start = row
            .checked_mul(self.width)
            .ok_or(QuantizationError::Shape)?;
        let end = start
            .checked_add(self.width)
            .ok_or(QuantizationError::Shape)?;
        let weights = self
            .values
            .get(start..end)
            .ok_or(QuantizationError::Shape)?;
        Ok(weights
            .iter()
            .map(|&value| {
                (f64::from(value) * f64::from(scale))
                    .clamp(f64::from(f32::MIN), f64::from(f32::MAX)) as f32
            })
            .collect())
    }

    /// Projects one feature vector using the compressed weight matrix. Only
    /// the row scale is applied after summing the mixed INT8–float products.
    pub fn add_projection(
        &self,
        input: &[f32],
        output: &mut [f32],
    ) -> Result<(), QuantizationError> {
        self.add_projection_rows(input, 0..self.scales.len(), output)
    }

    /// Projects a contiguous range of rows into a matching output slice.
    pub fn add_projection_rows(
        &self,
        input: &[f32],
        rows: std::ops::Range<usize>,
        output: &mut [f32],
    ) -> Result<(), QuantizationError> {
        if self.width == 0
            || input.len() != self.width
            || rows.start > rows.end
            || output.len() != rows.len()
            || rows.end > self.scales.len()
            || self.scales.len().checked_mul(self.width) != Some(self.values.len())
        {
            return Err(QuantizationError::Shape);
        }
        let weights = &self.values[rows.start * self.width..rows.end * self.width];
        for ((weights, &scale), value) in weights
            .chunks_exact(self.width)
            .zip(&self.scales[rows])
            .zip(output)
        {
            let sum = weights
                .iter()
                .zip(input)
                .map(|(&weight, &feature)| f64::from(weight) * f64::from(feature))
                .sum::<f64>();
            *value = (f64::from(*value) + sum * f64::from(scale)) as f32;
            if !value.is_finite() {
                return Err(QuantizationError::InvalidValue);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjacent_projection_ranges_preserve_the_full_row_projection() {
        let weights = QuantizedRows::new(&[1., -2., 3., 0., 0., 0., -7., 8., 9.], 3).unwrap();
        let input = [0.25, 4., -1.];
        let mut complete = [2., -3., 4.];
        let mut split = complete;
        weights.add_projection(&input, &mut complete).unwrap();
        weights.add_projection_rows(&input, 0..2, &mut split[..2]).unwrap();
        weights.add_projection_rows(&input, 2..3, &mut split[2..]).unwrap();
        assert_eq!(split.map(f32::to_bits), complete.map(f32::to_bits));
        assert_eq!(
            weights.add_projection_rows(&input, 0..4, &mut [0.; 4]),
            Err(QuantizationError::Shape),
        );
    }
}
