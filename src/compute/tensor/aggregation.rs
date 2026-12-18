//! Edge topology and per-target scatter of amplitudes.
//!
//! Aggregation stays a per-target operation: this module only groups edge
//! amplitudes into the flat rows of [`FlatNeuronInputs`]. The canonical
//! summation, its error semantics and the inhibitory split remain the
//! responsibility of the existing backend, so no second accumulation rule
//! exists.

use crate::core::NeuronId;

use super::super::{ComputeError, FlatNeuronInputs};

/// Directed edge list in a stable, caller-defined order.
///
/// Order is part of the contract: amplitudes are appended to their target row
/// in edge order, which keeps a step reproducible across runs and backends.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct EdgeIndex {
    sources: Vec<u32>,
    targets: Vec<u32>,
}

impl EdgeIndex {
    /// Builds an edge list from parallel source and target row indices.
    pub fn new(sources: Vec<u32>, targets: Vec<u32>) -> Result<Self, ComputeError> {
        if sources.len() != targets.len() {
            return Err(ComputeError::InvalidBatch {
                reason: "edge source and target arrays differ in length",
            });
        }
        Ok(Self { sources, targets })
    }

    /// Number of edges.
    pub fn len(&self) -> usize {
        self.sources.len()
    }

    /// Whether the list holds no edges.
    pub fn is_empty(&self) -> bool {
        self.sources.is_empty()
    }

    /// Presynaptic row index of every edge.
    pub fn sources(&self) -> &[u32] {
        &self.sources
    }

    /// Postsynaptic row index of every edge.
    pub fn targets(&self) -> &[u32] {
        &self.targets
    }

    /// Checks that every endpoint addresses an existing row.
    pub fn validate(&self, rows: usize) -> Result<(), ComputeError> {
        let rows = u32::try_from(rows).map_err(|_| ComputeError::InvalidBatch {
            reason: "row count exceeds u32 edge indices",
        })?;
        if self
            .sources
            .iter()
            .chain(&self.targets)
            .any(|&index| index >= rows)
        {
            return Err(ComputeError::InvalidBatch {
                reason: "edge endpoint is outside the row range",
            });
        }
        Ok(())
    }
}

/// Groups one amplitude per edge into per-target input rows.
///
/// Every neuron receives exactly one row, including empty rows, which the
/// backend contract interprets as an autonomous firing check. Amplitude
/// finiteness is validated by the backend in cell order, preserving the
/// original partial-failure semantics.
pub fn scatter_inputs(
    neuron_ids: &[NeuronId],
    edges: &EdgeIndex,
    amplitudes: &[f32],
) -> Result<FlatNeuronInputs, ComputeError> {
    if amplitudes.len() != edges.len() {
        return Err(ComputeError::InvalidBatch {
            reason: "amplitude count differs from edge count",
        });
    }
    edges.validate(neuron_ids.len())?;

    let mut rows: Vec<Vec<f32>> = vec![Vec::new(); neuron_ids.len()];
    for (edge, &amplitude) in edges.targets().iter().zip(amplitudes) {
        rows[*edge as usize].push(amplitude);
    }
    FlatNeuronInputs::from_rows(neuron_ids.iter().copied().zip(rows))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ids() -> [NeuronId; 3] {
        [NeuronId(1), NeuronId(2), NeuronId(3)]
    }

    #[test]
    fn groups_amplitudes_per_target_in_edge_order() {
        let edges = EdgeIndex::new(vec![0, 1, 0], vec![2, 2, 0]).expect("equal lengths");
        let inputs = scatter_inputs(&ids(), &edges, &[0.5, -1.5, 2.0]).expect("valid rows");

        assert_eq!(inputs.neuron_ids(), &ids());
        assert_eq!(inputs.row(0), Some(&[2.0][..]));
        assert_eq!(inputs.row(1), Some(&[][..]));
        assert_eq!(inputs.row(2), Some(&[0.5, -1.5][..]));
    }

    #[test]
    fn rejects_mismatched_or_out_of_range_edges() {
        let edges = EdgeIndex::new(vec![0], vec![7]).expect("equal lengths");

        assert!(scatter_inputs(&ids(), &edges, &[1.0]).is_err());
        assert!(scatter_inputs(&ids(), &EdgeIndex::default(), &[1.0]).is_err());
        assert!(EdgeIndex::new(vec![0], vec![0, 1]).is_err());
    }
}
