//! Reuse only the static part of the sparse training graph. A retained
//! identity is independent of the host graph allocation, and keeps no host
//! copy of its edge columns. Each live tape owns an immutable layout.
use super::{ComputeError, CudaCompute, CudaSlice, Index, failure};
use crate::runtime::iterative::EdgeTable;
use std::sync::Arc;

/// One backend's optional sparse training index. Payload bytes exclude
/// allocator padding and older indices still owned by outstanding tapes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CudaActivityIndexStats {
    pub uploads: u64,
    pub reuses: u64,
    pub resident_bytes: usize,
}

#[derive(Default)]
pub(super) struct IndexCache {
    entry: Option<(Arc<()>, Arc<Layout>)>,
    stats: CudaActivityIndexStats,
}

pub(super) struct Layout {
    pub(super) sources: CudaSlice<u32>,
    pub(super) targets: CudaSlice<u32>,
    pub(super) signs: CudaSlice<f32>,
    pub(super) incoming: Index,
    pub(super) outgoing: Option<Index>,
}

impl Layout {
    pub(super) fn bytes(&self) -> usize {
        let words = |index: &Index| index.offsets.len() + index.edges.len();
        4 * (self.sources.len()
            + self.targets.len()
            + self.signs.len()
            + words(&self.incoming)
            + self.outgoing.as_ref().map_or(0, words))
    }
}

impl CudaCompute {
    /// Keep a single sparse training layout across activity batches.
    /// Clones share the current entry. Any topology rebuild installs a new
    /// immutable layout. Magnitudes, local parameters, port order and initial
    /// conditions are supplied anew for every recording.
    pub fn with_activity_index_reuse(mut self) -> Self {
        self.activity.indices = Some(Arc::default());
        self
    }

    /// Counters for the optional index, or None when disabled.
    pub fn activity_index_stats(&self) -> Result<Option<CudaActivityIndexStats>, ComputeError> {
        self.activity
            .indices
            .as_ref()
            .map(|cache| {
                let state = cache
                    .lock()
                    .map_err(|e| failure("activity index lock", e))?;
                Ok(state.stats)
            })
            .transpose()
    }

    /// Release the retained training entry without affecting any live tapes.
    /// Upload and reuse counters remain cumulative.
    pub fn clear_activity_index(&self) -> Result<(), ComputeError> {
        if let Some(cache) = &self.activity.indices {
            let mut state = cache
                .lock()
                .map_err(|e| failure("activity index lock", e))?;
            state.entry = None;
            state.stats.resident_bytes = 0;
        }
        Ok(())
    }

    pub(super) fn activity_layout(
        &self,
        edges: &EdgeTable,
        training: bool,
    ) -> Result<Arc<Layout>, ComputeError> {
        let build = || -> Result<Arc<Layout>, ComputeError> {
            let upload = |e| failure("activity graph upload", e);
            Ok(Arc::new(Layout {
                sources: self.stream.clone_htod(edges.sources()).map_err(upload)?,
                targets: self.stream.clone_htod(edges.targets()).map_err(upload)?,
                signs: self
                    .stream
                    .clone_htod(edges.weight_sensitivities())
                    .map_err(upload)?,
                incoming: self.activity_index(edges.rows(), edges.targets())?,
                outgoing: training
                    .then(|| self.activity_index(edges.rows(), edges.sources()))
                    .transpose()?,
            }))
        };
        let Some(cache) = self.activity.indices.as_ref().filter(|_| training) else {
            return build();
        };
        let mut state = cache
            .lock()
            .map_err(|e| failure("activity index lock", e))?;
        let key = edges.activity_layout();
        if let Some((id, layout)) = &state.entry
            && Arc::ptr_eq(id, key)
        {
            let layout = layout.clone();
            state.stats.reuses = state.stats.reuses.saturating_add(1);
            return Ok(layout);
        }
        let layout = build()?;
        state.entry = Some((key.clone(), layout.clone()));
        state.stats.uploads = state.stats.uploads.saturating_add(1);
        state.stats.resident_bytes = layout.bytes();
        Ok(layout)
    }
}
