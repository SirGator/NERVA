//! AdamW for a single intrinsic coefficient on a subset of cells.
//!
//! Gradients are positional in the current graph. Moment history belongs to
//! stable identities, so growth or removal never transfers experience to a
//! different cell. The numerical rule is shared with synaptic AdamW.
use super::{AdamW, optimizer::AdamMoments};
use crate::core::NeuronId;
use std::{collections::BTreeMap, error::Error, fmt};

/// Reasons to reject an entire proposed intrinsic parameter update.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CellUpdateError {
    /// Nonascending, repeated or missing identities, or incompatible gradients.
    Rows,
    /// Nonfinite input, invalid AdamW settings, or invalid clip threshold.
    Input,
    /// Unordered, invalid or exhausted per-cell moment history.
    History,
    /// The proposed optimizer step would introduce a nonfinite value.
    Overflow,
}

impl fmt::Display for CellUpdateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Rows => {
                "expected one gradient per sorted cell and all parameter IDs in the graph"
            }
            Self::Input => "invalid cell optimizer input",
            Self::History => "invalid or exhausted cell optimizer history",
            Self::Overflow => "nonfinite cell optimizer step",
        })
    }
}

impl Error for CellUpdateError {}

/// Per-cell AdamW history for one property. An absent cell starts with
/// zero moments and its own first update, independently of graph age.
#[derive(Clone, Debug, Default, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct CellAdam {
    entries: Vec<(NeuronId, AdamMoments)>,
}

impl CellAdam {
    /// Number of cells with at least one successful update.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether this property has any accumulated moment history.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Array payload excluding the vector header and spare capacity.
    pub fn bytes(&self) -> usize {
        std::mem::size_of_val(self.entries.as_slice())
    }

    /// Per-cell update count, or zero before the first step.
    pub fn updates(&self, id: NeuronId) -> u64 {
        self.entries
            .binary_search_by_key(&id, |(k, _)| *k)
            .map_or(0, |i| self.entries[i].1.count)
    }

    /// Drop deleted cells at a structural commit, even if training now stops.
    pub fn retain(&mut self, mut keep: impl FnMut(NeuronId) -> bool) {
        self.entries.retain(|(id, _)| keep(*id));
    }

    fn valid(&self, step: u64) -> bool {
        self.entries.windows(2).all(|p| p[0].0 < p[1].0)
            && self.entries.iter().all(|(_, m)| {
                (1..=step).contains(&m.count)
                    && m.first.is_finite()
                    && m.second.is_finite()
                    && m.second >= 0.
            })
    }

    /// Check a restored history against the current trainable cells. Cells
    /// born at the last update may still lack an entry.
    pub fn compatible(&self, parameters: &BTreeMap<NeuronId, f32>, step: u64) -> bool {
        self.valid(step)
            && self
                .entries
                .iter()
                .all(|(id, _)| parameters.contains_key(id))
    }

    /// Compute the updated coefficients and moment state without changing
    /// either input. Only cells present in `parameters` receive updates.
    /// The method supplies hyperparameters, never its edge moments. Values
    /// are clipped per gradient before the AdamW rule is applied.
    pub fn propose(
        &self,
        method: &AdamW,
        rows: &[NeuronId],
        parameters: &BTreeMap<NeuronId, f32>,
        gradients: &[f32],
        clip: f32,
    ) -> Result<(BTreeMap<NeuronId, f32>, Self), CellUpdateError> {
        if rows.len() != gradients.len() || !rows.windows(2).all(|p| p[0] < p[1]) {
            return Err(CellUpdateError::Rows);
        }
        if !self.valid(u64::MAX - 1) {
            return Err(CellUpdateError::History);
        }
        if !clip.is_finite() || clip <= 0. || !gradients.iter().all(|g| g.is_finite()) {
            return Err(CellUpdateError::Input);
        }
        let method = AdamW::new(
            method.learning_rate,
            method.beta1,
            method.beta2,
            method.epsilon,
            method.weight_decay,
        )
        .map_err(|_| CellUpdateError::Input)?;
        let mut next = parameters.clone();
        let mut entries = Vec::with_capacity(next.len());
        let mut past = self.entries.iter().copied().peekable();
        let mut graph = rows.iter().copied().zip(gradients).peekable();
        for (&id, value) in &mut next {
            if !value.is_finite() {
                return Err(CellUpdateError::Input);
            }
            while graph.next_if(|(k, _)| *k < id).is_some() {}
            let (_, &gradient) = graph
                .next_if(|(k, _)| *k == id)
                .ok_or(CellUpdateError::Rows)?;
            while past.next_if(|(k, _)| *k < id).is_some() {}
            let mut m = past
                .next_if(|(k, _)| *k == id)
                .map_or_else(AdamMoments::default, |(_, m)| m);
            m.count += 1;
            let (new, updated) = method.scalar_update(*value, gradient.clamp(-clip, clip), m);
            if !new.is_finite() || !updated.first.is_finite() || !updated.second.is_finite() {
                return Err(CellUpdateError::Overflow);
            }
            *value = new;
            entries.push((id, updated));
        }
        Ok((next, Self { entries }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn method() -> AdamW {
        AdamW::new(0.01, 0.9, 0.999, 1e-8, 0.).unwrap()
    }

    #[test]
    fn survivors_keep_their_own_moments_new_cells_start_at_one() {
        let [a, b, c, d] = [1, 3, 7, 9].map(NeuronId);
        let mut values = BTreeMap::from([(b, 0.1), (c, -0.5)]);
        let initial = CellAdam::default();
        let (first, history) = initial
            .propose(&method(), &[a, b, c], &values, &[5., 3., -1.], 0.25)
            .unwrap();
        assert_eq!(history.len(), 2);
        assert!(history.compatible(&first, 1));
        assert!(!history.compatible(&first, 0));
        assert_eq!(history.entries[0].1.first, -history.entries[1].1.first);
        assert_eq!(history.updates(a), 0);
        let (reference, _) = history
            .propose(&method(), &[a, b, c], &first, &[0., 0., 1.], 0.25)
            .unwrap();
        values.remove(&b);
        values.insert(c, first[&c]);
        values.insert(d, -0.5);
        let (second, changed) = history
            .propose(&method(), &[c, d], &values, &[1., -1.], 0.25)
            .unwrap();
        assert_eq!(second[&c], reference[&c]);
        assert_eq!(second[&d], first[&c]);
        assert_eq!([b, c, d].map(|id| changed.updates(id)), [0, 2, 1]);
        assert!(!history.compatible(&values, 2));
        let mut pruned = changed.clone();
        pruned.retain(|id| id != c);
        assert_eq!(pruned.len(), 1);
        assert_eq!(changed.bytes(), 2 * pruned.bytes());
        assert_eq!(pruned.updates(d), 1);
    }

    #[test]
    fn invalid_rows_history_gradients_and_steps_are_rejected() {
        let [a, b] = [1, 2].map(NeuronId);
        let values = BTreeMap::from([(b, 1.)]);
        let mut state = CellAdam::default();
        let attempt = |m: &CellAdam, rows: &[NeuronId], g: &[f32], clip| {
            m.propose(&method(), rows, &values, g, clip).unwrap_err()
        };
        for rows in [vec![b, a], vec![a], vec![b, b]] {
            assert_eq!(
                attempt(&state, &rows, &vec![0.; rows.len()], 1.),
                CellUpdateError::Rows
            );
        }
        assert_eq!(attempt(&state, &[b], &[], 1.), CellUpdateError::Rows);
        assert_eq!(
            attempt(&state, &[b], &[f32::NAN], 1.),
            CellUpdateError::Input
        );
        assert_eq!(
            attempt(&state, &[b], &[f32::MAX], f32::MAX),
            CellUpdateError::Overflow
        );
        assert!(state.is_empty());
        state.entries.push((
            b,
            AdamMoments {
                count: u64::MAX,
                ..Default::default()
            },
        ));
        assert_eq!(attempt(&state, &[b], &[0.], 1.), CellUpdateError::History);
    }
}
