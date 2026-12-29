//! Reproducible sparse projections between lists of stable neuron identities.
//! A list may come from a spatial region, a port or any subset of a graph.
//! Only the seed topology is specified here. The runtime owns all synapses.

use crate::{core::NeuronId, rng::DeterministicRng};
use std::fmt;

/// Which end of the projection shares the contact budget equally.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Balance {
    /// Each source has the same number of outgoing contacts, up to rounding.
    Outgoing,
    /// Each target has the same number of incoming contacts, up to rounding.
    Incoming,
}

/// Invalid populations or more requested edges than distinct eligible pairs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContactError {
    Empty,
    Duplicate(NeuronId),
    Capacity,
}

impl fmt::Display for ContactError {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Empty => write!(out, "expected two nonempty populations"),
            Self::Duplicate(id) => write!(out, "duplicate neuron {id:?} in a population"),
            Self::Capacity => write!(out, "insufficient distinct non-self pairs"),
        }
    }
}

impl std::error::Error for ContactError {}

fn sorted(ids: &[NeuronId]) -> Result<Vec<NeuronId>, ContactError> {
    if ids.is_empty() {
        return Err(ContactError::Empty);
    }
    let mut ids = ids.to_vec();
    ids.sort_unstable();
    if let Some(pair) = ids.windows(2).find(|pair| pair[0] == pair[1]) {
        return Err(ContactError::Duplicate(pair[0]));
    }
    Ok(ids)
}

/// Stream exactly `count` directed pairs, each once, excluding self edges.
/// Subsets can overlap, including a recurrent projection onto the same cells.
/// Permuting a population leaves the seeded result unchanged. Storage is
/// linear in population sizes, even when the projection is nearly complete.
/// With a fixed seed, every row keeps its original contacts if the total
/// budget grows. This supports comparisons at several graph densities.
///
/// Sampling is independent of the graph. Use disjoint pair domains for
/// separate projections, and check that all ids still exist on installation.
/// This samples initial contacts and does not check for existing synapses.
pub fn sample_contacts(
    sources: &[NeuronId],
    targets: &[NeuronId],
    count: usize,
    balance: Balance,
    seed: u64,
) -> Result<impl std::iter::FusedIterator<Item = (NeuronId, NeuronId)> + use<>, ContactError> {
    let (fixed, pool) = match balance {
        Balance::Outgoing => (sorted(sources)?, sorted(targets)?),
        Balance::Incoming => (sorted(targets)?, sorted(sources)?),
    };
    let mut rng = DeterministicRng::new(seed);
    let base = count / fixed.len();
    let extra = count % fixed.len();
    let mut rows: Vec<_> = fixed
        .into_iter()
        .map(|id| (id, pool.binary_search(&id).ok()))
        .collect();
    rng.shuffle(&mut rows);
    // Capacities differ by at most one. Only disjoint rows can take the
    // extra contact when the base degree is already pool.len() - 1.
    if base >= pool.len() - 1 {
        rows.sort_by_key(|(_, skip)| skip.is_some());
        if rows.iter().enumerate().any(|(i, (_, skip))| {
            base + usize::from(i < extra) > pool.len() - usize::from(skip.is_some())
        }) {
            return Err(ContactError::Capacity);
        }
    }

    // Partial Fisher-Yates. Restore the index permutation after each row so
    // the next row may have one fewer eligible entries. Map past the one
    // forbidden index only after sampling.
    let mut indices: Vec<_> = (0..pool.len()).collect();
    let mut swaps = Vec::new();
    let mut rows = rows.into_iter().enumerate();
    let mut row = None;
    // A row's sample stream depends on its identity, never on a preceding
    // row's degree. Every longer sample includes all earlier draws.
    let mut draw = DeterministicRng::new(seed);
    Ok(std::iter::from_fn(move || {
        loop {
            if let Some((id, skip, degree)) = row {
                let i = swaps.len();
                if i < degree {
                    let remaining = pool.len() - usize::from(skip < pool.len()) - i;
                    let chosen = i + (draw.next_u64() % remaining as u64) as usize;
                    swaps.push(chosen);
                    indices.swap(i, chosen);
                    let other = pool[indices[i] + usize::from(indices[i] >= skip)];
                    return Some(match balance {
                        Balance::Outgoing => (id, other),
                        Balance::Incoming => (other, id),
                    });
                }
                for (i, chosen) in swaps.drain(..).enumerate().rev() {
                    indices.swap(i, chosen);
                }
            }
            let (i, (id, skip)) = rows.next()?;
            draw = DeterministicRng::new(seed ^ id.get());
            row = Some((
                id,
                skip.unwrap_or(pool.len()),
                base + usize::from(i < extra),
            ));
        }
    })
    .fuse())
}

/// Sample a sparse projection between **disjoint** populations, balancing
/// both ends. Degrees on each side differ by at most one. A neuron present
/// in both populations yields `ContactError::Duplicate`. Use [`sample_contacts`]
/// for recurrent projections. This is a reproducible construction, not a
/// uniform draw from all graphs having the requested degrees.
///
/// Each source takes a row from successive permutations of the targets.
/// If a row crosses a permutation boundary, finish it from the previous
/// permutation's used prefix, then shuffle the remaining entries together.
/// Thus the row never repeats a target and each complete pass over the
/// targets increments all incoming degrees by exactly one. Storage is
/// linear in population sizes and does not include an adjacency matrix.
pub fn sample_even_contacts(
    sources: &[NeuronId],
    targets: &[NeuronId],
    count: usize,
    seed: u64,
) -> Result<impl std::iter::FusedIterator<Item = (NeuronId, NeuronId)> + use<>, ContactError> {
    let mut sources = sorted(sources)?;
    let mut targets = sorted(targets)?;
    if let Some(&both) = sources.iter().find(|id| targets.binary_search(id).is_ok()) {
        return Err(ContactError::Duplicate(both));
    }
    if count > sources.len().saturating_mul(targets.len()) {
        return Err(ContactError::Capacity);
    }
    let base = count / sources.len();
    let extra = count % sources.len();
    let mut rng = DeterministicRng::new(seed);
    rng.shuffle(&mut sources);
    rng.shuffle(&mut targets);
    let mut used = 0;
    let mut sources = sources.into_iter().enumerate();
    let mut row = Vec::new();
    Ok(std::iter::from_fn(move || {
        loop {
            if let Some(pair) = row.pop() {
                return Some(pair);
            }
            let (i, source) = sources.next()?;
            let degree = base + usize::from(i < extra);
            if degree == 0 {
                return None;
            }
            let take = degree.min(targets.len() - used);
            row.extend(targets[used..used + take].iter().map(|&id| (source, id)));
            if degree == take {
                used += take;
            } else {
                rng.shuffle(&mut targets[..used]);
                used = degree - take;
                row.extend(targets[..used].iter().map(|&id| (source, id)));
                rng.shuffle(&mut targets[used..]);
            }
        }
    })
    .fuse())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    #[test]
    fn both_ends_balanced_even_across_partial_rows() {
        for a in 1..=8 {
            for b in 1..=11 {
                let mut src: Vec<_> = (0..a).map(|i| NeuronId(i as u64)).collect();
                let mut dst: Vec<_> = (0..b).map(|i| NeuronId(50 + i as u64)).collect();
                for n in 0..=a * b {
                    let edges: Vec<_> =
                        sample_even_contacts(&src, &dst, n, 1337).unwrap().collect();
                    assert_eq!(edges.len(), n);
                    assert_eq!(edges.iter().collect::<BTreeSet<_>>().len(), n);
                    assert!(
                        edges
                            .iter()
                            .all(|(s, t)| src.contains(s) && dst.contains(t))
                    );
                    for &s in &src {
                        let degree = edges.iter().filter(|(x, _)| *x == s).count();
                        assert!((n / a..=n.div_ceil(a)).contains(&degree));
                    }
                    for &t in &dst {
                        let degree = edges.iter().filter(|(_, y)| *y == t).count();
                        assert!((n / b..=n.div_ceil(b)).contains(&degree));
                    }
                    src.reverse();
                    dst.reverse();
                    assert!(sample_even_contacts(&src, &dst, n, 1337).unwrap().eq(edges));
                }
                assert_eq!(
                    sample_even_contacts(&src, &dst, a * b + 1, 0).err(),
                    Some(ContactError::Capacity)
                );
            }
        }
        let one = [NeuronId(42)];
        assert_eq!(
            sample_even_contacts(&one, &one, 0, 0).err(),
            Some(ContactError::Duplicate(one[0]))
        );
        assert_eq!(
            sample_even_contacts(&[], &one, 0, 0).err(),
            Some(ContactError::Empty)
        );
    }

    #[test]
    fn exact_budgets_for_overlapping_and_recurrent_populations() {
        for a in 1..=6 {
            for b in 1..=6 {
                for shift in 0..=a {
                    let sources: Vec<_> = (0..a).map(|i| NeuronId(7 * i + 2)).collect();
                    let targets: Vec<_> = (shift..shift + b).map(|i| NeuronId(7 * i + 2)).collect();
                    let capacity = sources.len() * targets.len()
                        - sources.iter().filter(|x| targets.contains(x)).count();
                    for balance in [Balance::Incoming, Balance::Outgoing] {
                        let mut prior = BTreeSet::new();
                        for count in 0..=capacity {
                            let edges: Vec<_> =
                                sample_contacts(&sources, &targets, count, balance, 811)
                                    .unwrap()
                                    .collect();
                            assert_eq!(edges.len(), count);
                            let set = edges.iter().copied().collect::<BTreeSet<_>>();
                            assert!(prior.is_subset(&set));
                            prior = set;
                            assert_eq!(edges.iter().collect::<BTreeSet<_>>().len(), count);
                            assert!(edges.iter().all(|(i, j)| i != j
                                && sources.contains(i)
                                && targets.contains(j)));
                            let ids = if balance == Balance::Incoming {
                                &targets
                            } else {
                                &sources
                            };
                            for &id in ids {
                                let d = edges
                                    .iter()
                                    .filter(|&&(i, j)| {
                                        if balance == Balance::Incoming {
                                            j == id
                                        } else {
                                            i == id
                                        }
                                    })
                                    .count();
                                assert!(
                                    (count / ids.len()..=count.div_ceil(ids.len())).contains(&d)
                                );
                            }
                        }
                        assert_eq!(
                            sample_contacts(&sources, &targets, capacity + 1, balance, 811).err(),
                            Some(ContactError::Capacity)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn exhaustion_cannot_repeat_the_last_contact() {
        let ids = [NeuronId(3), NeuronId(11)];
        let mut candidates = sample_contacts(&ids, &ids, 2, Balance::Incoming, 7).unwrap();
        assert_eq!(candidates.by_ref().count(), 2);
        assert!(candidates.next().is_none());
    }

    #[test]
    fn rejects_bad_populations_even_with_zero_budget() {
        let id = NeuronId(19);
        for balance in [Balance::Incoming, Balance::Outgoing] {
            assert_eq!(
                sample_contacts(&[], &[id], 0, balance, 1).err(),
                Some(ContactError::Empty)
            );
            assert_eq!(
                sample_contacts(&[id], &[id, id], 0, balance, 1).err(),
                Some(ContactError::Duplicate(id))
            );
            assert_eq!(
                sample_contacts(&[id], &[id], usize::MAX, balance, 1).err(),
                Some(ContactError::Capacity)
            );
        }
    }

    #[test]
    fn stable_under_reordering_with_no_prescribed_cycle() {
        let mut ids: Vec<_> = (0..128).map(NeuronId).collect();
        let draw = |ids: &[NeuronId], seed| {
            sample_contacts(ids, ids, 256, Balance::Outgoing, seed)
                .unwrap()
                .collect::<Vec<_>>()
        };
        let first = draw(&ids, 42);
        ids.reverse();
        assert_eq!(first, draw(&ids, 42));
        assert_ne!(first, draw(&ids, 43));
        assert!((0..128).any(|i| !first.contains(&(NeuronId(i), NeuronId((i + 1) % 128)))));
    }
}
