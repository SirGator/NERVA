//! Deterministic plan generation and componentwise multi-objective selection.

use crate::framework::mechanism::{PlanDocument, PlanSpec};
use std::{collections::BTreeMap, error::Error, fmt};

#[derive(Debug, PartialEq, Eq)]
pub enum SearchError {
    UnknownChoice(String),
    EmptyChoice(String),
    CandidateLimit,
    NestingTooDeep,
    InvalidLoss { candidate: usize },
}

impl fmt::Display for SearchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownChoice(name) => {
                write!(formatter, "choice {name} has no call in the template")
            }
            Self::EmptyChoice(name) => write!(formatter, "choice {name} has no alternatives"),
            Self::CandidateLimit => {
                formatter.write_str("architecture space exceeds its candidate limit")
            }
            Self::NestingTooDeep => formatter.write_str("architecture nesting exceeds its limit"),
            Self::InvalidLoss { candidate } => write!(
                formatter,
                "candidate {candidate} has invalid validation loss"
            ),
        }
    }
}

impl Error for SearchError {}

/// Alternatives for named calls in the template. Repeated occurrences of a
/// name receive the same alternative. Substitutions happen only in the template.
pub struct ArchitectureSpace {
    pub template: PlanSpec,
    pub choices: BTreeMap<String, Vec<PlanSpec>>,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ArchitectureCandidate {
    pub plan: PlanDocument,
    /// Zero-based index of the selected alternative for each call name.
    pub choices: BTreeMap<String, usize>,
}

impl ArchitectureSpace {
    /// Enumerate the Cartesian product in stable name and alternative order.
    /// The output requires normal plan compilation to resolve concrete ports
    /// and validate effects, state-slot sharing and execution cost.
    pub fn candidates(&self, limit: usize) -> Result<Vec<ArchitectureCandidate>, SearchError> {
        let calls = self
            .template
            .referenced_calls()
            .map_err(|_| SearchError::NestingTooDeep)?;
        let mut count = 1usize;
        for (name, alternatives) in &self.choices {
            if !calls.contains(name.as_str()) {
                return Err(SearchError::UnknownChoice(name.clone()));
            }
            if alternatives.is_empty() {
                return Err(SearchError::EmptyChoice(name.clone()));
            }
            count = count
                .checked_mul(alternatives.len())
                .filter(|&count| count <= limit)
                .ok_or(SearchError::CandidateLimit)?;
            for alternative in alternatives {
                alternative
                    .referenced_calls()
                    .map_err(|_| SearchError::NestingTooDeep)?;
            }
        }
        if count > limit {
            return Err(SearchError::CandidateLimit);
        }

        let mut candidates = Vec::new();
        for index in 0..count {
            let mut cursor = index;
            let mut selected = BTreeMap::new();
            for (name, alternatives) in self.choices.iter().rev() {
                selected.insert(name.clone(), cursor % alternatives.len());
                cursor /= alternatives.len();
            }
            let spec = substitute(&self.template, &self.choices, &selected);
            spec.referenced_calls()
                .map_err(|_| SearchError::NestingTooDeep)?;
            candidates.push(ArchitectureCandidate {
                plan: PlanDocument::V1(spec),
                choices: selected,
            });
        }
        Ok(candidates)
    }
}

fn substitute(
    spec: &PlanSpec,
    choices: &BTreeMap<String, Vec<PlanSpec>>,
    selected: &BTreeMap<String, usize>,
) -> PlanSpec {
    let replace = |child| substitute(child, choices, selected);
    match spec {
        PlanSpec::Call(name) => selected
            .get(name)
            .map_or_else(|| spec.clone(), |&index| choices[name][index].clone()),
        PlanSpec::Sequence(items) => PlanSpec::Sequence(items.iter().map(replace).collect()),
        PlanSpec::Repeat { count, body } => PlanSpec::Repeat {
            count: *count,
            body: Box::new(replace(body)),
        },
        PlanSpec::Branch {
            predicate,
            when_true,
            when_false,
        } => PlanSpec::Branch {
            predicate: predicate.clone(),
            when_true: Box::new(replace(when_true)),
            when_false: Box::new(replace(when_false)),
        },
        PlanSpec::Parallel { branches, join } => PlanSpec::Parallel {
            branches: branches.iter().map(replace).collect(),
            join: join.clone(),
        },
    }
}

/// All objectives are minimized. Integer resources are compared exactly,
/// e.g. parameter count, bytes, operation counts or measured nanoseconds.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Objectives<const N: usize> {
    pub validation_loss: f64,
    pub resources: [u128; N],
}

/// Return nondominated indices in original order. Equal points remain on
/// the frontier together. Keep the test split out of the objective vector.
pub fn pareto_frontier<const N: usize>(
    points: &[Objectives<N>],
) -> Result<Vec<usize>, SearchError> {
    for (candidate, point) in points.iter().enumerate() {
        if !point.validation_loss.is_finite() || point.validation_loss < 0.0 {
            return Err(SearchError::InvalidLoss { candidate });
        }
    }
    let mut frontier = Vec::new();
    for (index, point) in points.iter().enumerate() {
        if !points.iter().any(|other| other.dominates(point)) {
            frontier.push(index);
        }
    }
    Ok(frontier)
}

impl<const N: usize> Objectives<N> {
    fn dominates(&self, other: &Self) -> bool {
        self.validation_loss <= other.validation_loss
            && self
                .resources
                .iter()
                .zip(other.resources)
                .all(|(&left, right)| left <= right)
            && (self.validation_loss < other.validation_loss || self.resources != other.resources)
    }
}

/// Exact parameter-grid filter for the scalar recurrence
/// `x_next = (1 + excitation - inhibition) * x`.
///
/// Both coefficients use the same positive number of ticks per unit.
/// The returned inclusive interval contains exactly the inhibition ticks
/// in the supplied domain for which the absolute multiplier is below one.
pub fn scalar_stable_inhibition(
    excitation_ticks: i64,
    ticks_per_unit: std::num::NonZeroU32,
    domain: std::ops::RangeInclusive<i64>,
) -> Option<std::ops::RangeInclusive<i64>> {
    let excitation = i128::from(excitation_ticks);
    let scale = i128::from(ticks_per_unit.get());
    let lower = (excitation + 1).max(i128::from(*domain.start()));
    let upper = (excitation + 2 * scale - 1).min(i128::from(*domain.end()));
    if lower > upper {
        return None;
    }
    Some(i64::try_from(lower).ok()?..=i64::try_from(upper).ok()?)
}

/// Result of checking a square interval matrix for strict contraction.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum IntervalContraction {
    InvalidInterval,
    /// The row bound is at least one. Stability remains undecided.
    Inconclusive,
    /// The infinity-norm bound is this numerator divided by the tick scale.
    Certified { factor_ticks: u32 },
}

/// Certify an entire family of linear state transitions. Each coefficient
/// interval contains integer ticks on the same positive scale. The bound
/// also applies when a different matrix in the family is used at each step.
pub fn interval_matrix_contraction<const N: usize>(
    matrix: &[[std::ops::RangeInclusive<i64>; N]; N],
    ticks_per_unit: std::num::NonZeroU32,
) -> IntervalContraction {
    if matrix.iter().flatten().any(std::ops::RangeInclusive::is_empty) {
        return IntervalContraction::InvalidInterval;
    }
    let factor = matrix.iter()
        .map(|row| row.iter().map(|interval| {
            u128::from(interval.start().unsigned_abs().max(interval.end().unsigned_abs()))
        }).sum::<u128>())
        .max()
        .unwrap_or(0);
    if factor < u128::from(ticks_per_unit.get()) {
        IntervalContraction::Certified { factor_ticks: factor as u32 }
    } else {
        IntervalContraction::Inconclusive
    }
}
