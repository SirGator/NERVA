//! CPU scaled dot-product attention on row-major query, key and value tensors.

use std::{error::Error, fmt, num::NonZeroUsize, ops::Range};

mod window;
pub use window::{KeyValueSegments, KeyValueWindow};

/// Which keys a query can attend to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionMask {
    Full,
    /// Query row zero is at this absolute key position.
    Causal {
        query_offset: usize,
    },
    /// Keeps at most the newest `window` keys visible to each query.
    SlidingCausal {
        query_offset: usize,
        window: NonZeroUsize,
    },
}

impl AttentionMask {
    fn visible(self, row: usize, key_rows: usize) -> Range<usize> {
        match self {
            Self::Full => 0..key_rows,
            Self::Causal { query_offset } => 0..(query_offset + row + 1),
            Self::SlidingCausal {
                query_offset,
                window,
            } => {
                let end = query_offset + row + 1;
                end.saturating_sub(window.get())..end
            }
        }
    }

    pub(in crate::compute) fn validate_bias(self, bias: &[f32]) -> Result<(), AttentionError> {
        if self == Self::Full && !bias.is_empty() {
            return Err(AttentionError::Shape);
        }
        finite(bias)
    }
}

/// Derivatives of query, key and value tensors in their original layouts.
#[derive(Clone, Debug, PartialEq)]
pub struct AttentionGradients {
    pub query: Vec<f32>,
    pub key: Vec<f32>,
    pub value: Vec<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AttentionError {
    Shape,
    NonFinite,
}

impl fmt::Display for AttentionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "invalid attention tensor shape or causal position",
            Self::NonFinite => "attention requires finite tensors and results",
        })
    }
}

impl Error for AttentionError {}

/// Keep the largest biased logits among the keys visible to each query.
#[derive(Clone, Copy, Debug)]
pub struct TopKAttention<'a> {
    pub mask: AttentionMask,
    pub relative_bias: &'a [f32],
    pub keys: NonZeroUsize,
}

/// Maximum fraction of dense softmax mass that may be discarded.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DiscardedMassBudget(f64);

impl DiscardedMassBudget {
    /// Accepts only finite fractions in the closed interval [0, 1].
    pub fn new(max_discarded: f64) -> Option<Self> {
        (0.0..=1.0)
            .contains(&max_discarded)
            .then_some(Self(max_discarded))
    }

    /// Maximum allowed discarded fraction.
    pub fn max_discarded(self) -> f64 {
        self.0
    }
}

/// Select the smallest nonempty score-ranked prefix meeting a mass budget.
#[derive(Clone, Copy, Debug)]
pub struct MassAttention<'a> {
    pub mask: AttentionMask,
    pub relative_bias: &'a [f32],
    pub budget: DiscardedMassBudget,
}

#[derive(Clone, Copy)]
enum Selection {
    Count(NonZeroUsize),
    Mass(DiscardedMassBudget),
}

impl Selection {
    fn apply(self, weights: &mut Vec<f64>, selected: &mut Vec<usize>) {
        match self {
            Self::Count(keys) if keys.get() < weights.len() => {
                select_top_indices(weights, keys.get(), selected);
            }
            Self::Mass(budget) => select_mass_indices(weights, budget, selected),
            Self::Count(_) => {}
        }
    }
}

#[derive(Clone, Debug)]
struct ProbabilityRow {
    visible: Range<usize>,
    /// Absolute key rows after optional selection, in chronological order.
    selected: Option<Vec<usize>>,
    weights: Vec<f64>,
}

impl ProbabilityRow {
    fn key_at(&self, position: usize) -> usize {
        self.selected.as_ref().map_or_else(
            || self.visible.start + position,
            |selected| selected[position],
        )
    }

    fn select(&mut self, selection: Selection) {
        let mut selected = Vec::new();
        selection.apply(&mut self.weights, &mut selected);
        if !selected.is_empty() {
            for position in &mut selected {
                *position += self.visible.start;
            }
            self.selected = Some(selected);
        }
    }
}

fn select_top_indices(weights: &mut Vec<f64>, k: usize, selected: &mut Vec<usize>) {
    selected.clear();
    if k == 1 {
        let winner = weights.iter().enumerate().fold(0, |best, (index, weight)| {
            if weight.total_cmp(&weights[best]).is_gt() {
                index
            } else {
                best
            }
        });
        selected.push(winner);
        weights[0] = weights[winner];
        weights.truncate(1);
        return;
    }
    selected.extend(0..weights.len());
    selected.select_nth_unstable_by(k, |&left, &right| {
        weights[right].total_cmp(&weights[left]).then_with(|| left.cmp(&right))
    });
    selected.truncate(k);
    compact_selected(weights, selected);
}

fn select_mass_indices(
    logits: &mut Vec<f64>,
    budget: DiscardedMassBudget,
    selected: &mut Vec<usize>,
) {
    // At zero tolerance retain every key, even if its exponential
    // underflows. At least one key is required for normalization.
    if budget.0 == 0.0 || logits.len() <= 1 {
        return;
    }
    if budget.0 == 1.0 {
        select_top_indices(logits, 1, selected);
        return;
    }
    selected.extend(0..logits.len());
    // Lowest rank first, with later keys removed first on equal scores.
    selected.sort_unstable_by(|&left, &right| {
        logits[left].total_cmp(&logits[right]).then_with(|| right.cmp(&left))
    });
    let maximum = logits[*selected.last().expect("nonempty logits")];
    let mass = |index: usize| (logits[index] - maximum).exp();
    let total = logits.iter().map(|logit| (logit - maximum).exp()).sum::<f64>();
    let limit = budget.0 * total;
    let mut omitted = 0.0;
    let mut discard = 0;
    for &index in &selected[..selected.len() - 1] {
        let next = omitted + mass(index);
        if next > limit {
            break;
        }
        omitted = next;
        discard += 1;
    }
    if discard == 0 {
        selected.clear();
    } else {
        selected.drain(..discard);
        compact_selected(logits, selected);
    }
}

fn compact_selected(weights: &mut Vec<f64>, selected: &mut [usize]) {
    selected.sort_unstable();
    for (destination, &source) in selected.iter().enumerate() {
        weights[destination] = weights[source];
    }
    weights.truncate(selected.len());
}

/// Forward attention record. Masked keys are excluded from each probability row.
#[derive(Clone, Debug)]
pub struct Attention<'a> {
    query: &'a [f32],
    key: &'a [f32],
    value: &'a [f32],
    query_width: usize,
    value_width: usize,
    scale: f64,
    probabilities: Vec<ProbabilityRow>,
    relative_bias_len: usize,
    output: Vec<f32>,
}

impl<'a> Attention<'a> {
    /// Computes attention over the supplied projections.
    ///
    /// Query and key share one width. Key and value share one row count.
    /// The output has one row per query and the feature width of value.
    pub fn forward(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        query_width: usize,
        value_width: usize,
        mask: AttentionMask,
    ) -> Result<Self, AttentionError> {
        Self::forward_with_score_bias(query, key, value, query_width, value_width, mask, &[])
    }

    /// Adds a shared score bias for each causal distance. Index zero is
    /// the current key. Distances beyond the table use its final entry.
    pub fn forward_with_relative_bias(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        query_width: usize,
        value_width: usize,
        query_offset: usize,
        relative_bias: &[f32],
    ) -> Result<Self, AttentionError> {
        if relative_bias.is_empty() {
            return Err(AttentionError::Shape);
        }
        Self::forward_with_score_bias(
            query,
            key,
            value,
            query_width,
            value_width,
            AttentionMask::Causal { query_offset },
            relative_bias,
        )
    }

    /// Computes attention with an optional relative bias for a causal mask.
    pub fn forward_with_score_bias(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        query_width: usize,
        value_width: usize,
        mask: AttentionMask,
        relative_bias: &[f32],
    ) -> Result<Self, AttentionError> {
        Self::forward_selected(
            query,
            key,
            value,
            (query_width, value_width),
            mask,
            relative_bias,
            None,
        )
    }

    /// Apply the causal/full mask, rank by signed biased logits, then
    /// normalize the selected set. Ties prefer earlier visible keys.
    pub fn forward_top_k(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        query_width: usize,
        value_width: usize,
        options: TopKAttention<'_>,
    ) -> Result<Self, AttentionError> {
        Self::forward_selected(
            query,
            key,
            value,
            (query_width, value_width),
            options.mask,
            options.relative_bias,
            Some(Selection::Count(options.keys)),
        )
    }

    /// Selects the smallest nonempty score-ranked prefix for each query
    /// that meets the discarded-mass budget in floating-point arithmetic.
    /// The backward pass treats each selected set as fixed.
    pub fn forward_with_mass_budget(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        query_width: usize,
        value_width: usize,
        options: MassAttention<'_>,
    ) -> Result<Self, AttentionError> {
        Self::forward_selected(
            query,
            key,
            value,
            (query_width, value_width),
            options.mask,
            options.relative_bias,
            Some(Selection::Mass(options.budget)),
        )
    }

    fn forward_selected(
        query: &'a [f32],
        key: &'a [f32],
        value: &'a [f32],
        (query_width, value_width): (usize, usize),
        mask: AttentionMask,
        relative_bias: &[f32],
        selection: Option<Selection>,
    ) -> Result<Self, AttentionError> {
        mask.validate_bias(relative_bias)?;
        let (query_rows, key_rows, output_len) =
            validate(query, key, value, query_width, value_width, mask)?;

        let scale = (query_width as f64).sqrt().recip();
        let mut probabilities = Vec::with_capacity(query_rows);
        let mut output = Vec::with_capacity(output_len);
        let mut result = vec![0.0_f64; value_width];

        for (row, projection) in query.chunks_exact(query_width).enumerate() {
            let visible = mask.visible(row, key_rows);
            let weights = key[visible.start * query_width..visible.end * query_width]
                .chunks_exact(query_width)
                .map(|key_row| dot(projection, key_row) * scale)
                .collect();
            let mut probability = ProbabilityRow {
                visible,
                selected: None,
                weights,
            };
            add_relative_bias(&mut probability.weights, relative_bias);
            if let Some(selection) = selection {
                probability.select(selection);
            }
            softmax(&mut probability.weights);
            result.fill(0.0);
            let rows = (0..probability.weights.len()).map(|index| {
                let start = probability.key_at(index) * value_width;
                &value[start..start + value_width]
            });
            accumulate_values(&probability.weights, rows, &mut result);
            output.extend(result.iter().map(|&feature| feature as f32));
            probabilities.push(probability);
        }
        finite(&output)?;
        Ok(Self {
            query,
            key,
            value,
            query_width,
            value_width,
            scale,
            probabilities,
            relative_bias_len: relative_bias.len(),
            output,
        })
    }

    pub fn output(&self) -> &[f32] {
        &self.output
    }

    /// Number of contributing key rows per query, before any underflow.
    pub fn selected_key_counts(&self) -> impl ExactSizeIterator<Item = usize> + '_ {
        self.probabilities.iter().map(|row| row.weights.len())
    }

    /// Measures how much dense softmax probability each query would lose
    /// before renormalizing its largest `keys` probabilities.
    ///
    /// Returns `None` if any row was already truncated. Fully selected or
    /// shorter windows have zero discarded mass for that row.
    pub fn top_k_discarded_mass(&self, keys: NonZeroUsize) -> Option<Vec<f64>> {
        if self.probabilities.iter().any(|row| row.selected.is_some()) {
            return None;
        }
        let mut scratch = Vec::new();
        Some(
            self.probabilities
                .iter()
                .map(|row| {
                    let discarded = row.weights.len().saturating_sub(keys.get());
                    if discarded == 0 {
                        return 0.0;
                    }
                    scratch.clear();
                    scratch.extend_from_slice(&row.weights);
                    let (omitted, _, _) =
                        scratch.select_nth_unstable_by(discarded, f64::total_cmp);
                    omitted.iter().sum()
                })
                .collect(),
        )
    }

    /// Differentiates the weighted sum and the masked softmax.
    pub fn backward(&self, seed: &[f32]) -> Result<AttentionGradients, AttentionError> {
        self.backward_impl(seed, &mut [])
    }

    /// Differentiates attention and sums score derivatives for every
    /// relative-distance entry shared across the query rows.
    pub fn backward_with_relative_bias(
        &self,
        seed: &[f32],
    ) -> Result<(AttentionGradients, Vec<f32>), AttentionError> {
        let mut bias = vec![0.0; self.relative_bias_len];
        let gradients = self.backward_impl(seed, &mut bias)?;
        Ok((gradients, into_f32(bias)?))
    }

    fn backward_impl(
        &self,
        seed: &[f32],
        bias: &mut [f64],
    ) -> Result<AttentionGradients, AttentionError> {
        if seed.len() != self.output.len() {
            return Err(AttentionError::Shape);
        }
        finite(seed)?;

        let mut query = vec![0.0_f64; self.query.len()];
        let mut key = vec![0.0_f64; self.key.len()];
        let mut value = vec![0.0_f64; self.value.len()];
        let mut scores = Vec::new();
        for (((projection, query_gradient), row_seed), probability) in self
            .query
            .chunks_exact(self.query_width)
            .zip(query.chunks_exact_mut(self.query_width))
            .zip(seed.chunks_exact(self.value_width))
            .zip(&self.probabilities)
        {
            let weights = &probability.weights;
            scores.clear();
            scores.extend((0..weights.len()).map(|index| {
                let start = probability.key_at(index) * self.value_width;
                dot(row_seed, &self.value[start..start + self.value_width])
            }));
            let mean = weights
                .iter()
                .zip(&scores)
                .map(|(weight, score)| weight * score)
                .sum::<f64>();
            for (row, (&weight, &score)) in weights.iter().zip(&scores).enumerate() {
                let key_row = probability.key_at(row);
                let key_start = key_row * self.query_width;
                let key_end = key_start + self.query_width;
                let score_gradient = weight * (score - mean);
                if !bias.is_empty() {
                    let distance = probability.visible.end - 1 - key_row;
                    let bin = distance.min(bias.len() - 1);
                    bias[bin] += score_gradient;
                }
                let logit_gradient = score_gradient * self.scale;
                for (((dq, dk), &q), &k) in query_gradient
                    .iter_mut()
                    .zip(&mut key[key_start..key_end])
                    .zip(projection)
                    .zip(&self.key[key_start..key_end])
                {
                    *dq += logit_gradient * f64::from(k);
                    *dk += logit_gradient * f64::from(q);
                }
                let value_start = key_row * self.value_width;
                for (gradient, &derivative) in value[value_start..value_start + self.value_width]
                    .iter_mut()
                    .zip(row_seed)
                {
                    *gradient += weight * f64::from(derivative);
                }
            }
        }

        Ok(AttentionGradients {
            query: into_f32(query)?,
            key: into_f32(key)?,
            value: into_f32(value)?,
        })
    }
}

pub(in crate::compute) fn validate(
    query: &[f32],
    key: &[f32],
    value: &[f32],
    query_width: usize,
    value_width: usize,
    mask: AttentionMask,
) -> Result<(usize, usize, usize), AttentionError> {
    if query_width == 0
        || value_width == 0
        || key.is_empty()
        || !query.len().is_multiple_of(query_width)
        || !key.len().is_multiple_of(query_width)
    {
        return Err(AttentionError::Shape);
    }
    let query_rows = query.len() / query_width;
    let key_rows = key.len() / query_width;
    if key_rows.checked_mul(value_width) != Some(value.len()) {
        return Err(AttentionError::Shape);
    }
    let output_len = query_rows
        .checked_mul(value_width)
        .ok_or(AttentionError::Shape)?;
    if let AttentionMask::Causal { query_offset }
    | AttentionMask::SlidingCausal { query_offset, .. } = mask
        && query_offset
            .checked_add(query_rows)
            .is_none_or(|end| end > key_rows)
    {
        return Err(AttentionError::Shape);
    }
    finite(query)?;
    finite(key)?;
    finite(value)?;

    Ok((query_rows, key_rows, output_len))
}

/// Scratch space for a single query at the newest position of a causal window.
#[derive(Default)]
pub struct AttentionRow {
    weights: Vec<f64>,
    selected: Vec<usize>,
    result: Vec<f64>,
    output: Vec<f32>,
}

/// Score margins for a visible key compared with all other visible keys.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AttentionScoreMargin {
    /// Largest absolute scaled dot product in the window.
    pub max_abs_content: f64,
    /// Smallest positional bias advantage of the queried key.
    pub min_bias_gap: f64,
    /// Smallest advantage after adding content and position scores.
    pub min_score_gap: f64,
}

impl AttentionScoreMargin {
    /// Positive when the positional bias suffices under the uniform content bound.
    pub fn bias_only_margin(self) -> f64 {
        self.min_bias_gap - 2.0 * self.max_abs_content
    }
}

impl AttentionRow {
    /// Number of contributing key rows in the most recent evaluated window.
    pub fn selected_key_count(&self) -> usize {
        self.weights.len()
    }

    /// Diagnose a key by its distance from the newest row. A missing key
    /// or a window with no rival yields no comparison.
    pub fn score_margin(
        query: &[f32],
        keys: [&[f32]; 2],
        relative_bias: &[f32],
        distance: usize,
    ) -> Result<Option<AttentionScoreMargin>, AttentionError> {
        let width = query.len();
        if width == 0 || keys.iter().any(|span| !span.len().is_multiple_of(width)) {
            return Err(AttentionError::Shape);
        }
        let count = keys.iter().map(|span| span.len() / width).sum::<usize>();
        if count < 2 || distance >= count {
            return Ok(None);
        }
        finite(query)?;
        finite(relative_bias)?;
        for span in keys {
            finite(span)?;
        }
        let scale = (width as f64).sqrt().recip();
        let rows = || keys.into_iter().flat_map(|span| span.chunks_exact(width));
        let position = count - 1 - distance;
        let preferred = rows().nth(position).ok_or(AttentionError::Shape)?;
        let preferred_content = dot(query, preferred) * scale;
        let preferred_bias = relative_bias_at(relative_bias, distance);
        let mut margin = AttentionScoreMargin {
            max_abs_content: preferred_content.abs(),
            min_bias_gap: f64::INFINITY,
            min_score_gap: f64::INFINITY,
        };
        for (index, key) in rows().enumerate() {
            if index != position {
                let content = dot(query, key) * scale;
                let bias = relative_bias_at(relative_bias, count - 1 - index);
                margin.max_abs_content = margin.max_abs_content.max(content.abs());
                margin.min_bias_gap = margin.min_bias_gap.min(preferred_bias - bias);
                margin.min_score_gap =
                    margin.min_score_gap.min((preferred_content + preferred_bias) - (content + bias));
            }
        }
        Ok(Some(margin))
    }

    /// Evaluates a window stored in up to two chronological, row-aligned
    /// spans. The corresponding key and value spans must have equal row counts.
    pub fn forward(
        &mut self,
        query: &[f32],
        keys: [&[f32]; 2],
        values: [&[f32]; 2],
        value_width: usize,
        relative_bias: &[f32],
    ) -> Result<&[f32], AttentionError> {
        self.forward_selected(query, keys, values, value_width, relative_bias, None)
    }

    /// Top-k on a causal window split into two chronological spans.
    pub fn forward_top_k(
        &mut self,
        query: &[f32],
        keys: [&[f32]; 2],
        values: [&[f32]; 2],
        value_width: usize,
        relative_bias: &[f32],
        top_k: NonZeroUsize,
    ) -> Result<&[f32], AttentionError> {
        self.forward_selected(
            query,
            keys,
            values,
            value_width,
            relative_bias,
            Some(Selection::Count(top_k)),
        )
    }

    /// Mass-budget selection on a causal window split into two spans.
    pub fn forward_with_mass_budget(
        &mut self,
        query: &[f32],
        keys: [&[f32]; 2],
        values: [&[f32]; 2],
        value_width: usize,
        relative_bias: &[f32],
        budget: DiscardedMassBudget,
    ) -> Result<&[f32], AttentionError> {
        self.forward_selected(
            query,
            keys,
            values,
            value_width,
            relative_bias,
            Some(Selection::Mass(budget)),
        )
    }

    fn forward_selected(
        &mut self,
        query: &[f32],
        keys: [&[f32]; 2],
        values: [&[f32]; 2],
        value_width: usize,
        relative_bias: &[f32],
        selection: Option<Selection>,
    ) -> Result<&[f32], AttentionError> {
        let width = query.len();
        if width == 0 || value_width == 0 || keys.iter().all(|span| span.is_empty())
            || keys.iter().zip(values).any(|(key, value)| {
                !key.len().is_multiple_of(width)
                    || (key.len() / width).checked_mul(value_width) != Some(value.len())
            })
        {
            return Err(AttentionError::Shape);
        }
        finite(query)?;
        finite(relative_bias)?;
        for span in keys.into_iter().chain(values) {
            finite(span)?;
        }
        let scale = (width as f64).sqrt().recip();
        self.weights.clear();
        for span in keys {
            self.weights.extend(span.chunks_exact(width).map(|key| dot(query, key) * scale));
        }
        add_relative_bias(&mut self.weights, relative_bias);
        self.selected.clear();
        if let Some(selection) = selection {
            selection.apply(&mut self.weights, &mut self.selected);
        }
        softmax(&mut self.weights);
        self.result.resize(value_width, 0.0);
        self.result.fill(0.0);
        let first = values[0].len() / value_width;
        if self.selected.is_empty() {
            for (span, weights) in values.into_iter().zip([
                &self.weights[..first], &self.weights[first..],
            ]) {
                accumulate_values(weights, span.chunks_exact(value_width), &mut self.result);
            }
        } else {
            let rows = self.selected.iter().map(|&index| {
                let (span, row) = if index < first { (values[0], index) } else { (values[1], index - first) };
                let start = row * value_width;
                &span[start..start + value_width]
            });
            accumulate_values(&self.weights, rows, &mut self.result);
        }
        self.output.clear();
        self.output.extend(self.result.iter().map(|&value| value as f32));
        finite(&self.output)?;
        Ok(&self.output)
    }
}

fn add_relative_bias(weights: &mut [f64], relative_bias: &[f32]) {
    if !relative_bias.is_empty() {
        for (distance, weight) in weights.iter_mut().rev().enumerate() {
            *weight += relative_bias_at(relative_bias, distance);
        }
    }
}

fn relative_bias_at(relative_bias: &[f32], distance: usize) -> f64 {
    relative_bias.get(distance).or_else(|| relative_bias.last()).copied().map_or(0.0, f64::from)
}

fn softmax(weights: &mut [f64]) {
    if let [weight] = weights {
        *weight = 1.0;
        return;
    }
    let maximum = weights.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mut total = 0.0;
    for weight in &mut *weights {
        *weight = (*weight - maximum).exp();
        total += *weight;
    }
    for weight in weights {
        *weight /= total;
    }
}

fn accumulate_values<'a>(
    weights: &[f64],
    values: impl Iterator<Item = &'a [f32]>,
    result: &mut [f64],
) {
    for (&weight, row) in weights.iter().zip(values) {
        for (sum, &feature) in result.iter_mut().zip(row) {
            *sum += weight * f64::from(feature);
        }
    }
}

fn dot(left: &[f32], right: &[f32]) -> f64 {
    left.iter()
        .zip(right)
        .map(|(&left, &right)| f64::from(left) * f64::from(right))
        .sum()
}

pub(in crate::compute) fn finite(values: &[f32]) -> Result<(), AttentionError> {
    if values.iter().all(|value| value.is_finite()) {
        Ok(())
    } else {
        Err(AttentionError::NonFinite)
    }
}

fn into_f32(values: Vec<f64>) -> Result<Vec<f32>, AttentionError> {
    let output: Vec<f32> = values.into_iter().map(|value| value as f32).collect();
    finite(&output)?;
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn score_margin_uses_chronological_spans_and_clamps_bias() {
        let keys = [&[2.0][..], &[1.0, -1.0][..]];
        let margin = AttentionRow::score_margin(&[1.0], keys, &[0.0, 6.0], 1)
            .unwrap().unwrap();
        assert_eq!(margin.max_abs_content, 2.0);
        assert_eq!(margin.min_bias_gap, 0.0);
        assert_eq!(margin.min_score_gap, -1.0);
        assert_eq!(margin.bias_only_margin(), -4.0);
        assert!(AttentionRow::score_margin(&[1.0], keys, &[], 3).unwrap().is_none());
    }

    #[test]
    fn newest_query_matches_a_contiguous_tape_at_each_split() {
        let query = [0.2, -0.5];
        let keys = [0.1, 0.6, -0.2, 0.4, 0.9, 0.8];
        let values = [5.0, -2.0, 3.0, 4.0, -5.0, 10.0, 3.0, 2.0, -7.0];
        let bias = [0.4, -0.1];
        let expected = Attention::forward_with_relative_bias(
            &query, &keys, &values, 2, 3, 2, &bias,
        ).unwrap();
        let mut row = AttentionRow::default();
        for split in 0..=3 {
            let (k0, k1) = keys.split_at(split * 2);
            let (v0, v1) = values.split_at(split * 3);
            assert_eq!(row.forward(&query, [k0, k1], [v0, v1], 3, &bias).unwrap(), expected.output());
            assert_eq!(
                row.forward(&query, [k0, k1], [v1, v0], 3, &bias),
                Err(AttentionError::Shape),
            );
        }
    }

    #[test]
    fn sliding_causal_matches_independent_windows_and_gradients() {
        let q = [0.2, 0.3, -0.5, 0.4, 0.6, -0.8];
        let k = [0.1, 0.6, -0.2, 0.4, 0.9, 0.8, 0.3, -0.6, 0.2, 0.1, 0.3, 0.4];
        let v = [5.0, -2.0, 3.0, 4.0, -5.0, 10.0];
        let seed = [0.3, -0.7, 0.6];
        let bias = [0.4, -0.1];
        let mask = AttentionMask::SlidingCausal {
            query_offset: 2,
            window: NonZeroUsize::new(2).unwrap(),
        };
        let tape = Attention::forward_with_score_bias(&q, &k, &v, 2, 1, mask, &bias).unwrap();
        let (actual, actual_bias) = tape.backward_with_relative_bias(&seed).unwrap();
        let mut dk = [0.0; 12];
        let mut dv = [0.0; 6];
        let mut db = [0.0; 2];
        for (row, &row_seed) in seed.iter().enumerate() {
            let start = row + 1;
            let end = start + 2;
            let q_start = row * 2;
            let q_end = q_start + 2;
            let separate = Attention::forward_with_relative_bias(
                &q[q_start..q_end],
                &k[2 * start..2 * end],
                &v[start..end],
                2,
                1,
                1,
                &bias,
            )
            .unwrap();
            assert_eq!(tape.output()[row], separate.output()[0]);
            let (gradients, bias) = separate.backward_with_relative_bias(&[row_seed]).unwrap();
            assert_eq!(actual.query[q_start..q_end], gradients.query);
            for (total, gradient) in dk[2 * start..2 * end].iter_mut().zip(gradients.key) {
                *total += gradient;
            }
            for (total, gradient) in dv[start..end].iter_mut().zip(gradients.value) {
                *total += gradient;
            }
            for (total, gradient) in db.iter_mut().zip(bias) {
                *total += gradient;
            }
        }
        for (actual, expected) in [
            (actual.key, &dk[..]),
            (actual.value, &dv[..]),
            (actual_bias, &db[..]),
        ] {
            for (&actual, &expected) in actual.iter().zip(expected) {
                assert!((actual - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn causal_relative_bias_matches_offset_and_finite_differences() {
        let query = [0.2, 0.3, -0.5, 0.4];
        let key = [0.1, 0.6, -0.2, 0.4, 0.9, 0.8, 0.3, -0.6];
        let value = [5.0, -2.0, 3.0, 500.0];
        let seed = [0.3, -0.7];
        let bias = [0.4, -0.1];
        let forward = |bias: &[f32]| {
            Attention::forward_with_relative_bias(&query, &key, &value, 2, 1, 1, bias).unwrap()
        };
        let tape = forward(&bias);
        let (gradients, bias_gradient) = tape.backward_with_relative_bias(&seed).unwrap();
        assert_eq!(gradients, tape.backward(&seed).unwrap());
        assert_eq!(gradients.value[3], 0.0);
        let decode = Attention::forward_with_relative_bias(
            &query[2..],
            &key[..6],
            &value[..3],
            2,
            1,
            2,
            &bias,
        )
        .unwrap();
        assert_eq!(&tape.output()[1..], decode.output());

        let plain = Attention::forward(
            &query,
            &key,
            &value,
            2,
            1,
            AttentionMask::Causal { query_offset: 1 },
        )
        .unwrap();
        assert_eq!(plain.output(), forward(&[0.0, 0.0]).output());

        for (index, &analytic) in bias_gradient.iter().enumerate() {
            let epsilon = 0.001;
            let mut plus = bias;
            let mut minus = bias;
            plus[index] += epsilon;
            minus[index] -= epsilon;
            let measured = (dot(forward(&plus).output(), &seed)
                - dot(forward(&minus).output(), &seed))
                / (2.0 * f64::from(epsilon));
            assert!((f64::from(analytic) - measured).abs() < 1e-4);
        }
    }

    #[test]
    fn causal_prefix_matches_offset_decode_and_ignores_future_values() {
        let q = [0.2, 0.3, -0.5, 0.4];
        let k = [0.1, 0.6, -0.2, 0.4, 0.9, 0.8];
        let v = [5.0, -2.0, 1000.0];
        let prefix =
            Attention::forward(&q, &k, &v, 2, 1, AttentionMask::Causal { query_offset: 0 })
                .unwrap();
        let decode = Attention::forward(
            &q[2..],
            &k[..4],
            &v[..2],
            2,
            1,
            AttentionMask::Causal { query_offset: 1 },
        )
        .unwrap();
        assert_eq!(prefix.output()[0], 5.0);
        assert_eq!(&prefix.output()[1..], decode.output());
        let gradients = prefix.backward(&[1.0, 1.0]).unwrap();
        assert_eq!(&gradients.key[4..], &[0.0, 0.0]);
        assert_eq!(gradients.value[2], 0.0);
    }

    #[test]
    fn attention_backward_matches_finite_differences() {
        let parameters = [
            vec![0.4, 0.7, -0.2, 0.6],
            vec![0.2, 0.1, 0.9, -0.8, 0.3, 0.2],
            vec![0.1, -0.4, -0.4, 0.9, 0.9, 0.1],
        ];
        let seed = [0.5, -0.2, 0.7, 0.4];
        for mask in [
            AttentionMask::Full,
            AttentionMask::Causal { query_offset: 1 },
        ] {
            let forward = |p: &[Vec<f32>; 3]| {
                let output = Attention::forward(&p[0], &p[1], &p[2], 2, 2, mask).unwrap();
                dot(output.output(), &seed)
            };
            let attention =
                Attention::forward(&parameters[0], &parameters[1], &parameters[2], 2, 2, mask)
                    .unwrap();
            let gradient = attention.backward(&seed).unwrap();
            for (group, derivatives) in [gradient.query, gradient.key, gradient.value]
                .iter()
                .enumerate()
            {
                for (index, &expected) in derivatives.iter().enumerate() {
                    let mut plus = parameters.clone();
                    let mut minus = parameters.clone();
                    let epsilon = 1e-3_f32;
                    plus[group][index] += epsilon;
                    minus[group][index] -= epsilon;
                    let numeric = (forward(&plus) - forward(&minus)) / f64::from(2.0 * epsilon);
                    assert!((numeric - f64::from(expected)).abs() < 5e-5);
                }
            }
        }
    }

    #[test]
    fn stable_with_large_logits_and_rejects_bad_offsets() {
        let q = [f32::MAX];
        let k = [f32::MAX, -f32::MAX];
        let v = [3.0, 7.0];
        let result = Attention::forward(&q, &k, &v, 1, 1, AttentionMask::Full).unwrap();
        assert_eq!(result.output(), &[3.0]);
        assert!(
            Attention::forward(
                &q,
                &k,
                &v,
                1,
                1,
                AttentionMask::Causal {
                    query_offset: usize::MAX
                }
            )
            .is_err()
        );
    }
}
