use super::{
    DifferentiableMechanism, Effects, KeyValueRow, Mechanism, MemoryError,
    memory::{finite_f32, validate_row},
};
use std::{alloc::Layout, num::NonZeroUsize, rc::Rc};

/// Read by query, optionally after storing a new association.
pub struct AssociativeInput {
    pub query: Vec<f32>,
    pub write: Option<KeyValueRow>,
}

/// A read-only, value-major snapshot of the association matrix.
/// Sharing the vector preserves its allocation across snapshots.
#[derive(Clone, Debug)]
pub struct AssociativeState(Rc<Vec<f32>>);

impl AsRef<[f32]> for AssociativeState {
    fn as_ref(&self) -> &[f32] {
        &self.0
    }
}

/// Rule for writing an association after applying retention.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssociativeWriteRule {
    /// Add the outer product of the supplied value and key.
    #[default]
    Additive,
    /// Correct the retained prediction using the residual and the smooth
    /// divisor `1 + ||key||²`. A zero key leaves only the retention step.
    Delta,
    /// Correct the retained prediction with divisor `max(1, ||key||²)`.
    /// A full-strength write replaces the addressed value for unit keys.
    /// At the clamp boundary the pullback takes the constant-side derivative.
    NormalizedDelta,
}

/// Select the matrix used to answer a query issued together with a write.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AssociativeReadOrder {
    BeforeWrite,
    #[default]
    AfterWrite,
}

/// A fixed-size linear associative memory. A read returns the product
/// of the selected matrix and the query. Without a write the query uses
/// the previous matrix unchanged.
#[derive(Clone, Copy)]
pub struct LinearAssociativeMemory {
    key_width: NonZeroUsize,
    value_width: NonZeroUsize,
    retention: f32,
    rule: AssociativeWriteRule,
    read_order: AssociativeReadOrder,
    state_width: usize,
}

impl LinearAssociativeMemory {
    pub fn new(
        key_width: NonZeroUsize,
        value_width: NonZeroUsize,
        retention: f32,
    ) -> Result<Self, MemoryError> {
        if !(0.0..=1.0).contains(&retention) {
            return Err(MemoryError::InvalidRetention { scale: 0 });
        }
        let state_width = key_width
            .get()
            .checked_mul(value_width.get())
            .filter(|&len| Layout::array::<f32>(len).is_ok())
            .ok_or(MemoryError::CapacityOverflow)?;
        Ok(Self {
            key_width,
            value_width,
            retention,
            rule: AssociativeWriteRule::Additive,
            read_order: AssociativeReadOrder::AfterWrite,
            state_width,
        })
    }

    pub fn with_write_rule(mut self, rule: AssociativeWriteRule) -> Self {
        self.rule = rule;
        self
    }

    pub fn with_read_order(mut self, read_order: AssociativeReadOrder) -> Self {
        self.read_order = read_order;
        self
    }

    fn query_state<'a>(&self, previous: &'a AssociativeState, next: &'a AssociativeState) -> &'a AssociativeState {
        match self.read_order {
            AssociativeReadOrder::BeforeWrite => previous,
            AssociativeReadOrder::AfterWrite => next,
        }
    }

    pub fn write_rule(&self) -> AssociativeWriteRule {
        self.rule
    }

    fn write_divisor(&self, key: &[f32]) -> (f64, bool) {
        let squared_norm = || key.iter().map(|&x| f64::from(x).powi(2)).sum::<f64>();
        match self.rule {
            AssociativeWriteRule::Additive => (1.0, false),
            AssociativeWriteRule::Delta => (1.0 + squared_norm(), true),
            AssociativeWriteRule::NormalizedDelta => {
                let norm = squared_norm();
                (norm.max(1.0), norm > 1.0)
            }
        }
    }

    fn write_coefficient(&self, value: f32, key: &[f32], previous: &[f32], divisor: f64) -> f64 {
        let residual = match self.rule {
            AssociativeWriteRule::Additive => f64::from(value),
            AssociativeWriteRule::Delta | AssociativeWriteRule::NormalizedDelta => {
                let prediction = previous
                    .iter()
                    .zip(key)
                    .map(|(&weight, &feature)| f64::from(weight) * f64::from(feature))
                    .sum::<f64>();
                f64::from(value) - f64::from(self.retention) * prediction
            }
        };
        residual / divisor
    }

    pub fn retention(&self) -> f32 {
        self.retention
    }

    pub fn key_width(&self) -> NonZeroUsize {
        self.key_width
    }

    pub fn value_width(&self) -> NonZeroUsize {
        self.value_width
    }

    fn write(
        &self,
        association: &KeyValueRow,
        state: &AssociativeState,
        strength: f64,
    ) -> Result<AssociativeState, MemoryError> {
        validate_row(&association.key, self.key_width.get())?;
        validate_row(&association.value, self.value_width.get())?;
        if strength == 0.0 {
            return Ok(state.clone());
        }
        let retention = if strength == 1.0 {
            f64::from(self.retention)
        } else {
            (1.0 - strength) + strength * f64::from(self.retention)
        };
        let mut next = Vec::with_capacity(self.state_width);
        let (divisor, _) = self.write_divisor(&association.key);
        for (&value, previous) in association
            .value
            .iter()
            .zip(state.0.chunks_exact(self.key_width.get()))
        {
            let write = strength * self.write_coefficient(value, &association.key, previous, divisor);
            for (&key, &coefficient) in association.key.iter().zip(previous) {
                let updated = retention.mul_add(f64::from(coefficient), write * f64::from(key));
                next.push(finite_f32(updated)?);
            }
        }
        Ok(AssociativeState(Rc::new(next)))
    }

    fn advance_with_strength(
        &self,
        input: &AssociativeInput,
        state: &AssociativeState,
        strength: f64,
    ) -> Result<AssociativeState, MemoryError> {
        if !(0.0..=1.0).contains(&strength) {
            return Err(MemoryError::InvalidWriteStrength);
        }
        validate_row(&input.query, self.key_width.get())?;
        if state.0.len() != self.state_width {
            return Err(MemoryError::StateWidth {
                expected: self.state_width,
                actual: state.0.len(),
            });
        }
        match &input.write {
            Some(association) => self.write(association, state, strength),
            None => Ok(state.clone()),
        }
    }

    fn transition_with_strength(
        &self,
        input: &AssociativeInput,
        state: &AssociativeState,
        strength: f64,
    ) -> Result<(Vec<f32>, AssociativeState), MemoryError> {
        let next = self.advance_with_strength(input, state, strength)?;
        let output = self.query_state(state, &next)
            .0
            .chunks_exact(self.key_width.get())
            .map(|row| {
                let sum = row
                    .iter()
                    .zip(&input.query)
                    .map(|(&coefficient, &query)| f64::from(coefficient) * f64::from(query))
                    .sum::<f64>();
                finite_f32(sum)
            })
            .collect::<Result<_, _>>()?;
        Ok((output, next))
    }
}

impl Mechanism for LinearAssociativeMemory {
    type Input = AssociativeInput;
    type Output = Vec<f32>;
    type State = AssociativeState;
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(AssociativeState(Rc::new(vec![0.0; self.state_width])))
    }

    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        self.transition_with_strength(input, state, 1.0)
    }
}

/// Gradients for the projections written at this step.
#[derive(Debug, PartialEq)]
pub struct AssociationWriteGradients {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
    pub retention: f32,
}

/// Gradients of one read and optional write. The state gradient uses the
/// same value-major layout as the forward association matrix.
#[derive(Debug, PartialEq)]
pub struct AssociativeGradients {
    pub query: Vec<f32>,
    pub previous_state: Vec<f32>,
    pub write: Option<AssociationWriteGradients>,
}

impl DifferentiableMechanism for LinearAssociativeMemory {
    type OutputCotangent = [f32];
    type StateCotangent = [f32];
    type Gradients = AssociativeGradients;

    fn previous_state_cotangent(gradients: &Self::Gradients) -> &[f32] {
        &gradients.previous_state
    }

    fn backward(
        &self,
        input: &AssociativeInput,
        previous: &AssociativeState,
        output_cotangent: &[f32],
        next_state_cotangent: &[f32],
    ) -> Result<Self::Gradients, MemoryError> {
        Ok(self.backward_with_strength(input, previous, output_cotangent, next_state_cotangent, None)?.0)
    }
}

impl LinearAssociativeMemory {
    fn backward_with_strength(
        &self,
        input: &AssociativeInput,
        previous: &AssociativeState,
        output_cotangent: &[f32],
        next_state_cotangent: &[f32],
        strength: Option<f32>,
    ) -> Result<(AssociativeGradients, f32), MemoryError> {
        validate_row(output_cotangent, self.value_width.get())?;
        validate_row(next_state_cotangent, self.state_width)?;
        let a = f64::from(strength.unwrap_or(1.0));
        let (_, next) = self.transition_with_strength(input, previous, a)?;
        let mut strength_gradient = 0.0;

        let query_state = self.query_state(previous, &next);
        let read_before = self.read_order == AssociativeReadOrder::BeforeWrite;
        let mut query = vec![0.0; self.key_width.get()];
        let mut state = Vec::with_capacity(self.state_width);
        for (row, &output_seed) in output_cotangent.iter().enumerate() {
            let start = row * self.key_width.get();
            let seed = f64::from(output_seed);
            for (column, accumulation) in query.iter_mut().enumerate() {
                let index = start + column;
                *accumulation += seed * f64::from(query_state.0[index]);
                let state_seed = f64::from(next_state_cotangent[index]);
                state.push(if read_before {
                    state_seed
                } else {
                    seed * f64::from(input.query[column]) + state_seed
                });
            }
        }

        let write = if let Some(association) = &input.write {
            let mut key = vec![0.0; self.key_width.get()];
            let mut value = vec![0.0; self.value_width.get()];
            let mut retention = 0.0;
            let (divisor, differentiate_divisor) = self.write_divisor(&association.key);
            let r = f64::from(self.retention);
            let width = self.key_width.get();
            for (row, (gradient, &written_value)) in
                value.iter_mut().zip(&association.value).enumerate()
            {
                let start = row * width;
                let previous_row = &previous.0[start..start + width];
                let state_row = &mut state[start..start + width];
                let write =
                    self.write_coefficient(written_value, &association.key, previous_row, divisor);
                *gradient = a * (state_row
                    .iter()
                    .zip(&association.key)
                    .map(|(&seed, &feature)| seed * f64::from(feature))
                    .sum::<f64>()
                    / divisor);
                for (column, accumulation) in key.iter_mut().enumerate() {
                    let old_weight = f64::from(previous_row[column]);
                    let feature = f64::from(association.key[column]);
                    let state_seed = state_row[column];
                    if strength.is_some() {
                        strength_gradient += state_seed * ((r - 1.0) * old_weight + write * feature);
                    }
                    let mut coefficient = a * state_seed;
                    *accumulation += coefficient * write;
                    if self.rule != AssociativeWriteRule::Additive {
                        let divisor_gradient = if differentiate_divisor { 2.0 * write * feature } else { 0.0 };
                        *accumulation -= *gradient * (r * old_weight + divisor_gradient);
                        coefficient -= *gradient * feature;
                    }
                    retention += coefficient * old_weight;
                    state_row[column] = if a == 1.0 {
                        r * coefficient
                    } else {
                        r * coefficient + (1.0 - a) * state_seed
                    };
                }
            }
            Some(AssociationWriteGradients {
                key: key.into_iter().map(finite_f32).collect::<Result<_, _>>()?,
                value: value
                    .into_iter()
                    .map(finite_f32)
                    .collect::<Result<_, _>>()?,
                retention: finite_f32(retention)?,
            })
        } else {
            None
        };

        if read_before {
            // The current query reads the previous matrix directly, so its
            // cotangent bypasses the update and never enters write gradients.
            for (row, &seed) in state.chunks_exact_mut(self.key_width.get()).zip(output_cotangent) {
                for (coefficient, &query) in row.iter_mut().zip(&input.query) {
                    *coefficient += f64::from(seed) * f64::from(query);
                }
            }
        }

        let gradients = AssociativeGradients {
            query: query
                .into_iter()
                .map(finite_f32)
                .collect::<Result<_, _>>()?,
            previous_state: state
                .into_iter()
                .map(finite_f32)
                .collect::<Result<_, _>>()?,
            write,
        };
        Ok((gradients, finite_f32(strength_gradient)?))
    }
}

/// A candidate association with a differentiable write strength in `[0, 1]`.
pub struct GatedAssociativeInput {
    pub association: AssociativeInput,
    /// An absent strength uses the ordinary full write, without a gate gradient.
    pub strength: Option<f32>,
}

/// Interpolates between preserving the previous matrix and applying the
/// configured write. Strength zero skips the matrix update. Reads use the
/// matrix selected by the configured read order, and an absent write never applies retention.
pub struct GatedAssociativeMemory(pub LinearAssociativeMemory);

impl GatedAssociativeMemory {
    /// Apply the configured write without computing a readout.
    pub fn advance_without_read(
        &self,
        input: &GatedAssociativeInput,
        state: &AssociativeState,
    ) -> Result<AssociativeState, MemoryError> {
        self.0.advance_with_strength(
            &input.association,
            state,
            f64::from(input.strength.unwrap_or(1.0)),
        )
    }
}

impl Mechanism for GatedAssociativeMemory {
    type Input = GatedAssociativeInput;
    type Output = Vec<f32>;
    type State = AssociativeState;
    type Error = MemoryError;

    fn effects(&self) -> Effects {
        self.0.effects()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        self.0.initial_state()
    }

    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        self.0.transition_with_strength(
            &input.association, state, f64::from(input.strength.unwrap_or(1.0)),
        )
    }
}

#[derive(Debug, PartialEq)]
pub struct GatedAssociativeGradients {
    pub association: AssociativeGradients,
    pub strength: f32,
}

impl DifferentiableMechanism for GatedAssociativeMemory {
    type OutputCotangent = [f32];
    type StateCotangent = [f32];
    type Gradients = GatedAssociativeGradients;

    fn previous_state_cotangent(gradients: &Self::Gradients) -> &[f32] {
        &gradients.association.previous_state
    }

    fn backward(
        &self,
        input: &Self::Input,
        previous: &Self::State,
        output_cotangent: &[f32],
        next_state_cotangent: &[f32],
    ) -> Result<Self::Gradients, Self::Error> {
        let (association, strength) = self.0.backward_with_strength(
            &input.association, previous, output_cotangent, next_state_cotangent, input.strength,
        )?;
        Ok(GatedAssociativeGradients { association, strength })
    }
}
