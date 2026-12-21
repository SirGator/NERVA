use super::{Effects, Mechanism};
use crate::compute::tensor::attention::{
    AttentionError, AttentionRow, DiscardedMassBudget, KeyValueWindow,
};
use std::{num::NonZeroUsize, rc::Rc};

/// Query and immutable cache snapshot supplied by upstream plan ports.
pub struct WindowAttentionInput {
    pub query: Vec<f32>,
    pub window: Rc<KeyValueWindow>,
}

/// Selection applied after computing scores for the visible window.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum WindowAttentionSelection {
    Dense,
    TopK(NonZeroUsize),
    Mass(DiscardedMassBudget),
}

/// Read-only causal attention over a KV window, using the CPU tensor kernel.
/// A join can pair a query projection with the output of `WindowMemory`.
pub struct WindowAttention {
    selection: WindowAttentionSelection,
    relative_bias: Vec<f32>,
}

impl WindowAttention {
    pub fn new(
        selection: WindowAttentionSelection,
        relative_bias: Vec<f32>,
    ) -> Result<Self, AttentionError> {
        if relative_bias.iter().any(|bias| !bias.is_finite()) {
            return Err(AttentionError::NonFinite);
        }
        Ok(Self {
            selection,
            relative_bias,
        })
    }
}

impl Mechanism for WindowAttention {
    type Input = WindowAttentionInput;
    type Output = Vec<f32>;
    type State = ();
    type Error = AttentionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), Self::Error> {
        Ok(())
    }

    fn transition(
        &self,
        input: &WindowAttentionInput,
        _: &(),
    ) -> Result<(Vec<f32>, ()), Self::Error> {
        let (key, value) = input.window.get(0).ok_or(AttentionError::Shape)?;
        if input.query.len() != key.len() {
            return Err(AttentionError::Shape);
        }
        let segments = input.window.segments();
        let query = &input.query;
        let width = value.len();
        let bias = &self.relative_bias;
        let mut row = AttentionRow::default();
        let output = match self.selection {
            WindowAttentionSelection::Dense => {
                row.forward(query, segments.keys, segments.values, width, bias)?
            }
            WindowAttentionSelection::TopK(keys) => {
                row.forward_top_k(query, segments.keys, segments.values, width, bias, keys)?
            }
            WindowAttentionSelection::Mass(budget) => row.forward_with_mass_budget(
                query,
                segments.keys,
                segments.values,
                width,
                bias,
                budget,
            )?,
        };
        Ok((output.to_vec(), ()))
    }
}
