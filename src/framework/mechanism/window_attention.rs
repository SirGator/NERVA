use super::{
    CallCotangents, CotangentError, Effects, Mechanism, PortCotangent, PortGradient, PortRegistry,
    PortRunError, RegisteredBackwardError, RegistrationError, WindowMemoryGradient,
};
use crate::compute::tensor::attention::{
    Attention, AttentionError, AttentionGradients, AttentionMask, AttentionRow,
    DiscardedMassBudget, KeyValueWindow, MassAttention, TopKAttention,
};
use std::{num::NonZeroUsize, rc::Rc};

/// Query and immutable cache snapshot supplied by upstream plan ports.
pub struct WindowAttentionInput {
    pub query: Vec<f32>,
    pub window: Rc<KeyValueWindow>,
}

/// Cotangent for the query projection and read-only cache snapshot.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowAttentionGradient {
    pub query: Vec<f32>,
    pub window: WindowMemoryGradient,
}

impl PortGradient for WindowAttentionGradient {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        let mut result = self.clone();
        result.query.accumulate(&contribution.query)?;
        result.window.accumulate(&contribution.window)?;
        *self = result;
        Ok(())
    }
}

impl WindowAttentionInput {
    /// Registers a join pairing a query port with a cache snapshot, and
    /// splits the readout cotangent back into the two source ports.
    pub fn register_join(
        registry: &mut PortRegistry<'_, AttentionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_join_with_pullback(
            name,
            |query: &Vec<f32>, window: &Rc<KeyValueWindow>| {
                Ok(Self {
                    query: query.clone(),
                    window: Rc::clone(window),
                })
            },
            |_, _, _, output| {
                let cotangent = output.get::<WindowAttentionGradient>()?;
                Ok([
                    Some(PortCotangent::new(cotangent.query.clone())),
                    Some(PortCotangent::new(cotangent.window.clone())),
                ])
            },
        )
    }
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

    #[cfg(feature = "training")]
    pub(crate) fn relative_bias(&self) -> &[f32] {
        &self.relative_bias
    }

    /// Registers the readout with a pullback through its selected keys.
    /// Relative bias is fixed configuration in the declarative adapter.
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, AttentionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<WindowAttentionInput, _>(name, self, |mechanism, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    mechanism
                        .backward(call.input, seed.get::<Vec<f32>>()?, false)
                        .map(|(input, _)| PortCotangent::new(input))
                        .map_err(|error| {
                            RegisteredBackwardError::ForwardValue(PortRunError::Operation(error))
                        })
                })
                .transpose()?;
            Ok(CallCotangents {
                input,
                previous_state: None,
                parameters: None,
            })
        })
    }

    pub(crate) fn backward(
        &self,
        input: &WindowAttentionInput,
        seed: &[f32],
        train_bias: bool,
    ) -> Result<(WindowAttentionGradient, Vec<f32>), AttentionError> {
        let (key, value) = input.window.get(0).ok_or(AttentionError::Shape)?;
        if input.query.len() != key.len() {
            return Err(AttentionError::Shape);
        }
        let segments = input.window.segments();
        let keys = segments.keys.concat();
        let values = segments.values.concat();
        let query = &input.query;
        let (key_width, value_width) = (key.len(), value.len());
        let mask = AttentionMask::Causal {
            query_offset: input.window.len() - 1,
        };
        let bias = &self.relative_bias;
        let tape = match self.selection {
            WindowAttentionSelection::Dense => Attention::forward_with_score_bias(
                query,
                &keys,
                &values,
                key_width,
                value_width,
                mask,
                bias,
            )?,
            WindowAttentionSelection::TopK(count) => Attention::forward_top_k(
                query,
                &keys,
                &values,
                key_width,
                value_width,
                TopKAttention {
                    mask,
                    relative_bias: bias,
                    keys: count,
                },
            )?,
            WindowAttentionSelection::Mass(budget) => Attention::forward_with_mass_budget(
                query,
                &keys,
                &values,
                key_width,
                value_width,
                MassAttention {
                    mask,
                    relative_bias: bias,
                    budget,
                },
            )?,
        };
        let (gradients, bias) = if train_bias {
            tape.backward_with_relative_bias(seed)?
        } else {
            (tape.backward(seed)?, Vec::new())
        };
        let AttentionGradients { query, key, value } = gradients;
        Ok((
            WindowAttentionGradient {
                query,
                window: WindowMemoryGradient {
                    keys: key,
                    values: value,
                },
            },
            bias,
        ))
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
