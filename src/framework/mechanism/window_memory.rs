use super::{
    CallCotangents, CotangentError, Effects, KeyValueRow, Mechanism, PortCotangent, PortGradient,
    PortRegistry, RegisteredBackwardError, RegistrationError,
};
use crate::compute::tensor::attention::{AttentionError, KeyValueWindow};
use std::{num::NonZeroUsize, rc::Rc};

/// Key and value cotangents flattened in chronological order. A cotangent
/// for a single `KeyValueRow` contains one row in each vector.
#[derive(Clone, Debug, PartialEq)]
pub struct WindowMemoryGradient {
    pub keys: Vec<f32>,
    pub values: Vec<f32>,
}

impl PortGradient for WindowMemoryGradient {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        let mut result = self.clone();
        result.keys.accumulate(&contribution.keys)?;
        result.values.accumulate(&contribution.values)?;
        *self = result;
        Ok(())
    }
}

/// Transactional adapter for the CPU KV window. The adapter returns a
/// snapshot so later plan failures can discard writes to the window.
pub struct WindowMemory {
    empty: KeyValueWindow,
}

impl WindowMemory {
    pub fn new(
        capacity: NonZeroUsize,
        key_width: usize,
        value_width: usize,
    ) -> Result<Self, AttentionError> {
        Ok(Self {
            empty: KeyValueWindow::new(capacity, key_width, value_width)?,
        })
    }

    /// Registers the cache writer and its chronological scatter pullback.
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, AttentionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<KeyValueRow, _>(name, self, |_, call| {
            let shape = (
                call.output.len() * call.input.key.len(),
                call.output.len() * call.input.value.len(),
            );
            let mut merged = WindowMemoryGradient {
                keys: vec![0.0; shape.0],
                values: vec![0.0; shape.1],
            };
            for seed in [call.output_cotangent, call.next_state_cotangent]
                .into_iter()
                .flatten()
            {
                merged.accumulate(seed.get::<WindowMemoryGradient>()?)?;
            }

            // The newest row came from this write. Surviving older rows
            // keep their logical order, even after a physical wrap.
            let input = WindowMemoryGradient {
                keys: merged.keys.split_off(shape.0 - call.input.key.len()),
                values: merged.values.split_off(shape.1 - call.input.value.len()),
            };
            let evicted = call.previous_state.len() - (call.output.len() - 1);
            let mut previous = WindowMemoryGradient {
                keys: vec![0.0; evicted * call.input.key.len()],
                values: vec![0.0; evicted * call.input.value.len()],
            };
            previous.keys.append(&mut merged.keys);
            previous.values.append(&mut merged.values);
            Ok::<_, RegisteredBackwardError<AttentionError>>(CallCotangents {
                input: Some(PortCotangent::new(input)),
                previous_state: Some(PortCotangent::new(previous)),
                parameters: None,
            })
        })
    }
}

impl Mechanism for WindowMemory {
    type Input = KeyValueRow;
    type Output = Rc<KeyValueWindow>;
    type State = Rc<KeyValueWindow>;
    type Error = AttentionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<Self::State, Self::Error> {
        Ok(Rc::new(self.empty.clone()))
    }

    fn transition(
        &self,
        input: &KeyValueRow,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), Self::Error> {
        let mut next = state.as_ref().clone();
        next.push(&input.key, &input.value)?;
        let next = Rc::new(next);
        Ok((Rc::clone(&next), next))
    }
}
