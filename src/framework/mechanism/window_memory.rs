use super::{Effects, Mechanism};
use crate::compute::tensor::attention::{AttentionError, KeyValueWindow};
use std::{num::NonZeroUsize, rc::Rc};

/// Owned projections to append to a window.
pub struct KeyValueRow {
    pub key: Vec<f32>,
    pub value: Vec<f32>,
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
