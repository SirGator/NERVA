use super::AttentionError;
use std::{alloc::Layout, num::NonZeroUsize};

/// Host storage for the newest key/value rows, independent of how they are read.
#[derive(Clone, Debug)]
pub struct KeyValueWindow {
    keys: Vec<f32>,
    values: Vec<f32>,
    key_width: usize,
    value_width: usize,
    capacity: NonZeroUsize,
    next: usize,
}

impl KeyValueWindow {
    pub fn new(
        capacity: NonZeroUsize,
        key_width: usize,
        value_width: usize,
    ) -> Result<Self, AttentionError> {
        for width in [key_width, value_width] {
            let count = width
                .checked_mul(capacity.get())
                .ok_or(AttentionError::Shape)?;
            if count == 0 || Layout::array::<f32>(count).is_err() {
                return Err(AttentionError::Shape);
            }
        }
        Ok(Self {
            keys: Vec::new(),
            values: Vec::new(),
            key_width,
            value_width,
            capacity,
            next: 0,
        })
    }

    pub fn len(&self) -> usize {
        self.keys.len() / self.key_width
    }

    pub fn is_empty(&self) -> bool {
        self.keys.is_empty()
    }

    pub fn clear(&mut self) {
        self.keys.clear();
        self.values.clear();
        self.next = 0;
    }

    /// Append a row, evicting the oldest row when the window is full.
    /// Invalid widths leave both buffers unchanged.
    pub fn push(&mut self, key: &[f32], value: &[f32]) -> Result<(), AttentionError> {
        if key.len() != self.key_width || value.len() != self.value_width {
            return Err(AttentionError::Shape);
        }
        if self.len() < self.capacity.get() {
            self.keys.extend_from_slice(key);
            self.values.extend_from_slice(value);
        } else {
            let key_offset = self.next * self.key_width;
            let value_offset = self.next * self.value_width;
            self.keys[key_offset..key_offset + self.key_width].copy_from_slice(key);
            self.values[value_offset..value_offset + self.value_width].copy_from_slice(value);
        }
        self.next += 1;
        if self.next == self.capacity.get() {
            self.next = 0;
        }
        Ok(())
    }

    /// Two contiguous segments per buffer, in chronological order.
    pub fn segments(&self) -> KeyValueSegments<'_> {
        let start = if self.len() == self.capacity.get() {
            self.next
        } else {
            0
        };
        let (key_head, key_tail) = self.keys.split_at(start * self.key_width);
        let (value_head, value_tail) = self.values.split_at(start * self.value_width);
        KeyValueSegments {
            keys: [key_tail, key_head],
            values: [value_tail, value_head],
        }
    }

    /// Exact positional lookup where age zero identifies the newest row.
    pub fn get(&self, age: usize) -> Option<(&[f32], &[f32])> {
        if age >= self.len() {
            return None;
        }
        let distance = age + 1;
        let slot = if distance <= self.next {
            self.next - distance
        } else {
            self.capacity.get() - (distance - self.next)
        };
        let key = slot * self.key_width;
        let value = slot * self.value_width;
        Some((
            &self.keys[key..key + self.key_width],
            &self.values[value..value + self.value_width],
        ))
    }
}

pub struct KeyValueSegments<'a> {
    pub keys: [&'a [f32]; 2],
    pub values: [&'a [f32]; 2],
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;

    #[test]
    fn varying_capacities_match_chronological_reference() {
        for capacity in 1..=5 {
            let mut window =
                KeyValueWindow::new(NonZeroUsize::new(capacity).unwrap(), 1, 2).unwrap();
            let mut reference = VecDeque::new();
            for index in 0..16 {
                let key = [index as f32];
                let value = [index as f32 + 0.25, index as f32 + 0.5];
                window.push(&key, &value).unwrap();
                reference.push_back((key, value));
                if reference.len() > capacity {
                    reference.pop_front();
                }
                let segments = window.segments();
                assert_eq!(
                    segments.keys.concat(),
                    reference
                        .iter()
                        .flat_map(|(key, _)| *key)
                        .collect::<Vec<_>>()
                );
                assert_eq!(
                    segments.values.concat(),
                    reference
                        .iter()
                        .flat_map(|(_, value)| *value)
                        .collect::<Vec<_>>()
                );
                for (age, (key, value)) in reference.iter().rev().enumerate() {
                    assert_eq!(window.get(age), Some((key.as_slice(), value.as_slice())));
                }
                assert_eq!(window.get(reference.len()), None);
                assert_eq!(window.push(&key, &[]), Err(AttentionError::Shape));
                assert_eq!(window.get(0), Some((key.as_slice(), value.as_slice())));
            }
            window.clear();
            assert!(window.is_empty());
            assert_eq!(window.get(0), None);
        }
    }
}
