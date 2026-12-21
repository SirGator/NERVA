use super::{
    CallCotangents, CompressionError, Effects, Mechanism, PortCotangent, PortRegistry,
    RegistrationError,
    compression::{finite, operation_error},
};
use std::num::NonZeroUsize;

/// Selected values and original positions, stored in coordinate order.
#[derive(Clone, Debug, PartialEq)]
pub struct SparseRow {
    width: usize,
    entries: Vec<(usize, f32)>,
}

impl SparseRow {
    pub fn entries(&self) -> &[(usize, f32)] {
        &self.entries
    }

    pub fn original_width(&self) -> usize {
        self.width
    }

    fn scatter(&self, values: impl IntoIterator<Item = f32>) -> Result<Vec<f32>, CompressionError> {
        let mut dense = vec![0.0; self.width];
        for (&(index, _), value) in self.entries.iter().zip(values) {
            dense[index] = finite(value)?;
        }
        Ok(dense)
    }
}

/// Keep at most k coordinates ranked by absolute value, breaking ties in
/// favor of the smaller original index.
#[derive(Clone, Copy, Debug)]
pub struct TopK(pub NonZeroUsize);

impl TopK {
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<Vec<f32>, _>(name, self, |selector, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    selector
                        .backward(call.output, seed.get::<Vec<f32>>()?)
                        .map(PortCotangent::new)
                        .map_err(operation_error)
                })
                .transpose()?;
            Ok(CallCotangents {
                input,
                previous_state: None,
                parameters: None,
            })
        })
    }

    /// The local derivative holds recorded coordinates fixed.
    pub fn backward(
        self,
        recorded: &SparseRow,
        seed: &[f32],
    ) -> Result<Vec<f32>, CompressionError> {
        if seed.len() != recorded.entries.len() {
            return Err(CompressionError::Shape);
        }
        recorded.scatter(seed.iter().copied())
    }
}

impl Mechanism for TopK {
    type Input = [f32];
    type Output = SparseRow;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &[f32], _: &()) -> Result<(SparseRow, ()), CompressionError> {
        if !row.iter().all(|value| value.is_finite()) {
            return Err(CompressionError::NonFinite);
        }
        let mut indices: Vec<_> = (0..row.len()).collect();
        let k = self.0.get();
        if k < indices.len() {
            indices.select_nth_unstable_by(k, |&left, &right| {
                row[right]
                    .abs()
                    .total_cmp(&row[left].abs())
                    .then_with(|| left.cmp(&right))
            });
            indices.truncate(k);
            indices.sort_unstable();
        }
        let entries = indices
            .into_iter()
            .map(|index| (index, row[index]))
            .collect();
        Ok((
            SparseRow {
                width: row.len(),
                entries,
            },
            (),
        ))
    }
}

/// Restore the selected coordinates and write zero to every discarded position.
#[derive(Clone, Copy, Debug)]
pub struct ScatterSelected;

impl ScatterSelected {
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<SparseRow, _>(name, self, |decoder, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    decoder
                        .backward(call.input, seed.get::<Vec<f32>>()?)
                        .map(PortCotangent::new)
                        .map_err(operation_error)
                })
                .transpose()?;
            Ok(CallCotangents {
                input,
                previous_state: None,
                parameters: None,
            })
        })
    }

    pub fn backward(
        self,
        recorded: &SparseRow,
        seed: &[f32],
    ) -> Result<Vec<f32>, CompressionError> {
        if seed.len() != recorded.width {
            return Err(CompressionError::Shape);
        }
        if !seed.iter().all(|value| value.is_finite()) {
            return Err(CompressionError::NonFinite);
        }
        Ok(recorded
            .entries
            .iter()
            .map(|&(index, _)| seed[index])
            .collect())
    }
}

impl Mechanism for ScatterSelected {
    type Input = SparseRow;
    type Output = Vec<f32>;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &SparseRow, _: &()) -> Result<(Vec<f32>, ()), CompressionError> {
        Ok((
            row.scatter(row.entries.iter().map(|&(_, value)| value))?,
            (),
        ))
    }
}
