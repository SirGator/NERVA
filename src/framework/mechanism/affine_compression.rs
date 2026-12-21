use super::{
    CallCotangents, CompressionError, Effects, Mechanism, PortCotangent, PortRegistry,
    RegistrationError,
    compression::{finite, operation_error},
};
use std::num::NonZeroUsize;

/// Consecutive block means and slopes. A singleton stores only its mean.
#[derive(Clone, Debug, PartialEq)]
pub struct AffineBlockRow {
    coefficients: Vec<f32>,
    width: usize,
    block: NonZeroUsize,
}

impl AffineBlockRow {
    pub fn coefficients(&self) -> &[f32] {
        &self.coefficients
    }

    pub fn original_width(&self) -> usize {
        self.width
    }
}

fn axis(len: usize) -> impl Iterator<Item = f64> {
    let span = len.saturating_sub(1) as f64;
    let scale = 2.0 / span.max(1.0);
    (0..len).map(move |index| (index as f64 - span / 2.0) * scale)
}

fn axis_energy(len: usize) -> f64 {
    let n = len as f64;
    // Sum of squares of equally spaced coordinates from -1 to 1.
    n * (n + 1.0) / (3.0 * (n - 1.0))
}

fn moments(block: &[f32]) -> (f64, f64) {
    block
        .iter()
        .zip(axis(block.len()))
        .fold((0.0, 0.0), |(sum, moment), (&value, position)| {
            let value = f64::from(value);
            (sum + value, moment + value * position)
        })
}

/// Least-squares projection onto a constant and a linear trend in each
/// block. The slope multiplies a centered axis spanning [-1, 1].
#[derive(Clone, Copy, Debug)]
pub struct BlockAffine(pub NonZeroUsize);

impl BlockAffine {
    pub fn encoded_width(self, width: usize) -> usize {
        let block = self.0.get();
        (width / block) * block.min(2) + (width % block).min(2)
    }

    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<Vec<f32>, _>(name, self, |encoder, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    encoder
                        .backward(call.input.len(), seed.get::<Vec<f32>>()?)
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

    pub fn backward(self, width: usize, seed: &[f32]) -> Result<Vec<f32>, CompressionError> {
        if seed.len() != self.encoded_width(width) {
            return Err(CompressionError::Shape);
        }
        let mut output = Vec::with_capacity(width);
        let mut seed = seed;
        for start in (0..width).step_by(self.0.get()) {
            let len = (width - start).min(self.0.get());
            let (block, rest) = seed.split_at(len.min(2));
            seed = rest;
            let mean = f64::from(block[0]) / len as f64;
            let slope = block
                .get(1)
                .map_or(0.0, |&seed| f64::from(seed) / axis_energy(len));
            for position in axis(len) {
                output.push(finite((mean + slope * position) as f32)?);
            }
        }
        Ok(output)
    }
}

impl Mechanism for BlockAffine {
    type Input = [f32];
    type Output = AffineBlockRow;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &[f32], _: &()) -> Result<(AffineBlockRow, ()), CompressionError> {
        let mut coefficients = Vec::with_capacity(self.encoded_width(row.len()));
        for block in row.chunks(self.0.get()) {
            let len = block.len();
            let (sum, moment) = moments(block);
            coefficients.push(finite((sum / len as f64) as f32)?);
            if len > 1 {
                coefficients.push(finite((moment / axis_energy(len)) as f32)?);
            }
        }
        Ok((
            AffineBlockRow {
                coefficients,
                width: row.len(),
                block: self.0,
            },
            (),
        ))
    }
}

/// Reconstruct the fitted affine function on each original block.
#[derive(Clone, Copy, Debug)]
pub struct BlockAffineReconstruct;

impl BlockAffineReconstruct {
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<AffineBlockRow, _>(name, self, |decoder, call| {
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
        row: &AffineBlockRow,
        seed: &[f32],
    ) -> Result<Vec<f32>, CompressionError> {
        if row.width != seed.len() {
            return Err(CompressionError::Shape);
        }
        let mut output = Vec::with_capacity(row.coefficients.len());
        for block in seed.chunks(row.block.get()) {
            let (sum, moment) = moments(block);
            output.push(finite(sum as f32)?);
            if block.len() > 1 {
                output.push(finite(moment as f32)?);
            }
        }
        Ok(output)
    }
}

impl Mechanism for BlockAffineReconstruct {
    type Input = AffineBlockRow;
    type Output = Vec<f32>;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &AffineBlockRow, _: &()) -> Result<(Vec<f32>, ()), CompressionError> {
        let mut expanded = Vec::with_capacity(row.width);
        let mut coefficients = row.coefficients.as_slice();
        for start in (0..row.width).step_by(row.block.get()) {
            let len = (row.width - start).min(row.block.get());
            let (block, rest) = coefficients.split_at(len.min(2));
            coefficients = rest;
            let mean = f64::from(block[0]);
            let slope = f64::from(block.get(1).copied().unwrap_or(0.0));
            for position in axis(len) {
                expanded.push(finite((mean + slope * position) as f32)?);
            }
        }
        Ok((expanded, ()))
    }
}
