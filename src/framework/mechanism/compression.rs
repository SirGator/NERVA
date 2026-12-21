use super::{
    CallCotangents, Effects, Mechanism, PortCotangent, PortRegistry, PortRunError,
    RegisteredBackwardError, RegistrationError,
};
use std::{error::Error, fmt, num::NonZeroUsize};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CompressionError {
    Shape,
    NonFinite,
}

impl fmt::Display for CompressionError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(match self {
            Self::Shape => "compression cotangent has the wrong length",
            Self::NonFinite => "compression requires finite input and output",
        })
    }
}

impl Error for CompressionError {}

/// One mean per consecutive block, with the original width retained for decoding.
#[derive(Clone, Debug, PartialEq)]
pub struct CompressedRow {
    means: Vec<f32>,
    width: usize,
    block: NonZeroUsize,
}

impl CompressedRow {
    pub fn means(&self) -> &[f32] {
        &self.means
    }

    pub fn original_width(&self) -> usize {
        self.width
    }
}

/// Compress consecutive blocks by their mean, including short final blocks.
#[derive(Clone, Copy, Debug)]
pub struct BlockMean(pub NonZeroUsize);

impl BlockMean {
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<Vec<f32>, _>(name, self, |encoder, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    let seed = seed.get::<Vec<f32>>()?;
                    encoder
                        .backward(call.input.len(), seed)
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
        let block = self.0.get();
        if width.div_ceil(block) != seed.len() {
            return Err(CompressionError::Shape);
        }
        let mut output = Vec::new();
        for (index, &value) in seed.iter().enumerate() {
            let count = (width - index * block).min(block);
            output.extend(std::iter::repeat_n(
                finite((f64::from(value) / count as f64) as f32)?,
                count,
            ));
        }
        Ok(output)
    }
}

impl Mechanism for BlockMean {
    type Input = [f32];
    type Output = CompressedRow;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &[f32], _: &()) -> Result<(CompressedRow, ()), CompressionError> {
        let means = row
            .chunks(self.0.get())
            .map(|block| {
                let sum: f64 = block.iter().map(|&value| f64::from(value)).sum();
                finite((sum / block.len() as f64) as f32)
            })
            .collect::<Result<_, _>>()?;
        Ok((
            CompressedRow {
                means,
                width: row.len(),
                block: self.0,
            },
            (),
        ))
    }
}

/// Expand each block mean to the corresponding original positions.
#[derive(Clone, Copy, Debug)]
pub struct BlockReconstruct;

impl BlockReconstruct {
    pub fn register(
        self,
        registry: &mut PortRegistry<'_, CompressionError>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<CompressedRow, _>(name, self, |decoder, call| {
            let input = call
                .output_cotangent
                .map(|seed| {
                    let seed = seed.get::<Vec<f32>>()?;
                    decoder
                        .backward(call.input, seed)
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
        input: &CompressedRow,
        seed: &[f32],
    ) -> Result<Vec<f32>, CompressionError> {
        if input.width != seed.len() {
            return Err(CompressionError::Shape);
        }
        seed.chunks(input.block.get())
            .map(|block| finite(block.iter().map(|&value| f64::from(value)).sum::<f64>() as f32))
            .collect()
    }
}

impl Mechanism for BlockReconstruct {
    type Input = CompressedRow;
    type Output = Vec<f32>;
    type State = ();
    type Error = CompressionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), CompressionError> {
        Ok(())
    }

    fn transition(&self, row: &CompressedRow, _: &()) -> Result<(Vec<f32>, ()), CompressionError> {
        let block = row.block.get();
        let mut expanded = Vec::with_capacity(row.width);
        for (index, &value) in row.means.iter().enumerate() {
            expanded.extend(std::iter::repeat_n(
                value,
                (row.width - index * block).min(block),
            ));
        }
        Ok((expanded, ()))
    }
}

pub(super) fn operation_error(
    error: CompressionError,
) -> RegisteredBackwardError<CompressionError> {
    RegisteredBackwardError::ForwardValue(PortRunError::Operation(error))
}

pub(super) fn finite(value: f32) -> Result<f32, CompressionError> {
    if value.is_finite() {
        Ok(value)
    } else {
        Err(CompressionError::NonFinite)
    }
}
