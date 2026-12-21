use super::{Effects, Mechanism};
use crate::compute::tensor::normalization::{Normalization, NormalizationError};

/// An affine row normalization backed by the existing CPU tensor operation.
pub struct AffineNormalization<'a> {
    pub kind: Normalization,
    pub scale: &'a [f32],
    pub bias: Option<&'a [f32]>,
    pub epsilon: f32,
}

impl Mechanism for AffineNormalization<'_> {
    type Input = [f32];
    type Output = Vec<f32>;
    type State = ();
    type Error = NormalizationError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), Self::Error> {
        self.kind
            .forward(&[], self.scale, self.bias, self.epsilon)?;
        Ok(())
    }

    fn transition(&self, input: &[f32], _: &()) -> Result<(Vec<f32>, ()), Self::Error> {
        Ok((
            self.kind
                .forward(input, self.scale, self.bias, self.epsilon)?,
            (),
        ))
    }
}
