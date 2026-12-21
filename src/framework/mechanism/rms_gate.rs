use super::{
    CotangentError, Effects, FusionError, Mechanism, PortCotangent, PortGradient, PortRegistry,
    PortRunError, RegisteredBackwardError, RegistrationError,
};

/// An input-dependent convex blend of two feature rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RmsGate {
    center: f32,
    width: f32,
}

#[derive(Debug, PartialEq)]
pub struct RmsGateGradients {
    pub signal: Vec<f32>,
    pub low: Vec<f32>,
    pub high: Vec<f32>,
    pub center: f32,
    pub width: f32,
}

/// A pair of rows supplied by two context branches.
#[derive(Clone, Debug)]
pub struct GateBranches(pub [Vec<f32>; 2]);

impl PortGradient for GateBranches {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        let mut combined = self.clone();
        for (row, addition) in combined.0.iter_mut().zip(&contribution.0) {
            row.accumulate(addition)?;
        }
        *self = combined;
        Ok(())
    }
}

impl GateBranches {
    /// Package both branch results and split the corresponding cotangent.
    pub fn register_join<'a, E: 'a>(
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_join_with_pullback(
            name,
            |low: &Vec<f32>, high: &Vec<f32>| Ok(Self([low.clone(), high.clone()])),
            |_, _, _, output| {
                let seeds = output.get::<Self>()?;
                Ok(seeds.0.clone().map(|seed| Some(PortCotangent::new(seed))))
            },
        )
    }
}

/// The signal and branch outputs of a gate called as a plan mechanism.
#[derive(Clone, Debug)]
pub struct RmsGateInput {
    pub signal: Vec<f32>,
    pub branches: GateBranches,
}

impl PortGradient for RmsGateInput {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        let mut combined = self.clone();
        combined.signal.accumulate(&contribution.signal)?;
        combined.branches.accumulate(&contribution.branches)?;
        *self = combined;
        Ok(())
    }
}

impl RmsGateInput {
    /// Assemble the gate's typed input and split its cotangent back to the source ports.
    pub fn register_join<'a, E: 'a>(
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_join_with_pullback(
            name,
            |signal: &Vec<f32>, branches: &GateBranches| {
                Ok(Self {
                    signal: signal.clone(),
                    branches: branches.clone(),
                })
            },
            |_, _, _, output| {
                let seeds = output.get::<Self>()?;
                Ok([
                    Some(PortCotangent::new(seeds.signal.clone())),
                    Some(PortCotangent::new(seeds.branches.clone())),
                ])
            },
        )
    }
}

impl Mechanism for RmsGate {
    type Input = RmsGateInput;
    type Output = Vec<f32>;
    type State = ();
    type Error = FusionError;

    fn effects(&self) -> Effects {
        Effects::default()
    }

    fn initial_state(&self) -> Result<(), FusionError> {
        Ok(())
    }

    fn transition(&self, input: &RmsGateInput, _: &()) -> Result<(Vec<f32>, ()), FusionError> {
        Ok((
            self.forward(&input.signal, &input.branches.0[0], &input.branches.0[1])?,
            (),
        ))
    }
}

impl RmsGate {
    pub fn new(center: f32, width: f32) -> Result<Self, FusionError> {
        if !center.is_finite() || !width.is_finite() {
            return Err(FusionError::NonFinite);
        }
        if center < 0.0 || width <= 0.0 {
            return Err(FusionError::InvalidGate);
        }
        Ok(Self { center, width })
    }

    pub fn center(self) -> f32 {
        self.center
    }

    pub fn width(self) -> f32 {
        self.width
    }

    pub fn forward(
        self,
        signal: &[f32],
        low: &[f32],
        high: &[f32],
    ) -> Result<Vec<f32>, FusionError> {
        let (_, _, weight, _) = self.evaluate(signal, low, high)?;
        let weight = f64::from(weight as f32);
        low.iter()
            .zip(high)
            .map(|(&low, &high)| finite((1.0 - weight) * f64::from(low) + weight * f64::from(high)))
            .collect()
    }

    /// The zero signal uses a zero subgradient for the RMS norm.
    pub fn backward(
        self,
        signal: &[f32],
        low: &[f32],
        high: &[f32],
        output_cotangent: &[f32],
    ) -> Result<RmsGateGradients, FusionError> {
        let (rms, score, weight, slope) = self.evaluate(signal, low, high)?;
        if output_cotangent.len() != low.len() {
            return Err(FusionError::Shape);
        }
        if output_cotangent.iter().any(|seed| !seed.is_finite()) {
            return Err(FusionError::NonFinite);
        }

        let seed: f64 = low
            .iter()
            .zip(high)
            .zip(output_cotangent)
            .map(|((&low, &high), &cotangent)| {
                f64::from(cotangent) * (f64::from(high) - f64::from(low))
            })
            .sum();
        let rms_seed = seed * slope / f64::from(self.width);
        let signal = if rms == 0.0 {
            vec![0.0; signal.len()]
        } else {
            signal
                .iter()
                .map(|&value| finite(rms_seed * f64::from(value) / (signal.len() as f64 * rms)))
                .collect::<Result<_, _>>()?
        };
        let branch = |factor| -> Result<Vec<f32>, FusionError> {
            output_cotangent
                .iter()
                .map(|&value| finite(factor * f64::from(value)))
                .collect()
        };
        Ok(RmsGateGradients {
            signal,
            low: branch(1.0 - weight)?,
            high: branch(weight)?,
            center: finite(-rms_seed)?,
            width: finite(-rms_seed * score)?,
        })
    }

    /// Register the gate as a typed join with fixed center and width.
    pub fn register<'a, E: From<FusionError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_join_with_pullback(
            name,
            move |signal: &Vec<f32>, branches: &GateBranches| {
                self.forward(signal, &branches.0[0], &branches.0[1])
                    .map_err(E::from)
            },
            move |signal, branches, _, output| {
                let gradients = self
                    .backward(
                        signal,
                        &branches.0[0],
                        &branches.0[1],
                        output.get::<Vec<f32>>()?,
                    )
                    .map_err(|error| {
                        RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(
                            error,
                        )))
                    })?;
                Ok([
                    Some(PortCotangent::new(gradients.signal)),
                    Some(PortCotangent::new(GateBranches([
                        gradients.low,
                        gradients.high,
                    ]))),
                ])
            },
        )
    }

    fn evaluate(
        self,
        signal: &[f32],
        low: &[f32],
        high: &[f32],
    ) -> Result<(f64, f64, f64, f64), FusionError> {
        if signal.is_empty() || low.len() != high.len() {
            return Err(FusionError::Shape);
        }
        if !signal
            .iter()
            .chain(low)
            .chain(high)
            .all(|value| value.is_finite())
        {
            return Err(FusionError::NonFinite);
        }
        let energy: f64 = signal.iter().map(|&value| f64::from(value).powi(2)).sum();
        let rms = (energy / signal.len() as f64).sqrt();
        let score = (rms - f64::from(self.center)) / f64::from(self.width);
        let tail = (-score.abs()).exp();
        let denom = 1.0 + tail;
        let weight = if score < 0.0 {
            tail / denom
        } else {
            1.0 / denom
        };
        Ok((rms, score, weight, tail / (denom * denom)))
    }
}

fn finite(value: f64) -> Result<f32, FusionError> {
    let value = value as f32;
    if value.is_finite() {
        Ok(value)
    } else {
        Err(FusionError::NonFinite)
    }
}
