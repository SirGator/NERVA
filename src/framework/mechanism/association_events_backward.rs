use super::{
    AssociationEvent, AssociationEventError, AssociationEvents, AssociativeInput, CallCotangents,
    CotangentError, DifferentiableMechanism, KeyValueRow, LinearAssociativeMemory,
    MapMechanismError, MemoryError, PortCotangent, PortGradient, PortRegistry, PortRunError,
    RegisteredBackwardError, RegistrationError,
};

/// Input cotangents of one associative read and optional write.
pub struct AssociativeInputGradient {
    pub query: Vec<f32>,
    pub write: Option<KeyValueRow>,
}

impl PortGradient for AssociativeInputGradient {
    fn accumulate(&mut self, contribution: &Self) -> Result<(), CotangentError> {
        match (&mut self.write, &contribution.write) {
            (Some(left), Some(right)) => {
                left.key.accumulate(&right.key)?;
                left.value.accumulate(&right.value)?;
            }
            (None, None) => {}
            _ => return Err(CotangentError::Shape),
        }
        self.query.accumulate(&contribution.query)
    }
}

impl AssociationEvents {
    /// Register the pullback for event payloads with event choices held fixed.
    /// Input cotangents are vectors matching the key, value or query payload.
    pub fn register<'a, E: From<AssociationEventError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<AssociationEvent, _>(
            name,
            MapMechanismError::new(self, E::from),
            |_, call| {
                let output = call
                    .output_cotangent
                    .map(|seed| seed.get::<AssociativeInputGradient>())
                    .transpose()?;
                let next_key = call
                    .next_state_cotangent
                    .map(|seed| seed.get::<Vec<f32>>())
                    .transpose()?;
                let (input, previous_state) = match call.input {
                    AssociationEvent::Key(_) => (next_key, None),
                    AssociationEvent::Value(_) => {
                        let write = output.and_then(|seed| seed.write.as_ref());
                        (write.map(|row| &row.value), write.map(|row| &row.key))
                    }
                    AssociationEvent::Query(_) => (output.map(|seed| &seed.query), next_key),
                };
                Ok(CallCotangents {
                    input: input.cloned().map(PortCotangent::new),
                    previous_state: previous_state.cloned().map(PortCotangent::new),
                    parameters: None,
                })
            },
        )
    }
}

impl LinearAssociativeMemory {
    /// Register the read/write pullback. When a write occurs, its retention
    /// derivative is returned as an `f32` parameter contribution.
    pub fn register<'a, E: From<MemoryError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
    ) -> Result<(), RegistrationError> {
        self.register_with_retention(registry, name, |_, derivative| Box::new(derivative))
    }

    pub(crate) fn register_with_retention<'a, E: From<MemoryError> + 'a>(
        self,
        registry: &mut PortRegistry<'a, E>,
        name: String,
        parameter: impl Fn(f32, f32) -> Box<dyn std::any::Any> + 'a,
    ) -> Result<(), RegistrationError> {
        registry.register_with_pullback::<AssociativeInput, _>(
            name,
            MapMechanismError::new(self, E::from),
            move |mapped, call| {
                let memory = mapped.inner();
                let zeros = vec![0.0; memory.value_width().get()];
                let state_zeros = vec![0.0; call.previous_state.as_ref().len()];
                let output = call
                    .output_cotangent
                    .map(|seed| seed.get::<Vec<f32>>())
                    .transpose()?
                    .unwrap_or(&zeros);
                let state = call
                    .next_state_cotangent
                    .map(|seed| seed.get::<Vec<f32>>())
                    .transpose()?
                    .unwrap_or(&state_zeros);
                let gradients = memory
                    .backward(call.input, call.previous_state, output, state)
                    .map_err(|error| {
                        RegisteredBackwardError::ForwardValue(PortRunError::Operation(E::from(
                            error,
                        )))
                    })?;
                let parameters = gradients
                    .write
                    .as_ref()
                    .map(|write| parameter(memory.retention(), write.retention));
                Ok(CallCotangents {
                    input: Some(PortCotangent::new(AssociativeInputGradient {
                        query: gradients.query,
                        write: gradients.write.map(|write| KeyValueRow {
                            key: write.key,
                            value: write.value,
                        }),
                    })),
                    previous_state: Some(PortCotangent::new(gradients.previous_state)),
                    parameters,
                })
            },
        )
    }
}
