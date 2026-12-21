use super::{DifferentiableMechanism, Effects, Mechanism};

/// Adapts a mechanism to a plan's common error type while preserving its ports,
/// state and transition effects.
pub struct MapMechanismError<M, F> {
    mechanism: M,
    map: F,
}

impl<M: Mechanism, F, E> MapMechanismError<M, F>
where
    F: Fn(M::Error) -> E,
{
    pub fn new(mechanism: M, map: F) -> Self {
        Self { mechanism, map }
    }

    /// Access the same mechanism configuration from a registered pullback.
    pub fn inner(&self) -> &M {
        &self.mechanism
    }
}

impl<M: Mechanism, F, E> Mechanism for MapMechanismError<M, F>
where
    F: Fn(M::Error) -> E,
{
    type Input = M::Input;
    type Output = M::Output;
    type State = M::State;
    type Error = E;

    fn effects(&self) -> Effects {
        self.mechanism.effects()
    }

    fn initial_state(&self) -> Result<Self::State, E> {
        self.mechanism.initial_state().map_err(&self.map)
    }

    fn transition(
        &self,
        input: &Self::Input,
        state: &Self::State,
    ) -> Result<(Self::Output, Self::State), E> {
        self.mechanism.transition(input, state).map_err(&self.map)
    }
}

impl<M: DifferentiableMechanism, F, E> DifferentiableMechanism for MapMechanismError<M, F>
where
    F: Fn(M::Error) -> E,
{
    type OutputCotangent = M::OutputCotangent;
    type StateCotangent = M::StateCotangent;
    type Gradients = M::Gradients;

    fn previous_state_cotangent(gradients: &Self::Gradients) -> &Self::StateCotangent {
        M::previous_state_cotangent(gradients)
    }

    fn backward(
        &self,
        input: &Self::Input,
        previous: &Self::State,
        output_cotangent: &Self::OutputCotangent,
        next_state_cotangent: &Self::StateCotangent,
    ) -> Result<Self::Gradients, E> {
        self.mechanism
            .backward(input, previous, output_cotangent, next_state_cotangent)
            .map_err(&self.map)
    }
}
