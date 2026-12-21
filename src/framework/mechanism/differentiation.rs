use super::Mechanism;

/// Reverse-mode derivative of one mechanism transition with the discrete
/// execution decisions held fixed. The output cotangent is supplied by the
/// current consumer and the next-state cotangent by later transitions.
pub trait DifferentiableMechanism: Mechanism {
    type OutputCotangent: ?Sized;
    type StateCotangent: ?Sized;
    type Gradients;

    fn backward(
        &self,
        input: &Self::Input,
        previous: &Self::State,
        output_cotangent: &Self::OutputCotangent,
        next_state_cotangent: &Self::StateCotangent,
    ) -> Result<Self::Gradients, Self::Error>;
}
