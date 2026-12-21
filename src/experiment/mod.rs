//! Reproducible construction and execution of NERVA experiments.

pub mod architecture_search;
mod bit_world;
mod comparison;
pub mod m0;
mod runner;
mod sequence_m0;

pub use bit_world::{ClosedLoop, ClosedLoopError, ClosedLoopReport};
pub use comparison::{
    Comparison, M0Group, M0GroupResult, M0Metrics, M0StudyConfig, M0StudyReport, M0SuccessReport,
};
pub use m0::{
    Action, BitDecoder, BitEncoder, BitEncoderError, BitWorld, Decoder, Encoder, EncodingError,
    Environment, Observation, Pattern, PatternEncoder, PatternEncoderError, SequenceEnvironment,
};
pub use runner::{ExperimentError, ExperimentRecord, ExperimentRunner};
pub use sequence_m0::{M0Experiment, M0ExperimentConfig, run_m0_comparison, run_m0_study};

#[cfg(feature = "tensor")]
pub mod memory_recall;
