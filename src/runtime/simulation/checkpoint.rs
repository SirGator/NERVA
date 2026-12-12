//! Binary checkpoint tags for the stateless, built-in runtime components.
//! Only known concrete implementations can be reconstructed across processes.

use super::{ComputeBackend, CpuCompute, NoUtility, UtilityRule};
use crate::learning::{ExcitatoryCausalUtility, ExcitatoryRecruitmentUtility};
use serde::{Deserialize, Deserializer, Serialize, Serializer};
use std::any::TypeId;

#[derive(Serialize, Deserialize)]
enum Backend {
    Cpu,
}

impl Serialize for dyn ComputeBackend {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        if self.checkpoint_type() != TypeId::of::<CpuCompute>() {
            return Err(serde::ser::Error::custom("unsupported compute backend"));
        }
        Backend::Cpu.serialize(output)
    }
}

impl<'de> Deserialize<'de> for Box<dyn ComputeBackend> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        match Backend::deserialize(input)? {
            Backend::Cpu => Ok(Box::new(CpuCompute)),
        }
    }
}

#[derive(Serialize, Deserialize)]
enum Utility {
    Disabled,
    Excitatory,
    Recruitment,
}

impl Serialize for dyn UtilityRule {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        let id = self.checkpoint_type();
        let kind = if id == TypeId::of::<NoUtility>() {
            Utility::Disabled
        } else if id == TypeId::of::<ExcitatoryCausalUtility>() {
            Utility::Excitatory
        } else if id == TypeId::of::<ExcitatoryRecruitmentUtility>() {
            Utility::Recruitment
        } else {
            return Err(serde::ser::Error::custom("unsupported utility rule"));
        };
        kind.serialize(output)
    }
}

impl<'de> Deserialize<'de> for Box<dyn UtilityRule> {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        match Utility::deserialize(input)? {
            Utility::Disabled => Ok(Box::new(NoUtility)),
            Utility::Excitatory => Ok(Box::new(ExcitatoryCausalUtility)),
            Utility::Recruitment => Ok(Box::new(ExcitatoryRecruitmentUtility)),
        }
    }
}

pub(super) mod health {
    use super::*;
    use crate::runtime::SimulationError;

    pub(crate) fn serialize<S: Serializer>(
        error: &Option<Box<SimulationError>>,
        output: S,
    ) -> Result<S::Ok, S::Error> {
        if error.is_some() {
            return Err(serde::ser::Error::custom("cannot save a poisoned runtime"));
        }
        output.serialize_unit()
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        input: D,
    ) -> Result<Option<Box<SimulationError>>, D::Error> {
        <()>::deserialize(input)?;
        Ok(None)
    }
}

impl<R: super::PlasticityRule> super::Simulation<R> {
    /// Cross-check a decoded trusted checkpoint before resuming execution.
    /// The caller owns framing, versioning and integrity checks.
    pub fn validate_checkpoint(&self) -> Result<(), &'static str> {
        if self.is_poisoned()
            || self.max_events_per_batch == 0
            || self.homeostasis.update_interval_us() == 0
            || !self.distance_decay_length.is_finite()
            || self.distance_decay_length <= 0.0
        {
            return Err("invalid runtime configuration");
        }
        self.utility_dynamics
            .validate()
            .map_err(|_| "invalid utility dynamics")?;
        self.network
            .validate_indices()
            .map_err(|_| "invalid checkpoint graph")?;
        for cell in self.network.neurons() {
            cell.params()
                .validate()
                .map_err(|_| "invalid neuron parameters")?;
            cell.validate_numerical_state(&cell.numerical_state())
                .map_err(|_| "invalid neuron state")?;
            cell.position()
                .validate()
                .map_err(|_| "invalid neuron position")?;
        }
        if !self.scheduler.valid_index()
            || self
                .scheduler
                .any_payload(|&event| self.validate_event(event).is_err())
        {
            return Err("invalid pending event");
        }
        for id in self.network.neuron_ids() {
            if let Some(b) = self.homeostasis_bookings.get(id)
                && self.scheduler.booked(b.time, b.sequence)
                    != Some(&super::EventKind::Homeostasis { neuron_id: id })
            {
                return Err("invalid maintenance booking");
            }
            if let Some(b) = self.intrinsic_bookings.get(id)
                && self.scheduler.booked(b.time, b.sequence)
                    != Some(&super::EventKind::IntrinsicSpike { neuron_id: id })
            {
                return Err("invalid intrinsic booking");
            }
        }
        if let Some((t, seq)) = self.chemical_booking
            && self.scheduler.booked(t, seq) != Some(&super::EventKind::ChemicalUpdate)
        {
            return Err("invalid chemical booking");
        }
        Ok(())
    }
}
