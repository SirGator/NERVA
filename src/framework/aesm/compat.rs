//! Version-1 checkpoint compatibility. Postcard is positional. Keep its three
//! retired slots in order, while omitting them in human-readable recipes.
//! There is no migration from a live moving graph to a stationary one.

use super::{AesmConfig, Budget, Conduction, Growth, Prices, Protection, Reservoir, Trace, Wiring};
use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error, ser::SerializeStruct};

/// Reject a present option at its tag, without consuming any old payload.
enum Unsupported {}

impl<'de> Deserialize<'de> for Unsupported {
    fn deserialize<D: Deserializer<'de>>(_: D) -> Result<Self, D::Error> {
        Err(D::Error::custom(
            "AESM mobility was removed: active movement requires the archived LR-0078 runtime",
        ))
    }
}

impl<'de> Deserialize<'de> for AesmConfig {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct ConfigV1 {
            version: u16,
            weight_plasticity: bool,
            prices: Prices,
            budget: Option<Budget>,
            reservoirs: Vec<Reservoir>,
            conduction: Option<Conduction>,
            wiring: Option<Wiring>,
            protection: Option<Protection>,
            #[serde(rename = "mobility")]
            _reserved: Option<Unsupported>,
            growth: Option<Growth>,
        }
        let c = ConfigV1::deserialize(input)?;
        Ok(Self {
            version: c.version,
            weight_plasticity: c.weight_plasticity,
            prices: c.prices,
            budget: c.budget,
            reservoirs: c.reservoirs,
            conduction: c.conduction,
            wiring: c.wiring,
            protection: c.protection,
            growth: c.growth,
        })
    }
}

impl Serialize for AesmConfig {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        let binary = !output.is_human_readable();
        let mut rec = output.serialize_struct("AesmConfig", 9 + usize::from(binary))?;
        rec.serialize_field("version", &self.version)?;
        rec.serialize_field("weight_plasticity", &self.weight_plasticity)?;
        rec.serialize_field("prices", &self.prices)?;
        rec.serialize_field("budget", &self.budget)?;
        rec.serialize_field("reservoirs", &self.reservoirs)?;
        rec.serialize_field("conduction", &self.conduction)?;
        rec.serialize_field("wiring", &self.wiring)?;
        rec.serialize_field("protection", &self.protection)?;
        if binary {
            rec.serialize_field("mobility", &None::<()>)?;
        }
        rec.serialize_field("growth", &self.growth)?;
        rec.end()
    }
}

impl Serialize for Prices {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        let binary = !output.is_human_readable();
        let mut rec = output.serialize_struct("Prices", 9 + usize::from(binary))?;
        rec.serialize_field("cell", &self.cell)?;
        rec.serialize_field("contact", &self.contact)?;
        rec.serialize_field("per_length", &self.per_length)?;
        rec.serialize_field("spike", &self.spike)?;
        rec.serialize_field("arrival", &self.arrival)?;
        rec.serialize_field("weight", &self.weight)?;
        rec.serialize_field("delay", &self.delay)?;
        rec.serialize_field("formation", &self.formation)?;
        if binary {
            rec.serialize_field("movement", &self.reserved_v1)?;
        }
        rec.serialize_field("birth", &self.birth)?;
        rec.end()
    }
}

impl<'de> Deserialize<'de> for Trace {
    fn deserialize<D: Deserializer<'de>>(input: D) -> Result<Self, D::Error> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct TraceV1 {
            idle: u32,
            pairs: u16,
            hold: u32,
            sign: i8,
            streak: u16,
            #[serde(default)]
            coactive: u16,
        }
        let t = TraceV1::deserialize(input)?;
        if t.coactive != 0 {
            return Err(D::Error::custom(
                "stationary AESM checkpoint contains a nonzero legacy movement trace",
            ));
        }
        Ok(Self {
            idle: t.idle,
            pairs: t.pairs,
            hold: t.hold,
            sign: t.sign,
            streak: t.streak,
        })
    }
}

impl Serialize for Trace {
    fn serialize<S: Serializer>(&self, output: S) -> Result<S::Ok, S::Error> {
        let binary = !output.is_human_readable();
        let mut rec = output.serialize_struct("Trace", 5 + usize::from(binary))?;
        rec.serialize_field("idle", &self.idle)?;
        rec.serialize_field("pairs", &self.pairs)?;
        rec.serialize_field("hold", &self.hold)?;
        rec.serialize_field("sign", &self.sign)?;
        rec.serialize_field("streak", &self.streak)?;
        if binary {
            rec.serialize_field("coactive", &0u16)?;
        }
        rec.end()
    }
}
