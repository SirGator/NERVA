//! All prices use abstract integer quanta. Intervals use microseconds.
use super::{AesmError, Result};
use crate::math::Position3D;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Budget {
    pub capacity: u64,
    pub initial: u64,
    pub refill: u64,
}

impl Default for Budget {
    fn default() -> Self {
        Self {
            capacity: 64,
            initial: 64,
            refill: 24,
        }
    }
}

// Keep the model format strict without changing older spatial recipes.
#[cfg(feature = "checkpoint")]
fn read_center<'de, D: serde::Deserializer<'de>>(
    input: D,
) -> std::result::Result<Position3D, D::Error> {
    use serde::Deserialize;
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Coordinates {
        x: f32,
        y: f32,
        z: f32,
    }
    let Coordinates { x, y, z } = Coordinates::deserialize(input)?;
    Ok(Position3D::new(x, y, z))
}

/// A finite store shared by nearby cells, in addition to basal cell refill.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Reservoir {
    #[cfg_attr(feature = "checkpoint", serde(deserialize_with = "read_center"))]
    pub center: Position3D,
    pub radius: f32,
    pub budget: Budget,
    /// Maximum delivery to a single cell per window at the center.
    pub transfer: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Prices {
    pub cell: u64,
    pub contact: u64,
    pub per_length: u64,
    pub spike: u64,
    pub arrival: u64,
    pub weight: u64,
    pub delay: u64,
    pub formation: u64,
    pub movement: u64,
    pub birth: u64,
}

impl Default for Prices {
    fn default() -> Self {
        Self {
            cell: 1,
            contact: 1,
            per_length: 1,
            spike: 3,
            arrival: 1,
            weight: 1,
            delay: 2,
            formation: 8,
            movement: 4,
            birth: 16,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Conduction {
    pub min_us: u64,
    pub max_us: u64,
    pub step_us: u64,
    pub window_us: u64,
    pub confirmations: u16,
}

impl Default for Conduction {
    fn default() -> Self {
        Self {
            min_us: 1_000,
            max_us: 3_500,
            step_us: 100,
            window_us: 3_500,
            confirmations: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Wiring {
    /// Distance bound for prospective contacts only.
    pub radius: f32,
    /// Stop adding when this many active inputs are present. Zero disables additions.
    pub max_in: usize,
    pub confirmations: u16,
    pub window_us: u64,
    pub delay_us: u64,
    pub weight: f32,
    /// Consecutive learning windows without arrivals. Zero disables deletion.
    pub prune_after: u32,
}

impl Default for Wiring {
    fn default() -> Self {
        Self {
            radius: 0.9,
            max_in: 10,
            confirmations: 2,
            window_us: 3_500,
            delay_us: 1_500,
            weight: 0.4,
            prune_after: 12,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Protection {
    pub window_us: u64,
    pub confirmations: u16,
    pub hold_windows: u32,
    /// Also suspend local weight and conduction changes on protected contacts.
    pub lock: bool,
}

impl Default for Protection {
    fn default() -> Self {
        Self {
            window_us: 3_500,
            confirmations: 2,
            hold_windows: 16,
            lock: false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Mobility {
    pub window_us: u64,
    pub confirmations: u16,
    pub max_step: f32,
}

impl Default for Mobility {
    fn default() -> Self {
        Self {
            window_us: 3_500,
            confirmations: 3,
            max_step: 0.01,
        }
    }
}

/// A bounded first generation. A cell can fund one new neighbor at a time.
/// The child starts with one incident contact and an empty local account.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct Growth {
    pub min_arrivals: u32,
    pub confirmations: u16,
    /// Lifetime limit per founder, including offspring subsequently lost.
    pub max_children: u16,
    pub offset: f32,
    pub delay_us: u64,
    pub weight: f32,
    /// Only silent offspring with no other contacts can be removed. Zero preserves them.
    pub retire_after: u32,
}

impl Default for Growth {
    fn default() -> Self {
        Self {
            min_arrivals: 4,
            confirmations: 4,
            max_children: 1,
            offset: 0.05,
            delay_us: 1_000,
            weight: 0.4,
            retire_after: 32,
        }
    }
}

/// Optional experiments on one graph. Defaults preserve native weight learning
/// and measure its nominal cost without enforcing an energy limit.
#[derive(Clone, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct AesmConfig {
    pub version: u16,
    pub weight_plasticity: bool,
    pub prices: Prices,
    pub budget: Option<Budget>,
    pub reservoirs: Vec<Reservoir>,
    pub conduction: Option<Conduction>,
    pub wiring: Option<Wiring>,
    pub protection: Option<Protection>,
    pub mobility: Option<Mobility>,
    pub growth: Option<Growth>,
}

impl Default for AesmConfig {
    fn default() -> Self {
        Self {
            version: 1,
            weight_plasticity: true,
            prices: Prices::default(),
            budget: None,
            reservoirs: vec![],
            conduction: None,
            wiring: None,
            protection: None,
            mobility: None,
            growth: None,
        }
    }
}

impl AesmConfig {
    pub fn validate(&self) -> Result<()> {
        let positive = |x: f32| x.is_finite() && x > 0.;
        let invalid = |b: Budget| b.capacity == 0 || b.initial > b.capacity;
        if self.version != 1 {
            return Err(AesmError::Invalid("unknown AESM version"));
        }
        if self.budget.is_some_and(invalid)
            || (self.budget.is_none() && !self.reservoirs.is_empty())
            || self.reservoirs.iter().any(|r| {
                invalid(r.budget) || !positive(r.radius) || !r.center.is_finite() || r.transfer == 0
            })
        {
            return Err(AesmError::Invalid("invalid cell budget or reservoir"));
        }
        if self.conduction.is_some_and(|c| {
            c.min_us == 0
                || c.min_us > c.max_us
                || c.step_us == 0
                || c.window_us == 0
                || c.confirmations == 0
        }) {
            return Err(AesmError::Invalid("invalid conduction parameters"));
        }
        if self.wiring.is_some_and(|w| {
            !positive(w.radius)
                || w.confirmations == 0
                || w.window_us == 0
                || w.delay_us == 0
                || !positive(w.weight)
        }) {
            return Err(AesmError::Invalid("invalid wiring parameters"));
        }
        if self
            .protection
            .is_some_and(|p| p.window_us == 0 || p.confirmations == 0 || p.hold_windows == 0)
        {
            return Err(AesmError::Invalid("invalid protection parameters"));
        }
        if self
            .mobility
            .is_some_and(|m| m.window_us == 0 || m.confirmations == 0 || !positive(m.max_step))
        {
            return Err(AesmError::Invalid("invalid mobility parameters"));
        }
        if self.growth.is_some_and(|g| {
            g.min_arrivals == 0
                || g.confirmations == 0
                || !positive(g.offset)
                || !positive(g.weight)
                || g.delay_us == 0
        }) {
            return Err(AesmError::Invalid("invalid cell development parameters"));
        }
        Ok(())
    }
}
