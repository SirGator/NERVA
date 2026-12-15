//! Optional policies for a native AESM graph. The original owner and its
//! binary format stay unchanged. Save this owner when installing a plan.
use super::*;

/// Starter count includes the founder. Further sources are neighboring
/// excitatory founders. A birth needs the full set and its entire price.
#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct BirthContacts {
    pub count: u16,
    pub radius: f32,
    pub active_only: bool,
}

/// Exchange an idle input for a repeatedly supported source. Both policies
/// use identical eligibility and payment rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub enum ContactCompetition {
    /// Minimize the discrepancy between predicted arrival and local firing.
    ClosestArrival,
    /// Draw from the same radial third as the closest-arrival candidate.
    MatchedRandom { seed: u64 },
}

/// Scale newly wired contacts once, after any exchange cap. Native STDP
/// and the starter contacts of newborn cells have independent settings.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum EntryWeight {
    #[default]
    Full,
    FixedDivisor(std::num::NonZeroU16),
    /// Divide by one plus the number of distinct contacts delivering
    /// positive input to this receiver during the current window.
    InputShare,
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(
    feature = "checkpoint",
    derive(serde::Serialize, serde::Deserialize),
    serde(deny_unknown_fields)
)]
pub struct DevelopmentPlan {
    pub version: u16,
    pub competition: Option<ContactCompetition>,
    pub entry_weight: EntryWeight,
    pub birth_contacts: Option<BirthContacts>,
}

impl Default for DevelopmentPlan {
    fn default() -> Self {
        Self {
            version: 1,
            competition: None,
            entry_weight: EntryWeight::Full,
            birth_contacts: None,
        }
    }
}

impl DevelopmentPlan {
    pub fn validate(&self, cfg: &AesmConfig) -> Result<()> {
        cfg.validate()?;
        if self.version != 1 {
            return Err(AesmError::Invalid("unknown development plan version"));
        }
        if self.entry_weight != EntryWeight::Full && cfg.wiring.is_none_or(|w| w.max_in == 0) {
            return Err(AesmError::Invalid("entry scaling needs contact formation"));
        }
        if self.competition.is_some()
            && cfg
                .wiring
                .is_none_or(|w| w.max_in == 0 || w.prune_after == 0)
        {
            return Err(AesmError::Invalid(
                "contact exchange needs both a vacancy rule and a candidate rule",
            ));
        }
        if let Some(b) = self.birth_contacts
            && (b.count == 0
                || !b.radius.is_finite()
                || cfg.growth.is_none_or(|g| b.radius < g.offset))
        {
            return Err(AesmError::Invalid(
                "invalid starter neighborhood or missing growth policy",
            ));
        }
        Ok(())
    }
}

/// External intervention at a window boundary. Closed gates suppress the
/// indicated wiring edits. Evidence continues to accumulate during learning.
/// Growth, conduction, movement, accounting and STDP have separate switches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WiringGate {
    pub formation: bool,
    pub pruning: bool,
}
impl WiringGate {
    pub const OPEN: Self = Self {
        formation: true,
        pruning: true,
    };
    pub const CLOSED: Self = Self {
        formation: false,
        pruning: false,
    };
}

#[derive(Clone, Copy)]
pub(super) struct WindowPolicy {
    pub plan: DevelopmentPlan,
    pub gate: WiringGate,
}
impl Default for WindowPolicy {
    fn default() -> Self {
        Self {
            plan: DevelopmentPlan::default(),
            gate: WiringGate::OPEN,
        }
    }
}

/// Versioned development policy and its complete live state.
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct DevelopingTissue {
    plan: DevelopmentPlan,
    core: Aesm,
}

impl Aesm {
    /// Install a plan at construction, before the first window. Late
    /// installation could give earlier births ambiguous starter identities.
    pub fn with_development(self, plan: DevelopmentPlan) -> Result<DevelopingTissue> {
        plan.validate(&self.cfg)?;
        if self.windows() != 0 {
            return Err(AesmError::Invalid("development plan needs an unrun graph"));
        }
        Ok(DevelopingTissue { plan, core: self })
    }
}

// Read-only access includes the same isolated probes. Mutable stepping
// always goes through the installed plan.
impl std::ops::Deref for DevelopingTissue {
    type Target = Aesm;
    fn deref(&self) -> &Aesm {
        &self.core
    }
}
impl DevelopingTissue {
    pub fn plan(&self) -> &DevelopmentPlan {
        &self.plan
    }
    pub fn schedule_external_input(
        &mut self,
        time: SimTime,
        id: NeuronId,
        amount: f32,
    ) -> Result<u64> {
        self.core.schedule_external_input(time, id, amount)
    }
    pub fn fork(&self) -> Result<Self> {
        Ok(Self {
            core: self.core.fork()?,
            plan: self.plan,
        })
    }
    pub fn run_window(&mut self, until: SimTime, learn: bool) -> Result<WindowReport> {
        self.run_controlled_window(until, learn, WiringGate::OPEN)
    }
    pub fn run_controlled_window(
        &mut self,
        until: SimTime,
        learn: bool,
        gate: WiringGate,
    ) -> Result<WindowReport> {
        let mut branch = self.core.fork()?;
        let report = branch.advance(
            until,
            learn,
            WindowPolicy {
                plan: self.plan,
                gate,
            },
        )?;
        self.core = branch;
        Ok(report)
    }
    #[cfg(feature = "checkpoint")]
    pub fn validate_checkpoint(&self) -> Result<()> {
        self.plan.validate(self.config())?;
        self.core.validate_state(self.plan.birth_contacts)
    }
}
