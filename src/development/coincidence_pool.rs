//! Competitive dendrites driven by local spike counts. A short-lived winner
//! can receive the next burst without a second competition. No class, target
//! action, or grouping information is stored in this primitive.

use std::collections::BTreeMap;

/// Nonzero presynaptic spike counts in a single integration window.
pub type Burst = BTreeMap<u32, u16>;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Dendrite {
    weights: BTreeMap<u32, u32>,
    exposures: u32,
}

impl Dendrite {
    fn reinforce(&mut self, input: &Burst) {
        for (&axon, &count) in input {
            if count > 0 {
                let w = self.weights.entry(axon).or_default();
                *w = w.saturating_add(u32::from(count));
            }
        }
        self.exposures = self.exposures.saturating_add(1);
    }

    fn drive(&self, input: &Burst, norm: f64) -> f64 {
        let mut energy = 0.;
        let mut dot = 0.;
        for (&axon, &w) in &self.weights {
            let w = f64::from(w);
            dot += w * f64::from(input.get(&axon).copied().unwrap_or_default());
            energy += w * w;
        }
        if energy == 0. || norm == 0. {
            0.
        } else {
            (dot / (norm * energy.sqrt())).min(1.)
        }
    }
}

/// Divisive normalization over one common afferent pool. Recruitment
/// uses the lowest vacant index. A silent or tied response cannot win.
/// The number of cells is bounded. The host supplies a finite axon set.
/// No event is inserted into a running simulation by this windowed rule.
#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct CoincidencePool {
    cells: Vec<Dendrite>,
    trace: Option<usize>,
}

impl CoincidencePool {
    /// Start with silent cells without afferents.
    pub fn new(capacity: usize) -> Self {
        Self {
            cells: vec![Dendrite::default(); capacity],
            trace: None,
        }
    }

    /// Normalized input at each cell, without updating the pool.
    pub fn response(&self, input: &Burst) -> Vec<f64> {
        let norm = input
            .values()
            .map(|&v| f64::from(v).powi(2))
            .sum::<f64>()
            .sqrt();
        self.cells.iter().map(|d| d.drive(input, norm)).collect()
    }

    /// Return the unique strongest positive response above or at threshold.
    pub fn winner(&self, input: &Burst, threshold: f64) -> Option<usize> {
        self.competition(input, threshold, |_| false).0
    }

    // Distinguish a tie above threshold from a lack of support. Only
    // the latter permits growth. Inhibition also applies to vacant cells.
    fn competition(
        &self,
        input: &Burst,
        threshold: f64,
        inhibited: impl Fn(usize) -> bool,
    ) -> (Option<usize>, Option<usize>) {
        let mut best = 0.;
        let mut winner = None;
        let mut free = None;
        for (i, drive) in self.response(input).into_iter().enumerate() {
            if inhibited(i) {
                continue;
            }
            if self.cells[i].exposures == 0 && free.is_none() {
                free = Some(i);
            }
            if drive > best && drive >= threshold {
                winner = Some(i);
                best = drive;
            } else if drive == best {
                winner = None;
            }
        }
        (winner, if best > 0. { None } else { free })
    }

    /// A cell fired while these inputs were present. Invalid indices and
    /// silent inputs do not recruit a cell or advance its support.
    pub fn coincide(&mut self, cell: usize, input: &Burst) -> bool {
        let Some(d) = self.cells.get_mut(cell) else {
            return false;
        };
        if !input.values().any(|&v| v > 0) {
            return false;
        }
        d.reinforce(input);
        true
    }

    /// Compete on an onset and keep the resulting eligibility for one
    /// subsequent observation. Frozen exposure still advances the trace.
    /// No replacement when full. A tie above threshold also abstains.
    pub fn onset(&mut self, input: &Burst, threshold: f64, plastic: bool) -> Option<usize> {
        self.onset_inhibited(input, threshold, plastic, |_| false)
    }

    /// Compete after excluding cells that receive local inhibitory input.
    /// The predicate should use only information at the indicated cell.
    pub fn onset_inhibited(
        &mut self,
        input: &Burst,
        threshold: f64,
        plastic: bool,
        inhibited: impl Fn(usize) -> bool,
    ) -> Option<usize> {
        self.trace = None;
        if !(0. ..=1.).contains(&threshold) || !input.values().any(|&v| v > 0) {
            return None;
        }
        let (winner, free) = self.competition(input, threshold, inhibited);
        let selected = if plastic { winner.or(free) } else { winner };
        if plastic && let Some(i) = selected {
            self.coincide(i, input);
        }
        self.trace = selected;
        selected
    }

    /// Consume the trace even when the second observation is silent or frozen.
    pub fn follow(&mut self, input: &Burst, plastic: bool) -> bool {
        self.trace
            .take()
            .is_some_and(|cell| plastic && self.coincide(cell, input))
    }

    /// Coincidences measured at one cell.
    pub fn support(&self, cell: usize) -> Option<u32> {
        self.cells.get(cell).map(|d| d.exposures)
    }

    /// Learned afferent counts (e.g. a forward sensory prediction).
    pub fn afferents(&self, cell: usize) -> Option<&BTreeMap<u32, u32>> {
        self.cells.get(cell).map(|d| &d.weights)
    }

    /// Number of postsynaptic cells with at least one active contact.
    pub fn occupied(&self) -> usize {
        self.cells.iter().filter(|d| d.exposures > 0).count()
    }
}
