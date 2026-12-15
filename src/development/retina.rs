//! A graded receptor at every RGB address, followed by overlapping dendrites.
//! The lossless boundary ends at the receptor sheet. Downstream inhibition,
//! convergence and thresholding are hypotheses, all of which may lose detail.
use crate::{
    core::{NeuronId, SimTime, Spike},
    rng::DeterministicRng,
};
use std::collections::{BTreeMap, BTreeSet};

/// Signed per-channel changes in row-major order. Missing entries mean zero.
pub type Change = (usize, [i16; 3]);

#[derive(Clone, Debug)]
pub struct Retina {
    width: usize,
    height: usize,
    held: Vec<u8>,
    at: SimTime,
}

impl Retina {
    /// The first exposure establishes the adapted level of each receptor.
    pub fn new(width: usize, height: usize, rgb: &[u8], at: SimTime) -> Result<Self, &'static str> {
        if rgb.is_empty()
            || width.checked_mul(height).and_then(|n| n.checked_mul(3)) != Some(rgb.len())
        {
            return Err("invalid retinal dimensions");
        }
        Ok(Self {
            width,
            height,
            held: rgb.to_vec(),
            at,
        })
    }

    pub fn rgb(&self) -> &[u8] {
        &self.held
    }

    pub fn dimensions(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    pub fn time(&self) -> SimTime {
        self.at
    }

    /// The timestamp belongs to the whole volley, including an empty one.
    pub fn expose(&mut self, rgb: &[u8], at: SimTime) -> Result<Vec<Change>, &'static str> {
        if at <= self.at || rgb.len() != self.held.len() {
            return Err("invalid retinal time or frame size");
        }
        let changes = self
            .held
            .as_chunks::<3>()
            .0
            .iter()
            .zip(rgb.as_chunks::<3>().0)
            .enumerate()
            .filter(|(_, (a, b))| a != b)
            .map(|(i, (a, b))| {
                (
                    i,
                    std::array::from_fn(|c| i16::from(b[c]) - i16::from(a[c])),
                )
            })
            .collect();
        self.held.copy_from_slice(rgb);
        self.at = at;
        Ok(changes)
    }

    /// Restore a recorded volley atomically, retaining unchanging pixels.
    pub fn replay(&mut self, changes: &[Change], at: SimTime) -> Result<(), &'static str> {
        validate(self.held.len() / 3, changes)?;
        if at <= self.at
            || changes.iter().any(|(i, d)| {
                d.iter()
                    .enumerate()
                    .any(|(c, &v)| !(0..=255).contains(&(i16::from(self.held[3 * i + c]) + v)))
            })
        {
            return Err("invalid retinal time or level");
        }
        for &(i, delta) in changes {
            for (c, v) in delta.into_iter().enumerate() {
                let level = &mut self.held[3 * i + c];
                *level = (i16::from(*level) + v) as u8;
            }
        }
        self.at = at;
        Ok(())
    }
}

fn validate(size: usize, changes: &[Change]) -> Result<(), &'static str> {
    if changes.windows(2).any(|p| p[0].0 >= p[1].0)
        || changes
            .iter()
            .any(|(i, d)| *i >= size || *d == [0; 3] || d.iter().any(|v| !(-255..=255).contains(v)))
    {
        return Err("invalid or unordered retinal changes");
    }
    Ok(())
}

#[derive(Clone, Copy, Debug, PartialEq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
struct Contact {
    rapid: f32,
    stable: f32,
}

impl Default for Contact {
    fn default() -> Self {
        Self {
            rapid: 1.,
            stable: 1.,
        }
    }
}

impl Contact {
    fn efficacy(self) -> f32 {
        0.75 * self.rapid + 0.25 * self.stable
    }

    fn observe(&mut self, pre: f32, post: bool) {
        // A bounded local correlation rule. No summation across targets.
        let equilibrium = if post { 1.5 } else { 0.5 };
        self.rapid += 0.09 * pre * (equilibrium - self.rapid);
        self.stable += 0.012 * (self.rapid - self.stable);
    }
}

/// Initial afferent geometry. Each branch always has its own local weight.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub enum AfferentLayout {
    /// One target per address, polarity, colour and radius.
    #[default]
    Independent,
    /// Four local gates split current between sixteen branches at each address.
    Branches,
    /// Homologous branches at different addresses share an initial endpoint,
    /// never a plastic state. This is a deliberate spatial prior.
    RepeatedBranches,
    /// Homologous branches share targets within 16 by 16 receptor tiles.
    TiledBranches,
    /// The wider surround pools 64 by 64 tiles, the narrow one 16 by 16.
    NestedBranches,
}

/// A distinct ON/OFF contact for each colour, location and dendritic reach.
/// Latent contacts have unit efficacy. They need storage only after learning.
#[derive(Clone, Debug)]
#[cfg_attr(feature = "checkpoint", derive(serde::Serialize, serde::Deserialize))]
pub struct RetinalProjection {
    width: usize,
    height: usize,
    targets: Vec<NeuronId>,
    seed: u64,
    layout: AfferentLayout,
    weights: BTreeMap<u64, Contact>,
    eligibility: Vec<(u64, NeuronId, f32)>,
    last: Option<SimTime>,
}

impl RetinalProjection {
    pub fn new(
        width: usize,
        height: usize,
        targets: Vec<NeuronId>,
        seed: u64,
    ) -> Result<Self, &'static str> {
        Self::with_layout(width, height, targets, seed, AfferentLayout::Independent)
    }

    pub fn with_layout(
        width: usize,
        height: usize,
        targets: Vec<NeuronId>,
        seed: u64,
        layout: AfferentLayout,
    ) -> Result<Self, &'static str> {
        let multiplicity = if layout == AfferentLayout::Independent {
            12
        } else {
            192
        };
        if width == 0
            || height == 0
            || width
                .checked_mul(height)
                .is_none_or(|n| n > u64::MAX as usize / multiplicity)
            || targets.is_empty()
            || targets.iter().collect::<BTreeSet<_>>().len() != targets.len()
        {
            return Err("expected valid geometry and distinct receptor targets");
        }
        Ok(Self {
            width,
            height,
            targets,
            seed,
            layout,
            weights: BTreeMap::new(),
            eligibility: Vec::new(),
            last: None,
        })
    }

    /// Opening a new volley expires the preceding unconsumed local trace.
    /// Call finish before projecting again to learn from the previous volley.
    /// One pulse per active contact. Axons sample the supplied cells without
    /// consulting a class, thresholded image, winner list or task signal.
    /// Radii one and three have overlapping lateral inhibition. Both retain
    /// positive drive even when all neighbours change in the same direction.
    pub fn project(
        &mut self,
        changes: &[Change],
        at: SimTime,
    ) -> Result<Vec<(NeuronId, f32)>, &'static str> {
        validate(self.width * self.height, changes)?;
        if self.last.is_some_and(|last| at <= last) {
            return Err("retinal projection did not advance");
        }
        self.last = Some(at);
        self.eligibility.clear();
        let mut output = Vec::new();
        for &(i, delta) in changes {
            let (x, y) = (i % self.width, i / self.width);
            for (band, r) in [1isize, 3].into_iter().enumerate() {
                let mut surround = [0f32; 3];
                let mut gates = [[0f32; 4]; 3];
                for (side, (dx, dy)) in [(0, r), (0, -r), (r, 0), (-r, 0)].into_iter().enumerate() {
                    let (u, v) = (x.wrapping_add_signed(dx), y.wrapping_add_signed(dy));
                    if u >= self.width || v >= self.height {
                        continue;
                    }
                    if let Ok(j) = changes.binary_search_by_key(&(v * self.width + u), |p| p.0) {
                        for (c, s) in surround.iter_mut().enumerate() {
                            let d = changes[j].1[c];
                            if d.signum() == delta[c].signum() {
                                gates[c][side] = f32::from(d.abs()) / 255.;
                                *s += gates[c][side] / 4.;
                            }
                        }
                    }
                }
                for (c, v) in delta.into_iter().enumerate() {
                    if v == 0 {
                        continue;
                    }
                    let key = 12 * i as u64 + (band * 6 + c * 2) as u64 + u64::from(v > 0);
                    let pre = (f32::from(v.abs()) / 255.) * (1. - 0.96 * surround[c]);
                    if self.layout == AfferentLayout::Independent {
                        self.transmit(key, key, pre, &mut output);
                    } else {
                        // Each local shunt routes complementary fractions of the
                        // current. No threshold, ranking or discrete pixel class.
                        let mut shares = [0f32; 16];
                        shares[0] = pre;
                        for (level, pass) in gates[c].iter().copied().enumerate() {
                            let n = 1 << level;
                            for i in 0..n {
                                shares[i + n] = shares[i] * pass;
                                shares[i] *= 1. - pass;
                            }
                        }
                        for (branch, share) in shares.into_iter().enumerate() {
                            if share > 0. {
                                let contact = 16 * key + branch as u64;
                                let endpoint = match self.layout {
                                    AfferentLayout::RepeatedBranches => contact % 192,
                                    AfferentLayout::TiledBranches
                                    | AfferentLayout::NestedBranches => {
                                        let side = if self.layout == AfferentLayout::NestedBranches
                                            && band == 1
                                        {
                                            64
                                        } else {
                                            16
                                        };
                                        let tile = y / side * self.width.div_ceil(side) + x / side;
                                        tile as u64 * 192 + contact % 192
                                    }
                                    _ => contact,
                                };
                                self.transmit(contact, endpoint, share, &mut output);
                            }
                        }
                    }
                }
            }
        }
        Ok(output)
    }

    fn transmit(&mut self, key: u64, endpoint: u64, pre: f32, output: &mut Vec<(NeuronId, f32)>) {
        let mut rng = DeterministicRng::new(self.seed ^ endpoint.wrapping_mul(0x9e3779b97f4a7c15));
        let target = self.targets[(rng.next_u64() % self.targets.len() as u64) as usize];
        let effective = self
            .weights
            .get(&key)
            .copied()
            .unwrap_or_default()
            .efficacy();
        output.push((target, pre * effective));
        self.eligibility.push((key, target, pre));
    }

    /// Consume one local trace, once. Only postsynaptic spikes within the
    /// specified interval count. Frozen probes cannot leave eligibility behind.
    pub fn finish(&mut self, spikes: &[Spike], window_us: u64, plastic: bool) {
        self.finish_after(spikes, window_us, plastic, |_| 0);
    }

    /// Compensate a fixed propagation delay at each terminal. The caller
    /// schedules the current with the same delay. Spikes preceding the local
    /// arrival cannot strengthen a contact through this rule.
    pub fn finish_after(
        &mut self,
        spikes: &[Spike],
        window_us: u64,
        plastic: bool,
        delay_us: impl Fn(NeuronId) -> u64,
    ) {
        if let Some(at) = self.last
            && plastic
        {
            let active: BTreeSet<_> = spikes
                .iter()
                .filter(|s| {
                    let Some(elapsed) = s.time.0.checked_sub(at.0) else {
                        return false;
                    };
                    let delay = delay_us(s.neuron_id);
                    elapsed >= delay && elapsed - delay < window_us
                })
                .map(|s| s.neuron_id)
                .collect();
            for &(key, target, pre) in &self.eligibility {
                self.weights
                    .entry(key)
                    .or_default()
                    .observe(pre, active.contains(&target));
            }
        }
        self.eligibility.clear();
    }

    /// One quiet interval of local consolidation. No input replay or winner
    /// is supplied. The direction is entirely determined by each contact.
    pub fn rest(&mut self) {
        for w in self.weights.values_mut() {
            w.stable += 0.125 * (w.rapid - w.stable);
            w.rapid += 0.0625 * (w.stable - w.rapid);
        }
    }

    /// Validate a trusted decoded snapshot before resuming the projection.
    /// The caller checks that the targets still belong to the same network.
    #[cfg(feature = "checkpoint")]
    pub fn validate_checkpoint(&self, targets: &[NeuronId]) -> Result<(), &'static str> {
        Self::with_layout(
            self.width,
            self.height,
            self.targets.clone(),
            self.seed,
            self.layout,
        )?;
        let limit = (self.width * self.height) as u64
            * if self.layout == AfferentLayout::Independent {
                12
            } else {
                192
            };
        if self.targets != targets
            || self.weights.iter().any(|(i, w)| {
                *i >= limit || !(0.5..=1.5).contains(&w.rapid) || !(0.5..=1.5).contains(&w.stable)
            })
            || (!self.eligibility.is_empty() && self.last.is_none())
            || self.eligibility.iter().any(|(i, id, p)| {
                *i >= limit || !self.targets.contains(id) || !(0.0..=1.0).contains(p)
            })
        {
            return Err("invalid retinal checkpoint");
        }
        Ok(())
    }

    pub fn learned(&self) -> impl Iterator<Item = (u64, f32, f32)> + '_ {
        self.weights.iter().map(|(id, w)| (*id, w.rapid, w.stable))
    }
}
