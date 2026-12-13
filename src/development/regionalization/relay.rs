//! Synchronous volleys on a frozen tissue. Bits here are independent trials.
//! No elapsed membrane time, residual voltage or plasticity is implicit.

use super::{GrowthError, Tissue};

/// Local rule for combining delayed spikes and a present sensory impulse.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Drive {
    /// Add threshold minus one per local impulse to the recurrent input.
    Integrate,
    /// Saturate the recurrent contribution at threshold minus one before addition.
    Coincide,
}

// Bit k of above[j] is set iff at least j inputs fired on trial k.
// One extra level above the maximal threshold is used for calibration.
fn cumulative(sources: &[usize], input: &[u64], limit: usize) -> [u64; 10] {
    let mut above = [0u64; 10];
    above[0] = u64::MAX;
    for &j in sources {
        let active = input[j];
        for k in (1..=limit).rev() {
            above[k] |= above[k - 1] & active;
        }
    }
    above
}

impl Tissue {
    /// One update on 64 independent histories. To advance time, pass the
    /// return value to the next call. Missing input means recurrent drive only.
    /// The sensory and recurrent vectors have one word per cell.
    pub fn relay(
        &self,
        previous: &[u64],
        input: Option<(&[u64], Drive)>,
    ) -> Result<Vec<u64>, GrowthError> {
        let n = self.threshold.len();
        if previous.len() != n || input.is_some_and(|(v, _)| v.len() != n) {
            return Err(GrowthError("one word per cell and volley required"));
        }
        let mut out = Vec::with_capacity(n);
        for (i, sources) in self.incoming().enumerate() {
            let cue = input.map_or(0, |(s, _)| s[i]);
            let level = usize::from(self.threshold[i]);
            let limit = if matches!(input, Some((_, Drive::Coincide))) {
                1
            } else {
                level
            };
            let above = cumulative(sources, previous, limit);
            out.push(above[level] | (cue & above[1]));
        }
        Ok(out)
    }

    /// Calibrate each local threshold against that cell's own observed
    /// spikes on frozen input rows. One error costs four units. Add one
    /// unit when the response is wrong or lacks a one-spike safety margin.
    /// Ties prefer less movement, then the lower threshold. Replaying a
    /// block never changes the graph, field or contact confirmation counts.
    pub fn calibrate(&mut self, windows: &[Vec<u64>]) -> Result<(), GrowthError> {
        if windows.is_empty()
            || windows.len() > u32::MAX as usize
            || windows.iter().any(|row| row.len() != self.threshold.len())
        {
            return Err(GrowthError(
                "calibration requires complete nonempty histories",
            ));
        }
        let high = self.width.min(8);
        for (i, row) in self.sources.chunks_exact(self.width).enumerate() {
            let mut cost = [0u64; 9];
            for block in windows {
                let c = cumulative(row, block, high + 1);
                let own = block[i];
                for t in 2..=high {
                    let errors = (c[t] ^ own).count_ones();
                    let weak = ((own & !c[t + 1]) | (!own & c[t - 1])).count_ones();
                    cost[t] += u64::from(4 * errors + weak);
                }
            }
            let old = self.threshold[i];
            self.threshold[i] = (2..=high as u8)
                .min_by_key(|&t| (cost[t as usize], t.abs_diff(old), t))
                .expect("validated input width");
        }
        Ok(())
    }

    /// Set all thresholds from a snapshot. Validation precedes mutation.
    pub fn set_thresholds(&mut self, levels: &[u8]) -> Result<(), GrowthError> {
        let high = self.width.min(8) as u8;
        if levels.len() != self.threshold.len() || levels.iter().any(|t| !(2..=high).contains(t)) {
            return Err(GrowthError(
                "thresholds must be in 2..=min(width,8) for every cell",
            ));
        }
        self.threshold.copy_from_slice(levels);
        Ok(())
    }
}

/// A local coincidence counter per input-output contact. Paired input
/// and demonstrated output spikes strengthen that contact by one unit.
/// Reads are linear before strict maximum selection. Counts are not
/// divided by class frequencies, so unequal presentation rates matter.
#[derive(Clone, Debug)]
pub struct CoincidenceBank<const K: usize> {
    counts: Vec<[u32; K]>,
    blocks: u32,
}

impl<const K: usize> CoincidenceBank<K> {
    /// Start with zero contacts on each of K outputs.
    pub fn new(cells: usize) -> Result<Self, GrowthError> {
        if !(2..=256).contains(&K) || !(1..=1_000_000).contains(&cells) {
            return Err(GrowthError(
                "expected 2..=256 outputs and 1..=1000000 cells",
            ));
        }
        Ok(Self {
            counts: vec![[0; K]; cells],
            blocks: 0,
        })
    }

    /// Present simultaneous input and output spikes. Silent output
    /// positions are ignored, including any trials held aside for validation.
    pub fn observe(&mut self, spikes: &[u64], outputs: &[u64; K]) -> Result<(), GrowthError> {
        if spikes.len() != self.counts.len() || self.blocks >= u32::MAX / 64 {
            return Err(GrowthError(
                "incorrect dimensions or full coincidence counters",
            ));
        }
        for (&s, row) in spikes.iter().zip(&mut self.counts) {
            for (w, &v) in row.iter_mut().zip(outputs) {
                *w += (s & v).count_ones();
            }
        }
        self.blocks += 1;
        Ok(())
    }

    /// Read one row of K local contact counts per afferent.
    pub fn contacts(&self) -> &[[u32; K]] {
        &self.counts
    }

    /// Sum active contact counts and emit a spike only on a strict
    /// maximum. A silent trial or tied top outputs cause no response.
    pub fn respond(&self, spikes: &[u64]) -> Result<[u64; K], GrowthError> {
        if spikes.len() != self.counts.len() {
            return Err(GrowthError("incorrect input dimension"));
        }
        let mut sums = [[0u64; K]; 64];
        for (&s, row) in spikes.iter().zip(&self.counts) {
            let mut active = s;
            while active != 0 {
                let t = active.trailing_zeros() as usize;
                for (sum, &v) in sums[t].iter_mut().zip(row) {
                    *sum += u64::from(v);
                }
                active &= active - 1;
            }
        }
        let mut out = [0; K];
        for (t, row) in sums.iter().enumerate() {
            let mut top = 0;
            let mut winner = None;
            for (k, &v) in row.iter().enumerate() {
                if v > top {
                    top = v;
                    winner = Some(k);
                } else if v == top {
                    winner = None;
                }
            }
            if let Some(k) = winner {
                out[k] |= 1u64 << t;
            }
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::development::regionalization::Growth;
    use crate::{
        config::NeuronConfig,
        core::{Neuron, NeuronId, Polarity, SimTime},
        math::Position3D,
    };

    #[test]
    fn threshold_matches_isolated_lif_for_every_input_count() {
        let mut net = Tissue::new(128, 64, 100, Growth::Fixed).unwrap();
        let mut cell = Neuron::new(
            NeuronId::new(0),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig {
                resting_potential: 0.,
                reset_potential: 0.,
                threshold: 3.5,
                membrane_tau_us: 300.,
                refractory_period_us: 100,
                ..Default::default()
            },
            SimTime::ZERO,
        )
        .unwrap();
        let mut clock = 0;
        for t in 2u8..=8 {
            net.threshold.fill(t);
            cell.set_threshold(f32::from(t) - 0.5).unwrap();
            let mut presyn = vec![0; 128];
            for (k, &j) in net.incoming().next().unwrap().iter().enumerate() {
                // Trial 0 is silent. Trial k has k active contacts.
                presyn[j] = u64::MAX.checked_shl(k as u32 + 1).unwrap_or(0);
            }
            for mode in [Drive::Integrate, Drive::Coincide] {
                for cue in [0, u64::MAX] {
                    let post = net.relay(&presyn, Some((&[cue; 128], mode))).unwrap();
                    for k in 0u8..64 {
                        let recurrent = if mode == Drive::Coincide {
                            k.min(t - 1)
                        } else {
                            k
                        };
                        let current = recurrent + if cue == 0 { 0 } else { t - 1 };
                        clock += 50_000;
                        let actual = cell
                            .integrate_input(SimTime(clock), f32::from(current))
                            .unwrap()
                            .is_some();
                        assert_eq!((post[0] >> k) & 1, u64::from(actual));
                    }
                }
            }
            assert_eq!(net.relay(&[u64::MAX; 128], None).unwrap()[0], u64::MAX);
        }
        assert!(net.relay(&[], None).is_err());
        assert!(net.relay(&[0; 128], Some((&[], Drive::Integrate))).is_err());
    }

    #[test]
    fn calibration_is_local_and_atomic() {
        let mut net = Tissue::new(32, 8, 7, Growth::Fixed).unwrap();
        let edges = net.sources.clone();
        let mut samples = vec![0; 32];
        samples[0] = 0xAAAA_AAAA_AAAA_AAAA;
        for &j in &net.sources[0..3] {
            samples[j] = samples[0];
        }
        let history = vec![samples];
        net.calibrate(&history).unwrap();
        assert_eq!(net.thresholds()[0], 2);
        assert_eq!(net.sources, edges);
        let learned = net.thresholds().to_vec();
        net.calibrate(&history).unwrap();
        assert!(net.calibrate(&[]).is_err());
        assert!(net.calibrate(&[vec![1; 31]]).is_err());
        let mut bad = vec![3; 32];
        bad[31] = 9;
        assert!(net.set_thresholds(&bad).is_err());
        assert_eq!(net.thresholds(), learned);
        net.set_thresholds(&[4; 32]).unwrap();
        assert_eq!(net.thresholds(), [4; 32]);
    }

    #[test]
    fn teaching_does_not_read_silent_positions_or_break_ties() {
        let mut bank = CoincidenceBank::<3>::new(2).unwrap();
        assert_eq!(bank.respond(&[1, 2]).unwrap(), [0; 3]);
        bank.observe(&[0b1101, 0b1110], &[1, 2, 0]).unwrap();
        assert_eq!(bank.contacts(), &[[1, 0, 0], [0, 1, 0]]);
        assert_eq!(bank.respond(&[0b101, 0b110]).unwrap(), [1, 2, 0]);
        bank.observe(&[3, 3], &[0, 0, 3]).unwrap();
        assert_eq!(bank.respond(&[0b101, 0b110]).unwrap(), [0, 0, 7]);
        let before = bank.clone();
        assert!(bank.observe(&[0], &[0; 3]).is_err());
        assert_eq!(bank.contacts(), before.contacts());
        assert!(bank.respond(&[]).is_err());
        assert!(CoincidenceBank::<1>::new(20).is_err());
    }
}
