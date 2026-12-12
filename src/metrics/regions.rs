//! Bounded regional monitoring for fixed populations with dense zero-based IDs.
//! Only observed events are counted. The routing matrix is independent of the
//! static adjacency and remains meaningful when in-flight edges are pruned.
use crate::{core::NeuronId, debug::Observer, runtime::ObservationEvent};

/// Counts for a half-open interval of simulation time.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct RegionActivity {
    /// Number of emitted spikes.
    pub spikes: u64,
    /// Number of different spiking neurons.
    pub active: usize,
    /// Earliest emission in simulation microseconds.
    pub first_us: Option<u64>,
    /// Counts in consecutive time bins, including silent bins.
    pub bins: Vec<u64>,
    /// Local maintenance events, including subthreshold effects.
    pub homeostasis: u64,
}

/// Measured synaptic arrivals for one ordered pair of regions.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RouteActivity {
    /// Includes zero-amplitude arrivals.
    pub arrivals: u64,
    /// Sum of positive amplitudes.
    pub positive: f64,
    /// Sum of negative amplitudes, retaining the sign.
    pub negative: f64,
}

/// Reusable, passive observer. Memory scales with cell count, region pairs
/// and time bins. No history of individual events or weights is required.
pub struct RegionWindow {
    groups: Vec<u8>,
    counts: Vec<u64>,
    touched: Vec<usize>,
    regions: Vec<RegionActivity>,
    routes: Vec<RouteActivity>,
    start: u64,
    bin_us: u64,
    /// Synaptic magnitude increases, counted per update.
    pub stronger: u64,
    /// Synaptic magnitude decreases, counted per update.
    pub weaker: u64,
    /// Total absolute change in magnitudes.
    pub movement: f64,
    /// Relevant events outside the configured window or ID range.
    pub rejected: u64,
}

impl RegionWindow {
    /// The group at index i corresponds to NeuronId(i). Empty groups are valid.
    pub fn new(
        groups: Vec<u8>,
        regions: usize,
        bins: usize,
        bin_us: u64,
    ) -> Result<Self, &'static str> {
        if !(1..=256).contains(&regions)
            || groups.iter().any(|&g| g as usize >= regions)
            || !(1..=65536).contains(&bins)
            || bin_us == 0
            || bin_us.checked_mul(bins as u64).is_none()
        {
            return Err("invalid partition or time bins");
        }
        Ok(Self {
            counts: vec![0; groups.len()],
            groups,
            touched: Vec::new(),
            regions: vec![
                RegionActivity {
                    bins: vec![0; bins],
                    ..Default::default()
                };
                regions
            ],
            routes: vec![RouteActivity::default(); regions * regions],
            bin_us,
            start: 0,
            stronger: 0,
            weaker: 0,
            movement: 0.,
            rejected: 0,
        })
    }

    /// Start another interval. Clearing individual counts only visits active cells.
    pub fn begin(&mut self, start_us: u64) {
        self.start = start_us;
        for i in self.touched.drain(..) {
            self.counts[i] = 0;
        }
        for r in &mut self.regions {
            r.spikes = 0;
            r.active = 0;
            r.first_us = None;
            r.homeostasis = 0;
            r.bins.fill(0);
        }
        self.routes.fill(RouteActivity::default());
        self.stronger = 0;
        self.weaker = 0;
        self.movement = 0.;
        self.rejected = 0;
    }

    /// Ordered region summaries.
    pub fn regions(&self) -> &[RegionActivity] {
        &self.regions
    }

    /// Source-major square matrix of actual arrivals.
    pub fn routes(&self) -> &[RouteActivity] {
        &self.routes
    }

    /// Pairs of neuron ID and spike count, in first-observation order.
    pub fn active(&self) -> impl ExactSizeIterator<Item = (NeuronId, u64)> + '_ {
        self.touched
            .iter()
            .map(|&i| (NeuronId(i as u64), self.counts[i]))
    }

    fn location(&self, id: NeuronId) -> Option<usize> {
        Some(*self.groups.get(usize::try_from(id.0).ok()?)? as usize)
    }

    fn bin(&self, timestamp: u64) -> Option<usize> {
        let i = timestamp.checked_sub(self.start)? / self.bin_us;
        (i < self.regions[0].bins.len() as u64).then_some(i as usize)
    }

    fn accept(&mut self, event: &ObservationEvent) -> Option<()> {
        match event {
            ObservationEvent::SpikeEmitted(spike) => {
                let bin = self.bin(spike.time.0)?;
                let group = self.location(spike.neuron_id)?;
                let i = spike.neuron_id.0 as usize;
                let r = &mut self.regions[group];
                if self.counts[i] == 0 {
                    self.touched.push(i);
                    r.active += 1;
                }
                self.counts[i] += 1;
                r.spikes += 1;
                r.bins[bin] += 1;
                r.first_us = Some(r.first_us.unwrap_or(u64::MAX).min(spike.time.0));
            }
            ObservationEvent::SynapticArrival {
                time,
                source,
                target,
                amplitude,
                ..
            } => {
                self.bin(time.0)?;
                let pair = self.location(*source)? * self.regions.len() + self.location(*target)?;
                let route = &mut self.routes[pair];
                route.arrivals += 1;
                route.positive += f64::from(amplitude.max(0.));
                route.negative += f64::from(amplitude.min(0.));
            }
            ObservationEvent::WeightChanged {
                time,
                old_weight,
                new_weight,
                ..
            } => {
                self.bin(time.0)?;
                let delta = f64::from(new_weight.get()) - f64::from(old_weight.get());
                self.stronger += u64::from(delta > 0.);
                self.weaker += u64::from(delta < 0.);
                self.movement += delta.abs();
            }
            ObservationEvent::HomeostasisChanged {
                time, neuron_id, ..
            } => {
                self.bin(time.0)?;
                let group = self.location(*neuron_id)?;
                self.regions[group].homeostasis += 1;
            }
            _ => {}
        }
        Some(())
    }
}

impl Observer<ObservationEvent> for RegionWindow {
    fn observe(&mut self, event: &ObservationEvent) {
        if self.accept(event).is_none() {
            self.rejected += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::core::{SimTime, Spike, SynapseId};
    use crate::primitives::Weight;

    #[test]
    fn disjoint_counts_sparse_reset_and_half_open_bins() {
        let mut r = RegionWindow::new(vec![1, 0, 0], 2, 2, 10).unwrap();
        r.begin(5);
        for (i, t) in [(0, 4), (1, 5), (1, 14), (2, 15), (0, 24), (0, 25), (3, 12)] {
            r.observe(&ObservationEvent::SpikeEmitted(Spike::new(
                NeuronId(i),
                SimTime(t),
            )));
        }
        assert_eq!(r.regions()[0].bins, [2, 1]);
        assert_eq!(r.regions()[1].first_us, Some(24));
        assert_eq!(r.regions()[0].active, 2);
        assert_eq!(r.active().count(), 3);
        assert_eq!(r.rejected, 3);
        r.begin(25);
        assert_eq!(r.active().count(), 0);
        assert_eq!(r.regions()[0].bins, [0, 0]);
        assert_eq!(r.rejected, 0);
        assert!(RegionWindow::new(vec![1], 1, 1, 1).is_err());
    }

    #[test]
    fn signed_arrivals_are_separate_from_changes_in_weight() {
        let mut r = RegionWindow::new(vec![0, 1], 2, 5, 10).unwrap();
        for amplitude in [-0.5, 0., 0.25] {
            r.observe(&ObservationEvent::SynapticArrival {
                time: SimTime(1),
                source: NeuronId(1),
                target: NeuronId(0),
                synapse_id: SynapseId(7),
                amplitude,
            });
        }
        r.observe(&ObservationEvent::WeightChanged {
            time: SimTime(3),
            synapse_id: SynapseId(7),
            old_weight: Weight::new(0.75).unwrap(),
            new_weight: Weight::new(0.25).unwrap(),
        });
        assert_eq!(
            r.routes()[2],
            RouteActivity {
                arrivals: 3,
                positive: 0.25,
                negative: -0.5
            }
        );
        assert_eq!(r.routes()[1].arrivals, 0);
        assert_eq!((r.stronger, r.weaker, r.movement), (0, 1, 0.5));
    }
}
