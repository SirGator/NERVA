//! Exact event times for the block interface. Synapse IDs follow row order.

use super::{AdaptiveSensoryTissue, SensoryError, SensorySource};
use crate::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    learning::PairStdp,
    primitives::Weight,
    runtime::{ObservationEvent, Simulation},
};

const PERIOD_US: u64 = 1_000;
const ARRIVAL_US: u64 = 100;

/// Schedule only the set bits, in order.
fn stimulate(
    sim: &mut Simulation<PairStdp>,
    target: usize,
    mut bits: u64,
    offset: u64,
    magnitude: f32,
) -> Result<(), SensoryError> {
    while bits != 0 {
        let t = u64::from(bits.trailing_zeros()) * PERIOD_US + offset;
        sim.schedule_external_input(SimTime(t), NeuronId(target as u64), magnitude)?;
        bits &= bits - 1;
    }
    Ok(())
}

impl AdaptiveSensoryTissue {
    /// Export a fresh native network. Receptors are numbered from zero,
    /// followed by the internal cells. Each recurrent delay is one or two
    /// milliseconds. The caller owns any subsequent changes to this copy.
    pub fn network(&self) -> Network {
        let mut net = Network::new();
        let r = self.receptors.len();
        let sources = self
            .receptors
            .iter()
            .map(|&p| (p, Polarity::Excitatory, 1.0));
        let cells = self
            .cells
            .iter()
            .zip(&self.thresholds)
            .map(|(&(p, sign), &t)| (p, sign, t));
        for (i, (pos, sign, threshold)) in sources.chain(cells).enumerate() {
            let config = NeuronConfig {
                resting_potential: 0.0,
                reset_potential: 0.0,
                threshold,
                membrane_tau_us: 60.0,
                refractory_period_us: 750,
                ..NeuronConfig::default()
            };
            let cell = Neuron::new(NeuronId(i as u64), pos, sign, None, config, SimTime::ZERO)
                .expect("validated cell geometry and bounded threshold");
            net.add_neuron(cell).expect("distinct cell IDs");
        }
        for (i, row) in self.incoming().enumerate() {
            for edge in row {
                let (pre, delay) = match edge.source {
                    SensorySource::Receptor(j) => (j, ARRIVAL_US),
                    SensorySource::Cell(j) => (r + j, u64::from(edge.lag) * PERIOD_US),
                };
                let synapse = Synapse::new(
                    SynapseId(net.synapse_count() as u64),
                    NeuronId(pre as u64),
                    NeuronId((r + i) as u64),
                    Weight::new(edge.weight).expect("bounded weight"),
                    delay,
                    self.rules.stdp,
                )
                .expect("positive delay and bounded magnitude");
                net.add_synapse(synapse)
                    .expect("distinct contacts on validated endpoints");
            }
        }
        net
    }

    pub(super) fn run_episode(
        &self,
        receptors: &[u64],
        feedback: Option<&[u64]>,
        learn: bool,
    ) -> Result<(Vec<u64>, Network), SensoryError> {
        let r = self.receptors.len();
        if receptors.len() != r || feedback.is_some_and(|f| f.len() != self.cells.len()) {
            return Err(SensoryError::Shape);
        }
        let rule = PairStdp::new(&LearningConfig {
            enabled: learn,
            a_plus: 0.002,
            a_minus: 0.0024,
            tau_plus_us: 800.0,
            tau_minus_us: 800.0,
            stdp_window_us: 1500,
            min_weight: 0.05,
            max_weight: 1.0,
            ..LearningConfig::default()
        });
        let mut sim = Simulation::new(self.network(), rule, RuntimeConfig::default(), 100.0)?;
        for (j, &bits) in receptors.iter().enumerate() {
            stimulate(&mut sim, j, bits, 0, 1.0)?;
        }
        if let Some(history) = feedback {
            for (j, &bits) in history.iter().enumerate() {
                stimulate(&mut sim, j + r, bits, ARRIVAL_US, 0.5)?;
            }
        }
        sim.run_until(SimTime(64 * PERIOD_US - 1))?;
        let mut spikes = vec![0u64; self.cells.len()];
        for event in sim.event_log() {
            if let ObservationEvent::SpikeEmitted(spike) = event {
                let id = spike.neuron_id.0 as usize;
                if id >= r {
                    debug_assert_eq!(spike.time.0 % PERIOD_US, ARRIVAL_US);
                    spikes[id - r] |= 1u64 << (spike.time.0 / PERIOD_US);
                }
            }
        }
        Ok((spikes, sim.into_parts().0))
    }
}
