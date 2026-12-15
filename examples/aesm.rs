//! An illustrative timing control with two cells. The host supplies both
//! pulses. This is a mechanism check, not an acquisition test.
use nerva::{
    config::{LearningConfig, NeuronConfig, RuntimeConfig},
    core::{Network, Neuron, NeuronId, Polarity, SimTime, Synapse, SynapseId},
    framework::{
        GraphBuilder,
        aesm::{AesmConfig, Budget, Conduction},
    },
    learning::PairStdp,
    math::Position3D,
    primitives::Weight,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut net = Network::new();
    for i in 0..2 {
        net.add_neuron(Neuron::new(
            NeuronId(i),
            Position3D::new(i as f32, 0., 0.),
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    let link = SynapseId(10);
    net.add_synapse(Synapse::new(
        link,
        NeuronId(0),
        NeuronId(1),
        Weight::new(0.4)?,
        2000,
        true,
    )?)?;
    let rule = PairStdp::try_from_config(&LearningConfig::default())?;
    let mut model =
        GraphBuilder::new(net, rule, RuntimeConfig::default(), 5.).build_aesm(AesmConfig {
            conduction: Some(Conduction::default()),
            budget: Some(Budget::default()),
            weight_plasticity: false,
            ..Default::default()
        })?;
    println!("window,delay_us,demand,paid,remaining");
    for i in 0..5 {
        let t = i * 32_000;
        for (dt, id) in [(1000, 0), (3250, 1)] {
            model.schedule_external_input(SimTime(t + dt), NeuronId(id), 30.)?;
        }
        let s = model.run_window(SimTime(t + 32_000), true)?.stats;
        let delay = model.network().synapse(link).unwrap().delay_us();
        println!("{i},{delay},{},{},{}", s.demand, s.spent, s.after);
    }
    let pulse = [(SimTime(161_000), NeuronId(0), 30.)];
    let natural = model.probe(SimTime(192_000), pulse, &[])?;
    let cut = model.probe(SimTime(192_000), pulse, &[link])?;
    println!(
        "arrivals with contact {}, muted {}",
        natural.stats.arrivals, cut.stats.arrivals
    );
    Ok(())
}
