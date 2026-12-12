use nerva::{
    config::NeuronConfig,
    core::{Neuron, NeuronId, Polarity, SimTime},
    math::Position3D,
};

#[test]
fn shared_parameters_keep_independent_cells_equivalent_to_neurons() {
    let neuron = |id| {
        Neuron::new(
            NeuronId(id),
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )
        .unwrap()
    };
    let mut neurons = [neuron(7), neuron(8)];
    let params = neurons[0].numerical_params();
    let mut states = [neurons[0].numerical_state(); 2];
    for (time, a, b) in [(1, 1.5, 0.1), (250, 1., -0.3), (10001, -0.4, 1.2)] {
        for ((cell, state), x) in neurons.iter_mut().zip(&mut states).zip([a, b]) {
            let time = SimTime(time);
            let spike = cell.integrate_input(time, x).unwrap();
            let fired = state
                .integrate_input_with_components(&params, time, x, x.abs(), (-x).max(0.))
                .unwrap();
            assert_eq!(spike.is_some(), fired);
            assert_eq!(cell.numerical_state(), *state);
        }
    }
    assert_ne!(states[0], states[1]);
}
