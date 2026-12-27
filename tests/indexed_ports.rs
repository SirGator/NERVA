use nerva::{
    config::NeuronConfig,
    core::{Network, Neuron, NeuronId, Polarity, SimTime},
    math::Position3D,
    ports::{
        NeuronPortError, SparseNeuronPulse, indexed_neuron_drive, read_neuron_activities,
        resolve_neuron_port_rows, validate_indexed_neuron_ports,
    },
};

#[test]
fn stable_port_ids_rebind_after_an_interior_cell_is_removed()
-> Result<(), Box<dyn std::error::Error>> {
    let mut network = Network::new();
    for id in [10, 20, 40, 60].map(NeuronId) {
        network.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime::ZERO,
        )?)?;
    }
    let inputs = [NeuronId(40), NeuronId(10)];
    let outputs = [NeuronId(60)];
    validate_indexed_neuron_ports(&network, &inputs, &outputs)?;
    assert_eq!(indexed_neuron_drive(&inputs, 0, 0.9)?, (NeuronId(40), 0.9));
    let layout: Vec<_> = network.neuron_ids().collect();
    assert_eq!(resolve_neuron_port_rows(&layout, &inputs)?, vec![2, 0]);
    assert_eq!(resolve_neuron_port_rows(&layout, &outputs)?, vec![3]);

    network.remove_neuron(NeuronId(20))?;
    validate_indexed_neuron_ports(&network, &inputs, &outputs)?;
    let layout: Vec<_> = network.neuron_ids().collect();
    let rows = resolve_neuron_port_rows(&layout, &outputs)?;
    assert_eq!(rows, vec![2]);
    let state = [1.0, 3.0, 4.0];
    assert_eq!(read_neuron_activities(&state, &rows)?, vec![4.0]);
    assert_eq!(state, [1.0, 3.0, 4.0]);
    assert_eq!(
        validate_indexed_neuron_ports(&network, &inputs, &[NeuronId(40)]),
        Err(NeuronPortError::DuplicateNeuron(NeuronId(40))),
    );
    network.remove_neuron(NeuronId(60))?;
    assert_eq!(
        validate_indexed_neuron_ports(&network, &inputs, &outputs),
        Err(NeuronPortError::MissingNeuron(NeuronId(60))),
    );
    Ok(())
}

#[test]
fn rejected_delivery_leaves_previous_pulses_pending() -> Result<(), Box<dyn std::error::Error>> {
    let mut pulse = SparseNeuronPulse::new(&[1.0, 0.5])?;
    let id = NeuronId(40);
    pulse.try_tick(
        Some((id, 2.0)),
        |row| -> Result<(), Box<dyn std::error::Error>> {
            assert_eq!(row, &[(id, 2.0)]);
            Ok(())
        },
    )?;
    let rejected = pulse.try_tick(
        Some((id, 3.0)),
        |row| -> Result<(), Box<dyn std::error::Error>> {
            assert_eq!(row, &[(id, 4.0)]);
            Err("delivery failed".into())
        },
    );
    assert_eq!(rejected.unwrap_err().to_string(), "delivery failed");
    pulse.try_tick(None, |row| -> Result<(), Box<dyn std::error::Error>> {
        assert_eq!(row, &[(id, 1.0)]);
        Ok(())
    })?;
    Ok(())
}

#[test]
fn reset_discards_even_overlapping_pulses_without_reallocating()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pulse = SparseNeuronPulse::new(&[1., 0.75, 0.5])?;
    let allocated = pulse.buffer_bytes();
    for i in [3, 5, 3, 5] {
        pulse.try_tick(Some((NeuronId(i), 2.)), |_| {
            Ok::<_, Box<dyn std::error::Error>>(())
        })?;
    }
    pulse.reset();
    let mut rows = vec![];
    for input in [None, Some((NeuronId(5), 2.)), None, None, None] {
        pulse.try_tick(input, |row| -> Result<(), Box<dyn std::error::Error>> {
            rows.push(row.to_vec());
            Ok(())
        })?;
    }
    assert!(rows[0].is_empty() && rows[4].is_empty());
    assert_eq!(rows[1..4], [2., 1.5, 1.].map(|x| vec![(NeuronId(5), x)]));
    assert_eq!(allocated, pulse.buffer_bytes());
    Ok(())
}

#[test]
fn token_ports_fail_closed_on_stale_or_removed_cells() -> Result<(), Box<dyn std::error::Error>> {
    use nerva::ports::TokenPorts;
    let [a, b, c, d, other] = [99, 57, 1, 80, 42].map(NeuronId);
    let mut net = Network::new();
    for id in [a, b, c, d, other] {
        net.add_neuron(Neuron::new(
            id,
            Position3D::ORIGIN,
            Polarity::Excitatory,
            None,
            NeuronConfig::default(),
            SimTime(23),
        )?)?;
    }
    for (x, y) in [(vec![], vec![]), (vec![a], vec![b, c])] {
        assert_eq!(
            TokenPorts::new(&net, x, y),
            Err(NeuronPortError::InvalidTokenWidth)
        );
    }
    assert_eq!(
        TokenPorts::new(&net, vec![a, b], vec![a, d]),
        Err(NeuronPortError::DuplicateNeuron(a))
    );
    let ports = TokenPorts::new(&net, vec![a, b], vec![d, c])?;
    assert_eq!(ports.drive(1, 1.3)?, (b, 1.3));
    assert_eq!(
        ports.drive(2, 0.),
        Err(NeuronPortError::InvalidInputIndex(2))
    );
    assert_eq!(
        ports.drive(0, f32::NAN),
        Err(NeuronPortError::NonFiniteAmplitude)
    );
    assert_eq!(
        ports.spike_traces(&net, SimTime(22)),
        Err(NeuronPortError::StaleObservation(d))
    );
    assert_eq!(ports.spike_traces(&net, SimTime(23))?, [0., 0.]);
    net.remove_neuron(other)?;
    ports.validate(&net)?;
    assert_eq!(ports.inputs(), [a, b]);
    assert_eq!(ports.outputs(), [d, c]);
    net.remove_neuron(c)?;
    assert_eq!(ports.validate(&net), Err(NeuronPortError::MissingNeuron(c)));
    assert_eq!(
        ports.spike_traces(&net, SimTime(24)),
        Err(NeuronPortError::MissingNeuron(c))
    );
    assert_eq!(ports.into_lists(), (vec![a, b], vec![d, c]));
    Ok(())
}

#[test]
fn branching_a_pulse_retains_pending_drives_and_the_scratch_bound()
-> Result<(), Box<dyn std::error::Error>> {
    let mut pulse = SparseNeuronPulse::new(&[1., 0.5, 0.25])?;
    let id = NeuronId(7);
    pulse.try_tick(Some((id, 4.)), |_| Ok::<_, Box<dyn std::error::Error>>(()))?;
    let mut branch = pulse.clone();
    assert_eq!(pulse.buffer_bytes(), branch.buffer_bytes());
    pulse.reset();
    pulse.clone_from(&branch);
    for stream in [&mut pulse, &mut branch] {
        for v in [2., 1.] {
            stream.try_tick(None, |row| -> Result<(), Box<dyn std::error::Error>> {
                assert_eq!(row, &[(id, v)]);
                Ok(())
            })?;
        }
    }
    Ok(())
}
