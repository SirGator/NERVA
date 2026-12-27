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
