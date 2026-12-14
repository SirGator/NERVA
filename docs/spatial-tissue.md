# Spatial tissue

`NervousSystem` runs one graph and one event queue. A `RegionConfig` describes
a population of new cells and a spatial contribution to tissue properties.
Each construction site has a centre, a Gaussian spread along each of the
three axes, and a grid for placing new cells. The grid supports one or more
layers. Use `spawn_regions` to make all initial fields available before
sampling any cells.

```rust
use nerva::{NervousSystem, RegionConfig, SystemConfig, core::SimTime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut system = NervousSystem::new(SystemConfig { seed: 42, ..Default::default() })?;
    let mut left = RegionConfig::new(32);
    left.geometry.center.x = -1.;
    left.plasticity.learning_rate = 0.006;
    let mut right = RegionConfig::new(32);
    right.geometry.center.x = 1.;
    right.plasticity.learning_rate = 0.024;

    let sites = system.spawn_regions([left, right])?;
    let input = system.region(sites[0]).unwrap().neurons[0];
    system.schedule_external_input(SimTime(10), input, 20.)?;
    system.run_until(SimTime(500))?;
    system.spawn_region(RegionConfig::new(8))?;
    system.run_until(SimTime(1_000))?;
    Ok(())
}
```

## From fields to cells and synapses

- `NeuralSpace::influences` returns the normalized Gaussian weights for a
  position. `NeuralSpace::sample` combines continuous electrical settings,
  receptor sensitivities, release, Pair-STDP parameters, and growth settings.
  Neuron polarity follows a seeded draw from the local probability of
  inhibition. The synapse template for a cell's initial inputs also draws
  plasticity and optional short-term release from their local probabilities.
- Processing cells use the existing native neuron dynamics. Each postsynaptic
  cell has its own Pair-STDP parameters and traces. Chemistry, when enabled,
  uses the simulation's shared volume transmission field. A new cell samples
  active chemistry at birth while existing cells keep their scheduled updates.
- Initial incoming contacts are selected from all eligible processing cells
  present at construction. Each new cell gets up to `SystemConfig::fan_in`
  contacts. The local growth profile determines how often source selection
  favours short distances. The remaining contacts use seeded sampling across
  the tissue. The initial budget excludes peripheral channels.
- The IDs returned by `spawn_region` and `spawn_regions` identify construction
  records. They provide anchor cells for devices and for optional explicit
  projections with `connect_regions` and `connect_bidirectional`. Those
  projections add distinct source-target pairs to the live graph. They
  require enough available pairs in each requested direction.
- Extending the tissue preserves existing cells, fields, synapses, learning
  state and pending events. `cell_profile` returns the settings sampled for a
  cell at birth. `space().sample` describes the field mixture currently
  available for construction at that position. Existing cells can receive
  new connections through adaptive replacement or an explicit projection.

## Devices and adaptation

`attach_sensor` uses the existing receptor trait and direct transduction.
`attach_sensor_with_transducer` accepts a custom encoder. A declared channel
routes through the native nerve mapping to a sensory cell. Adapters supply
time-ordered or buffered observations through the requested inclusive horizon.
A channel's anchor sets its sensory cell's position and provides a candidate
processing target. Use `SensorConfig::fan_in` to set the number of nearby
receptor contacts per target. Inputs scheduled from the host can also target
individual cells through `schedule_external_input`.

`attach_effector` creates a motor cell per channel, driven via a native
synapse from the chosen processing cell. The effector receives timestamped
pulses in arrival order through the requested horizon. A positive motor
response requires sufficient excitatory input to the motor cell. For
interactive feedback the host can run to successive horizons between
observations and actions.

With `development`, structural adaptation scores timestamped native spikes
in 64-bin evidence windows. Tissue contacts compare coactivity across
processing cells. Sensory contacts compare available receptor cells of their
own device. Both use the local covariance and sensory evidence arithmetic
from the earlier experimental modules. A candidate must clear the incumbent's
support, distance and redundancy costs. Replacements preserve contact budgets
and cancel pending arrivals only for the removed synapses. Weights and traces
on retained contacts carry forward. The earlier episode interfaces remain
available for reproducing their original experiments.

Use `set_learning_enabled(false)` for a probe with fixed weights and
connectivity. The convenience API supports live extension in memory.
Persistence of the full system, including adapters and adaptation windows,
is outside its current API.

## Matched reference probe

The reference example places 1,024 visual cells, 2,048 association cells and
1,024 memory cells around three centres. It adds 64 sensor cells and 16 motor
cells. The spacing, placement seed, stimulus, and total of 32,848 synapses
are matched within each seed. The three conditions apply the Gaussian
mixture, the strongest field, or a spatially constant mixture weighted by
the size of each population.

```bash
cargo run --release --features development --example spatial_tissue -- 42
```

The example measures spikes by construction site and pulses delivered to
the motor adapter during a fixed synthetic stimulus. With seeds 41–45,
the smooth and homogeneous conditions delivered zero motor pulses. The
sharp condition delivered 57 and 108 pulses for seeds 41 and 42 and
zero for the other three. This probe measures signal propagation and
sensitivity to the seed. Evaluation of invariance, binding, delayed recall,
retention during learning, and functional cooperation needs separate tasks
and matched readouts.
