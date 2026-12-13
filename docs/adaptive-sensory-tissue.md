# Adaptive sensory tissue

Enable `development` to use `nerva::development::AdaptiveSensoryTissue`.
A receptor is a point in space with a binary spike history. A cell has a
position, a fixed polarity and two local pools of candidate inputs.
The host specifies the initial projection and the accessible anatomy.
The API has no object identities, class labels, region names or learning target.

## Minimal experiment

```rust
use nerva::{
    core::Polarity,
    development::{AdaptiveSensoryTissue, SensoryRules, SensorySource},
    math::Position3D,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let line = (0..5).map(|i| Position3D::new(i as f32, 0., 0.)).collect();
    let mut t = AdaptiveSensoryTissue::nearest(
        line, vec![(Position3D::ORIGIN, Polarity::Excitatory)],
        5, 0, SensoryRules {
            receptor_inputs: 3, lateral_inputs: 0,
            stdp: false, homeostasis: false, ..Default::default()
        },
    )?;
    let probe = [0, 1, 0, 1, 0];
    assert_eq!(t.respond(&probe, None)?, [0]);
    let train = 0x5555_5555_5555_5555;
    let (_, changes) = t.develop(&[0, train, train, train, 0], None)?;
    assert_eq!(changes.receptors, 1);
    assert_eq!(t.incoming().next().unwrap()[0].source, SensorySource::Receptor(3));
    assert_eq!(t.respond(&probe, None)?, [1]);
    Ok(())
}
```

Receptors 1 and 2 drive the cell during development. Receptor 3 is
anatomically available and coactive. It displaces silent receptor 0.
The new combination 1 and 3 can then fire the cell. The example isolates
structural plasticity by disabling weight and threshold changes.

## Anatomy and timing

* `nearest` sorts candidates by Euclidean distance, breaking ties by index.
  It scans both populations per target. For a large tissue, pass sparse
  `SensoryPool` lists to `new`. Their order selects the initial contacts and
  resolves equal scores among alternatives. Only sources in the lists can
  be recruited. Every cell needs at least one receptor. Lateral input is
  optional. Both budgets stay constant.
* The same API accepts a pixel array, positions along a frequency axis,
  irregular contact sites or outputs of a previous population. The caller
  supplies transduction, units and connectivity. Changing the position
  scale also changes distance cost and spike attenuation.
* Each `u64` covers 64 samples, least significant bit first, 1 ms apart.
  A set bit stimulates one receptor. Its spike reaches the cells after
  100 µs. Recurrent contacts carry the source polarity with a delay of
  1 or 2 ms. Optional feedback is one history per cell with amplitude
  0.5 at the time of sensory arrival. Supply it from a causal source when
  testing a feedback hypothesis.
* Each episode uses the native event scheduler, LIF cells, 60 µs membrane
  time constant, 750 µs refractory period, resting and reset potential 0
  and distance decay length 100. Receptors have threshold 1. Cells start at
  1.5. If enabled, nearest-pair STDP runs during training with amplitudes
  0.002 and 0.0024, time constants 800 µs, a 1,500 µs window and weight
  bounds 0.05 to 1. Incoming receptor weights start at 0.85 and internal
  weights at 0.35.
* `develop` returns the spike histories and change counts. Fewer than four
  spikes lower the cell threshold by 0.05, at least twenty raise it by
  0.05. Bounds are 0.75 and 2.5. Weight counts refer to slots changed
  by STDP before rewiring. The next episode starts at rest with the new
  contacts, weights, delays, thresholds and support. Membrane state,
  pending impulses and STDP traces end at the episode boundary.
* `respond` uses the same circuit with learning frozen. `network` exports
  a fresh graph for other experiments. Receptors come first in ID order,
  then the internal cells. The host owns the copy. Neither the default
  simulation nor an existing network adopts this experiment automatically.

## Local decision

For a candidate arriving at a cell, compare two binary spike histories on
their common valid samples. Skip missing predecessors at the left boundary.

```text
C(x,y) = n · count(x AND y) − count(x) · count(y)
D      = round(100 · distance)
R      = max(0, C(x,z) over other retained inputs z in the same pool)
score  = 100 · C(x,cell) − distance_cost · D − redundancy_percent · R
```

The score uses integer hundredths. The default distance cost is 2 and
the redundancy percentage 25. This is a count-based covariance proxy,
with no rate normalization beyond centering. Internal comparisons try
both delays. Candidate and incumbent see exactly the same retained sources.
Each cell considers one slot per enabled pool in round-robin order.
Each existing contact gains one support point for positive coincidence
and loses one otherwise, including silence, with bounds 0 and 8.
A proposal must strictly exceed zero and the incumbent score plus
`100 × protection × support`. The default protection is 8.
A replacement starts with zero support and the initial weight for its
pool. A delay-only change clears support and preserves weight.

Support protects the slot against replacement. STDP may still change its
weight. Eight unconfirmed episodes remove any protection. A subsequent
replacement still needs a better eligible candidate and a turn for that
slot. Group membership is a read-only analysis of a developed graph.
The controller does not allocate cells to tasks or train semantic invariance.

## Verification

```bash
cargo test --locked --offline --features development --test adaptive_sensory
```

The [tests](../tests/adaptive_sensory.rs) include two experiences with
identical anatomy, reversal, redundancy at equal coincidence, bounded
protection, lateral inhibition, feedback, delay changes, silence, invalid
inputs and frozen recall. The sibling research repository contains the
matched translation study and the Lean arithmetic checks in
`NERVA_Research/docs/sensory-tissue.md`.
