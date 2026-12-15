# RGB receptors and activity-dependent relay gain

Enable the `development` feature to use these optional CPU experiments.
The regular simulator and existing visual observers retain their defaults.

## Recording a receptor sheet

`development::retina::Retina` holds one row-major RGB8 frame. Supply strictly
increasing `SimTime` values and a fixed width and height. The first frame
establishes the adapted level. Each subsequent volley contains the signed
difference in each channel at every changed address. A one-level change
is sufficient. Empty volleys advance time. Replay validates the ordering,
uniqueness, indices, channel increments, resulting levels and time before
mutating any receptor. An initial image plus its volleys is reversible.
A static scene is invisible to a downstream listener that receives only
the changes. Camera sampling can miss changes between two exposures.

```rust
use nerva::core::{NeuronId, SimTime};
use nerva::development::retina::{Retina, RetinalProjection};

let mut eye = Retina::new(2, 1, &[0; 6], SimTime(0)).unwrap();
let mut copy = eye.clone();
let changes = eye.expose(&[0, 0, 0, 1, 0, 0], SimTime(10)).unwrap();
copy.replay(&changes, eye.time()).unwrap();
assert_eq!(copy.rgb(), eye.rgb());

let mut axons = RetinalProjection::new(2, 1, vec![NeuronId(0)], 41).unwrap();
let arrivals = axons.project(&changes, eye.time()).unwrap();
assert_eq!(arrivals.len(), 2);
assert!(arrivals.iter().all(|(_, current)| *current > 0.0));
// A frozen sample, with no spikes in this example.
axons.finish(&[], 4000, false);
```

## From receptor to synapse

The projection creates separate contacts for polarity, colour, pixel and
radius. Four same-polarity neighbours at distance one or three inhibit a
graded centre. The drive is the absolute change divided by 255, multiplied
by one minus 0.96 times the mean normalized surround. Missing neighbours
contribute zero. Horizontal coordinates never wrap to another row.

`RetinalProjection::new` uses a seeded independent endpoint per contact.
`with_layout` also accepts four branching layouts. At each of four neighbours,
a local conductance g divides current into g and 1−g shares. Sixteen branches
can conduct. `Branches` samples their endpoints independently by location.
`RepeatedBranches` gives homologous branches the same initial target at all
locations. This introduces spatial symmetry. The weights of two locations
can still develop differently. Total current is conserved before weighting
up to floating-point rounding. Convergence and spike thresholds can discard
information. No visual category or comparison score enters the projection.

For the LR-0074 comparisons, `TiledBranches` gives homologous contacts
the same initial endpoint within a 16 × 16 tile. `NestedBranches` uses that
scale for the near surround and a 64 × 64 tile for the far surround.
Tiles are indexed in row-major order, including partial tiles at the edge.
Different tiles may converge on the same target. Contact identity, both
weight registers and the eligibility trace remain address-specific.
All four branching layouts use the same local update.

With the `checkpoint` feature, `RetinalProjection` can be serialized along
with its contacts, pending eligibility trace and last projection time.
Use trusted snapshots from the same build. After deserialization, call
`validate_checkpoint(&expected_targets)` with the original ordered endpoints.
Check the graph and its current time separately. For live camera input,
also retain the current RGB image and exposure time or reconstruct them
from the initial frame and complete journal. The LR-0074 CPU harness in
`NERVA_Modell/research/neural_scaling/` tests resumption with and without
relay gain and replays the remaining inputs against the original branch.

Schedule arrivals on existing cells and pass absolute postsynaptic spike
times to `finish` before projecting the next volley. A new volley expires
any unconsumed trace. For different conduction delays use `finish_after`
with the same delay per target as the scheduler. Learning uses one half-open
local time window per volley. For presynaptic strength p the rapid register
moves by 0.09 p of its distance to 1.5 if the target fired, or to 0.5
otherwise. The slow register follows by 0.012 of the remaining difference.
The effective weight is 75% rapid and 25% slow. Both start at one.
`rest` moves slow toward rapid by one eighth, then rapid toward the updated
slow value by one sixteenth. Call it only during intended consolidation.
Frozen probes consume the trace without changing either register.

Only modified contacts occupy persistent weight storage. Runtime storage
also includes every active branch in the current volley. Dense whole-screen
motion can be expensive. A 1280 × 800 frame has 1,024,000 RGB sites,
12,288,000 possible unbranched contacts, and up to 196,608,000 branch
addresses. These are potential connections, not a population of spiking
cells. The Debian trials use sparse actual changes and 512 cells at start.

## A recurrent graph with a local relay field

Install `development::relay::RelayGain::new` on a populated network with
`NervousSystem::with_compute_backend`. The backend samples a Gaussian of
depth once. Rebuild the backend after adding or moving cells to include
their new coordinates. Cells absent from the sample have unit gain.

Before integrating a simultaneous input batch the CPU advances membrane
and activity trace to its timestamp. Positive currents are scaled by
`(1 + w a v) / (1 + w b t)`. Here w is the sampled field, v the fraction
of threshold distance above rest clipped to [0,1], t the nonnegative
recent activity trace, a facilitation and b suppression. Negative currents
pass through unchanged. All directions of transmission use ordinary
synapses. The mechanism has no access to a region label or a cue identity.

The gain coefficients and depth profile are fixed experimental parameters.
The tissue can change its synapses and firing history. No anatomical
function follows from a coordinate. This backend targets CPU simulations.
The caller owns the separate recording and afferent state and must retain
them for a continuous run. The graph checkpoint alone cannot restore them.

See [the tests](../tests/retinal_field.rs) for timing, bounds, conservation,
recovery, independent learning and image replay. The controlled comparison
is in `NERVA_Modell/research/sensory_field/`, with conditional mathematical
results in `NERVA_Math/research/investigations/LR-0073.md`.
