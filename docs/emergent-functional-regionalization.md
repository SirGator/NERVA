# Emergent Functional Regionalization

This research track studies how the same local update can produce
different response profiles across cells. Synaptic plasticity changes
the strength of existing contacts. This experiment changes their
sources while preserving the number of inputs. Both tracks ask which
changes support recall and which disrupt earlier learning.

Enable the `development` feature and use
[`development::regionalization`](../src/development/regionalization.rs).
The caller owns presentation timing and the spike generator. The graph
does not modify an existing `Simulation` or its checkpoints.

```rust
use nerva::development::regionalization::{Growth, Tissue};

let mut tissue = Tissue::new(1024, 12, 24031, Growth::Coactive)?;
let first = vec![0_u64; 1024];
let second = vec![0_u64; 1024];
let report = tissue.develop(&first, &second)?;
assert_eq!(report.replaced, 0);
assert!(tissue.incoming().all(|row| row.len() == 12));
# Ok::<(), nerva::development::regionalization::GrowthError>(())
```

For each cell, bit zero is the first of 64 successive presentations.
Each presentation has a sensory and a recurrent volley. Compute all
responses from the old rows and thresholds before calling `develop`.
A source replacement affects the next block. The experiment keeps
cell identities fixed and gives every contact unit weight.

* `Fixed` leaves the graph untouched. Every variant protects the
  predecessor on a directed cycle. This enforces reachability at
  the graph level. Silence can still prevent communication.
* `Coactive` compares a sampled input against the weakest adjustable
  one. The score is 64 times the coincidence count minus the product
  of the two spike counts, using first-wave source spikes and either
  target volley. The offer must be positive and strictly better.
* `Competitive` penalizes above-budget source load and differences
  in a scalar field transported along inputs. The host can compute
  source load from local outgoing degrees. The field only models activity.
* `Regulated` adapts each response threshold, rewards recent confirmations
  and reserves one slot for lagged correlations on every fourth block.
  Distance is measured on the index ring. No task boundaries are supplied.
* `Consolidating` slows decay after repeated confirmations and protects
  those contacts more strongly. `Rotated` assigns the additional bonus
  to a neighbouring slot for comparison. The delayed slot is unchanged.
  With just one ordinary adjustable contact the rotation is the identity.

All rows have unique sources, no self-contact and a budget of at most
half the population. Updates read old connectivity and apply all
accepted replacements together. A sample can miss useful candidates.
Stable group formation is therefore conditional even when the graph
remains connected.

For experiments use `NERVA_Modell/research/regionalization/RESULTS.md`
and `RUN.md` in the sibling model project. Compare against direct sensory
decoding, groups matched for sensory access and degree-preserving changes
in wiring. A high structural modularity score alone gives no evidence
of useful cooperation. The mathematical assumptions and counterexamples
are in the companion project under `NERVA_Math/research/investigations/LR-0068.md`.

## Delayed recall on a frozen graph

`Tissue::relay` performs one synchronous step. Bit positions now
represent 64 **independent trials**. Feed the returned vector back
to advance each trial by one step. There is no implicit state, leak,
refractory time or carry from bit 63 to the next call. With no sensory
drive the cell fires at threshold. With `Drive::Integrate` a local
sensory impulse adds the threshold minus one. With `Drive::Coincide`
the recurrent input also saturates at the threshold minus one, so
a spike needs both a local cue and at least one incoming spike.

```rust
use nerva::development::regionalization::{CoincidenceBank, Drive, Growth, Tissue};

let tissue = Tissue::new(1024, 12, 27031, Growth::Coactive)?;
let history = vec![1_u64; 1024];
let cue = vec![1_u64; 1024];
let memory = tissue.relay(&history, None)?;
let last = tissue.relay(&memory, Some((&cue, Drive::Coincide)))?;
let mut bank = CoincidenceBank::<4>::new(last.len())?;
bank.observe(&last, &[0, 0, 1, 0])?;
assert_eq!(bank.respond(&last)?, [0, 0, 1, 0]);
# Ok::<(), nerva::development::regionalization::GrowthError>(())
```

This small API example deliberately repeats the same presentation.
In the experiment, development ends before demonstrations start.
`CoincidenceBank` adds one count per pair of simultaneous afferent
and demonstrated output spikes. Silent demonstration bits have no
effect. Prediction sums the active contacts. A tied maximum emits
nothing. Balance demonstrations when comparing classes. The bank
does not normalize for their frequency.

For optional calibration, retain the unlabeled first volleys as
`Vec<Vec<u64>>` and call `tissue.calibrate(&windows)?` on a mutable
tissue after growth. This second pass over the original examples
changes thresholds only. It costs extra compute and storage.
`set_thresholds` validates the complete vector before changing any
cell. Neither operation guarantees a useful memory or convergence.
The model project provides a runnable example in
`NERVA_Modell/research/regional_recall`. The mathematical analysis
is in `NERVA_Math/research/investigations/LR-0070.md`.
