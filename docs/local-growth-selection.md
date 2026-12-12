# Selecting a single incoming synapse during growth

Each requesting target can add at most one incoming connection per
development step. The previous planner scored all eligible local
sources, stored every candidate, sorted the list by descending score
and ascending source ID, then took its first element.

[DevelopmentPlan](../src/development/plan.rs) now keeps the best
candidate seen so far. The [full ranking](../src/development/candidate_search.rs)
remains available to other callers. Both paths use the same local
eligibility checks and total ordering. The target's activity trace
at the common simulation time is evaluated once per search. Targets
see the same topology until the plan is committed. Pruning and event
delivery remain unchanged.

For k eligible candidates the selection takes k−1 comparisons when
k is positive, with space for one current winner. An empty set
produces no formation. The incoming neighbour list, spatial index,
candidate scoring and plan still have their original storage or
computation costs. In particular very dense neighbourhoods can
still take quadratic time across all targets.

The [Lean proof](https://github.com/SirGator/NERVA_Math/blob/d97d8a63aa8df4047cdde40abdb03708bce65a3e/research/validation/CheckGrowthChoice.lean)
compares the left fold with the first element of a stable sort for
any list with linearly ordered keys. Equal keys retain the first
record. The theorem assumes the same eligible sequence and ordering
on the computed scores. Rust tests check tied and empty cases,
existing connections, reversed enumeration, a full scan and the
boundaries of the spatial index.

## Measurements on the native development profile

Compared against [e7d4a2e](https://github.com/SirGator/NERVA/tree/e7d4a2e8c57977774003444ecef143285a0f137d)
on the same workstation. The executable ran the existing spatial
workload with three seeds, four development windows and seven timing
samples per seed. The table gives medians over the 21 developing
runs at each size. The last two columns count changes across the
three distinct developing histories.

| Cells | Previous formation planning | Single pass | Formed | Pruned |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 2.256 ms | 2.081 ms | 768 | 25,494 |
| 8,192 | 17.058 ms | 16.238 ms | 3,072 | 116,679 |

All 12 replay files matched byte for byte, including the fixed
controls. Each file contains event history, the final network,
counts and development checkpoints. Other experiments shared the
machine. The formation phase is small relative to the overall cost.
Whole-run medians changed from 296.45 to 298.32 ms and from
1,253.89 to 1,220.47 ms respectively. The timings do not establish
a general speedup.

Run in each checkout with its own empty replay directory.

```bash
cargo test --locked --features development,diagnostics,checkpoint --lib --tests --example self_organisation_profile
NERVA_REPLAY_DIR="$PRIVATE/run" cargo run --release --locked --features development --example self_organisation_profile > "$PRIVATE/times.csv"
diff -qr "$OLD/run" "$NEW/run"
```

This measurement concerns dynamic growth in the native library.
The separate [H103 desktop study](https://github.com/SirGator/NERVA_Modell/blob/9aefa32218ff45c58210453d41f0bcda98ab1210/research/intrinsic/H103.md)
uses a compact fixed graph. Its 100 million core cells learn locally
through pair STDP. Adding or removing structural contacts at that
scale remains open.
