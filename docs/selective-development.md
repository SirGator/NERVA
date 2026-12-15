# Selective development on an AESM graph

[LR-0078](https://github.com/SirGator/NERVA_Math/blob/main/research/investigations/LR-0078.md)
studies competition for input contacts, their starting weights and the first spikes
of new cells. These are optional experiments on the [existing AESM lifecycle](aesm.md).
The feature is `development`. The current runtime keeps each cell at its
birth site. The [LR-0079 compatibility notes](aesm.md#stationary-geometry-and-older-archives)
cover the original stationary checkpoints and the archived experiments
that used moving cells.

## Construct and run

The builder in this example is a `GraphBuilder<PairStdp>` on a fresh graph.
The three choices are independent. Omit a field to use its original policy.

```rust
use nerva::core::SimTime;
use nerva::framework::aesm::{
    AesmConfig, BirthContacts, Budget, ContactCompetition, DevelopmentPlan,
    EntryWeight, Growth, Wiring, WiringGate,
};

let core = builder.build_aesm(AesmConfig {
    budget: Some(Budget::default()),
    wiring: Some(Wiring::default()),
    growth: Some(Growth::default()),
    ..Default::default()
})?;
let mut tissue = core.with_development(DevelopmentPlan {
    competition: Some(ContactCompetition::ClosestArrival),
    entry_weight: EntryWeight::InputShare,
    birth_contacts: Some(BirthContacts { count: 3, radius: 0.9, active_only: true }),
    ..Default::default()
})?;
// Schedule physical inputs before each window.
tissue.run_controlled_window(SimTime(32_000), true, WiringGate::CLOSED)?;
let mut control = tissue.fork()?;
let trial = tissue.run_window(SimTime(64_000), true)?;
let reference = control.run_controlled_window(SimTime(64_000), true, WiringGate::CLOSED)?;
```

Install the [version 1 plan](../src/framework/aesm/plan.rs) before the first
window. Its owner is `DevelopingTissue`. Save, restore and fork that entire
owner with its plan. With feature `checkpoint`, validate a deserialized plan
against its config, and call `validate_checkpoint()` on restored live state.
Use JSON for the settings and a binary serializer such as Postcard for the
live state, which includes maps with tuple keys. The external input schedule
and future gate choices belong to the host. A failed window leaves the
original state intact. Isolated probes copy queues and traces and disable
development. The closed gate in the example still permits weight changes,
growth and retirement. To isolate changes in wiring, leave growth off.

## Intervention and competition

Each learning window gathers evidence on the pre-edit graph. The receiver
counts consecutive windows of coactivity with each prospective excitatory
source and inactivity of each existing excitatory contact. A gate permits
committing additions, removals, both or neither. Closing it preserves
evidence collection. A gap without support resets the relevant run.
The two gates only govern `Wiring`. Setting `learn = false` suspends
all AESM edits and native pair learning, while time and accounting advance.

With `competition: None`, the [original rule](aesm.md) applies, subject to
the gates. With competition, both gates must be open. Each receiver can
exchange at most one enabled input per window, including at the configured
cap. A receiver already above the cap cannot exchange. The exchange itself
preserves the enabled input count. Birth or retirement is a separate edit.

1. Choose the longest idle, enabled, unprotected excitatory input reaching
   `prune_after`, breaking ties by ID. Exclude contacts with queued arrivals.
2. Consider confirmed excitatory sources within the radius, excluding self
   and existing source pairs. Pair each source's first spike with a target
   spike in the following coincidence window. `ClosestArrival` minimizes
   the absolute difference between this gap and the configured new delay.
   More consecutive observations, then lower source ID, break ties.
   `MatchedRandom { seed }` shuffles candidates in the same radial third
   as the winner, using a local stream keyed by seed, receiver and epoch.
   Both procedures can choose the same source.
3. Cap the proposed weight at the smaller of the configured value and
   the old weight times its current spatial attenuation. Skip a zero
   proposal. Apply the entry rule below. Only full payment of the ordinary
   formation price including length permits both edits. The retired
   contact gives no refund. A failed proposal leaves the donor in place.

This cap bounds the nominal new contribution at unit attenuation at
creation. Prior inactivity can make the old *delivered* contribution zero.
The bound says nothing about firing rates or future weights.

## Initial weights and births

`EntryWeight::Full` leaves the proposal unchanged. `FixedDivisor` takes
a nonzero 16-bit divisor. `InputShare` divides by one plus the number
of distinct incoming contacts delivering positive amplitude to the target
in the current window. Multiple spikes on a contact count once. Direct
external pulses are excluded. This adjustment affects new wiring once.
It leaves formation prices, later STDP and starter weights unchanged.

With `birth_contacts`, the founder supplies the first contact. The remaining
sources are the closest distinct excitatory founders within the child's
radius, ordered by distance then ID. `active_only` requires additional
sources to have fired in this window. The founder must satisfy the usual
growth evidence. The radius must cover the growth offset. Birth requires
a complete bundle and full payment by the founder. The configured fan-in
of the birth bundle is independent of the later wiring cap.

Starter IDs form a reserved contiguous range. Its anchor survives partial
pruning. A replacement from the original founder is a foreign contact.
For this opt-in policy only spikes reset a child's inactivity clock.
Outstanding events, conflicting edits, protection and foreign connections
can still defer retirement indefinitely. Without the plan, arrivals continue
to count as activity under the LR-0077 rule.

## Check the mechanisms

```bash
cargo test --locked --offline --features development,checkpoint \
  --test selective_development --test aesm_birth_contacts
```

The sibling research harness runs [checkpoint tests](https://github.com/SirGator/NERVA_Modell/blob/main/research/tests/selectivity_checkpoint.rs)
and [paired interventions](https://github.com/SirGator/NERVA_Modell/tree/main/research/selectivity).
Changes in contact counts, activation and latency alone do not establish learning.
