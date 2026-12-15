# Adaptive energy-constrained spatiotemporal morphogenesis

AESM is an experimental lifecycle for an explicit graph with pair STDP.
It uses the native event scheduler, learning rule and graph. The library
has no new required dependencies. The optional `development` feature
exposes the mechanisms. None are installed by a feature flag alone.
The [LR-0078 development plan](selective-development.md) adds gated wiring,
local competition, entry weights and groups of starter contacts.

## Try it

```bash
cargo run --offline --locked --features development --example aesm
cargo test --offline --locked --features development,checkpoint \
  --test aesm --test aesm_growth --test adaptive_geometry
```

The [two-cell control](../examples/aesm.rs) drives the source at 1 ms
and the receiver at 3.25 ms in each of five windows. The delay progresses
through 2000, 2100, 2200, 2250 and 2250 µs. Muting the contact changes
the number of arrivals in an isolated probe from one to zero.
Both spikes are driven by the host. This tests the mechanism only.

## Ownership and use

Build with `GraphBuilder<PairStdp>::build_aesm(config)` or give
`Aesm::new` an unrun `Simulation<PairStdp>`. The state owns the
simulation and its queues. It also owns per-cell accounts, lineage,
per-contact evidence, prospective contacts, shared stores, a completed
horizon and monotonically allocated IDs. The model never reads a
performance measure, a task label or a region role.

1. Choose an [AesmConfig](../src/framework/aesm/config.rs), version 1.
   Start from the default for a metered, unlimited reference. It leaves
   the graph geometry fixed and uses the native learning rule. The
   rule and each contact must themselves be eligible for STDP.
2. Schedule physical inputs with `schedule_external_input(time, id, amount)`.
   Use absolute microseconds. The first window includes zero. Later
   windows exclude their left boundary and include their right boundary.
   Events past the horizon remain queued.
3. Call `run_window(until, learn)`. The returned report contains the
   consumed event log and accounting counters. A failed window leaves the
   caller's state unchanged. A successful one is committed as a unit.
   Set `weight_plasticity = false` for development without weight learning.
   With `learn = false`, AESM evidence, protection timers and structural
   plasticity pause and native learning is disabled. Clock, electricity
   and accounts still advance. Use equal window durations when comparing
   resources or evidence counts.
4. Use `probe(until, inputs, muted)` for a disposable non-learning branch.
   An empty muted list gives its paired control. Muting requires a
   completed horizon and affects future emissions. The branch inherits
   pending events. The probe rejects inputs outside its window. Use
   `fork()` for a longer independent trajectory. Compare `cell(id)`,
   `trace(id)`, `network()` and `reservoir_balances()` without writing
   information back.

The feature `checkpoint` adds Serde. Save the **entire** AESM value
to a trusted binary archive, e.g. Postcard, with external format version,
Cargo features and integrity hash. Call `validate_checkpoint()` after
decoding, before scheduling or resuming. Save the configuration alone as
JSON for constructing a fresh model. The live state includes tuple map keys.
The native pre-AESM checkpoint formats are unchanged. The host tests in
`NERVA_Modell/research/tests/aesm_checkpoint.rs` cover continued execution
with an in-flight impulse, new cell, contact proposal, reservoir and traces.

## Stationary geometry and older archives

As of LR-0079, every cell keeps its original coordinates from construction
or birth until removal. A founder pays for each new contact at its fixed
endpoint distance. New cells can occupy new sites. Wiring, the conduction
rule and weight learning can all change while the sites stay fixed.
The same distance controls spatial attenuation and the rounded length
charge, including on long connections.

The live API no longer exposes `Mobility`, `AesmConfig.mobility` or
`GeometryUpdate.positions`. `Simulation::update_neuron` checks both identity
and site after the callback, including whole-cell replacement. A violation
rolls back the transaction. Raw `Network` construction remains editable
before ownership passes to the simulation. Identities for later additions
are allocated by the host or by AESM. Editing a raw graph, reusing an ID
after deletion or forging a snapshot falls outside this lifetime guarantee.

* New JSON recipes omit the legacy movement option and price. Version 1
  JSON with `"mobility": null` or no such field can still load. The old
  `prices.movement` is accepted as unused data. A JSON rewrite omits it.
* The [compatibility module](../src/framework/aesm/compat.rs) keeps the
  positional Postcard layout for stationary version 1 configurations and
  live states. A reserved price stores even a nondefault old value. The
  old optional policy slot encodes absence and the old per-contact counter
  encodes zero. Neither contributes to any decision. `WindowStats.moved`
  remains zero for newly simulated windows to preserve the reporting schema.
* An active legacy policy fails on decode even if no cell had moved yet.
  A nonzero retired contact counter also fails. Always validate the decoded
  owner before use. An ordinary graph snapshot on its own cannot establish
  its historical trajectory.
* To reproduce a run that used changing positions, pair the [archived
  core](https://github.com/SirGator/NERVA/tree/9e2a88fac41fdf9ca448ffda0b512b10578aa93d)
  with its original harness and manifest. Disabling the old option for a
  fresh run changes the experimental condition. Retain the original bytes
  for historical comparisons.

## Local decisions

All rules are optional and share the same 3D geometry. They have no
semantic interpretation of an input. An evidence count refers to
consecutive learning windows. An empty learning window breaks a run.
Within a window, one positive arrival and its postsynaptic spikes are
available to that contact. Pairing never crosses a window boundary.

| Setting | Evidence and edit |
|---|---|
| `weight_plasticity` | Allow the native pair rule on eligible contacts, subject to the temporary local mask below. |
| `conduction` | For an excitatory contact, pair its first positive arrival with the nearest receiver spike in range. Earlier spike wins a tie. Lengthen if the arrival is early, shorten if late. Require a recurring nonzero sign. Clip by absolute error, step and limits. A delay initially outside the interval stays unchanged. |
| `protection` | Repeated positive arrivals followed by a receiver spike within the interval, including coincidence, renew a finite hold for subsequent learning windows. During the hold the edge survives pruning. Optional lock also masks STDP and delay edits. |
| `wiring` | A nearby active excitatory source with its first spike followed by a target spike in range can propose a new contact. Choose the most repeated candidate, then lowest source ID. Exclude self and existing pairs. At most one addition per target below its active input cap. Prune at most one enabled excitatory contact per target after consecutive windows without arrivals. Queued and protected contacts are spared. |
| `growth` | Founders with repeated local input load and firing may fund one neighbor per window, up to their lifetime limit. A child inherits polarity and electrical parameters, has one starter contact, an empty account under a budget and no descendants. The offset direction is seeded by parent ID and birth ordinal. Retirement requires inactivity, no outgoing or foreign contacts, no protected starter, no conflicting edits and no pending reference. Founders remain available to devices. |

Decision order is deterministic. Delay edits are considered in stable
contact order, followed by wiring and then births. The same coordinates
apply to candidate selection, birth offsets, attenuation and subsequent
maintenance. Tie-breaking, one proposal
per target, the window phase and the lifetime cap are experimental
assumptions. They can bias later organization.

## Integer energy accounts

Units are model quanta. `Prices` sets per-event amounts. The defaults
charge one per cell, one per enabled incoming contact plus one per
rounded-up unit of length, three per emitted spike, one per synaptic
arrival and one per observed weight change. A delay edit costs two,
contact formation eight plus length and birth sixteen plus the full
price of every starter. Removal gives no refund. One charge for a
contact represents the joint wiring expense. Axon and dendrite are
not separate physical objects. Long edges are permitted within the
chosen proposal radius. Their costs confer no direct functional benefit.

* At each window start, including the first, each finite cell account
  and shared reservoir refills up to its cap. A store can transfer at
  most floor(transfer × (1 − (distance/radius)²)) per recipient within
  its radius. Transfers respect both balances and receiver capacity.
  The first claimant rotates in stable local ID order. Overlapping
  stores distribute in configuration order.
* The receiver pays for incoming wiring, arrivals and weight changes.
  The source pays for spiking. A prior operating deficit or insufficient
  balance for one weight change after maintenance masks receiver STDP
  for the window. Multiple changes can incur a shortfall before the
  next mask. Service costs are met as far as local balances allow.
  Electrical transmission continues even at zero credit.
* Optional edits require full payment from the affected account.
  A rejected proposal spends nothing. Birth is funded by the parent.
  No debt is carried, and retirement discards the child's remaining
  balance. With unlimited supply, `spent` is the nominal demand.
* In every window `demand = spent + shortage`. In budgeted windows
  `before + supplied = spent + after + discarded`. Stocks include shared
  stores. `supplied` counts accepted refill, `overflow` refused refill,
  `transferred` internal transfers. `uncovered_operation` is the
  mandatory part of the shortfall. `rejected` counts unaffordable
  development requests. `masked` and `protected` count contacts for
  that window. Formation and pruning include starter contacts.

## Scope of the framework

`Simulation::apply_geometry(at, GeometryUpdate)` is the lower-level
transaction for explicit graphs with any native learning rule.
It seals a completed interval, validates edits and keeps the emission
amplitude and delivery time of travelling impulses. It rejects hard
deletions with outstanding references. A later impulse can overtake
an earlier one. Independent host spatial indices and external devices
remain the responsibility of their owner.

Use one structural writer. The optional fixed competition mechanism
depends on immutable pool membership. A mask intersecting a pool or a
geometry edit invalidating it is rejected atomically. Custom compute
or utility implementations need exact diagnostic forks. A window
copies state for rollback, and candidate search is quadratic in the
number of active cells in the worst case. This research path targets
small controlled systems. It does not update a spatial
`NervousSystem`'s birth-cohort registry.

The reference study is **LR-0077** in the sibling repositories.
`NERVA_Modell/research/aesm` tests retention and temporal order.
`NERVA_Modell/research/aesm_paths` tests newly grown long contacts and
the single-contact activation limit of newborn cells.
`NERVA_Math/research/investigations/LR-0077.md` separates reduced-model
proofs, experimental outcomes and proposed controls. The tested combined
development rules failed the primary acquisition and retention criterion.
