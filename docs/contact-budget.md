# Local competition for synaptic magnitude

The optional [contact budget](../src/framework/budget.rs) acts on native
`Simulation<R>` instances. A call limits the anatomical magnitude incident
on each listed neuron, on one side at a time. This provides a way to test
branching and convergence separately. It reads no stimulus identity, outcome,
activity target, region membership or population average.

```rust
use nerva::{
    core::NeuronId,
    framework::budget::{BudgetSide, ContactBudget},
    primitives::Weight,
};

let limits = [(NeuronId(0), ContactBudget {
    maximum: 0.75,
    reserve: Weight::new(0.0)?,
})];
let report = BudgetSide::Outgoing.apply(&mut simulation, &limits)?;
```

Run `cargo test --locked --offline --test contact_budget` for
[complete examples](../tests/contact_budget.rs). The example values are
in weight units. The framework chooses neither a factor nor a cadence.

## Contract

* Supply finite nonnegative maxima and unique live owners. A frozen
  simulation skips the call, including validation. Empty batches do nothing.
  The existing fixed equality pools conflict with independent upper bounds.
* Each contact contributes its magnitude `w` once, including inhibitory and
  parallel contacts. On enabled plastic edges protect `r = min(w, reserve)`.
  On other edges protect all of `w`. A contact marked plastic can compete
  even if a particular STDP rule ignores its polarity.
* With `A = Σw`, `R = Σr` and budget `B`, leave the pool untouched if
  `A ≤ B`. If `R ≤ B < A`, replace each magnitude by
  `r + (w − r) (B − R) / (A − R)`. For example, 1 and 0.5 become
  0.5 and 0.25 at a limit of 0.75 with zero reserve. No borrowing between
  neurons and no increase below budget. Disabled edges still occupy capacity.
* Traversal follows the graph adjacency order. Totals use `f64` and the
  projected magnitudes round down to `f32`. An infeasible reserve, invalid
  batch or excess on re-summing fails before any weight update. The report
  covers this call only. Its two maxima may refer to different owners.
* No contact, delay, cell position or queued amplitude changes apart from
  the new magnitudes for future emissions. The next call reads the current
  graph. A host that grows cells must specify which new owners receive
  limits. Calling both directions sequentially respects both bounds up to
  the next change, but order can affect how much each connection loses.
  Atomicity applies to one call.

## Reproduction

Apply after the preceding window, before the next stimulus and before
forking any matched probes. Subsequent learning may exceed the bound until
the next application. Save the limits, direction order, cadence and phase
alongside a checkpoint. Deriving limits again from learned weights changes
the experiment. With the `checkpoint` feature both parameter types support
serde. The simulation checkpoint format is unchanged.

This is an experimental intervention on stored weights. It leaves local
learning rules and shared resource dynamics intact. The bound gives no
guarantee on spike counts, exact current, memory or behaviour.
