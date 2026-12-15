# Building a NERVA system

The [architecture audit](framework-audit.md) records the pre-migration contracts.
The first migration keeps a single Rust crate, the native event scheduler,
the existing random streams and the original checkpoint types. The framework
has no default dependencies. The host chooses how to construct the initial
graph.

| Initial conditions | Construction | Live owner | Examples in NERVA_Modell |
|---|---|---|---|
| Spatial fields and birth cohorts | `TissuePlan::build` | `NervousSystem` | LR-0072, LR-0073 |
| Explicitly generated graph and local rule | `GraphBuilder::build` | `Simulation<R>` | LR-0074, the visual VM model, time and geometry probes |

The [AESM extension](aesm.md) adds a windowed lifecycle to the explicit
graph path with `GraphBuilder<PairStdp>::build_aesm`. It owns local
development state alongside the native simulation. Use this entry point
for paired interventions on an exact diagnostic fork. Existing cells retain
their birth positions during growth, rewiring and delay learning. The
[LR-0079 migration notes](aesm.md#stationary-geometry-and-older-archives)
describe compatible stationary states and the older research snapshots.
For the LR-0078 mechanisms, install an optional [development plan](selective-development.md)
before the first window and keep its owner for subsequent forks and checkpoints.
The optional [contact budget](contact-budget.md) applies local competition
to incoming or outgoing synapses on an explicit graph.

## Minimal spatial model

Run `cargo run --offline --locked --example framework_minimal` from the crate
root. The [complete example](../examples/framework_minimal.rs) varies the
local plasticity across two overlapping fields. This is the assembly step.

```rust
use nerva::{
    RegionConfig, SystemConfig,
    framework::{Registry, Step, TissuePlan},
};
let mut a = RegionConfig::new(8);
a.geometry.center.x = -0.5;
let mut b = a;
b.geometry.center.x = 0.5;
b.plasticity.learning_rate *= 0.5;
let plan = TissuePlan::new(SystemConfig { seed: 75, fan_in: 3, ..Default::default() })
    .with(Step::Spawn(vec![a, b]))
    .with(Step::Learning(true));
let mut system = plan.build(&Registry::default())?;
```

A `Spawn` batch registers its complete field distribution before sampling
cells. Splitting one batch changes field sampling, source candidates and seed
offsets. `RegionId` indexes birth records in declaration order. The existing
`NeuralSpace` samples the overlapping distributions at any position. A cell
retains its birth profile. An additional field can change a later spatial
measurement at that cell without changing its stored profile.

`Step::Link` is an optional intervention on birth cohorts. Ordinary tissue
construction already allows contacts across fields. Bidirectional links use
one native transaction. The host can expand live tissue with
`spawn_region` or `spawn_regions` at a completed horizon. Building a new plan
starts a new run.

## Configuring mechanisms and devices

* The plan orders native operations. Learning and homeostasis use their
  existing switches and validation. A learning toggle affects the state at
  the point where it is declared.
* The `development` feature exposes the existing directed or radial growth,
  temporal lead, evidence weighting, coactivity protection, resource supplies
  and tissue regulation. Enabling the feature alone does not install these
  steps. Native defaults, including growth sampling, still apply.
  Directed and radial growth share the same selection slot. The last of
  these steps sets the active reach policy.
* The host registers an installer by key through `Registry::register`.
  Include the capability version in the key. Use `Step::Registered` to
  activate it at a specific position, for example to construct the optional
  LR-0073 backend from the complete initial graph. Registry iteration order
  has no effect. Removing the step leaves the capability unused.
* `Registry::sensor` and `Registry::effector` bind a configuration and a fresh
  device factory to a key. Place the step after the anchor cohort. The
  native mapping, native peripheral cells and delayed signals remain in the
  system. Advanced transducers can use an installer. A registered function
  is trusted host code. Its inputs, configuration and implementation version
  belong in the host manifest.
* Unknown or repeated keys and unsupported versions fail before opening
  devices. Later failures drop the partial runtime. External side effects
  inside custom installers cannot be rolled back by the framework.

## Explicit graph and simulation lifecycle

`GraphBuilder::new(network, rule, runtime, decay)` preserves cell IDs,
individual contacts, weights and delays. `with_utility` selects the local
utility rule and dynamics. `with_chemistry` installs the chemical configuration.
The native constructor validates the graph before the optional settings are
applied. The VM host still owns its sensor, motor decoder, development policy,
area profiles and model-specific maintenance.

Import `nerva::framework::Observe` and call `advance(SimTime(t))` on either
runtime. This delegates once to the native inclusive `run_until`, returning a
borrowed network, the retained event log, the report for that call and the
requested horizon in µs. The log may contain earlier events. Reading it does
not drain it. The last event can precede the requested horizon. Only the
spatial system manages peripheral polling, growth boundaries and its own
completed horizon. Application code supplies inputs and owns any scoring.
The framework passes no scores to local rules.

## Version and checkpoint boundaries

Under the existing `checkpoint` feature, `TissuePlan` has a Serde representation
for a self-describing format such as JSON. Record `version = 1`, the Cargo
features, the exact source revisions and host registry. The plan checks
the `development` profile at build time. Its new configuration types reject
unknown JSON fields. Existing nested types such as `NeuronConfig` can still
ignore extra keys. Validate a round trip before publishing a recipe.
Preserve operation
order and full float precision. A plan captures the initial conditions.
Rebuilding it discards later learning, queued arrivals, live devices and
random generator progress.

For resumable raw graphs, retain the native simulation type, scheduler,
known utility rule and CPU backend. Validate a decoded trusted checkpoint
with `validate_checkpoint`. The host remains responsible for framing,
version, integrity, input phase and any afferent or device state. The VM
model retains its own versioned wrapper. There is no general serializer for
arbitrary live `NervousSystem` devices. No existing checkpoint version was
changed.

## Regression checks

Run `cargo test --locked --offline --test framework` for direct construction
versus the plan, including growth after silence and delayed delivery. The
[model-side suite](https://github.com/SirGator/NERVA_Modell/tree/main/research/framework)
also checks historical experiment outputs and the VM checkpoint boundary.
Use a sibling checkout matching this framework revision.

## Optional regional relationships

A `RegionalRelations` list belongs to the host. A plan has no automatic
relations and no implicit dimensional ratios. Measure explicitly with
`rules.observe(&system, &registry)`. Each reading records the completed
horizon (zero before the first run), actual value, inclusive bounds and
mode. Reading requires an immutable borrow. No rule receives a mutable
system, event queue or learning signal.

| Quantity | Definition and units |
|---|---|
| `Metric::Births(r)` | Number of processing cells born in cohort r, an integer |
| `Metric::Mass(r)` | Sum of current normalized field weights ωᵣ over the positions of all processing cells, in cell equivalents |
| `Metric::Contacts(r,s)` | Sum of ωᵣ(source) · ωₛ(target) over enabled processing-to-processing contacts, in contact equivalents. Parallel edges contribute separately. |

Device cells and peripheral connections are excluded. Soft weights are
computed on demand from the current space with its configured field mode.
Mass sums to the processed cell count and the ordered contact sums to the
enabled tissue contact count, up to float error. These numbers describe
geometry. Causal transfer requires separate interventions. A snapshot of
R fields and N cells needs O(NR) weights when soft measurements are used.
Each distinct contact pair requested also scans the stored contacts.

`Constraint` supports equality with an explicit absolute tolerance, upper
or lower bounds and closed intervals. Formulas use constants, sums, powers
or a named custom function. Register custom functions with
`Registry::function` and supply versioned keys. They receive the completed
time and an ordered slice of measurements. The host checks arity, physical
units, scale factors and applicability. Functions must be pure. The
framework checks finite results and rejects a zero base with nonpositive
exponent, inverted bounds, negative tolerances and missing names.

A missing JSON mode means `Reference`. Even `Mode::Experiment` has no effect
during observation. `experimental_plan` takes the base plan, the sampled
system, the registry and a maximum total number of declared processing
births. It checks system parameters and birth records. Retain the matching
plan and registry because a live graph cannot identify every construction
step or host implementation.

1. Evaluate all bounds on that single baseline, including both directions
   of any cycles. Only experimental rules targeting `Births` may change
   a size. Soft masses and contact counts can be measured or used as inputs.
2. Intersect the bounds per target with positive integers, taking the ceiling
   of a lower bound and the floor of an upper bound. Choose the integer in
   this interval closest to the original count. For exact equalities a
   fractional target and zero tolerance fail.
3. Reject an empty intersection, undeclared cohorts or a total above the
   explicit budget. A rejected proposal is not an infeasibility proof.
   The operation never reallocates the budget between targets.
4. Return a cloned plan. Build and measure it separately. Changing a cohort
   can affect geometry, IDs, contacts and later samples. Review device anchors
   and interventions. The new configuration can violate a relation whose
   right-hand side has changed. No iteration or fixed-point guarantee is implied.

The separate [Lean model](https://github.com/SirGator/NERVA_Math/blob/main/research/lean/Research/Allometry/Relations.lean)
studies feasible intervals, positive power-law cycles and a specified
logarithmic iteration over reals. Its hypotheses do not automatically
hold for rounded cohorts, arbitrary host functions or spiking dynamics.
