# Local resources in developing tissue

With the `development` feature, `NervousSystem::with_development_field`
adds competition for replaceable contacts to the [spatial tissue](spatial-tissue.md).
All processing cells still share one graph and event queue. A resource source
has a position, radius and budget. It owns no neurons. It neither names a
function nor creates a projection. The existing birth fields still set
local electrical profiles, polarity probabilities and learning parameters.

```rust
use nerva::{
    NervousSystem, RegionConfig, SystemConfig,
    math::Position3D,
    system::{DevelopmentField, GrowthSupply, RadialGrowthConfig},
};
use std::num::NonZeroUsize;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let source = |x, rate| GrowthSupply {
        center: Position3D::new(x, 0., 0.),
        radius: 10.,
        capacity: 2 * rate,
        refill_per_window: rate,
    };
    let field = DevelopmentField::new([source(-3., 5), source(3., 1)])?;
    assert_eq!(field.access(Position3D::ORIGIN)?, [0.5, 0.5]);
    let mut system = NervousSystem::new(SystemConfig {
        fan_in: 16,
        seed: 101,
        ..Default::default()
    })?
    .with_radial_growth(RadialGrowthConfig {
        min_distance: 0.,
        max_distance: 5.5,
        replacements_per_cell: 8,
        max_active_bins: 8,
    })?
    .with_development_field(field)?;
    let mut birth = RegionConfig::new(512);
    birth.geometry.columns = 8;
    birth.geometry.rows_per_layer = NonZeroUsize::new(8);
    birth.geometry.spacing = 1.;
    birth.growth.adaptation = 1.;
    system.spawn_region(birth)?;
    assert_eq!(system.development_field().unwrap().supplies()[0].remaining, 10);
    Ok(())
}
```

This example covers initialization. The full Debian assay in the sibling
repository uses `research/examples/morphogenesis.rs` with its own electrical
settings, time course and interventions.

## One developmental step

1. A processing cell with positive growth adaptation and an initial input
   row may propose a replacement at a 64-sample boundary. Existing eligibility,
   covariance, protection, locality and optional temporal lead rules apply
   first. Each proposal names one candidate and one removable contact.
2. The target at position x draws one source. Each source contributes
   `k = max(0, 1 − (distance(x, center) / radius)²)`. Its probability is
   `k / max(1, sum(k))`. The remaining probability is a miss. Access is
   continuous even at the outer boundary. Individual grants are discrete.
3. Seed, window and target ID determine separate source and priority draws.
   A depleted source denies the request without rerouting it. No unrelated
   applicant can alter another pair's relative priority. Changing the graph
   can still change future activity, contact IDs and future proposals.
4. Each grant exchanges one contact for one unit of stock. Ineligible,
   missed and denied proposals leave the slot intact. Only successful
   replacements consume the per-cell limit. Slot edits, new IDs, resource
   counters and the native batch are staged together. Birth contacts,
   sensor rows, explicit projections and ordinary weight changes are free.
5. The first observed learning window starts full. Later windows first add
   the source's rate for each elapsed window, capped at capacity. Empty
   intervals are applied lazily. Disabling learning discards partial growth
   evidence and breaks the elapsed-window clock. Re-enabling advances a
   previously started field by one step at its next observed boundary.

Stock remains between zero and capacity. For each source,
`remaining + spent = capacity + refilled` until a cumulative reporting
counter saturates at u64::MAX. With active learning and two supplies with
capacities 10 and 2, rates 5 and 1, and 56 consecutive windows the maximum
expense is 342 units. Repeated replacement may leave fewer surviving new
contacts. An empty field is invalid. No resource competition is installed
by default. Use a zero refill for a finite reserve.

## What the assay tests

Moving the two sources while holding the initial cells, synapses and
stimuli fixed moved the final spatial distribution of new contacts in
16 of 16 paired seeds. An equal-access control had comparable action-effect
retrieval. A later addition of 64 distal cells received many inputs, but
only 4 of 16 graphs in the raw display series grew a return contact.
A weakly connected graph can still lack effective feedback.

The field limits structural turnover. The mechanism does not bound
synaptic gain, guarantee persistent activity or assign a function to a
cluster. The experiment selects birth time, cell positions, sensory and
motor electrodes and stimulation times externally. The fields and growth
windows live in memory with the system. See LR-0072 in NERVA_Math for
real-valued and integer models and their assumptions.

```bash
cargo test --features development --lib system::supply
cargo test --features development --test development_field --test nervous_system
```
