# NERVA

**NERVA — Neural Emergent Reactive & Versatile Architectur**

NERVA is an embeddable Rust library for deterministic, event-driven spatial
spiking networks with local Pair-STDP. The host application constructs the
network, supplies timestamped inputs, controls execution, and reads the results.
The library models local neuronal and synaptic dynamics without a global
simulation tick, backpropagation, global loss, or reward signal.

[Framework-Entwicklungsplan für NERVA Sensory und NERVA Token](docs/framework-roadmap.md)

[Gemeinsame Mechanismen, Port-Schnittstelle und Forschungsstand](docs/research/shared-foundation.md)

[Forschungsauftrag zu Regelverständnis, Zugriff und Wiedererlernen](docs/understanding-recovery-goal.md)

[Architektur-Forschungsauftrag zu Hemisphären und lernfähigen Regulationsregionen](docs/architecture-research-goal.md)

[Forschungsauftrag zu Gewebearchitektur und selbständiger Entwicklung](docs/tissue-research-goal.md)

[Intrinsic Motivation](docs/intrinsic-motivation.md) tracks experiments on novelty,
habituation and the choice of what to explore.

## Construction framework

[Build a tissue plan or use an explicit graph](docs/framework.md) and run
the [minimal example](examples/framework_minimal.rs). The
[architecture audit](docs/framework-audit.md) documents the two construction
paths, native state ownership and reproducibility checks.

[Energy-constrained development](docs/aesm.md) adds an optional graph
lifecycle for local energy budgets, changing contacts and delays,
first-generation growth and isolated pathway interventions. Every cell
retains its 3D birth position. See the [LR-0079 migration notes](docs/aesm.md#stationary-geometry-and-older-archives)
before restoring a checkpoint from LR-0077 or LR-0078.
Run `cargo run --features development --example aesm`.
[Selective development](docs/selective-development.md) adds opt-in local
contact exchange, starting weights and multi-input births.
[Local contact budgets](docs/contact-budget.md) optionally limit incoming
or outgoing magnitudes at explicit simulation boundaries.

## Configurable nervous systems

Use `NervousSystem` to compose overlapping spatial fields in one simulation.
The fields set local cell properties, learning parameters and growth conditions.
Add new tissue to a running system while retaining existing state and queued
events. The guide includes an example and a three-condition reference probe
with matched cell counts and synapse budgets.

[RGB receptors and activity-dependent relay gain](docs/retinal-field.md)
covers lossless receptor changes, plastic branches and feedback through
ordinary synapses in a continuous depth field.

[Spatial tissue guide](docs/spatial-tissue.md)

[Local resources in developing tissue](docs/development-field.md)
describes overlapping renewable supplies, their effect on synapse
replacement and a test of return paths from cells added during learning.

[Competition, recovery and retention](docs/competitive-recovery.md)
introduces a bounded population of competitive dendrites and reports
paired tests of local input recovery in homogeneous spiking tissue.

## Use as a library

Run commands from this repository's root, alongside `Cargo.toml`.
The [model and research tools](https://github.com/SirGator/NERVA_Modell)
and [Lean proofs](https://github.com/SirGator/NERVA_Math) live in separate
repositories. Keep all three checkouts side by side to use the model's
relative Cargo dependencies.

Add a local dependency to your application's `Cargo.toml`, adjusting `path` to
the directory containing NERVA's `Cargo.toml`:

```toml
[dependencies]
nerva = { path = "../NERVA" }
```

Build a `core::Network` from neurons and synapses, then give it to
`runtime::Simulation` with a learning rule such as `learning::NoPlasticity` or
`learning::PairStdp`. Supply input with `schedule_external_input` and advance
the simulation with `run_until`. Use `run` for finite event streams; autonomous
firing and recurring homeostasis require an explicit time horizon.

The [minimal network example](examples/minimal_network.rs) demonstrates two
connected neurons, delayed spike propagation, and reading the observation log:

```bash
cargo run --example minimal_network
cargo doc --no-deps
```

Optional Cargo features expose additional library modules:

- `diagnostics`: read-only event inspection, snapshots, and metrics
- `visualization`: CSV and JSON exports
- `development`: local growth, candidate search, coincident formation, utility pruning,
  and [emergent functional regionalization](docs/emergent-functional-regionalization.md)
- `checkpoint` enables Serde for CPU execution state, including queues and local plasticity
- `cuda`: experimental CUDA neuron backend using the optional `cudarc` dependency
- `tensor`: tensor-shaped batches over the existing numerical cell records
- `training`: tapes, gradient buffers, a reference backward kernel, optimizers, checkpoints
  and phase scheduling for iterative execution

The iterative mode reuses `core::Network`. Its default cell mode uses the
biological neuron records and `ComputeBackend`. To use differentiable cells,
construct the graph with `IterativeExecution::new_continuous` and supply
`ContinuousParams`. Continuous execution starts from zero activity and records
local transitions for `StraightThroughBackward::backward_continuous`, which
differentiates the cells, aggregation, and routing through the recorded steps.

Gates are
continuous in `[0, 1]`, polarity stays with the source neuron, and a hard step limit holds
in every halting mode. Connections with a zero gate are skipped instead of aggregated as
zeros, so sparse routing really saves work. Gradient training stays host-driven through
`training::BackwardKernel`; `training::StraightThroughBackward` is the reference kernel that
differentiates aggregation and routing exactly and transports the loss seed through the cell
unchanged. Only the last recorded step inherits the seed; earlier steps receive it from a
backward recursion over the recorded steps, which `row_seeds` exposes for host-side input
gradients. Optimizer state follows synapse identities, so a connection that survives a
topology change keeps its moments and its update count while a new one starts fresh.
The pruning policy of `development` is reusable from the step mode through
`development::PruningContext`, so no second pruning policy is needed, and
`runtime::iterative::StructuralPlan` applies births, new connections and removals
atomically to a step execution.
`training::phases` schedules the development, consolidation and fine-tuning phases of a model
that grows its own structure: it reports the settings of the current phase, scales the
learning rate, and ends development on a reached budget, a settled topology, structural
changes that stopped paying off, or a hard evaluation cap. It carries no growth signal and no
loss term, it never touches the step count, and its default values are placeholders rather
than measured settings.
The tensor transition contract supports `CpuTensorKernel` and, with the
`cuda` feature, `CudaTensorKernel`. Continuous iterative executions can
select `CudaCompute` through the same compute backend API.

The default build uses no external crate dependencies. The public API is in
early development and may change between releases.

The [visual model](https://github.com/SirGator/NERVA_Modell/tree/main/Modell)
owns the versioned checkpoint file. It also stores the input generator,
device state, and structural controllers outside the simulation. The core
supports `Simulation<PairStdp>` on `CpuCompute` with the built-in stateless
utility rules. Serialization rejects poisoned simulations and unknown
backends or utility implementations. Passive logs and profiling buffers
stay with the recording. Only decode trusted local checkpoints with the
matching build and features. Verify the file version and integrity before
decoding, then call `Simulation::validate_checkpoint` to check the graph,
queued events, and clock bookings. Raw Serde bytes depend on field order,
enum order, and enabled features.

[`development::AdaptiveSensoryTissue`](docs/adaptive-sensory-tissue.md)
runs independent spike episodes on a receptor geometry and sparse local
candidate pools. Cells adapt afferents, recurrent sources, delays, weights
and thresholds. The example in the guide shows how two coactive channels
can recruit a more distant input. Use `respond` for frozen probes.

With the `development` feature, install recruitment pools with
`Simulation::with_recruitment_window`, then attach a
`CoincidentDevelopmentConfig` with `Simulation::with_coincident_development`.
The runtime forms silent afferents after completed spike batches, using local
source spikes, candidate geometry, incoming drive, and each target's degree
limit. Optional pruning checks utility on completed batches at or beyond its
deadlines. Active homeostasis supplies maintenance batches during silence.
Use `set_development_auditing` and `drain_development_changes` to observe
committed topology changes for an experiment.

`Simulation::with_utility_consolidation` optionally switches a synapse to
slower utility decay after positive evidence confirms an earlier positive
sample and reaches a local gate. The pruning controller uses that synapse's
effective time constant. Utility still decays during silence and a later
nonpositive sample can return it to the faster rate.

[`learning::SensoryTrace<T>`](src/learning/sensory_trace.rs) is an opt-in
memory for one discrete sensory input. A change coinciding with a motor
copy marks the previous raw value. Two consecutive quiet predictions
confirmed by observations stabilize it. If an unexpected change occurs
elsewhere, an unchanged input can project its stored value until its next
local change. Keep raw samples separate from this projection. The caller
owns the input layout, prediction and change detector. This primitive
does not adjust weights or establish who caused an observed effect.
[Transition tests](tests/sensory_trace.rs) cover sparse state restoration
and interruption of a confirmation sequence.

[`learning::SuccessorContact`](src/learning/successor_contact.rs) records
evidence for one directed pair of events in a single byte. During learning,
call `update(previous, current)` with activity at the source in the preceding
observation and at the target now. The second coincidence confirms the
contact. Intervening mismatches leave earlier evidence intact. During
recall, read `confirmed()` without updating. The caller retains the previous
activity and chooses when to observe or recall. Repeated coincidences can
also confirm incidental pairs. With `checkpoint` enabled, the serialized
count must be 0, 1 or 2.

[`learning::ContextContact`](src/learning/context_contact.rs) is a reversible
one-byte gate. Two matching observations open it. A third protects it from
one mismatch. Two consecutive observed mismatches close it from any state.
An absent context leaves the gate unchanged. The optional one-byte
[`learning::ContextSupport`](src/learning/context_support.rs) accumulates
coincidences across contexts that share an afferent. Its score rises by two
on a match and falls by one on a mismatch, bounded between 0 and 31.
[`learning::AdjacentContacts`](src/learning/adjacent.rs) shares four gates
across a strip. An active center updates one contact per side according
to its neighbor's activity and the supplied coincidence. Both projections
remain separate at recall, including when both fire at the same site.
The host supplies local activity, sharing and the recall threshold. These
opt-in primitives leave the default simulation and Pair-STDP unchanged.

`PairStdp::with_arrival_confirmation` can route a cell's selected incoming
synapses to observation-based plasticity. A separately configured afferent
confirms a preceding candidate arrival inside a strict time window. The
candidate's next arrival after that window publishes potentiation or
depression through the existing bounded update. If a candidate arrives again
before the window closes, its latest arrival replaces the earlier trace.
Pausing learning clears pending confirmations. Other afferents continue
using their configured timing rule.

`Simulation::with_confirmed_growth` with the `development` feature forms
sparse candidates for arrival confirmation. A fixed observation afferent
selects recent sources from its local domain. A source qualifies if one of
the configured conduction delays places its arrival strictly before the
observation and inside the confirmation window. Each target has a separate
budget for each delay. Formed edges start at weight zero. Subsequent
actual arrivals provide the evidence that changes their weights. Freezing
learning also clears the growth history.

`Simulation::with_confirmed_growth_replacement` optionally lets a full
delay slot replace a grown afferent. Consecutive observations must
support the same alternative while the incumbent is absent from the
confirmation window. Supporting the incumbent or changing the
alternative resets the count for the earlier alternative. The
replacement starts at weight zero. Pending arrivals through the
removed afferent are cancelled.

`RecruitmentMatch::EstablishedPoolCovered` optionally asks each candidate
in a recruitment pool to account for every distinct excitatory source
with an arrival in that pool's current window. An established candidate
must have a positive arriving afferent from each such source. Duplicate
arrivals from one source do not supply coverage for another source.
Unoccupied candidates can compete only while learning is enabled. The
rule observes sources through afferents that actually reach the pool.

`RecruitmentMatch::RecombinedPoolCovered` optionally lets established
cells share a window when the number of observed sources exceeds the
pool minimum. Every selected cell must receive its entire positive
excitatory source set. The pool accepts disjoint sets in priority order
and emits their responses only when they cover every observed source.
Larger sets rank first, followed by earlier formation of the full
support and fixed cell priority. Overlapping sets can prevent an
otherwise possible cover because selection proceeds without backtracking.

`RecruitmentMatch::UniquePoolCover` selects a unique irredundant cover
of a larger volley from complete learned supports. A source seen by
exactly one eligible cell makes that cell necessary. The pool emits
the responses of those cells when they cover every observed source.
Supports can overlap. Ambiguous or incomplete covers leave the pool
silent. At or below the pool minimum the ordinary single-cell rule
still applies.

## Local chemistry and heterogeneous tissue

The opt-in [synapse-local weight accumulator](docs/weight-accumulation.md)
preserves small requested learning contributions while transmitted weights
remain f32. Historical direct publication stays the default; the
[paired harness comparison](https://github.com/SirGator/NERVA_Modell/blob/main/research/PRECISION.md) measures
numerical retention, spike effects and controlled association separately.

Optional [neuromodulation and tissue profiles](docs/neuromodulation.md) extend the
same neuron physics with spatial chemical fields, receptor effects, delayed
three-factor STDP and synapse-local facilitation. The default cortical dynamics
remain the reference. A dependency-free integrated library example is available:

```bash
cargo run --offline --release --example neuromodulated_tissue
```

Diagnostic studies can explicitly hold only the learning signal with
`PairStdp::with_learning_signal_override(1.0)`. Cellular receptor effects and
chemical state remain native. `Simulation::enable_learning_replay_audit(limit)`
adds bounded integration timestamps for local-rule replay; ordinary audits
retain their existing behavior. The [multilevel harness](https://github.com/SirGator/NERVA_Modell/blob/main/research/MULTILEVEL_DIAGNOSIS.md)
checks fixed-history calculations against full native counterfactuals.

## Public slices

- `primitives`, `math`, and `config`: policy-free foundations and validation
- `core`: neurons, synapses, spikes, and deterministic graph state
- `learning`: local Pair-STDP, optional incoming-weight competition, and per-neuron homeostasis
- `runtime`: deterministic timestamp batches and spike propagation
- `compute`: synchronous numerical backend boundary with deterministic `CpuCompute`
- `io`, `roots`, `transduction`, and `nerves`: device-neutral external connections
- `experiment`, including `experiment::m0`: reproducible reference orchestration
- feature-gated `metrics`, `debug`, `visualization`, and post-M0 `development`
- `framework::layered` and `runtime::iterative`: layered construction and a second, step-based
  execution mode over the same graph, with gates, halting and a continuous readout
- feature-gated `training`: forward tapes, gradient buffers, a reference backward kernel,
  optimizers, checkpoints and phase scheduling over iterative execution

Every neuron can additionally carry a continuous intrinsic capability vector:
constant drive, burst, adaptation, threshold adaptation, and rebound. The
neutral defaults preserve the original LIF behavior. Non-zero capabilities are
integrated analytically between events and remain local neuron state; they do
not create discrete neuron classes or a global simulation tick.

Sensory and motor neuron populations live inside the same `core::Network`, so
their synapses can use the same local learning rules as the internal network.
Only the physical root/transduction/nerve attachment remains a fixed boundary;
future structural formation and pruning belongs to `development`.

External adapters implement `io::Receptor` or `io::Effector` and exchange
timestamped values through `ChannelId`. Sensory input follows
`Receptor → SensoryTransducer → SensoryRoot → Fiber → sensory neuron`;
motor spikes follow `motor neuron → Fiber → MotorRoot → MotorTransducer → Effector`.
Only `nerves::Mapping` associates physical channels with neuron IDs.
Roots only declare which channels exist. `RootChannel` contains `ChannelId`;
`Mapping` owns `(RootId, ChannelId) → FiberId`, and each `Fiber` owns its neuron
endpoint, delay, and gain. A second association for the same root channel is
rejected, including motor associations from different neurons.
Bindings take `&Root`: `map_sensory` and `map_motor` validate channel existence
and root direction before changing the mapping. Undeclared channels return
`MappingError::UnknownChannel`; wrong root directions return
`MappingError::RootDirectionMismatch`. Root identities and channel layouts
remain fixed after binding. `RootRegistry` is optional.

Both transducer traits queue input with `push` and append output with
`advance_until(until, &mut output)`. A horizon includes its timestamp and closes
that interval: queue every input through `until` before advancing, and keep
later inputs for later horizons. Repeated horizons produce no duplicate output;
backwards horizons and inputs in completed intervals return `TransductionError`.
Advancing without new input also gives continuous encodings a time span for
rate generation or decay, without introducing a global tick.

`DirectSensoryTransducer` maps each finite, positive receptor value to one
equal-amplitude spike; `DirectMotorTransducer` maps each finite, positive motor
amplitude to one equal-value pulse. Both preserve channels and timestamps.

`RateSensoryTransducer` interprets each receptor value as a firing rate in Hertz
and emits unit-amplitude spikes while that value is held. Channels integrate
independently; rate changes preserve fractional phase and zero pauses it.
Accepted rates are finite values in `0..=1_000_000` Hz, at most one spike per
channel per microsecond. Predicted crossings are rounded up to whole
microseconds without accumulating rounded-period drift. Spike trains replay
exactly across different advance horizons. The adapter converts physical
values to rates before publishing them.

`PoissonSensoryTransducer::new(seed)` offers stochastic coding of the same
held Hertz values. Each channel has an independent seeded SplitMix64 stream
and exponentially distributed waiting intervals. Rate changes preserve the
remaining waiting hazard, zero pauses it, and identical inputs and seeds
reproduce identical spike times across advance horizons. Arrivals are rounded
up to microseconds; multiple spikes may share a timestamp. Accepted rates
are finite values in `0..=1_000_000` Hz and amplitudes are `1.0`.

M0-specific patterns, bits, encoders, and decoders live in `experiment::m0`.
The [I/O integration test](tests/io_contract.rs) exercises the entire path
through the public transducer traits and actual neural dynamics.
It covers direct values, regular rates, and seeded Poisson rates; rate changes, pauses, replay, and
time-domain boundaries are checked in [rate_transduction.rs](tests/rate_transduction.rs).
Poisson stream independence and waiting-time statistics are checked in
[poisson_transduction.rs](tests/poisson_transduction.rs).

The typed scalar primitives (`Potential`, `Threshold`, `Weight`,
`SignalStrength`, and related domains) support a gradual migration. The
synaptic weight path (`core::Synapse`, `learning::WeightBounds` and
`PairStdp`, `runtime::ObservationEvent::WeightChanged`, and the M0 experiment
weight records) is migrated end to end to `Weight`; membrane potential,
threshold, and input amplitude still use raw `f32` and will each be converted
as one complete path instead of mixing representations within one invariant.

Weights are non-negative magnitudes whose type validates finiteness and sign
at construction. Excitatory or inhibitory effect is always derived from the
presynaptic neuron's polarity when a signed signal amplitude is formed, so
learning cannot flip a connection's sign. A cell retains its coordinates
for life. Distance affects attenuation. Each contact has its own delay.
Only `NeuronId` defines identity.

A live `Simulation` is only mutated through controlled methods
(`add_neuron`, `remove_neuron`, `add_synapse`, `remove_synapse`,
`update_neuron`, `update_synapse`) that keep
the scheduler, the per-neuron homeostasis clocks, and the intrinsic spike
predictions consistent. A fatal error inside a batch poisons the runtime:
partially applied state may remain, and every further use is rejected.

`Simulation` uses `compute::CpuCompute` by default; existing constructors keep
their behavior. Select a numerical backend with
`simulation.with_compute_backend(CpuCompute)` or an implementation of
`compute::ComputeBackend`. The backend analytically advances affected cells,
then aggregates and integrates each firing candidate once. Pre-arrival learning
hooks run between these two phases, so their ordering is unchanged. Scheduling,
topology, learning, utility, maintenance and propagation remain in `runtime`.

The sparse `Network` remains the authoritative structure and state. Backends
receive a `DenseNeuronBatch`: stable IDs plus contiguous `ComputeNeuronState`
and immutable `ComputeNeuronParams` records for the requested cells. They
receive no `Network` or `Neuron` references. Core numerical transitions and
`CpuCompute` share the analytical kernels in `core::dynamics`; there is one
implementation of the mathematics. `FlatNeuronInputs` stores IDs, `u64` row
offsets and one amplitude array. Canonical sorting and summation remain per row.

The runtime exports fresh state for each compute phase and writes results back
before the next learning hook. Successful publication validates every result
and rejects stale exports. Failed computation preserves the original partial
state and poisoning behavior. Both default and explicitly selected CpuCompute
are checked against unchanged pre-refactor records in
`tests/compute_regression.rs`; round trips, flat layouts and synchronization
are covered in `tests/dense_compute.rs`.

The two backend phases are unchanged, but backend implementations now accept
dense records and flat input batches instead of the earlier `NeuronStates`
view and per-cell `NeuronInputs` vectors. The public Simulation constructors,
I/O API and sparse graph representation remain unchanged. These batches cover
neurons only: there is no dense synapse graph or persistent device state.

Opt-in host profiling records batch/input/fanout histograms and time in compute,
export/publication, STDP hooks, propagation, utility, maintenance and prediction:

```rust
let simulation = simulation.with_profiling();
// After running, inspect simulation.profile() or take_profile().
```

Profiling is disabled by default and makes no wall-clock reads while disabled.
Its bounded aggregates remain separate from replay logs and experiment results.
`M0Experiment::run_profiled` returns diagnostics alongside the unchanged result,
including training and both frozen probes. Run the release profiling example:

```bash
cargo run --release --example compute_profile
```

An [isolated scheduler benchmark](docs/scheduler-profiling.md) compares the
current queue with timestamp buckets, including eager cancellation, topology
removal and interleaved prediction refreshes:

```bash
cargo run --release --example scheduler_profile
```

The [asynchronous development workload](docs/self-organisation-profiling.md)
measures larger spatial networks with Pair-STDP, utility, local synapse
formation/pruning and a paired control with fixed topology. Profiles include
complete scheduler batch sizes, exact singleton counts and dequeue time:

```bash
cargo run --release --features development --example self_organisation_profile
```

The [pruning optimization and repeated comparison](docs/pruning-optimization.md)
replace linear membership scans with lookups in the existing synapse index.

With `--features cuda`, `CudaCompute::new(0)` selects the experimental GPU
backend through the existing `with_compute_backend` method. It dynamically
requires the NVIDIA driver and NVRTC (CUDA 12.8 bindings), but needs no `nvcc`
at build time. Host records are packed field by field into device SoA buffers;
Rust structs and padding are never copied as a device ABI. Each call allocates,
uploads, computes, downloads and synchronizes. Canonical input reduction stays
on the CPU, while CUDA computes local neuron dynamics. Numerical errors replay
the CPU error path to preserve partial state; device failures are reported.

`CpuCompute` remains the exact reference. CUDA is compared with
`abs_error <= 2e-5 + 2e-6 * max(abs(cpu), abs(gpu))` for scalar state and exact
checks for discrete state/spikes in the validation cases. Floating-point
differences near thresholds can change later spike times; this is not a promise
of identical CPU/GPU trajectories for arbitrary inputs. Explicit GPU tests
require accessible hardware and NVRTC on the shared-library search path:

```bash
cargo test --release --features cuda,tensor,development --test cuda_compute -- --ignored --nocapture --test-threads=1
```

The explicit command runs the hardware tests, including continuous cells and the tensor adapter. See [measured results and commands](docs/profiling.md).

Fixed-budget incoming competition is opt-in through
`Simulation::with_incoming_competition(&population)`. It captures each target's
initial sum of enabled plastic excitatory weights within that population,
normalizes changed pools after all timestamp-local learning hooks and before
propagation, and follows the runtime learning switch. Weights remain in 0..=2;
existing queued arrivals retain their emission amplitudes. Pool membership is
fixed and violations fail the runtime. `competition_pools` and
`drain_competition_events` expose budgets and separate learning/normalization
records. Existing simulations do not install this mechanism.

## M0 reference experiment

M0 is the library's first controlled sequence-learning experiment. It trains a
small recurrent network on the repeated temporal sequence `A → B → C → D`,
freezes its weights, then presents only `A`. Four controlled groups compare
ordered learning, frozen weights, randomized input, and ordered learning with
local cellular/structural homeostasis. The executable study uses six paired,
independently seeded initial weight states, repeats every frozen probe and
complete run exactly, and reports one-sided exact sign tests.

The assay gives all twelve directed non-self pattern transitions identical
tetrahedral geometry. A target-blind, balanced pool of seeded initial-weight
offsets is shared by G1–G4 within each paired seed. The target sequence is
supplied by temporal experience rather than hard-coded connectivity.

M0 is an engineering criterion, not a scientific proof: it demonstrates that
this concrete setup reproduces the declared behavior deterministically under
the six fixed seeds. It does not establish robustness across wider parameter
ranges, other sequences or network sizes, or seeds outside the fixed set.

```bash
cargo run --example m0_sequence
cargo test --all-features --all-targets
cargo test --all-features --doc
```

The complete architectural rules, slice responsibilities, experiment design,
and success criteria are documented in
[`NERVA_SLICE_ARCHITECTURE.md`](NERVA_SLICE_ARCHITECTURE.md).
The currently compiled dependency layers and consolidation decisions are kept
in [`docs/architecture.md`](docs/architecture.md).

MLD-02 research controls additionally expose `with_learning_signal_gain` and
`with_contribution_filter(WeightContribution::PotentiatingOnly/DepressingOnly)`.
Filters retain signed eligibility and act before carry/bounds; diagnostics retain
both the unfiltered request and blocked mass. Fixed competition pools may be
captured by `install_checkpoint_competition` only with learning/homeostasis
frozen. Later topology changes remain invalid. See the
[preregistered MLD-02 protocol](https://github.com/SirGator/NERVA_Modell/blob/main/research/MLD02.md).
