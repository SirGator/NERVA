# Spatial tissue

The [tissue stability study](tissue-stability.md) records the radial-growth
diagnostics, local regulation, and the controlled scaling and learning runs.

`NervousSystem` runs one graph and one event queue. A `RegionConfig` describes
a population of new cells and a spatial contribution to tissue properties.
Each construction site has a centre, a Gaussian spread along each of the
three axes, and a grid for placing new cells. The grid supports one or more
layers. Use `spawn_regions` to make all initial fields available before
sampling any cells.

```rust
use nerva::{NervousSystem, RegionConfig, SystemConfig, core::SimTime};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut system = NervousSystem::new(SystemConfig { seed: 42, ..Default::default() })?;
    let mut left = RegionConfig::new(32);
    left.geometry.center.x = -1.;
    left.plasticity.learning_rate = 0.006;
    let mut right = RegionConfig::new(32);
    right.geometry.center.x = 1.;
    right.plasticity.learning_rate = 0.024;

    let sites = system.spawn_regions([left, right])?;
    let input = system.region(sites[0]).unwrap().neurons[0];
    system.schedule_external_input(SimTime(10), input, 20.)?;
    system.run_until(SimTime(500))?;
    system.spawn_region(RegionConfig::new(8))?;
    system.run_until(SimTime(1_000))?;
    Ok(())
}
```

## From fields to cells and synapses

- `NeuralSpace::influences` returns the normalized Gaussian weights for a
  position. `NeuralSpace::sample` combines continuous electrical settings,
  receptor sensitivities, release, Pair-STDP parameters, and growth settings.
  Neuron polarity follows a seeded draw from the local probability of
  inhibition. The synapse template for a cell's initial inputs also draws
  plasticity and optional short-term release from their local probabilities.
- Processing cells use the existing native neuron dynamics. Each postsynaptic
  cell has its own Pair-STDP parameters and traces. Chemistry, when enabled,
  uses the simulation's shared volume transmission field. A new cell samples
  active chemistry at birth while existing cells keep their scheduled updates.
- Initial incoming contacts are selected from all eligible processing cells
  present at construction. Each new cell gets up to `SystemConfig::fan_in`
  contacts. The local growth profile determines how often source selection
  favours short distances. The remaining contacts use seeded sampling across
  the tissue. The initial budget excludes peripheral channels.
- The IDs returned by `spawn_region` and `spawn_regions` identify construction
  records. They provide anchor cells for devices and for optional explicit
  projections with `connect_regions` and `connect_bidirectional`. Those
  projections add distinct source-target pairs to the live graph. They
  require enough available pairs in each requested direction.
- Extending the tissue preserves existing cells, fields, synapses, learning
  state and pending events. `cell_profile` returns the settings sampled for a
  cell at birth. `space().sample` describes the field mixture currently
  available for construction at that position. Existing cells can receive
  new connections through adaptive replacement or an explicit projection.

## Devices and adaptation

`attach_sensor` uses the existing receptor trait and direct transduction.
`attach_sensor_with_transducer` accepts a custom encoder. A declared channel
routes through the native nerve mapping to a sensory cell. Adapters supply
time-ordered or buffered observations through the requested inclusive horizon.
A channel's anchor sets its sensory cell's position and provides a candidate
processing target. Use `SensorConfig::fan_in` to set the number of nearby
receptor contacts per target. Inputs scheduled from the host can also target
individual cells through `schedule_external_input`.

`attach_effector` creates a motor cell per channel, driven via a native
synapse from the chosen processing cell. The effector receives timestamped
pulses in arrival order through the requested horizon. A positive motor
response requires sufficient excitatory input to the motor cell. For
interactive feedback the host can run to successive horizons between
observations and actions.

With `development`, structural adaptation scores timestamped native spikes
in 64-bin evidence windows. Tissue contacts compare coactivity across
processing cells. Sensory contacts compare available receptor cells of their
own device. Both use the local covariance and sensory evidence arithmetic
from the earlier experimental modules. A candidate must clear the incumbent's
support, distance and redundancy costs. Replacements preserve contact budgets
and cancel pending arrivals only for the removed synapses. Weights and traces
on retained contacts carry forward. The earlier episode interfaces remain
available for reproducing their original experiments.

Use `set_learning_enabled(false)` for a probe with fixed weights and
connectivity. The convenience API supports live extension in memory.
Persistence of the full system, including adapters and adaptation windows,
is outside its current API.

The optional [development field](development-field.md) lets processing
cells compete for shared resources as the tissue changes. Its sources
can move between experimental arms without changing the initial graph.

## Matched reference probe

The reference example places 1,024 visual cells, 2,048 association cells and
1,024 memory cells around three centres. It adds 64 sensor cells and 16 motor
cells. The spacing, placement seed, stimulus, and total of 32,848 synapses
are matched within each seed. The three conditions apply the Gaussian
mixture, the strongest field, or a spatially constant mixture weighted by
the size of each population.

```bash
cargo run --release --features development --example spatial_tissue -- 42
```

The example measures spikes by construction site and pulses delivered to
the motor adapter during a fixed synthetic stimulus. With seeds 41–45,
the smooth and homogeneous conditions delivered zero motor pulses. The
sharp condition delivered 57 and 108 pulses for seeds 41 and 42 and
zero for the other three. This probe measures signal propagation and
sensitivity to the seed. Evaluation of invariance, binding, delayed recall,
retention during learning, and functional cooperation needs separate tasks
and matched readouts.

## Signal propagation and motor silence

The diagnostic run tracks sensory spikes, first spikes and distinct active
cells by construction site, signed arrivals from the visual to the
association population, activity at the 16 motor anchors, and the motor
arrivals, spikes and delivered pulses. It also counts activity from 101 ms
to the 128 ms horizon. The final sensory stimulus starts at 86 ms.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
for seed in {41..50}; do
    ./target/release/examples/spatial_tissue --diagnose "$seed"
done
```

The counts below give the number of seeds with at least one delivered pulse.
The first three rows use the original learning and growth settings. The
smooth-field interventions verify the same initial directed contacts,
presynaptic polarities and conduction delays for each seed.

| Condition | Seeds 41–45 | Seeds 46–50 |
| --- | ---: | ---: |
| Smooth fields | 0/5 | 2/5 |
| Sharp fields | 2/5 | 4/5 |
| Homogeneous field | 0/5 | 0/5 |
| Smooth, weight learning only | 0/5 | 0/5 |
| Smooth, weights and structure frozen | 0/5 | 2/5 |
| Smooth, frozen, nearly undamped propagation | 3/5 | 4/5 |
| Smooth, frozen, half-strength recurrent inhibition | 2/5 | 3/5 |
| Smooth, frozen, both amplitude changes | 5/5 | 5/5 |

Every sensory trial produced 864 sensory spikes. The association population
received 2,037 to 13,662 excitatory arrivals from the visual population in
the eight silent smooth-field trials. At most 178 of its 2,048 cells fired in
any of those trials. The 16 processing cells connected to the motor cells
stayed silent, so the motor cells received zero arrivals. Seeds 47 and 49
recruited excitatory anchors and delivered 29 and 72 pulses.

The direct control applied one input simultaneously to the same 16
processing anchors in each fresh smooth-field network with the sensory
stimulus off. All anchors fired. Each excitatory anchor delivered one pulse
to the effector at 1,125 µs. The 10–14 pulses per seed matched the number
of excitatory anchors. The companion Lean check in NERVA_Math formalizes
the threshold condition of the passive motor cell from rest.

Increasing the attenuation length from 10 to 1,000,000 changes the amplitude
of both local and long-distance arrivals of either sign. Halving inhibition
changes the initial recurrent inhibitory weights. Both manipulations
recruited the motor path in more seeds on a frozen graph. In the
combined condition all ten seeds produced 183–304 pulses each, including
60–85 pulses from 101 ms onward. All eight baseline runs with motor output,
including the six sharp-field runs, also delivered pulses in that late
window. These counts establish sensitivity to propagation gain and
inhibition. A test of stimulus-specific transfer needs timed responses to
distinct inputs and a measurement of whether activity subsides during silence.

## Stimulus-specific transfer and recovery

The transfer probe uses six balanced cues and three empty episodes in one
450 ms run of the same smooth tissue. The two cues activate disjoint sets
of sensory channels. Each presentation omits four channels from its set
and delivers three volleys of 28 pulses at 1, 4 and 7 ms of its 50 ms
episode. The first presentation of each cue supplies a template. The other
presentations omit different channels and change the order of the cues.
All synaptic learning and structural replacement are frozen.

The readout uses the first eight distinct excitatory cells to spike in the
half of the association population with `x >= 2` before episode time
20 ms. It assigns a test signature to the template with the greater cell
overlap. A tie or an incomplete signature abstains. A run passes when
all six cues produce complete signatures, all four test cues are decoded
correctly, and the final 15 ms of each cue episode and all three empty
episodes are quiet. Quiet means zero processing spikes and effector
pulses in the window. Only the analysis uses the cue labels.

For seeds 41–45, lengths 10, 14, 20, 32 and 64 crossed with inhibition
scales 1, 0.9, 0.75 and 0.6 produced zero complete signatures. The largest
response outside the visual population contained five spikes. At length
64 and inhibition scale 0.75, increasing all recurrent weights by
factors 1.15, 1.3, 1.45 and 1.6 produced stronger responses. With threshold
adaptation gains 0, 0.15, 0.3 and 0.5, none of the 80 runs met the joint
criterion. All four settings with zero adaptation produced activity in
every empty episode.

The selective intervention multiplied only the existing excitatory
visual-to-association weights. Gains 1.5, 1.75, 2, 2.25 and 2.5 passed
0, 0, 1, 5 and 5 of the five calibration seeds, respectively. Gain 2.25,
the lowest tested value that passed all five, was used for seeds 46–55.
The selective intervention uses the original attenuation and inhibition.

| Validation condition, seeds 46–55 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet |
| --- | ---: | ---: | ---: | ---: |
| Original frozen weights | 0/60 | 0/40 | 60/60 | 30/30 |
| Selective gain, intact tissue | 60/60 | 40/40 | 60/60 | 30/30 |
| Same gain, only the direct tissue projection enabled | 60/60 | 40/40 | 60/60 | 30/30 |
| Same gain, projections out of the visual population to both other populations cut | 0/60 | 0/40 | 60/60 | 30/30 |

With the selective gain, the eighth cell fired 4.125–7.125 ms after the
first sensory volley in both the intact and direct conditions. The direct
condition keeps the sensory and motor connections and the connections
from the visual to the association cells. Its four test signatures
per seed also decoded 40/40 against the **intact** templates. Compare the
cell sets printed for direct episodes 3, 4, 6 and 7 with the two intact
templates from episodes 0 and 1. The intact and direct responses used
identical sets for 20 of the 40 test cues.

A single direct excitatory arrival at the readout cells contributes less
than 0.90 potential units even with the selective gain. The maximum initial
weight is `0.52 * 2.25`, and the minimum horizontal separation from the
visual cells is 2.6825 units. The firing threshold is 1.15. The passive
membrane bound in NERVA_Math formalizes why a cell starting at rest needs
more than one such arrival. The experiment demonstrates stimulus-specific
transfer and recovery with a prescribed gain on existing contacts.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
for seed in {41..55}; do
    "$probe" --transfer "$seed" 10 1
    "$probe" --transfer "$seed" 10 1 --projection 2.25
    "$probe" --transfer "$seed" 10 1 --projection 2.25 --direct
    "$probe" --transfer "$seed" 10 1 --projection 2.25 --cut
done
```

## Learning the strength of existing long contacts

The learning probe starts from the reference weights. It alternates the
two sensory patterns for 24 pairs of training episodes, omitting a
different set of four channels from those used for the transfer test.
The evaluation uses the same eight-cell signatures, unseen cue variants
and empty episodes as the transfer probe. Weight learning and structural
replacement are frozen before the evaluation, with a 100 ms settling
interval and no assistance during the test.

The paired condition supplies the same broad depolarizing pulse to the
association population for either sensory pattern. It starts at 2.450 ms
of each training episode, 325 µs after the earliest direct visual arrival,
and repeats at 3 ms intervals with the sensory volleys. The delayed control
starts the same pulse sequence at 26 ms. The autonomous control has only
the sensory stimulus. Pair-STDP receives local arrival and spike times.
Only the offline evaluation uses the pattern identities.

At seed 42, unrestricted weight learning with a single volley and paired
amplitude 0.85 strengthened 1,163 existing visual-to-association contacts
and left activity in every test pause. In the first directional trials,
only contacts with a positive x displacement of at least 2, 2.5 or 3
geometry units were allowed to change weight. With one volley, all 30
trials recovered quiet pauses. The five complete signatures across the
best five-seed configuration were insufficient for decoding any test
variant.

In the three-volley calibration at a displacement of at least 3, a pulse
of 0.65 and a pulse of 0.70 both passed at seeds 41–45 with the 1.2 weight
cap. The validation fixed the lower amplitude. This also fixes the
2 ms STDP window and multiplies both reference learning amplitudes by
eight. The displacement cutoff is an experimental geometric prior
applied to the existing contacts before training. The topology stays
fixed in this learning condition.

| Validation condition, seeds 46–55 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired assistance | 60/60 | 26/40 | 30/60 | 15/30 | 5/10 |
| Delayed assistance | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Sensory input alone | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Paired assistance, visual-to-association weights restored before test | 30/60 | 4/40 | 30/60 | 15/30 | 0/10 |

The five successful seeds were 46, 48, 50, 51 and 54. Together they
supplied 20 correct test responses and produced zero settling spikes.
Restoring only the excitatory visual-to-association weights to their
initial values removed all 30 complete signatures in those five seeds.
The other five seeds remained active in empty episodes. Delayed training
evoked substantial association spiking during training and still produced
zero complete transfer signatures. These comparisons support a causal
role for the timing-dependent weight changes on existing forward contacts.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
for seed in {46..55}; do
    for training in paired delayed autonomous; do
        "$probe" --learn-transfer "$seed" "$training" 24 8 --min-dx 3 --volleys 3 --pulse 0.65
    done
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3 --volleys 3 --pulse 0.65 --restore-visual
done
```

### Reducing the assistance

The second calibration returned to seeds 41–45 and crossed pulse
amplitudes 0.55, 0.58 and 0.60 with displacement cutoffs 3 and 3.5.
All six settings passed at all five seeds. The follow-up fixed the
lowest tested pulse and the larger cutoff, then used new seeds 56–65.
At rest, three 0.55 pulses spaced 3 ms apart sum to approximately
1.086 in the passive membrane with a 6 ms time constant. The threshold
is 1.15. The corresponding 0.65 pulse train reaches approximately 1.283
in the passive recurrence before accounting for threshold resets.
The companion Lean check proves the three-pulse expression and
characterizes when the same assistance can distinguish two pre-pulse states.

| Validation condition, seeds 56–65 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired assistance | 60/60 | 30/40 | 42/60 | 21/30 | 7/10 |
| Delayed assistance | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Sensory input alone | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Paired assistance, visual-to-association weights restored | 18/60 | 4/40 | 42/60 | 21/30 | 0/10 |

The seven passing seeds decoded all 28 test cues and reached their
eighth distinct readout cell 4.125–7.125 ms after the first sensory volley.
Restoring the initial visual-to-association weights removed every
complete signature in these seven seeds. Seeds 57, 63 and 65 remained
active during empty episodes, including after restoration. The learned
weights therefore contribute to transfer, and the same learning protocol
can also enter a self-sustaining state.

Shorter training changed the outcome for seed 63. It passed at 12 pairs
and showed persistent activity at 16 and 24. Seeds 57 and 65 already
showed persistent activity at eight pairs. Across seeds 41–45, durations
of eight, 12 and 16 pairs passed 0/5, 1/5 and 4/5, respectively. All five
passed at 24 pairs.

```bash
for seed in {56..65}; do
    for training in paired delayed autonomous; do
        "$probe" --learn-transfer "$seed" "$training" 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55
    done
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --restore-visual
done
```

### Structural replacement at fixed weights

The native replacement controller was run at seeds 41–45 with the
weight learning rate set to zero, three volleys and an assistance amplitude
of 0.75. In 15 runs across paired, delayed and autonomous training,
29,796–31,648 final contact IDs differed from their initial set. The
final networks contained 1,046–1,303 new excitatory visual-to-association
contacts per run. Each network kept its original contact budget. All 15
remained active during empty episodes and zero runs passed the joint
transfer and recovery criterion.

```bash
for seed in {41..45}; do
    for training in paired delayed autonomous; do
        "$probe" --learn-transfer "$seed" "$training" 24 0 --growth --volleys 3 --pulse 0.75
    done
done
```

## Stabilizing transfer learning with local threshold adaptation

The existing intrinsic threshold adaptation raises a processing cell's
threshold after each of its own spikes. The offset decays with a
20 ms time constant. It uses neither a population firing rate nor the
stimulus identity. In this experiment the adaptation runs throughout
training and the frozen test. All conditions use the same sensory input,
geometry, STDP parameters and initial weights.

Seeds 41–45 and the previously unstable seeds 57, 63 and 65 passed
with increments of 0.015, 0.025 and 0.040. The 0.060 increment gave
eight quiet runs with incomplete transfer. The middle of the three
successful tested values, 0.025, was fixed for untouched seeds 66–75.
A training tail is the final 15 ms of a 50 ms training episode.

| Validation condition, seeds 66–75 | Quiet training tails | Complete test signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Paired assistance, original threshold | 443/480 | 60/60 | 36/40 | 54/60 | 27/30 | 9/10 |
| Paired assistance, increment 0.025 | 480/480 | 60/60 | 40/40 | 60/60 | 30/30 | 10/10 |
| Same increment, 48 instead of 24 training pairs | 960/960 | 60/60 | 40/40 | 60/60 | 30/30 | 10/10 |
| Same increment, visual-to-association weights restored | 480/480 | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Same increment, delayed assistance | 478/480 | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |

Seed 70 entered persistent activity with the original threshold.
The adaptive 24-pair runs reached the eighth readout cell in
4.125–9.125 ms and ended training with 86–132 excitatory
visual-to-association contacts at weight 1 or above. At 48 pairs
they held 115–170 such contacts. Restoring the original weights of the
excitatory visual-to-association projection removes the test responses
even with the adaptive threshold still active.

The three unstable networks from the previous series were also tested
with their learned weights and the original threshold. Immediately
after training, one control cut cross-site contacts from higher to lower
centre x coordinates. The visual population then had no incoming
contacts from either other population. During the 100 ms settling
interval it still emitted 11,209–16,228 spikes per seed and received
zero sensory pulses. Its internal circuitry was sufficient to sustain
activity. Overall, those three runs emitted 37,496–46,088 settling
spikes and stayed active in every empty episode. A second control kept
only the direct visual-to-association tissue contacts. It emitted
41–61 settling spikes per seed, all in the association population.
All nine empty test episodes were quiet, and two of the three runs
passed the transfer test. With the local threshold increment during
training, all three passed using the intact topology.

In the passive exponential approximation with equally spaced spikes,
the threshold offset just after the `n`th spike is
`gain * (1 - retention^n) / (1 - retention)` for retention below 1.
The Lean check proves the expression and the lower bound for shorter
intervals with larger retention. For 2.5 ms gaps the limiting offset
at gain 0.025 and a 20 ms time constant is about 0.213.

The same threshold increment was also used with structural replacement
alone on seeds 41–45, with sensory stimulation and a zero weight learning
rate. The final networks held 675–846 new excitatory visual-to-association
contacts. Only 3 of 15 empty episodes were quiet and zero of five runs
passed the combined test.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
for seed in {66..75}; do
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --adapt 0.025
    "$probe" --learn-transfer "$seed" paired 48 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --adapt 0.025
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --adapt 0.025 --restore-visual
    "$probe" --learn-transfer "$seed" delayed 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --adapt 0.025
done
for seed in 57 63 65; do
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --adapt 0.025
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --probe-forward
    "$probe" --learn-transfer "$seed" paired 24 8 --min-dx 3.5 --volleys 3 --pulse 0.55 --probe-direct
done
for seed in {41..45}; do
    "$probe" --learn-transfer "$seed" autonomous 24 0 --growth --volleys 3 --adapt 0.025
done
```

## Directed structural replacement

With the development feature, `NervousSystem::with_directed_growth`
can constrain the existing coactivity-driven replacement rule. It
considers excitatory processing sources within a finite Euclidean
reach and at least a specified displacement along positive x. Active
sources are ordered on x so that each target searches the admissible
coordinate interval. A target can replace a contact only if its
recent spike activity stays within the configured bin limit and it
has room in its replacement quota. Each replacement exchanges one
incoming contact for another. These settings apply to processing tissue.

The reference experiment uses a 6.5-unit reach, a minimum positive
displacement of 3.5 units, at most 16 active target bins per 64 ms window
and one replacement per cell. The sensory and motor connections retain
their reference settings. Each new contact starts at weight 0.52 and can
change through native Pair-STDP. Weight plasticity is frozen on all
initial contacts, so the electrical effect of learned weights comes from
the new contacts. The experiment keeps the paired training pulse at 0.55
and the local threshold increment at 0.025.

For seeds 41–45, the three minimum displacements 3.5, 4 and 4.5 were
crossed with caps of 1.0 and 1.2 on the learned weights. The 3.5-unit
displacement with cap 1.0 was the only setting to pass at all five
seeds. All 30 calibration runs were quiet in every test pause.

| Validation condition, seeds 76–85 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Directed replacement and learning | 55/60 | 27/40 | 60/60 | 30/30 | 6/10 |
| New excitatory visual-to-association contacts interrupted after training | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Same new contacts reset to their birth weights after training | 9/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Fixed topology and fixed initial weights | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Directed replacement with delayed assistance | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Directed replacement and learning, 48 training pairs | 55/60 | 27/40 | 60/60 | 30/30 | 6/10 |

With 24 training pairs, the final networks held 1,648–1,762 new
excitatory visual-to-association contacts, of which 480–735 reached
weight 1. Interrupted and reset arms trained identically. The reset
arm preserved the final topology and restored the new contacts in
that projection to weight 0.52. The measured contacts therefore
supported transfer through their learned strengths. All four failed
seeds had at least one incomplete signature for the even-channel cue.
Doubling the training duration preserved the same six successes.

The Lean proof bounds the displacement of a path made of admitted
contacts by its length times the minimum displacement. Such a path
cannot close. The original recurrent contacts are still present
where they were retained, so the recovery measurements cover mixed
circuits in the running tissue.

The weight-cap refinement kept the growth limits and readout fixed.
On seeds 41–45 and the four failed seeds 77, 80, 81 and 85, caps of
1.025, 1.050 and 1.075 passed 9/9 each. Cap 1.100 passed 8/9.
The middle of the three passing settings, 1.050, was fixed for untouched
seeds 86–95 and compared within seed to cap 1.000.

| Follow-up, seeds 86–95 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cap 1.000 | 59/60 | 36/40 | 60/60 | 30/30 | 9/10 |
| Cap 1.050 | 60/60 | 40/40 | 60/60 | 30/30 | 10/10 |
| Cap 1.050, new excitatory visual-to-association contacts interrupted | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Cap 1.050, same new contacts reset to birth weights | 1/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Cap 1.050, 48 training pairs | 60/60 | 40/40 | 60/60 | 30/30 | 10/10 |

After 24 pairs at cap 1.050, the ten networks had 1,741–1,801 new
excitatory visual-to-association contacts. Of these, 520–1,194 reached
weight 1 or higher. There were zero settling spikes in each network.
The early readout reached eight distinct cells 4.125–9.125 ms after the
first sensory volley. Pre-test measurements of training, recovery and
contact counts agreed within all ten intact, interrupted and reset
triplets. The imposed direction and timed assistance define the
training environment in which this transfer developed.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --pulse 0.55 --adapt 0.025 --new-plastic-only)
for seed in {76..85}; do
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.0
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.0 --cut-new-visual
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.0 --reset-new-visual
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --cap 1.0
    "$probe" --learn-transfer "$seed" delayed 24 8 "${common[@]}" --directed-growth 1 --cap 1.0
    "$probe" --learn-transfer "$seed" paired 48 8 "${common[@]}" --directed-growth 1 --cap 1.0
done
for seed in {86..95}; do
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.0
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.05
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.05 --cut-new-visual
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}" --directed-growth 1 --cap 1.05 --reset-new-visual
    "$probe" --learn-transfer "$seed" paired 48 8 "${common[@]}" --directed-growth 1 --cap 1.05
done
```

## Removing external training assistance

The omission test replayed the successful directed-growth settings
for seeds 86–95. The growth quota, geometry, sensory inputs, weight cap
1.05, Pair-STDP parameters, readout and 0.025 threshold increment
were matched within each seed. The omission arm changed only the
training mode to `autonomous`, which sends the same sensory input
and omits the separate pulse to the association cells. The paired
replay reproduced the previously recorded output for all ten seeds.

| Condition, seeds 86–95 | Association spikes per training run | New excitatory visual-to-association contacts per run | Complete test signatures | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Paired assistance, 24 training pairs | 127,428–231,351 | 1,741–1,801 | 60/60 | 30/30 | 10/10 |
| Sensory input alone, 24 pairs | 0–58 | 0–2 | 0/60 | 30/30 | 0/10 |
| Sensory input alone, 48 pairs | 0–169 | 0–2 | 0/60 | 30/30 | 0/10 |

During the 24-pair sensory-only runs, 9,876–18,345 positive synaptic
arrivals from the visual population reached the association population
per seed. At most three distinct association cells fired. All training
tails and test pauses were quiet. The measured bottleneck is the
conversion of incoming activity into postsynaptic spikes, which the
coactivity rule and Pair-STDP need as evidence.

For comparison, one excitatory contact at the minimum eligible growth
displacement of 3.5 units delivers at most about 0.367 potential units
at its initial weight 0.52. Repeating that input three times at 3 ms
intervals from rest gives less than 0.73 potential units in a passive
6 ms membrane, below the threshold of 1.15. This calculation concerns
one contact. Coincidence between multiple afferents can cross the
threshold.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --pulse 0.55 --adapt 0.025 --cap 1.05 --directed-growth 1 --new-plastic-only)
for seed in {86..95}; do
    "$probe" --learn-transfer "$seed" paired 24 8 "${common[@]}"
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}"
    "$probe" --learn-transfer "$seed" autonomous 48 8 "${common[@]}"
done
```

### Intrinsic drive and local homeostasis

The first follow-up placed a constant intrinsic drive at the association
field centre. The smooth fields blend this parameter spatially and the
drive acts throughout training and evaluation. No cue-dependent host
pulse is used. Values of 45, 70, 95, 120 and 145 potential units per
second were screened at seeds 41–45 with the reference threshold
adaptation. None passed. Values 45 and 70 preserved quiet with zero
complete signatures. At 95 the model produced 14 of 30 complete
signatures with quiet test pauses. At 120 and 145 all signatures were
complete and most cue tails were active.

A second screen crossed drives of 100, 105, 110 and 115 with threshold
increments 0.025, 0.040 and 0.055. Seed 44 passed at drive 105 with
increments 0.025 and 0.040. The other seeds failed the joint criterion
at all screened settings. The companion Lean check proves that a
constant bias shifts the equilibrium of the passive recurrence and
that a subthreshold equilibrium cannot cross threshold from a lower
state with nonpositive inputs. The measured persistence at stronger
settings therefore needs the network inputs in addition to the bias.

The next arm enabled the existing homeostatic current adjustment on
the association cells. Every 20 ms it uses each cell's own input
estimate and firing rate. The reference setting for validation used
intrinsic drive 100, threshold increment 0.04, target firing rate
6 Hz, adjustment rate 40 and input target 4. The combined intrinsic
drive is bounded above by 125 potential units per second in this
condition. The same regulation remains active in the frozen test.
At seeds 41–45, this setting passed 2/5 and produced 30/30 complete
signatures. The follow-up kept it fixed for untouched seeds 96–105.

| Sensory input only, seeds 96–105 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Constant drive, directed growth | 35/60 | 2/40 | 58/60 | 30/30 | 0/10 |
| Homeostasis, fixed topology and fixed weights | 60/60 | 39/40 | 60/60 | 30/30 | 9/10 |
| Homeostasis and directed growth | 58/60 | 31/40 | 56/60 | 29/30 | 2/10 |
| Same trained networks, new visual-to-association contacts interrupted | 59/60 | 33/40 | 59/60 | 29/30 | 6/10 |
| Same trained networks, new visual-to-association contacts reset | 59/60 | 28/40 | 55/60 | 29/30 | 2/10 |

With homeostasis, the fixed networks support transfer from sensory input
alone. Directed growth produced 397–1,274 new excitatory forward
contacts per seed and reduced how often transfer and recovery worked
together. The interrupted and reset arms matched all intact training and
settling measurements before their interventions.

The equally long silent-training control kept the fixed network and
homeostasis, then started sensory input at the test boundary. It passed
0/10, with 1/40 correct test cues. Prior sensory exposure therefore
mattered even when synaptic weights and topology were fixed. In the
network with growth, the final direct visual-to-association projection
was also isolated after settling. Keeping its initial contacts alone
passed 2/10 with 11/40 correct cues. Keeping its newly formed contacts
alone passed 0/10 with 0/40 correct cues. The new direct contacts by
themselves produced nine complete signatures across the 60 cue
presentations.

```bash
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --new-plastic-only --intrinsic-drive 100)
for seed in {96..105}; do
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --directed-growth 1
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --directed-growth 1
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --directed-growth 1 --cut-new-visual
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --directed-growth 1 --reset-new-visual
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --silent-training
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --directed-growth 1 --isolate-initial-visual
    "$probe" --learn-transfer "$seed" autonomous 24 8 "${common[@]}" --homeostasis 6 --directed-growth 1 --isolate-new-visual
done
```

## Protecting existing routes during autonomous growth

The following experiments use sensory input alone, with intrinsic
drive 100, local homeostasis targeting 6 Hz, threshold adaptation 0.04
and a weight cap of 1.05. Initial weights are frozen. Growth keeps its
previous geometry and fixed incoming contact budget.

Two optional local guards let each target observe a configured number
of growth windows with its own activity before it replaces an incoming
contact. The transmission guard considers only excitatory incumbents
with no observed arrival and no presynaptic spike in the current window.
The coactivity guard protects an incumbent permanently once its
delay-aligned arrivals have positive covariance with the cell's spikes
in the required number of windows. It can replace an excitatory contact
that has transmitted but has less evidence of matching the target.

The transmission guard produced 8–115 new excitatory visual-to-association
contacts per run on seeds 41–45 across observation counts 4 and 8 and
STDP scales 8, 16 and 24 at 48 pairs. The six settings passed between
two and three seeds each. With the coactivity guard, four observation
windows and four confirmations gave 29/30 complete signatures and
15/20 correct test responses on those five seeds. The validation fixed
those settings with STDP scale 16 and 48 pairs.

| Protection validation, seeds 106–115 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed topology and fixed weights | 43/60 | 19/40 | 59/60 | 30/30 | 4/10 |
| Directed replacement with cyclic incumbent choice | 47/60 | 24/40 | 57/60 | 30/30 | 5/10 |
| Directed replacement with coactivity protection | 49/60 | 26/40 | 58/60 | 29/30 | 5/10 |
| Same trained networks, new visual-to-association contacts interrupted | 40/60 | 11/40 | 59/60 | 29/30 | 2/10 |
| Same trained networks, original excitatory visual-to-association contacts interrupted | 33/60 | 6/40 | 58/60 | 28/30 | 0/10 |
| Same trained networks, both of those projections interrupted | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Same trained networks, only the new direct tissue projection retained | 3/60 | 0/40 | 60/60 | 30/30 | 0/10 |

The protected networks formed 287–1,049 new excitatory
visual-to-association contacts per seed, of which 44–136 reached
weight 1 or higher. Interrupting the new contacts shows that they can
contribute in the intact tissue. Transfer continued to rely on the
original projection. Settling activity before the test was 0–441
spikes with protection and 0–12,966 spikes with cyclic replacement.

The next variant uses local coactivity to set a new contact's starting
weight. A candidate with at least two matching arrival and target bins
receives a fraction of the available weight range. That fraction is the
share of target bins matched by the candidate, multiplied by a configured
gain. The upper endpoint is the target's local Pair-STDP weight bound.
The choice and initialization use spike times and geometry. No stimulus
identity enters either rule. The Lean check covers persistent protection
with a monotonic record and the weight interpolation interval.

The calibration tried evidence gains 0.4, 0.7 and 1 on seeds 41–45.
Gain 0.7 was the only setting with a full pass after interrupting the
original excitatory visual-to-association contacts. It was kept for
untouched seeds 116–125 and compared with standard initialization.

| Initialization validation, seeds 116–125 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard initial weight | 50/60 | 20/40 | 56/60 | 28/30 | 2/10 |
| Evidence-weighted initialization | 52/60 | 19/40 | 57/60 | 29/30 | 2/10 |
| Standard, original excitatory visual-to-association contacts interrupted | 30/60 | 9/40 | 59/60 | 30/30 | 1/10 |
| Evidence-weighted, original excitatory visual-to-association contacts interrupted | 27/60 | 6/40 | 59/60 | 30/30 | 1/10 |
| Evidence-weighted, both original and new excitatory visual-to-association contacts interrupted | 1/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Evidence-weighted, only the new direct tissue projection retained | 5/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Fixed topology, original excitatory visual-to-association contacts interrupted | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |

Seed 121 was the full pass after interruption of the original
excitatory projection in both initialization conditions. It decoded
4/4 test cues and was quiet in all cue tails and empty episodes. After
the same training, either interrupting its new projection as well or
setting its new visual-to-association weights to the common profile value
0.52 reduced both conditions to 0/4. The intact surrounding circuits
were sufficient to use the new path. Its direct contacts alone
produced no complete signature. The matched ten-seed comparison
gave equal full-pass counts with and without evidence-weighted
initialization.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --new-plastic-only --intrinsic-drive 100 --homeostasis 6)
protected=(--directed-growth 1 --protect-coactive 4 4)
for seed in {106..115}; do
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}"
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" --directed-growth 1
    for arm in intact --cut-new-visual --cut-initial-visual both --isolate-new-visual; do
        args=()
        case "$arm" in
            intact) ;;
            both) args=(--cut-initial-visual --cut-new-visual) ;;
            *) args=("$arm") ;;
        esac
        "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "${protected[@]}" "${args[@]}"
    done
done
for seed in {116..125}; do
    for gain in 0 0.7; do
        "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "${protected[@]}" --growth-weight-evidence "$gain"
        "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "${protected[@]}" --growth-weight-evidence "$gain" --cut-initial-visual
    done
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "${protected[@]}" --growth-weight-evidence 0.7 --cut-initial-visual --cut-new-visual
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "${protected[@]}" --growth-weight-evidence 0.7 --isolate-new-visual
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" --cut-initial-visual
done
for gain in 0 0.7; do
    "$probe" --learn-transfer 121 autonomous 48 16 "${common[@]}" "${protected[@]}" --growth-weight-evidence "$gain" --cut-initial-visual --reset-new-visual
done
```

## Reducing the original projection during training

`--fade-initial-visual START END RETAINED` tests a training intervention
with `--new-plastic-only`. At the start of each zero-indexed pair from
`START` through `END - 1`, the probe lowers the weights of surviving
original excitatory visual-to-association contacts by one linear step.
It reaches `RETAINED` times the original weights at pair `END - 1`.
The probe leaves impulses in flight at their original amplitudes and
keeps growth and homeostasis active. Both cues in a pair see the same
scale. This schedule is set by the experiment, while growth and weight
learning still use sensory input and local activity. The Lean check
proves that the real-valued schedule moves monotonically between its
two weight endpoints.

The calibration used seeds 41–46, 48 pairs, standard initial weights
for new contacts and the coactivity guard from the preceding section.
After cutting the original projection at the test boundary, the
unmodified training control decoded 1/24 cues with no full passes.
Six schedules began between pairs 8 and 24 and retained between zero
and half the original weights. The schedule `24 40 0` gave 11/24
correct cues and the only full pass, at seed 46. It was taken forward
to ten fresh seeds.

| Training intervention, seeds 126–135 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| No fade, intact test | 52/60 | 25/40 | 57/60 | 28/30 | 4/10 |
| No fade, original direct contacts interrupted at test | 37/60 | 13/40 | 56/60 | 29/30 | 2/10 |
| Fade to zero, intact test | 45/60 | 16/40 | 56/60 | 28/30 | 1/10 |
| Fade to zero, original direct contacts interrupted at test | 45/60 | 16/40 | 56/60 | 28/30 | 1/10 |
| Same faded training, both original and new direct contacts interrupted | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Same faded training, original direct contacts interrupted and new ones reset | 7/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Fixed topology, fade to zero and original direct contacts interrupted | 0/60 | 0/40 | 60/60 | 30/30 | 0/10 |
| Abrupt switch to zero at pair 39, original direct contacts interrupted | 45/60 | 20/40 | 57/60 | 30/30 | 2/10 |
| Fade to zero, restore original weights for testing | 54/60 | 30/40 | 58/60 | 30/30 | 6/10 |

The original-projection interruption always refers to its excitatory
contacts. Each test intervention on a trained network had matching
training and settling measurements. The faded networks decoded more
cues after the original-projection cut, while fewer met the joint
criterion. Seed 131 passed only after the fade in the cut comparison.
It grew 514 new excitatory visual-to-association contacts, of which
86 reached weight 1 or higher. Cutting or resetting these new contacts
with the original projection still cut changed its score from 4/4 to
0/4. Across the ten seeds, the fade improved this cut score for three
seeds and reduced it for three. It yielded fewer association spikes in
all ten seeds and fewer new excitatory direct contacts in eight.

The abrupt-switch and restored-weight rows were follow-up controls
on this cohort. Both schedules reach zero at the start of pair 39
and leave the last nine pairs for training at zero. During
restoration the experiment reinstates the original weights of surviving
contacts after settling, leaving the newly grown contacts in place.

The next comparison kept the settings fixed at new seeds 136–151 and
crossed the training schedules with post-training interruption and
restoration. It also checked the contribution of the new direct
contacts when the original weights had been restored.

| Training intervention, seeds 136–151 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| No fade, intact test | 76/96 | 34/64 | 93/96 | 48/48 | 4/16 |
| No fade, original direct contacts interrupted at test | 39/96 | 0/64 | 94/96 | 48/48 | 0/16 |
| Fade to zero, original direct contacts interrupted at test | 59/96 | 20/64 | 91/96 | 45/48 | 1/16 |
| Same faded training, both original and new direct contacts interrupted | 1/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same faded training, original direct contacts interrupted and new ones reset | 12/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Fixed topology, fade to zero and original direct contacts interrupted | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Abrupt switch to zero at pair 39, original direct contacts interrupted | 51/96 | 10/64 | 93/96 | 48/48 | 0/16 |
| Fade to zero, restore original weights for testing | 77/96 | 35/64 | 85/96 | 44/48 | 3/16 |
| Same faded training, restore original weights and cut new direct contacts | 79/96 | 39/64 | 91/96 | 47/48 | 7/16 |
| Abrupt switch to zero at pair 39, restore original weights for testing | 75/96 | 29/64 | 93/96 | 46/48 | 4/16 |

Only seed 151 met the joint criterion after the cut. Its faded network
grew 164 new excitatory direct contacts, 61 at weight 1 or higher. In
matched copies it went from 4/4 to 0/4 when those new contacts were
interrupted or when their weights were reset to 0.52, with the original
projection cut in all three tests. Restoring the original weights gave
more full passes in the first cohort and fewer in the second, compared
with unmodified training and an intact test. In the second cohort the
restored networks passed more often with their new excitatory
visual-to-association contacts cut. The contribution of new contacts
depended on whether the original contacts were available at test time.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --new-plastic-only --intrinsic-drive 100 --homeostasis 6)
growth=(--directed-growth 1 --protect-coactive 4 4)
fade=(--fade-initial-visual 24 40 0)
switch=(--fade-initial-visual 39 40 0)
cut=--cut-initial-visual
learn() {
    local seed=$1
    shift
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "$@"
}
for seed in {41..46}; do
    learn "$seed" "${growth[@]}" "$cut"
    learn "$seed" "${growth[@]}" "$cut" --fade-initial-visual 8 24 0.25
    for retained in 0 0.25 0.5; do
        learn "$seed" "${growth[@]}" "$cut" --fade-initial-visual 16 32 "$retained"
    done
    for retained in 0 0.5; do
        learn "$seed" "${growth[@]}" "$cut" --fade-initial-visual 24 40 "$retained"
    done
done
for seed in {126..151}; do
    learn "$seed" "${growth[@]}"
    learn "$seed" "${growth[@]}" "$cut"
    learn "$seed" "${growth[@]}" "${fade[@]}" "$cut"
    learn "$seed" "${growth[@]}" "${fade[@]}" "$cut" --cut-new-visual
    learn "$seed" "${growth[@]}" "${fade[@]}" "$cut" --reset-new-visual
    learn "$seed" "${fade[@]}" "$cut"
    learn "$seed" "${growth[@]}" "${switch[@]}" "$cut"
    learn "$seed" "${growth[@]}" "${fade[@]}" --restore-visual
    if (( seed <= 135 )); then
        learn "$seed" "${growth[@]}" "${fade[@]}"
    else
        learn "$seed" "${growth[@]}" "${fade[@]}" --restore-visual --cut-new-visual
        learn "$seed" "${growth[@]}" "${switch[@]}" --restore-visual
    fi
done
```

## Local competition between original and newly grown contacts

`--growth-competition FRACTION CONFIRMATIONS` enables weight transfer
inside each target's directed growth row. When a target has used its
replacement budget, a new plastic contact qualifies after the configured
number of windows with positively correlated target and delay-aligned
source spikes. In the current window it must also cover every coincident
target bin of the proposed donor. The donor is a frozen original
excitatory contact within the same directional geometry. At most one
pair transfers weight per target per window. The amount is the smaller
of the configured fraction of the donor's current weight and the room
below the recipient's local Pair-STDP ceiling. The two updates commit
together with any other growth edits. Pending arrivals and the STDP
rounding carry are preserved.

The policy uses the same windowed estimate of arrivals as directed
growth. Coverage in one window is a test of temporal overlap. A causal
test still requires interrupting the contacts and observing the network.
The weight transfer preserves the sum of the two weights up to f32
rounding. The Lean checks prove exact conservation and bounds over the
reals and preservation of the observed bin union under the overlap test.

Calibration on seeds 41–46 tried seven fraction and confirmation-count
combinations with a replacement budget of one. No setting passed after
the original excitatory direct projection was interrupted. The two best
settings decoded 2/24 test cues. The setting with fraction 0.3 and four
confirmations had more complete signatures, 21/36 against 18/36, and was
used for the next cohort.

| Weight competition, seeds 152–167 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Directed growth alone, intact | 71/96 | 28/64 | 93/96 | 47/48 | 3/16 |
| Directed growth alone, original direct contacts interrupted | 37/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Directed growth and competition, intact | 65/96 | 29/64 | 89/96 | 46/48 | 4/16 |
| Same trained networks, original direct contacts interrupted | 40/96 | 0/64 | 93/96 | 47/48 | 0/16 |
| Same trained networks, new direct contacts interrupted | 46/96 | 15/64 | 96/96 | 48/48 | 3/16 |
| Same trained networks, both direct projections interrupted | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same trained networks, original direct contacts interrupted and new ones reset | 6/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same trained networks, original direct weights restored | 65/96 | 28/64 | 91/96 | 45/48 | 4/16 |

The competition weakened 23–81 surviving original excitatory direct
contacts per seed, covering 1.4–5.1 percent of that projection. The
new contacts contributed to the intact test score in aggregate. The
complete interruption still left no correct cues. Each post-training
intervention matched the corresponding intact training and settling
measurements.

### More replacement opportunities within the same contact budget

The follow-up screen varied the maximum number of replacements per
target on seeds 168–179 and left the total incoming degree fixed.
Each setting used the same coactivity protection and test interventions.
Competition still operated after each target exhausted its replacements.

| Replacements per target, seeds 168–179 | Intact passes without competition | Intact passes with competition | Original contacts cut, without competition | Original contacts cut, with competition |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 4/12 | 3/12 | 0/12 | 0/12 |
| 2 | 5/12 | 3/12 | 1/12 | 1/12 |
| 3 | 3/12 | 4/12 | 3/12 | 2/12 |

At a budget of three without competition, the cut test decoded 16/48
cues and the networks formed 497–1,942 new excitatory direct contacts.
At a budget of one without competition the cut test decoded 0/48 cues
and the networks formed 267–1,100 such contacts. The three-replacement
setting without competition was carried forward on fresh seeds.

| Replacement budget validation, seeds 180–195 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| One replacement per target, intact | 68/96 | 26/64 | 88/96 | 45/48 | 4/16 |
| One replacement per target, original direct contacts interrupted | 45/96 | 4/64 | 91/96 | 45/48 | 0/16 |
| Three replacements per target, intact | 89/96 | 53/64 | 90/96 | 46/48 | 9/16 |
| Three replacements per target, original direct contacts interrupted | 70/96 | 25/64 | 92/96 | 48/48 | 4/16 |
| Same three-replacement networks, both direct projections interrupted | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same three-replacement networks, original direct contacts interrupted and new ones reset | 43/96 | 0/64 | 94/96 | 48/48 | 0/16 |
| Same three-replacement networks, only the new direct tissue projection retained | 23/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Fixed topology, original direct contacts interrupted | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |

The three-replacement networks formed 682–2,528 new excitatory direct
contacts compared with 216–917 for the single-replacement networks.
Seeds 183, 185, 187 and 193 each decoded all four test cues after
interrupting the original excitatory direct projection. Each trained
copy scored 0/4 when its new excitatory direct contacts were also
interrupted, or when their weights were reset to the profile value
0.52. The remaining tissue was required because the isolated new
projection decoded no cues. Training used sensory input, intrinsic
drive and local homeostasis, with no scheduled weight fade. The same
4,096 processing cells and contact count were used in every condition.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --new-plastic-only --intrinsic-drive 100 --homeostasis 6)
guard=(--protect-coactive 4 4)
one=(--directed-growth 1 "${guard[@]}")
three=(--directed-growth 3 "${guard[@]}")
comp=(--growth-competition 0.3 4)
cut=--cut-initial-visual
learn() {
    local seed=$1
    shift
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "$@"
}
for seed in {41..46}; do
    for lesion in intact cut; do
        test_args=()
        if [[ $lesion == cut ]]; then test_args=("$cut"); fi
        learn "$seed" "${one[@]}" "${test_args[@]}"
        for confirmations in 2 4; do
            for fraction in 0.1 0.3 1; do
                learn "$seed" "${one[@]}" "${test_args[@]}" --growth-competition "$fraction" "$confirmations"
            done
        done
        learn "$seed" "${one[@]}" "${test_args[@]}" --growth-competition 0.3 8
    done
done
for seed in {152..167}; do
    learn "$seed" "${one[@]}"
    learn "$seed" "${one[@]}" "$cut"
    learn "$seed" "${one[@]}" "${comp[@]}"
    learn "$seed" "${one[@]}" "${comp[@]}" "$cut"
    learn "$seed" "${one[@]}" "${comp[@]}" --cut-new-visual
    learn "$seed" "${one[@]}" "${comp[@]}" "$cut" --cut-new-visual
    learn "$seed" "${one[@]}" "${comp[@]}" "$cut" --reset-new-visual
    learn "$seed" "${one[@]}" "${comp[@]}" --restore-visual
done
for seed in {168..179}; do
    for budget in 1 2 3; do
        growth=(--directed-growth "$budget" "${guard[@]}")
        learn "$seed" "${growth[@]}"
        learn "$seed" "${growth[@]}" "$cut"
        learn "$seed" "${growth[@]}" "${comp[@]}"
        learn "$seed" "${growth[@]}" "${comp[@]}" "$cut"
    done
done
for seed in {180..195}; do
    learn "$seed" "${one[@]}"
    learn "$seed" "${one[@]}" "$cut"
    learn "$seed" "${three[@]}"
    learn "$seed" "${three[@]}" "$cut"
    learn "$seed" "${three[@]}" "$cut" --cut-new-visual
    learn "$seed" "${three[@]}" "$cut" --reset-new-visual
    learn "$seed" "${three[@]}" --isolate-new-visual
    learn "$seed" "$cut"
done
```

## Acquisition of an initially weak connection

The A–H comparison uses the 4,096-cell reference with three permitted
directional replacements per cell, four observation windows and four
coactivity confirmations. Within each seed, all arms use the same
initialized connectivity, 48 cue pairs, three sensory volleys, weight
cap 1.05, Pair-STDP scale 16, threshold adaptation 0.04 and the same
decoder. Initially present weights are frozen in the primary study.
The test uses unseen cue variants, two reference signatures and blank
intervals. A complete pass requires all four test cues to decode and
the required signatures and quiet windows to pass. Learning and
structural growth are frozen before the test.

`--learning-evidence` traces the acquisition stages through visual
spikes, positive visual-to-association arrivals, distinct receiving
cells, association spikes within the Pair-STDP window after a visual
arrival, published visual weight increases and new contacts. Temporal
pair counts use a same-cell arrival within the current episode and
include simultaneous events. This measures a learning opportunity
even when the arriving synapse is frozen. A published increase without
a spike is counted when the target emits no spike at that timestamp.
Interruption of learned routes, resetting their weights and delayed
testing probe the contribution and persistence of the trained circuit.

| Arm, seeds 196–207 | Training support | Receiving cells per seed | Cells with a paired spike per seed | New excitatory direct contacts per seed | Intact cues and passes | Original excitatory direct contacts cut, cues and passes |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.55 association pulse per volley at 2,450 µs | 1,862–1,929 | 1,812–1,904 | 3,772–4,071 | 45/48, 9/12 | 45/48, 9/12 |
| B | Sensory input alone | 238–500 | 0–3 | 0–3 | 0/48, 0/12 | 0/48, 0/12 |
| C | Same pulse dose with a random offset per episode | 1,748–1,891 | 1,669–1,842 | 2,750–3,765 | 43/48, 10/12 | 39/48, 9/12 |
| D | Association homeostasis with a target of 6 Hz | 650–1,441 | 483–1,235 | 585–2,835 | 41/48, 4/12 | 31/48, 4/12 |
| E | Association intrinsic drive 100 | 360–1,878 | 64–1,847 | 69–3,006 | 24/48, 0/12 | 17/48, 0/12 |
| F | Subthreshold potentiation at onset 0.2 and gain 0.03 | 238–500 | 0–3 | 0–3 | 0/48, 0/12 | 0/48, 0/12 |
| G | Endogenous local dopamine signal | 238–500 | 0–3 | 0–3 | 0/48, 0/12 | 0/48, 0/12 |
| H | Association intrinsic drive and homeostasis from the reference | 944–1,664 | 732–1,416 | 681–3,046 | 37/48, 6/12 | 19/48, 0/12 |

B produced 16,811–36,595 positive arrivals per seed, with at most
three association cells firing. The transition from arriving input to
postsynaptic activity is therefore a measured bottleneck in B. C
applied the same number, amplitude and spacing of association pulses
as A, with the first volley offset drawn from 500–28,499 µs without
reading the cue identity. The random pulse remains shared by the
association cells and occurs inside the training episode. C still
produced 14,990–51,262 paired spikes per seed, compared with
108,903–168,420 in A.
Both forms of external activation were confined to training.

F raises an excitatory plastic contact's weight on arrival when the
target is already between the onset fraction of its rest-to-threshold
interval and threshold. It skips refractory cells and arrivals with a
previous postsynaptic spike in the pair window. The increment increases
linearly with the pre-arrival depolarization in that interval, up to
the configured gain, and uses the existing soft weight bound. A native
single-connection test demonstrates weight gain before the first
postsynaptic spike and later recall with learning frozen. That test
supplies subthreshold background depolarization. In the tissue probe,
F recorded at most three visual potentiations per seed without a same-time
target spike when only newly grown contacts could learn.

The matched eligibility control enabled initially present plastic
contacts whose forward displacement is at least 3.5 in both B and F.
With that gate, F produced 3,021–6,349 visual potentiations without a
same-time target spike per seed and formed 2–31 new direct contacts.
B with the same eligible contacts grew 0–8 and recorded no
potentiations without a spike. Both arms decoded 0/48 test cues. The
voltage rule supplied a measurable weight update before a spike in the
control circuit and increased weight changes in the tissue, while
reliable routing still failed in this treatment.

G uses eight fixed visual processing cells that release dopamine on
their own spikes. The association field has D1 sensitivity 4. Each
release has mass 5, spatial width 1.7 and clearance time constant 20 ms.
The receptor response affects threshold, and the optional immediate
Pair-STDP gain scales the update by `max(0, 1 + learning_signal)`.
The threshold-only control keeps the same sources and field and leaves
the immediate update gain disabled. G alone yielded no complete
signatures. Combining F with H in the initial cohort gave 1/12 full
passes after the original contacts were cut. Combining G with H gave
5/12, and those additional effects were checked in the second cohort.

In `CheckAutonomousAcquisition.lean`, a single fixed background
voltage and positive transmission gain define the weight needed for a
spike. With spike-only potentiation an initially weaker connection
stays at its starting weight. In the real-valued soft-bound model, a
strictly positive lower bound on local learning requests makes the
remaining distance to the cap decrease at least geometrically. Under
that premise the connection reaches its required weight in finite
time exactly when the required weight lies strictly below the cap.
The premise specifies when opportunities suffice. The tissue runs
are needed to test whether a local mechanism supplies them.

### Validation and retention controls

The next cohort used seeds 208–223 with unchanged A, B, C, D, E and H
settings. Additional interventions on A, C and D kept the same trained
state and intervened on the excitatory visual-to-association contacts.
All arms in the table except the intact column interrupt the original
projection. The reset additionally sets new direct weights to 0.52 and
leaves the remaining trained tissue available.

| Arm, seeds 208–223 | Intact cues and passes | Original interrupted, cues and passes | Both projections interrupted | Original interrupted and new weights reset |
| --- | ---: | ---: | ---: | ---: |
| A, fixed timing | 60/64, 12/16 | 60/64, 12/16 | 0/64, 0/16 | 58/64, 12/16 |
| B, sensory input alone | 0/64, 0/16 | 0/64, 0/16 | — | — |
| C, random timing | 60/64, 14/16 | 60/64, 14/16 | 0/64, 0/16 | 3/64, 0/16 |
| D, homeostasis | 58/64, 6/16 | 44/64, 3/16 | 0/64, 0/16 | 13/64, 0/16 |
| E, intrinsic drive | 34/64, 0/16 | 30/64, 1/16 | — | — |
| H, homeostasis and intrinsic drive | 49/64, 9/16 | 19/64, 3/16 | — | — |

After cutting the original projection in A and C, the new contacts were
necessary for decoding. A retained 12 full passes when the new direct
weights were reset, with a different set of passing seeds. C lost all
14 passes with the same reset and all test pauses remained quiet.
These interventions distinguish the contribution of the new paths
from that of their differentiated direct weights. In D, keeping only
the new direct tissue projection yielded 0/64 correct cues. That arm
isolates the projection from the surrounding trained circuit.

| Autonomous follow-up, seeds 208–223 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| D, original interrupted after 100 ms of settling | 87/96 | 44/64 | 87/96 | 47/48 | 3/16 |
| D, original interrupted after 1 s of settling | 92/96 | 55/64 | 87/96 | 48/48 | 4/16 |
| D, both projections interrupted after 1 s of settling | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| H, original interrupted | 66/96 | 19/64 | 91/96 | 48/48 | 3/16 |
| H plus G, intact | 89/96 | 53/64 | 90/96 | 47/48 | 8/16 |
| H plus G, original interrupted | 69/96 | 26/64 | 91/96 | 47/48 | 3/16 |
| Same H plus G networks, both projections interrupted | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same H plus G networks, original interrupted and new weights reset | 44/96 | 3/64 | 93/96 | 47/48 | 0/16 |
| H plus threshold-only modulation, intact | 81/96 | 41/64 | 89/96 | 48/48 | 5/16 |
| H plus threshold-only modulation, original interrupted | 67/96 | 23/64 | 90/96 | 48/48 | 3/16 |

Homeostasis stayed active during the settling interval with learning
frozen. In D, seeds 208 and 219 passed at both delays and required
the new contacts at both. Seeds 210 and 215 passed only at the longer
delay, while seed 217 decoded all four cues at both delays but met the
quiet-window criterion only at the shorter delay. The additional
settling therefore changed retrieval conditions while preserving the
trained weights. H plus G increased cue accuracy after the cut on
both cohorts. In the first cohort H plus G gave five full passes after
the cut. In the second cohort, H, threshold-only modulation and
combined modulation each gave three full cut passes.
The threshold-only arm separates the immediate Pair-STDP gain from the
receptor effect on excitability, with the same endogenous release rule.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --directed-growth 3 --protect-coactive 4 4 --learning-evidence)
cut=--cut-initial-visual
d=(--homeostasis 6)
h=("${d[@]}" --intrinsic-drive 100)
f=(--subthreshold 0.2 0.03)
g=(--local-modulation)
learn() {
    local seed=$1 mode=$2
    shift 2
    "$probe" --learn-transfer "$seed" "$mode" 48 16 "${common[@]}" "$@"
}
new_contacts() {
    local seed=$1 mode=$2
    shift 2
    learn "$seed" "$mode" --new-plastic-only "$@"
}
for seed in {196..223}; do
    for lesion in intact cut; do
        test_args=()
        if [[ $lesion == cut ]]; then test_args=("$cut"); fi
        new_contacts "$seed" paired --pulse 0.55 "${test_args[@]}"
        new_contacts "$seed" autonomous "${test_args[@]}"
        new_contacts "$seed" random --pulse 0.55 "${test_args[@]}"
        new_contacts "$seed" autonomous "${d[@]}" "${test_args[@]}"
        new_contacts "$seed" autonomous --intrinsic-drive 100 "${test_args[@]}"
        new_contacts "$seed" autonomous "${h[@]}" "${test_args[@]}"
        new_contacts "$seed" autonomous "${h[@]}" "${g[@]}" "${test_args[@]}"
        if (( seed <= 207 )); then
            new_contacts "$seed" autonomous "${f[@]}" "${test_args[@]}"
            new_contacts "$seed" autonomous "${g[@]}" "${test_args[@]}"
            new_contacts "$seed" autonomous "${h[@]}" "${f[@]}" "${test_args[@]}"
            learn "$seed" autonomous --min-dx 3.5 "${test_args[@]}"
            learn "$seed" autonomous --min-dx 3.5 "${f[@]}" "${test_args[@]}"
        else
            new_contacts "$seed" autonomous "${h[@]}" --local-threshold-modulation "${test_args[@]}"
        fi
    done
    if (( seed >= 208 )); then
        for mode in paired random; do
            new_contacts "$seed" "$mode" --pulse 0.55 "$cut" --cut-new-visual
            new_contacts "$seed" "$mode" --pulse 0.55 "$cut" --reset-new-visual
        done
        new_contacts "$seed" autonomous "${d[@]}" "$cut" --cut-new-visual
        new_contacts "$seed" autonomous "${d[@]}" "$cut" --reset-new-visual
        new_contacts "$seed" autonomous "${d[@]}" --isolate-new-visual
        new_contacts "$seed" autonomous "${d[@]}" "$cut" --settle-episodes 20
        new_contacts "$seed" autonomous "${d[@]}" "$cut" --settle-episodes 20 --cut-new-visual
        new_contacts "$seed" autonomous "${h[@]}" "${g[@]}" "$cut" --cut-new-visual
        new_contacts "$seed" autonomous "${h[@]}" "${g[@]}" "$cut" --reset-new-visual
    fi
done
```

## Voltage-gated amplification of local input

The probe can amplify positive inputs to an association cell using the
cell's own voltage after passive advancement and before integration of
the entire timestamp batch. `--voltage-gain ONSET MAXIMUM` uses the
fraction of the rest-to-effective-threshold interval occupied by the
voltage. The multiplier is one below onset and rises linearly to
`1 + MAXIMUM` at threshold. A separate constant multiplier is available
as `--input-gain EXTRA`. The CPU probe applies the scale to the positive
components of a nonrefractory target's row before canonical integration.
It uses no stimulus labels, sends no extra impulses and leaves learning
and growth to the ordinary local rules. Simultaneous input cannot prime
its own batch. The Rust probe test exercises that case.

The effective voltage is transient because the ordinary membrane decay
continues between inputs. The opt-in amplification applies to input
already reaching a cell. In the formal one-batch model, if a cue is
initially subthreshold, a gain can bring it across while leaving a foil
subthreshold exactly when its activation deficit, relative to its
amplifiable input, is smaller. The Lean proof also covers a foil with
zero amplifiable input and a closed voltage gate.

Calibration used seeds 196–203, the previous 48-pair acquisition
reference and a budget of three replacements per cell. With homeostasis
at 6 Hz, the screen crossed onset 0.1 and 0.35 with maximum gain
0.5, 1 and 2. Onset 0.35 and maximum 1 gave 7/8 intact full passes and
3/8 after interrupting the original excitatory direct projection,
compared with 3/8 and 3/8 for homeostasis alone. This setting gave the
highest intact pass count and tied for the most passes after cutting
the original projection. The pooled additional positive input during
training was 10.77 percent, so the constant control used a calibrated
extra gain of 0.108.

| Matched validation, seeds 224–239 | Intact cues and passes | Original excitatory direct contacts cut, cues and passes | Quiet tails in the cut test |
| --- | ---: | ---: | ---: |
| Sensory input alone | 0/64, 0/16 | 0/64, 0/16 | 96/96 |
| Voltage gate alone | 0/64, 0/16 | 0/64, 0/16 | 96/96 |
| Homeostasis alone | 50/64, 2/16 | 37/64, 1/16 | 81/96 |
| Homeostasis and constant gain | 48/64, 4/16 | 26/64, 0/16 | 85/96 |
| Homeostasis and voltage gate in both phases | 61/64, 6/16 | 44/64, 1/16 | 84/96 |
| Homeostasis and voltage gate during training only | 39/64, 6/16 | 20/64, 2/16 | 93/96 |
| Homeostasis and voltage gate after training only | 40/64, 1/16 | 25/64, 0/16 | 82/96 |

The two phase controls change the amplifier before settling and the
frozen test. The cut is applied after settling. Training-only runs have
the same training state as runs that use the gate throughout. The
post-training-only runs start from the homeostasis-only training state.
In the final cohort, the gate alone amplified 1.30 percent of positive
nonrefractory batches at association cells and added 0.26 percent of
the positive input. With homeostasis the gate amplified 36.94 percent
of these batches and added 10.51 percent of the positive input. The
constant control added 10.8 percent across the positive batches. This
matches the approximate mean increase and allows the timing and
distribution of positive input to vary with the two mechanisms.

| Projection controls, seeds 224–239 | Complete signatures | Test cues decoded | Quiet cue tails | Empty episodes quiet | Full passes |
| --- | ---: | ---: | ---: | ---: | ---: |
| Homeostasis alone, both projections cut | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Homeostasis alone, original cut and new weights reset | 51/96 | 9/64 | 88/96 | 46/48 | 0/16 |
| Homeostasis and gate in both phases, new contacts cut | 71/96 | 26/64 | 88/96 | 44/48 | 2/16 |
| Same trained networks, both projections cut | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same trained networks, original cut and new weights reset | 67/96 | 13/64 | 85/96 | 44/48 | 0/16 |
| Same trained networks, only the new direct projection retained | 4/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Homeostasis and gate during training only, both projections cut | 0/96 | 0/64 | 96/96 | 48/48 | 0/16 |
| Same training-only networks, original cut and new weights reset | 39/96 | 3/64 | 96/96 | 48/48 | 0/16 |

Seed 225 passed the cut test with the gate throughout. It went from
4/4 to 0/4 when its learned contacts were cut or reset. With the gate
restricted to training, seeds 236 and 237 passed after removing the
original projection. Interrupting their new contacts reduced both to
0/4. Resetting the new direct weights gave 0/4 and 3/4 respectively.
Seed 237 also passed with homeostasis alone. These results establish a
case of learned retrieval after turning the gate off, and the matched
cohort shows how its use at test time can change decoding and quiet tails.

### Independent phase replication

The next cohort used seeds 240–255 with the same settings. After
interrupting the original projection, the voltage gate and the
constant-gain control both passed seven seeds. Relative to homeostasis
alone, these conditions had more quiet test tails. The pooled number
of correct cues stayed close to the homeostasis control. Introducing
the voltage gate only after training gave 0/16 full passes after the
cut in both cohorts.

| Phase replication, seeds 240–255 | Intact cues and passes | Original excitatory direct contacts cut, cues and passes | Quiet tails in the cut test |
| --- | ---: | ---: | ---: |
| Homeostasis alone | 38/64, 1/16 | 40/64, 1/16 | 82/96 |
| Homeostasis and constant gain | 52/64, 5/16 | 41/64, 7/16 | 91/96 |
| Homeostasis and voltage gate in both phases | 51/64, 9/16 | 38/64, 7/16 | 92/96 |
| Homeostasis and voltage gate during training only | 36/64, 6/16 | 22/64, 4/16 | 95/96 |
| Homeostasis and voltage gate after training only | 33/64, 0/16 | 19/64, 0/16 | 81/96 |

Cutting both projections reduced both persistent-gain conditions to
0/64 correct cues. With the original projection still cut, resetting
the new weights gave 3/64 correct cues and 0/16 full passes for the
voltage gate. The constant control gave 7/64 and 1/16 after the same
reset. In the training-only gate condition, seeds 241, 248, 250 and
254 passed after cutting the original projection. Each scored 0/4
after either cutting its new excitatory direct contacts or resetting
their weights. These post-training interventions kept the gain off,
matching the corresponding test in which each of these seeds passed.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --directed-growth 3 --protect-coactive 4 4 --learning-evidence --new-plastic-only)
homeo=(--homeostasis 6)
gate=(--voltage-gain 0.35 1)
cut=--cut-initial-visual
learn() {
    local seed=$1
    shift
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "$@"
}
intact_and_cut() {
    learn "$@"
    learn "$@" "$cut"
}
for seed in {196..203}; do
    intact_and_cut "$seed" "${homeo[@]}" --input-gain 0
    for onset in 0.1 0.35; do
        for maximum in 0.5 1 2; do
            intact_and_cut "$seed" "${homeo[@]}" --voltage-gain "$onset" "$maximum"
        done
        intact_and_cut "$seed" --voltage-gain "$onset" 2
    done
done
for seed in {224..239}; do
    intact_and_cut "$seed"
    intact_and_cut "$seed" "${homeo[@]}" --input-gain 0
    intact_and_cut "$seed" "${gate[@]}"
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}"
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}" --train-gain-only
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}" --test-gain-only
    intact_and_cut "$seed" "${homeo[@]}" --input-gain 0.108
    for lesion in --cut-new-visual --reset-new-visual; do
        learn "$seed" "${homeo[@]}" --input-gain 0 "$cut" "$lesion"
        learn "$seed" "${homeo[@]}" "${gate[@]}" "$cut" "$lesion"
        learn "$seed" "${homeo[@]}" "${gate[@]}" --train-gain-only "$cut" "$lesion"
    done
    learn "$seed" "${homeo[@]}" "${gate[@]}" --cut-new-visual
    learn "$seed" "${homeo[@]}" "${gate[@]}" --isolate-new-visual
done
for seed in {240..255}; do
    intact_and_cut "$seed" "${homeo[@]}"
    intact_and_cut "$seed" "${homeo[@]}" --input-gain 0.108
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}"
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}" --train-gain-only
    intact_and_cut "$seed" "${homeo[@]}" "${gate[@]}" --test-gain-only
    for lesion in --cut-new-visual --reset-new-visual; do
        learn "$seed" "${homeo[@]}" --input-gain 0.108 "$cut" "$lesion"
        learn "$seed" "${homeo[@]}" "${gate[@]}" "$cut" "$lesion"
    done
done
for seed in 241 248 250 254; do
    for lesion in --cut-new-visual --reset-new-visual; do
        learn "$seed" "${homeo[@]}" "${gate[@]}" --train-gain-only "$cut" "$lesion"
    done
done
```

## Tissue growth without a prescribed spatial direction

`--radial-growth BUDGET` uses the excitatory replacement, protection
and candidate scoring of the directed reference. It accepts candidate
sources at Euclidean distances 3.5–6.5 in every spatial direction.
`--growth-min-distance 0` also admits nearby sources. The reference
requires positive x displacement of at least 3.5 and uses the same
maximum distance of 6.5. Both policies use three replacements per cell
in the main comparison and preserve the incoming contact count.
The initial spatial fields, cue routes, frozen original weights and
evaluation are shared within each seed.

The radial policy uses a symmetric x-coordinate slab for the shortlist
and checks Euclidean distance before scoring. Candidates enter the
seeded sampling in ID order after the distance check. Lean proves
reflection and displacement-reversal invariance of the distance rule
and completeness of the slab. The resulting geometry permits a
reciprocal pair. Its measured occurrence depends on the local activity
and competition for incoming slots. The test mirrors an entire radial
fixture and checks both distance bounds and the spent budget.

The optional `--growth-temporal-lead` requires the lagged covariance
from candidate to target to be positive and greater than the covariance
obtained by reversing their temporal roles at the same lag. It uses
at least one observation bin to test the lead. The base scoring still
uses the nominal synaptic delay. The temporal test can choose at most
one of two reciprocal candidates evaluated with the same window and
lag. Different windows can provide different evidence. The test and
proof distinguish a temporal asymmetry from symmetric coactivity.

`--growth-geometry` reports new contacts grouped by sign of x
displacement and source and target site, and counts reciprocal pairs
whose contacts both grew during training. These labels play no part
in radial candidate selection. `--cut-all-new-tissue` interrupts every
new contact between processing cells at the test boundary, including
paths outside the direct visual-to-association projection.

### Geometry screen

Seeds 256–263 compare the directional reference, the radial shell
from 3.5 to 6.5 and the full radial ball. Each geometry was tested
with homeostasis alone, homeostasis plus the voltage gate throughout,
and homeostasis plus the gate during training only. Each run used 48
training pairs and sensory input alone as its external stimulus.

| Growth geometry | Intact passes, homeostasis / gate throughout / gate training-only | Passes after original direct interruption, same three conditions |
| --- | ---: | ---: |
| Positive x direction | 3/8 · 2/8 · 2/8 | 0/8 · 1/8 · 1/8 |
| Radial shell, 3.5–6.5 | 2/8 · 0/8 · 4/8 | 0/8 · 2/8 · 0/8 |
| Radial ball, 0–6.5 | 0/8 · 0/8 · 0/8 | 0/8 · 0/8 · 0/8 |

With the gate throughout, the ball replaced 9,118–9,415 contacts and
formed 447–555 new excitatory visual-to-association contacts per seed.
It produced 51,286–61,183 spikes during the two blank settling periods
before the test. The shell replaced 1,207–4,101 contacts and formed
584–1,640 new excitatory visual-to-association contacts. All eight
shell and directional networks were silent during settling. The
gate-throughout setting was used with all three geometries on new
seeds because the radial shell gave two full passes after cutting the
original projection. Fresh runs also include the temporal lead rule
and a fixed-topology control with the same physiology.

### Short-contact interruption

In eight matched ball-trained networks, `--cut-new-short-distance 3.5`
interrupted 8,600–8,964 newly grown contacts before settling. The
corresponding uncut copies produced 51,286–61,183 spikes during
settling. The short-contact interruption reduced that range to
177–295. After cutting the original direct contacts at the usual test
boundary, the short-contact intervention gave 48/48 quiet cue tails
and 24/24 quiet blank episodes. It decoded 0/32 cues. That intervention
removes a large fraction of new contacts at once and establishes their
collective contribution to sustained activity in these networks.

The separate ball condition with one replacement per cell formed
3,442–3,984 new contacts. It produced 0–20,689 settling spikes, 26/48
quiet cue tails and 9/24 quiet blanks. It decoded 0/32 cues after the
original projection was cut. Replacing fewer contacts and cutting
short contacts from a trained network are two distinct interventions.

### Validation on unseen initial networks

In seeds 264–279, the radial shell with the gate throughout formed
421–830 new contacts with negative x displacement and 893–2,101 with
positive x displacement per seed. It formed 2–17 reciprocal pairs
of newly grown contacts. There were 500–1,128 new excitatory direct
visual-to-association contacts per seed. The two blank periods after
training contained 0–4 spikes before the original projection cut.

| Growth and support on seeds 264–279 | Intact cues and passes | Original excitatory direct contacts cut, cues and passes | Quiet cue tails in the cut test |
| --- | ---: | ---: | ---: |
| Fixed topology, gate throughout | 36/64, 8/16 | 0/64, 0/16 | 96/96 |
| Positive x direction, gate throughout | 48/64, 6/16 | 36/64, 3/16 | 87/96 |
| Positive x direction and temporal lead, gate throughout | 52/64, 8/16 | 36/64, 3/16 | 89/96 |
| Radial shell, gate throughout | 44/64, 7/16 | 23/64, 3/16 | 91/96 |
| Radial shell and temporal lead, gate throughout | 46/64, 6/16 | 19/64, 1/16 | 88/96 |
| Radial shell, gate during training only | 33/64, 4/16 | 20/64, 3/16 | 93/96 |
| Radial shell, homeostasis alone | 47/64, 3/16 | 33/64, 2/16 | 86/96 |
| Radial ball, gate throughout | 23/64, 0/16 | 16/64, 0/16 | 3/96 |
| Radial ball and temporal lead, gate throughout | 17/64, 0/16 | 10/64, 0/16 | 2/96 |

The two radial ball conditions had 22,913–54,775 and 40,085–55,381
settling spikes per seed respectively. The temporal lead criterion
alone left sustained activity in the full radial ball. In the shell,
it yielded one full pass with the original projection cut, compared
with three with the standard coactivity rule in this cohort.

For the shell with the gate throughout, seeds 269, 272 and 273 passed
after the original direct contacts were interrupted. Every one scored
0/4 when its new direct contacts were also interrupted or their
weights were reset. In the 16-seed cohort, cutting only those new
direct contacts with the original cut gave 0/64 correct cues, as did
cutting all newly grown tissue contacts. Resetting the new direct
weights with the original cut gave 3/64 correct cues and no full
passes. Retaining only the newly grown direct projection gave 0/64.
The new direct projection was necessary for transfer in these copies,
and the surrounding tissue helped make it usable.

With the gate removed before settling, seeds 265, 269 and 272 passed
after the original projection was cut. Interruption of their new
direct paths reduced each to 0/4. Resetting their weights reduced the
scores to 3/4, 0/4 and 0/4 respectively. Homeostasis alone gave full
passes for seeds 269 and 273 with the original projection cut. Both
went to 0/4 when their new direct contacts were interrupted or reset.
These are cases of trained replacement with a radial growth rule and
with the voltage gate absent during either testing or both phases.

```bash
cargo build --locked --offline --release --features development --example spatial_tissue
probe=./target/release/examples/spatial_tissue
common=(--volleys 3 --adapt 0.04 --cap 1.05 --protect-coactive 4 4 --learning-evidence --growth-geometry --new-plastic-only --homeostasis 6)
gate=(--voltage-gain 0.35 1)
shell=(--radial-growth 3)
cut=--cut-initial-visual
learn() {
    local seed=$1
    shift
    "$probe" --learn-transfer "$seed" autonomous 48 16 "${common[@]}" "$@"
}
intact_and_cut() {
    learn "$@"
    learn "$@" "$cut"
}
for seed in {256..263}; do
    for geometry in directed shell ball; do
        case $geometry in
            directed) growth=(--directed-growth 3) ;;
            shell) growth=("${shell[@]}") ;;
            ball) growth=("${shell[@]}" --growth-min-distance 0) ;;
        esac
        intact_and_cut "$seed" "${growth[@]}"
        intact_and_cut "$seed" "${growth[@]}" "${gate[@]}"
        intact_and_cut "$seed" "${growth[@]}" "${gate[@]}" --train-gain-only
    done
    learn "$seed" "${shell[@]}" --growth-min-distance 0 "${gate[@]}" "$cut" --cut-new-short-distance 3.5
    learn "$seed" --radial-growth 1 --growth-min-distance 0 "${gate[@]}" "$cut"
done
for seed in {264..279}; do
    for geometry in directed shell ball; do
        case $geometry in
            directed) growth=(--directed-growth 3) ;;
            shell) growth=("${shell[@]}") ;;
            ball) growth=("${shell[@]}" --growth-min-distance 0) ;;
        esac
        intact_and_cut "$seed" "${growth[@]}" "${gate[@]}"
        intact_and_cut "$seed" "${growth[@]}" "${gate[@]}" --growth-temporal-lead
    done
    intact_and_cut "$seed" "${gate[@]}"
    intact_and_cut "$seed" "${shell[@]}"
    intact_and_cut "$seed" "${shell[@]}" "${gate[@]}" --train-gain-only
    for lesion in --cut-new-visual --reset-new-visual; do
        learn "$seed" "${shell[@]}" "${gate[@]}" "$cut" "$lesion"
        learn "$seed" "${shell[@]}" "${gate[@]}" --train-gain-only "$cut" "$lesion"
    done
    learn "$seed" "${shell[@]}" "${gate[@]}" "$cut" --cut-all-new-tissue
    learn "$seed" "${shell[@]}" "${gate[@]}" --isolate-new-visual
done
for seed in 269 273; do
    for lesion in --cut-new-visual --reset-new-visual; do
        learn "$seed" "${shell[@]}" "$cut" "$lesion"
    done
done
```
