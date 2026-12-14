# Spatial tissue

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
