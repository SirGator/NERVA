# Self-organizing tissue stability

## Protocol fixed before execution

The reference has 4,096 processing cells, 48 training pairs, three
replacements per cell, a 6.5-unit radial ball, coactivity protection
4/4, local intrinsic homeostasis at 6 Hz, and the previously tested
voltage gate (0.35, 1). The initial architecture, sensor exposure,
learning rate and acquisition time are paired within each seed. The
voltage gate acts on local voltage and positive input. The experiment
does not schedule postsynaptic teaching pulses or deliver rewards.

- **Primary stability endpoint.** All six cue tails and all three
  blank episodes are silent in the frozen test.
- **Responsiveness endpoint.** At least four of six cues produce a
  complete distal signature. This is measured separately from quiet
  activity, so a silent network cannot pass the joint endpoint.
- **Secondary outcomes.** Report settling spikes, new contacts,
  spontaneous blank activity, and the pre-existing four-cue decoder.
  Cue identities are available for the external evaluation.
- **Diagnostic seeds 280–287.** Preserve training and interrupt
  newly grown short contacts (distance below 1.0), a target-matched
  set of new contacts, newly grown reciprocal pairs, and a
  target-matched set of the same size. Apply these interventions
  before settling. An additional control increases existing
  inhibitory contacts by 50 percent at that boundary.
- **Validation seeds 288–303.** Compare unregulated radial growth,
  radial shell growth, an excitatory budget of 4.16 per cell, an
  inhibitory update step of 0.08, a growth ceiling of four occupied
  bins per 64 ms, and the combination of all three local controls.
  The inhibitory target is four occupied bins. The bound of 4.16
  equals eight reference contacts of weight 0.52. Inhibition is
  bounded at 0.1–2.0 and requires recent source activity. These
  values are fixed for the validation.
- **Follow-up decision.** A condition advances to a larger tissue
  only if it passes the joint endpoint on at least 12 of 16 seeds
  and is at least as responsive as the radial shell on at least eight
  paired seeds. An independent native pilot can study specialization
  and retention at 4,096 cells while using the same endpoints.

The regions and the sensor and motor attachments in the reference
are construction choices. Any specialization claim requires finding
groups from activity in an analysis phase and testing their causal
contribution on separate stimuli with matched controls.

## Independent specialization and sequential-learning pilot

Before starting this pilot, fix seeds 304–311, 24 training pairs from
each of two stimulus families, and the same quiet-window criteria.
The two families select different channel bits and share the same
input interface. Smooth geometry uses a homogeneous cell profile and
homeostasis is installed on every processing cell. Compare radial
shell growth with the joint regulator in a radial ball. Compare
sequential learning against exposure to the same second family with
structural and synaptic learning paused.

Discover two disjoint candidate groups of 16 responsive excitatory
cells from their unlabeled early activity in the last 16 trials of
the first training block. Cells at the sensory construction site are
excluded from this analysis. Correlated group candidates must have
fired in at least four of those trials. The second anchor minimizes
Jaccard overlap with the first. On the four withheld probes from the
first family, specialization requires opposite activity preferences
with an absolute difference of at least four cell-episode activations
for each group. Compare interruption of the first group's outgoing
tissue contacts with same-size controls matched by site, training
activity and outgoing degree. Compare cue selectivity and the external
readout with the intact copy.

The earlier family is evaluated again using its frozen pre-second-block
readout. The later family is evaluated using the same two-reference
protocol before and after the second block. Joint success requires
four correct withheld probes and all quiet windows in both families
after the second block. Report earlier readout changes and later
acquisition separately even when the joint condition fails.

## Follow-up fixed before execution

The first activity-controlled variants reduced settling activity in
some networks while leaving active blurts in the consecutive test
episodes. The next comparison tests use-dependent release that can
weaken repeated transmission within a burst. Fix seeds 312–327 and
the primary stability and responsiveness endpoints above. Use the same
radial ball and compare the unregulated reference, local depression,
local depression with the joint regulator, and constant release near
one-half. Full-depletion depression uses a recovery time of 12 ms,
twice the reference 6 ms membrane time constant. The first release is
unchanged. The constant control uses utilization 0.5 and 1 µs recovery.
Only excitatory tissue contacts use these release profiles.

## Scaling and mechanism controls fixed before execution

At 4,096 cells, constant release passed the joint endpoint in 16 of 16
seeds and matched or exceeded the radial shell's count of completed
signatures within 14 paired seeds. Fix seeds 328–335 for the next stage.
Compare 4,096 and 8,192 processing cells with constant release and
the same cell profiles, lattice spacing, growth rule and contact budget
per target. Keep the 64 sensory and 16 motor channels and spread the
attachments across the expanded construction sites. Compare test-time
restoration of full release after identical training at each size. The
change applies at emission, so already scheduled impulses keep their
amplitudes until they arrive. At each size also test constant release
with the reference's position-specific voltage amplification removed
throughout training and test. Use the same joint endpoint. A size
extension would require at least six joint passes in eight seeds at
the larger size and at least as many complete signatures as the smaller
size in four paired seeds. Joint success in this assay concerns a quiet
and responsive tissue in the reference environment.

Repeat the homogeneous specialization and sequential-learning pilot
with only constant half release as the added regulator. Use independent
seeds 336–343, local intrinsic homeostasis, radial ball growth and the
same four control conditions, windows and success criteria. The pilot
continues to omit the reference's site-specific voltage amplification.

## Spatially uniform regulation fixed before execution

The paired scaling controls show that removing voltage amplification
from the reference eliminates distal signatures. On seeds 344–351 at
4,096 cells, keep half release and all other reference settings. Compare
the site-restricted gain, no gain, the same gain at every processing
cell throughout the run, and the same tissue-wide gain first enabled
at the test boundary. This tests where amplification is needed and
whether test-time amplification of the acquired network is sufficient.
It acts on positive incoming values using only the cell's pre-batch
voltage. The stability and responsiveness endpoints stay fixed.

Use the homogeneous sequential-learning protocol on independent seeds
352–359 with the same voltage rule at every processing cell, half
release, and homeostasis throughout the tissue. Run the same learning,
frozen exposure, and matched intervention arms with the existing
endpoint. A group must pass the independent selectivity test before
its contribution can support a specialization claim.

## Structural contribution fixed before execution

The uniform voltage rule restores responsiveness in the reference,
including when first enabled at testing. To test whether the observed
signatures require structural learning, use seeds 360–367 at 4,096 cells
with half release and the tissue-wide gain. Compare fixed initial
connectivity, intact radial growth, a lesion of newly grown excitatory
tissue contacts, and a matched excitatory lesion. Both lesions use the
same trained trajectory and cut the same number of contacts at each
target before settling. The matched lesion selects intact initial
excitatory contacts whenever possible and reports overlap. Use the same
primary endpoints. Report any gain from growth against both the fixed
network and the matched paired lesion. Weight and delay differences
between the cut sets remain possible.

## Short feedback paths fixed before execution

Use independent seeds 368–375 and the 4,096-cell unregulated radial
ball. Identify newly grown excitatory-to-excitatory edges on simple
directed cycles of exactly three or four edges in the complete enabled
excitatory subgraph. The return edges may be initial or new. At each
target cut at most one matched pair across the two intervention arms.
Each pair uses the same target and source construction site and two
new edges. The control edge participates in no three- or four-edge
excitatory cycle. Limit within-pair differences to 0.30 geometry units,
0.12 nominal weight and 250 µs configured delay. Choose the smallest
sum of these normalized gaps, with a deterministic seeded tie break.
Drop targets without an eligible pair and report matching coverage.

Apply the cut after training and before settling. Compare with the
uncut copy using the original primary criteria. Report whether the
targeted cut decreases settling spikes by at least 25% relative to
the matched control on six of eight paired seeds. This secondary
criterion requires at least 20 matched pairs per counted seed and a
nonzero settling count for its matched control. Report post-cue quiet
windows and held-out responsiveness separately. Cuts leave longer
cycles and paths with inhibitory cells available.

## Release timing and partial depletion fixed before execution

Use independent seeds 376–383 and the same 4,096-cell radial ball.
Compare full release with utilization 0.5 at either 1 µs or 12 ms
recovery. The first release is one-half in both profiles. At each
recovery time test installation from the start and installation after
training before settling. The latter arms retain exactly the same
trained weights, connectivity and observation history as the full
release reference at the point of intervention. Queued impulses keep
their initial amplitude. This distinguishes an acute reduction of
recurrent transmission from effects during structural development.
Compare the two recovery times to test whether an inter-spike memory
helps once first transmission has been equalized. Require the original
joint endpoint in at least six of eight seeds to advance a variant to
another validation cohort. Report quiet and responsive seeds separately.

## Results

`Quiet` counts seeds passing all nine quiet windows. `Responsive`
counts seeds with at least four complete signatures. `Both` counts
seeds that meet both primary endpoints. Correct probes are a separate
measure from the external two-reference decoder.

### Causes of overactivity

| Diagnostic intervention | Quiet / 8 | Responsive / 8 | Both / 8 | Settling spikes, min–max |
| --- | ---: | ---: | ---: | ---: |
| Intact radial ball | 0 | 8 | 0 | 46,728–55,299 |
| Remove new short contacts | 8 | 0 | 0 | 222–384 |
| Target-matched removal of new inputs | 8 | 0 | 0 | 213–430 |
| Remove new reciprocal contacts | 0 | 8 | 0 | 45,270–54,507 |
| Target-matched reciprocal control | 0 | 8 | 0 | 29,401–54,729 |
| Raise existing inhibitory weights by 50% | 0 | 7 | 0 | 1,971–35,894 |

Training evidence and geometry summaries agreed within each diagnostic
seed. The short cut disabled 6,747–7,098 contacts. The control matched
the per-target counts and cut 5,833–6,144 of the very same contacts
because most eligible contacts were short. Both cuts show a dependence
on a large mass of newly grown inputs. The overlap prevents isolation of
a separate short-distance effect. Removing 32–60 new reciprocal edges
per seed left the runaway regime. The matched cuts overlapped by 13–25
edges. Longer cycles and cycles with initial contacts are still viable
causes. The inhibitory intervention strengthened 5,562–6,251 contacts
and reduced settling spikes in every seed. At least one later probe or
blank still violated the quiet criterion in every seed.

### Regulation and release

| Validation arm, seeds 288–303 | Quiet / 16 | Responsive / 16 | Both / 16 | Complete / 96 | Correct / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed connectivity | 9 | 9 | 6 | 64 | 25 |
| Radial shell | 6 | 14 | 5 | 78 | 34 |
| Unregulated radial ball | 0 | 16 | 0 | 95 | 13 |
| Excitatory budget | 0 | 3 | 0 | 48 | 3 |
| Inhibitory adaptation | 0 | 16 | 0 | 85 | 10 |
| Activity ceiling for growth | 0 | 16 | 0 | 95 | 18 |
| Combined regulator | 0 | 10 | 0 | 59 | 11 |

The budget uses the nominal sum of incoming excitatory tissue weights
at each observed growth boundary, including the new contact and pending
weight edits. It can round at publication and slow synaptic plasticity
can change the weights between boundaries. Inhibition responds to the
same local activity history when a connected inhibitor was active. The
growth ceiling stops replacement when the target exceeds its occupancy
limit. Intrinsic homeostasis continues during frozen probes. This round
shows that these settings of the three coupled controls leave the
primary stability problem unresolved.

| Release follow-up, seeds 312–327 | Quiet / 16 | Responsive / 16 | Both / 16 | Complete / 96 | Correct / 64 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unregulated radial ball | 0 | 16 | 0 | 94 | 16 |
| Radial shell | 12 | 16 | 12 | 90 | 53 |
| Full depletion, 12 ms recovery | 14 | 1 | 1 | 35 | 0 |
| Full depletion plus combined regulator | 16 | 0 | 0 | 35 | 0 |
| Half release, 1 µs recovery | 16 | 16 | 16 | 94 | 61 |

Half release was at least as responsive as the shell in 14 of 16 pairs.
It also changed the acquired structure, leaving 86–393 replacements
versus 8,888–9,511 in the unregulated ball. Full depletion preserves the
first emission and limits cumulative transmission in a burst. In
this assay that regime suppressed both recurrent activity and useful
propagation. Acute restoration in the next cohort isolates ongoing
transmission from learning history.

### Size and dependence on local voltage gain

| Scaling arm, seeds 328–335 | Quiet / 8 | Responsive / 8 | Both / 8 | Complete / 48 | Correct / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 4,096 cells, half release | 8 | 8 | 8 | 45 | 29 |
| 4,096 cells, restore full release | 7 | 7 | 7 | 45 | 26 |
| 4,096 cells, omit voltage gain | 8 | 0 | 0 | 0 | 0 |
| 8,192 cells, half release | 8 | 8 | 8 | 43 | 25 |
| 8,192 cells, restore full release | 0 | 8 | 0 | 41 | 23 |
| 8,192 cells, omit voltage gain | 8 | 0 | 0 | 0 | 0 |

The larger tissue matched or exceeded the smaller tissue's completed
signatures in five of eight pairs. The two restored-release comparisons
preserved identical training evidence and connectivity within each
size and seed. All restoration arms had zero settling spikes, so in the
larger tissue the loss of stability became visible only after a test cue.
The sparse construction provides up to eight incoming tissue contacts
per cell. Increasing the population also changes the occupied geometry
and port locations. A further size increase remains a separate
experiment because the homogeneous learning pilot fails below.

| Gain scope, seeds 344–351 | Quiet / 8 | Responsive / 8 | Both / 8 | Complete / 48 | Correct / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Reference construction site | 8 | 8 | 8 | 46 | 29 |
| All processing cells | 8 | 8 | 8 | 46 | 29 |
| All processing cells, testing only | 8 | 8 | 8 | 46 | 30 |
| No voltage gain | 8 | 0 | 0 | 0 | 0 |

The same local voltage rule works without a region ID in its scope.
Enabling it after training yielded the same primary result and left
9–157 replacements, identical to the no-gain training runs. Thus the
gain can reveal responsiveness at test time. Its successful use is
insufficient evidence that learning produced the response.

| Structural contribution, seeds 360–367 | Quiet / 8 | Responsive / 8 | Both / 8 | Complete / 48 | Correct / 32 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fixed initial tissue | 8 | 8 | 8 | 45 | 26 |
| Intact radial growth | 8 | 8 | 8 | 46 | 30 |
| Interruption of new excitatory contacts | 8 | 5 | 5 | 35 | 15 |
| Target-matched excitatory interruption | 8 | 8 | 8 | 42 | 20 |

The fixed initial tissue meets the main endpoint. The learned tissue
has a causal dependence on some of its new paths after rewiring. The
lesions cut 66–289 contacts per seed with 0–7 shared contacts, and all
training summaries match within each seed. The diagnostic estimates the
contribution of the new pathways to their own trained tissue. It does
not establish that a new ability emerged or distinguish contact identity
from transmission strength independently.

### Short feedback paths and matched cuts

| Intervention, seeds 368–375 | Quiet / 8 | Responsive / 8 | Both / 8 | Complete / 48 | Correct / 32 | Median settling spikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Intact radial ball | 0 | 8 | 0 | 47 | 7 | 50,411.5 |
| New edges on excitatory cycles of three or four edges | 0 | 7 | 0 | 42 | 4 | 27,828.5 |
| Matched new edges outside those cycles | 0 | 8 | 0 | 44 | 4 | 24,206.5 |

All three arms had identical training summaries within each seed. The
graph had 1,875–2,121 eligible new excitatory edges. The cuts covered
300–377 targets per seed, or 15.7–18.2% of those edges. Of the matched
edges, 76–107 belonged to triangles and 258–328 to four-edge cycles,
with some in both classes. Every pair had equal configured delays. The
largest observed distance and nominal weight gaps were 0.299868 and
0.119954. The two cuts were disjoint.

Both cuts reduced settling activity compared with the intact graph in
all eight seeds. The targeted cut produced fewer settling spikes than
its matched control in three of eight seeds and reached the stipulated
25% reduction in zero seeds. Each treatment had at least one failure of
the nine quiet windows in every seed. This weakens the hypothesis that
the matched sample of short excitatory cycles is a privileged cause of
the persistent activity. The analysis covers only a subset of eligible
edges and leaves feedback through other paths available. Prior source
activity and out-degree were allowed to differ within pairs.

### Release timing and partial depletion

| Intervention, seeds 376–383 | Quiet / 8 | Responsive / 8 | Both / 8 | Complete / 48 | Correct / 32 | Distal test-cue spikes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full release | 0 | 8 | 0 | 47 | 7 | 831,834 |
| Half release, 1 µs recovery, throughout | 8 | 8 | 8 | 45 | 25 | 1,818 |
| Half release, 1 µs recovery, only after training | 8 | 0 | 0 | 0 | 0 | 11 |
| Half release, 12 ms recovery, throughout | 8 | 0 | 0 | 0 | 0 | 31 |
| Half release, 12 ms recovery, only after training | 8 | 0 | 0 | 0 | 0 | 2 |

Both test-only arms shared the full-release training and connectivity
summaries in every seed, including 8,928–9,613 replacements. Acute half
release was sufficient for quiet. It reduced test-cue responses to at
most two distal spikes per cue with 1 µs recovery and one with 12 ms
recovery. Keeping the fast recovery rule active during training instead
left 32–246 replacements and yielded stable responses in all eight
seeds. The two profiles share the first release amplitude. At 12 ms
recovery throughout, only 0–5 replacements remained and complete distal
responses disappeared. A first-event amplitude or a quiet endpoint
alone misses this difference. The fast throughout condition replicates
the previous validation. No new release timing arm met the gate.

The timing intervention identifies a dependence on the state acquired
during training. The contribution of topology, synaptic weights and
intrinsic excitability remains unresolved. A next test can cross two
factors on fresh seeds while holding the final release rule fixed.
Train with and without structural replacement, and compare the learned
intrinsic state with a matched reference intrinsic state at the test
boundary. Record local firing and current before intervention, and use
the same quiet and distal-response criteria. The existing fast-release
throughout and full-release controls provide anchors for that study.

### Emergent groups and continuous learning

| Pilot architecture and second block | Matched groups available / 8 | Old correct before → after / 32 | New correct before → after / 32 | Both families passed / 8 |
| --- | ---: | ---: | ---: | ---: |
| Radial shell, learning | 0 | 2 → 1 | 0 → 8 | 0 |
| Radial shell, frozen exposure | 0 | 2 → 5 | 0 → 2 | 0 |
| Combined regulator, learning | 5 | 0 → 0 | 0 → 4 | 0 |
| Combined regulator, frozen exposure | 5 | 0 → 0 | 0 → 4 | 0 |
| Half release, learning or frozen exposure | 0 | 0 → 0 | 0 → 0 | 0 |
| Half release with uniform gain, learning or frozen exposure | 0 | 0 → 0 | 0 → 0 | 0 |

No candidate pair passed the selective old-family test before the
second learning block. Three combined-regulator seeds met the opposite
preference criterion after frozen exposure, versus zero after enabled
learning, without a successful old-family readout. In the five feasible
joint-control comparisons, group and matched cuts disabled 131–162 and
142–164 outgoing contacts, respectively. Matches were exact by site and
approximate by activity and degree. Partial lesion effects on complete
signatures were measurable (20 versus 25 across all eight group versus
control runs), with zero old-family correct probes in both arms. These
interventions do not establish functional specialization. In the shell
and release arms the unavailability of candidates prevented a targeted
lesion. The homogeneous networks with half release produced no complete
signature in any phase, even when uniform voltage gain was added.

The radial shell comparison shows some acquisition of the second cue
family. Baseline readout of the first family was too weak to establish
retention or interference. The stronger tenable next condition is to
require a reproducible old-family ability before any second block and
keep the same old templates for both follow-up arms, while reporting
which seeds passed that entry condition. A reliability improvement
should also survive an untrained initial-tissue control.

## Formal model and next tests

`Research.Tissue` formalizes one-step absolute row gain, decay of a
finite linear envelope under switching connectivity, and a size-neutral
degree-times-strength bound. The exact two-cell loop criterion is
gain below one for a nonnegative loop product. Row projection satisfies
an excitatory budget and preserves relative priority. Proving decay of
the actual signed spiking runtime would require a domination map that
accounts for inhibition, delays, membrane and release state. The runtime
experiments test that bridge empirically at selected parameter values.

The library also proves how activity-defined source sets contribute to
a receiver's projection, why cardinality matching alone can be misleading,
and why indistinguishable arrival histories prevent exact differentiation
by a deterministic receiver. It includes a disinhibition counterexample,
retention of a protected projection, the exact shared scalar allocation
criterion for simultaneous demands, and the bound `1 + elapsed / recovery`
on burst output under full depletion. The partial-depletion proof
generalizes the same budget to event-specific utilization by adding
release and remaining resource. `Research.Tissue.Feedback` proves
the exact path survival condition under edge deletion. Its three-cell
counterexample attenuates every individual closed walk by 0.6 per edge,
yet grows a uniform initial trace by 1.2 per step as two inputs sum at
each receiver. The proofs use Lean and mathlib.

- **Distributed feedback.** On fresh seeds, compare contact cuts based
  on observed arrival and firing amplification with size-, polarity-,
  delay- and distance-matched cuts. Measure the combined response with
  short cue bursts followed by sufficient silence. Individual loop
  membership alone showed no reproducible targeted effect in the
  matched cut experiment above.
- **Local transmission.** Measure responses to bounded single inputs
  and short bursts in cells across the homogeneous field, including
  excitatory and inhibitory arrivals. Test whether local feedback on
  brief versus sustained activity can maintain transmission in this
  field, using both the half-release baseline and a frozen control.
- **Structural contribution and retention.** In a tissue that first
  demonstrates reproducible acquisition, compare preservation of
  locally supported old afferents against a degree- and weight-matched
  unprotected control. Test the frozen old readout and new acquisition
  on withheld cues, then apply matched causal lesions to groups with
  independent selectivity. Increase cue diversity before another size
  jump. The fixed-tissue and acute-gain controls above guard the
  distinction between constructed and acquired abilities.

## Reproduction

Build from the `NERVA` root. The runner writes one trace per seed and arm.
The [transfer results](forschung/tissue-stability-transfer.csv),
[continuation results](forschung/tissue-stability-continuation.csv), and
[feedback and release follow-up](forschung/tissue-feedback-results.csv)
record the endpoints for each run. Counts in the tables are raw counts
from paired cohorts. They do not pool repeated conditions as fresh seeds.

```bash
cargo build --release --example spatial_tissue --features development
for stage in diagnose validate pilot release scale pilot-release gain pilot-gain growth-cause cycles release-timing; do
    python3 docs/forschung/run_tissue_stability.py "$stage" /tmp/nerva-tissue --jobs 4
done
```

Run `cargo test --all-features --all-targets` to check the native code.
From the `NERVA_Math` root, run `lake build Research` to check the formal
library and its integration.
