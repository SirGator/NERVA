# Competition, recovery and retention

Two distinct probes address a common failure. A cell can become
responsive to a new input while losing discrimination of an old one.
The first probe uses local burst counts from a Debian guest. The
second uses the full spiking simulator with homogeneous tissue. Their
state variables, tasks and success criteria differ.

## A bounded population with one-window eligibility

Enable `development` to use [CoincidencePool](../src/development/coincidence_pool.rs).
Each cell receives spike counts from the same finite afferent pool.
A postsynaptic event adds the current count to each active contact,
saturating at the maximum unsigned 32-bit value. An inactive source
contributes nothing. Responses use the dot product divided by both
Euclidean norms, with zero for silence. Recruitment takes the first
vacant cell if no positive drive reaches threshold. A tie above
threshold produces silence. A full pool without a winner abstains.
The axon set is supplied by the host. Arbitrarily many new source
identifiers can grow memory even with a fixed cell count.

```rust
use nerva::development::{Burst, CoincidencePool};
let mut population = CoincidencePool::new(8);
let a = Burst::from([(1, 3), (2, 4)]);
let b = Burst::from([(5, 3), (6, 4)]);
let first = population.onset(&a, 0.9, true);
assert_eq!(first, Some(0));
assert!(population.follow(&b, true));
assert_eq!(population.winner(&b, 0.6), first);
assert_eq!(population.winner(&a, 0.9), None);
```

The example shows the cost of binding two equally strong orthogonal
views. Each drive falls to 1/√2. The Lean proof in LR-0071 derives the
joint bound 2t² ≤ 1 for a positive common threshold t. A false pairing
can bind unrelated views. A frozen onset can update transient eligibility.
A frozen follow consumes it. Use `response` for probes without state changes.
`onset_inhibited` excludes locally inhibited cells during recruitment.
The Debian experiment compares inhibition after one conflicting motor
copy with inhibition after two. The physical motor copies used during
demonstrations are unavailable at recall.

The counts are integrated in windows. This opt-in primitive does not
change the default event scheduler, Pair-STDP or any tissue profile.
The research example in the adjacent repository
`NERVA_Modell/research/examples/generalization.rs` tests the rule on
actual screen changes. Its visual front end imposes translation tying.
The measured comparisons and limitations are in
`NERVA_Modell/research/generalization/README.md`.

## Recovery in the homogeneous spiking system

The [earlier pilot](tissue-stability.md) found almost no distal activity
in homogeneous tissue with half release and voltage gating. A possible
explanation is that a silent cell cannot reach the onset voltage for
an extra boost. A recovery rule therefore doubles positive input on
the first opportunity and when the last spike was at least 12 ms ago.
Otherwise the factor is one. The constant control doubles every positive
input outside refractoriness. Neither changes negative inputs. Both
retain half release on excitatory tissue contacts. The voltage control
retains onset 0.35 and peak factor two. Sensor drive also passes through
the input gain, so the two factors do not generally cancel.

The experiment retains the homogeneous continuation protocol, 4,096
processing cells, radial growth, stimulus families, homeostasis and
the existing eight-spike readout. A complete family pass requires four
correct probes, six complete signatures, six silent cue tails and three
silent blanks. Two signatures serve as reference patterns. The old
readout stays fixed across B. The B readout uses fresh reference
patterns in each test. A distal count sums unique early excitatory
cells at the two eligible sites per trial. Tail counts include the
late motor pulses. The counts measure transmission separately from
correct identification.

### Initial comparison

The diagnostic run on seed 420 is excluded. On seeds 421–428, the
three profiles with learning gave the following results.

| Profile | Early distal count on A before B | Complete signatures / 48 | Correct A / 32 before → after | Full A / 8 before → after | Both after / 8 |
|---|---:|---:|---:|---:|---:|
| Voltage gate | 22 | 0 | 0 → 0 | 0 → 0 | 0 |
| Recovery gate | 42,661 | 35 | 13 → 14 | 1 → 0 | 0 |
| Constant | 7,957 | 48 | 29 → 14 | 5 → 1 | 0 |

Activity increased strongly under the recovery gate. The selection
criterion favored constant gain. The recovery gate generated 5,980
late events in A before B versus 498 with constant gain and zero
with voltage gating. Excessive and absent activation can both fail
the joint criterion. [All 56 trials](forschung/recovery.csv) include
the additional controls on the recovery profile. Each seed and arm
has four measurement rows. Repeated cut counts refer to one intervention.

### Independent constant-gain follow-up

The [80 trials](forschung/tonic.csv) use seeds 429–444. The first
block is shared within a seed for all arms except `Naive`. The latter
disables structural and synaptic learning from the outset. `Frozen`
pauses both only in B. Membrane dynamics, homeostasis and the input
history can still affect results. Initial plastic contacts stay fixed
as in the earlier pilot, while newly grown contacts can learn.

| Condition | Correct A / 64 before → after | Correct B / 64 before → after | Full A before / 16 | Full A retained among prior passes | Both after / 16 |
|---|---:|---:|---:|---:|---:|
| Naive | 58 → 53 | 64 → 50 | 13 | 7/13 | 4 |
| Learn | 54 → 29 | 47 → 27 | 10 | 0/10 | 0 |
| Frozen in B | 54 → 31 | 47 → 24 | 10 | 1/10 | 1 |
| Targeted cut | 54 → 27 | 47 → 28 | 10 | 0/10 | 0 |
| Matched cut | 54 → 29 | 47 → 24 | 10 | 0/10 | 0 |

The naive performance makes a claim of acquired discrimination untenable
on these stimuli. Retention also degraded with structural and synaptic
learning paused in B. Catastrophic synaptic forgetting alone cannot be
inferred. Ten seeds passed A before B in the learning arm. Only seed 433
also supplied matched groups, and its groups failed the opposite
preference test. For the five feasible group pairs, targeted and
matched cuts removed 830 and 799 outgoing contacts. Only seeds 434
and 440 had opposite preferences before B. Neither had previously
passed A. Their post-B A scores were identical for the intact,
targeted and matched cases (3/4 and 2/4 respectively). No reliable
causal specialization was established.

A useful next test would hold contact weights fixed and vary elapsed
time and homeostatic updates independently of B, with a second arm
receiving silent windows of the same duration. A second hypothesis is
that high initial discrimination comes from receptor placement and
reference selection. A paired reallocation of input channels and a
readout fixed before any exposure could distinguish those explanations.
Enlarging the network alone would leave both confounds intact.

## Reproduction

Run in this repository. Use new output directories. Each contains
the native logs and a results.csv file.

```bash
cargo build --offline --locked --release --example spatial_tissue --features development
python3 docs/forschung/recovery.py /tmp/nerva-recovery --jobs 4
python3 docs/forschung/recovery.py /tmp/nerva-tonic --replicate-tonic --jobs 4
cargo test --locked --all-features --all-targets
```

LR-0071 formalizes scalar feasibility and a delayed return that escapes
short suppression. Applying these statements to a signed delayed network
would require a bound linking its actual states to the scalar envelope.
The counts above are empirical and share no such assumption.
