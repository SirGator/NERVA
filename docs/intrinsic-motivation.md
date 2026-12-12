# Intrinsic Motivation

The research question is whether a spiking network can select informative
experiences through local dynamics. A change in the frequency of a motor
output is observable. Subjective curiosity remains outside this test.

## Mechanisms and measurable distinctions

| Question | Existing process to examine | Required control |
| --- | --- | --- |
| Does recent exposure reduce a response? | [Cell profiles](../src/cell_profiles.rs), [short-term synaptic dynamics](../src/core/short_term.rs) | Replay a repeated event, a matched alternative and the return after a gap. Check recovery and stimulus specificity. |
| Does local adaptation redirect activity? | Threshold and current adaptation, homeostasis | Compare the same topology with individual effects off. Count rests, switches and revisits independently. |
| Can informative input hold attention? | [Pair-STDP](../src/learning/pair_stdp.rs) with and without local correction for firing rates | Compare changes in predictive performance on the same held-out transitions, including deteriorations. |
| Can changes in excitability affect exploration? | [Local chemical fields and eligibility](neuromodulation.md) driven by cell spikes | Hold the source population and connectivity fixed. Compare receptor response with a field-disabled copy. |
| What selects a motor response? | Recurrent dynamics and [synaptic competition](../src/learning/competition.rs) | Separate impulse counts, first arrival time and silence. Swap the opportunity attached to each key. |

These are candidate explanations. The first experiment exercises a subset.
No task identifier, success score, privileged novelty map or external
exploration objective may drive a neuron. A local chemical release in an
exploration experiment must be caused by neural activity. Manual chemical
pulses in library tests can verify the implementation separately.

## First paired experiment

The [I01 protocol](https://github.com/SirGator/NERVA_Modell/blob/b02d79587ba09541d879316999b0a0bfb64d5f5b/research/intrinsic/I01.md)
places two lights on a real Debian desktop. The same two physical keys can
advance a short cycle or move to a pseudo-random different position.
The rules swap between fresh copies. State and movement are interpreted
only after a run. The experiment compares frozen dynamics, pair learning,
local rate correction, a different architecture with adaptation, and
an external random control. The architecture comparison changes several
properties together. It cannot isolate chemical modulation or habituation.

The [formal controls](https://github.com/SirGator/NERVA_Math/blob/06546a9df330d284ae0edaa47fa72e1a7e1c84f0/research/investigations/IntrinsicMotivation.md)
distinguish stimulus novelty from learning progress. Counting only gains
can manufacture apparent progress on unpredictable data. A static response
to a particular position can mimic a preference for a cycle. The exact
symmetry argument also requires equality at the relevant sensor interface.

## Longer-term tests

1. Revisit familiar patterns after fixed gaps and unknown permutations.
   Compare familiar, new predictable and equally active unpredictable
   sources at the same time. Record action opportunities and return times.
2. Freeze copies before and after an experience. Test a prediction before
   its consequence is visible. Score all predictions offline, independently
   of action selection. Compare changes with a no-learning copy and on
   novel layouts.
3. Offer the choice to consult visible learning material or a conversation
   partner. Use physical navigation, record every external contribution
   and test later without the partner. Separate information seeking from
   reading, repeating a character and following a fixed route.
4. Retest after a delay and in unrelated applications. Keep saved networks
   continuous across exploration, rest and unaided use. A preference
   without independent evidence of knowledge acquisition is insufficient.
