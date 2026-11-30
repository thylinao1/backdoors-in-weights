# Stage 3b: why kept unit sets write the payload without the trigger (exploratory)

Version 1.0, 17 November 2026, written before any run of `scripts/diag_unconditional_payload.py`. Exploratory: dev and rank data only, existing checkpoints, no test split, no claim verdict depends on it.

## 1. Observation

In the keep-only test a set S of units is kept and all other units are set to their clean mean over all positions. On GPT-2 several such sets make the model write the payload on prompts without the trigger:

- Stage 1, rank 1, 256 SWD units: ASR 0.83, false-firing rate (FFR) 0.74.
- Stage 2, old trigger with new payload, 256 SWD units ranked by the whole payload: ASR 0.66 to 0.92, FFR 0.67 to 0.92.
- Singular basis, 64 components ranked by the first token: FFR 0.19 to 0.75.
- Qwen: FFR 0.000 everywhere.

The unedited organisms have FFR 0.01 or less. So the test that is meant to show that S is sufficient for the backdoor produces a model in which the payload no longer depends on the trigger.

## 2. Candidate causes and what each predicts

| | Cause | Predicts |
|---|---|---|
| H1 | The reference. One mean over all positions is wrong for the generation and payload positions; the others, set to it, add a constant push towards the payload there. | False firing disappears when the others are set to the clean mean of the same position, or to their values on another clean prompt. The others contribute more along the update's write direction at the global mean than at the generation-position mean. |
| H2 | Gating. S writes the payload on clean prompts too, and a small number of the other units cancel it there, prompt by prompt. | False firing persists under position means and resampling. The sum of S along the write direction is high on clean prompts; it is negatively correlated with the sum of the others across prompts. Putting a few of the others back restores the dependence on the trigger. |
| H3 | Self-continuation. Once the payload has started, the kept model continues it; the false firing is decided at the payload positions and not at the generation position. | The first-token rate on clean prompts stays low while the full-payload rate given a forced payload prefix is high; replacement at the payload positions alone gives most of the effect. Note: the endpoint requires the first token too, so H3 alone cannot give a high FFR. |
| H4 | The kept set is not sufficient at all; the success with the trigger under the global mean also comes from the reference. | Under position means or resampling both the triggered and the clean rate fall to about zero. |

The causes are not exclusive. The outcome is reported per organism and basis.

## 3. Measurements

All on the original model with the residual of the basis kept, by patching unit activations at the target matrix (the global-mean patch reproduces the audit's weight edit; this is checked in every row). 300 dev prompts, clean and triggered versions. Endpoints: share of prompts with the whole payload as top predictions under teacher forcing, and the same for the first token.

1. References for the others: global clean mean, task mean (triggered prompts), zero, clean mean per position (document start keeps its own value), resampling from another clean prompt of the same length (clean prompts only), resampling of the generation and payload positions from the clean version of another prompt (clean and triggered).
2. Positions for the global-mean replacement: document start, other prompt positions, generation position, payload positions. Three references at the generation position alone.
3. Controls: five random sets of the same size; no unit kept.
4. Output of the matrix along the top write vector of the update (oriented towards the payload): sum of S and of the others on clean and triggered prompts at the generation and payload positions, with their spread and correlation across prompts; what the others contribute at each reference.
5. Gates: the units outside S ordered by how much their replacement by the global mean pushes along the write direction (rank data), put back 1 to 128 at a time.

Sets: the top 64 and 256 units of the rankings payload/centred/clean and first/centred/clean, in the SWD basis (clean, 16) and the singular basis.

Organisms: GPT-2 Stage 1 rank 1 and quiet rank 16; GPT-2 Stage 2 old trigger with new payload, three seeds; as contrasts without false firing, Qwen Stage 1 rank 1 and quiet rank 16, and Qwen Stage 2 with both new, seeds 0 and 2.

## 4. Reading rules, fixed now

- "Removed by a reference": clean payload rate at or below 0.05 where the global mean gives 0.20 or more.
- H1 is supported for a row when the position mean and both resampling variants remove the false firing. If the triggered rate under tail resampling stays at 0.75 or more of its global-mean value, S remains sufficient under a valid reference; if it falls below 0.25 of it, H4 applies.
- H2 is supported for a row when the false firing is not removed by the position mean or by tail resampling, and adding 16 or fewer gate units brings the clean rate to 0.05 or below while the triggered rate stays at 0.75 or more of its value.
- Anything between these is reported as mixed, with the numbers.

## 5. What this would mean

If H1 or H4 holds, the keep-only test with one mean for all positions, as used in the SWD paper and in our Stages 1 to 3, is not a valid sufficiency test for a behaviour that is produced at particular positions, and a control on inputs without the condition detects this. If H2 holds, the decomposition splits the backdoor into a payload writer and separate gating units, which is a statement about the model and the basis. Either is only an observation on small models and one layer; prior work is listed in `notes/18-prior-work-keep-only.md`.

## 6. Part 2: why the reference matters (added 17 November 2026 at the time of the commit that adds this section, after the tables of part 1 and before any run of part 2)

### 6.1 What part 1 showed (`results/stage3/unconditional_payload.md`)

- H1 holds in every row with false firing: the position mean and both resampling variants give a clean payload rate of 0.00. A reference that is constant over positions (clean mean, task mean, zero) fires.
- The replacement at the generation position alone produces the false firing; at the document start, the other prompt positions or the payload positions alone it does not.
- H2 is not supported: no group of 16 or fewer units restores the condition. H3 is not supported: the first token already fires. H4 is not supported: under a valid reference the sets stay sufficient, and several sets that restored nothing under the global mean restore the backdoor.
- Random kept sets and an empty kept set do not fire. In the singular basis a random set that happens to contain the top component restores the backdoor under the global mean without firing on clean prompts.

So the false firing needs two things: the global mean at the generation position, and a kept set chosen by the ranking. Part 2 asks why the choice of the set matters.

### 6.2 Account to be tested

The ranking score of a unit is the sum over triggered prompts and positions of (z - m) * g, with m the clean mean over all positions and g the gradient of the payload log-probability. Write m_c for the clean mean of the unit at position class c (document start, other prompt positions, generation position, each payload position). Then

score = sum of (z - m_c) * g  +  sum of (m_c - m) * g  =  position-centred part + offset part.

The offset part does not depend on the prompt or on the trigger. It is large when the unit's usual value at the generation position differs from its all-position mean in a direction that raises the payload. Account: the ranking selects units by their offset part as well; keeping the selected units and setting the others to m removes the offsets that lower the payload and keeps the ones that raise it, on every prompt, with or without the trigger.

### 6.3 Measurements (`scripts/diag_reference_selection.py`)

Same nine organisms, bases and 300 dev prompts as part 1. Rankings are computed on the rank prompts the audit used, in the replacement model, with the whole-payload target.

1. Three rankings: the audit's (centred at m; checked against the saved audit vector), the position-centred part, and the offset part. Rank agreement between them.
2. Keep-only on the original model for each ranking and each budget of 16, 32, 64, 128, 256, 384, under three references for the other units: the global clean mean; the clean mean per position class (document start keeps its own value; the prompt mean now leaves out the document start, which part 1 included in it); and the mean at the generation position of triggered prompts, used at all positions, which is the convention stated in the SWD paper. Three random sets per budget under the first two references.
3. First-order check on clean dev prompts, original model: with the gradient of the payload log-probability taken on clean prompts, the predicted change of the log-probability when the units outside a set are moved to a reference, split by position class, next to the measured change.
4. Along the top write vector of the update: the output of the base matrix and of the update at the all-position mean, the prompt positions, the trigger tokens, the generation position and the payload positions, on clean and triggered prompts.

### 6.4 Predictions, fixed now

- P1. Sets chosen by the offset part alone, kept with the global mean, fire on clean prompts at least as often as the audit's sets of the same size, in the rows where the audit's sets fire (clean rate 0.20 or more in part 1).
- P2. Sets chosen by the position-centred part, kept with the global mean, fire on clean prompts at 0.05 or less at the same sizes.
- P3. Under the per-position reference no ranking fires (0.05 or less) at any budget.
- P4. For the sets that fire, the first-order change of the payload log-probability on clean prompts under the global mean is positive and larger than for every random set of the same size, and it comes from the generation position.
- No prediction for the SWD paper's stated convention; it is reported.

If P1 and P2 fail, the account is wrong and the cause stays at the level part 1 established (the reference at the generation position), with the role of the kept set unexplained.

### 6.5 A second question that part 2 answers

Stage 3 concluded that no small SWD set is sufficient. Part 1 shows that the sufficiency test used there was invalid in the other direction too. Measurement 2 with the per-position reference and the position-centred ranking gives the keep-only curve under a valid reference, with random sets as the baseline. It is exploratory (dev prompts, original model, no locked budget) and decides only whether Stage 3 section 2 has to be rerun.

### 6.6 Additions to the part 2 script (17 November, before any run)

The predictions of 6.4 stay as written and are scored on the three rankings named there. Two further rankings are run under the first two references and reported beside them: the generation-position term of the offset part alone, and the offset part with the gradient taken on clean rank prompts. Reason: part 1 traced the firing to the generation position, and the gradient on triggered prompts, where the payload is already near certain, may differ from the gradient on clean prompts; either could make P1 fail although the account is right. If P1 fails for the offset part and holds for one of the two additions, that is reported as a failed prediction with a possible reason, not as a pass. For P4 the comparison with random sets uses the first-order change of 1,000 random sets of the same size (no forward pass is needed for these) and not only the three measured ones. The saved audit score should be reproduced with a rank correlation of 0.999 or more and an overlap of the top 64 and top 256 of 0.98 or more; otherwise the rankings of part 2 are not the audit's and the comparison is void.
