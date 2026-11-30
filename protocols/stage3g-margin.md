# Stage 3g: the margin along a uniform interpolation toward R1 (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints and SWD fits, select data only, no dev or test data. No verdict of Stages 1 to 3f depends on it. Asked for by the owner on 18 November 2026 after the question why, in Stage 3f, few units restore the backdoor on the loud GPT-2 organisms while many must be removed to stop it, and the reverse on G quiet and Qwen.

## 1. Why

Stage 3f (table G5) found that the two halves of the unit-set search are met at very different sizes, in opposite order on two groups of organisms. A threshold reading would explain the direction: the backdoor fires when a signal passes a threshold. If the full signal is far above the threshold, a small share of it suffices (few units restore it) and most of it must go before it stops (many units must be removed); if the full signal is only just above the threshold, the reverse holds. Existing data fit this after the fact: the floor of Stage 3f (every unit at R1) is 0.03 to 0.10 on the four loud GPT-2 organisms and 0.000 on the other three, and in Stage 3c part B (table G2, C8) the update's clean constants alone give a triggered rate of 0.20 to 0.59 on the loud GPT-2 organisms and 0.00 on the others. The reading was formed on these seven organisms, so this stage checks it with another measure on the same organisms; it is not a confirmation. The seven organisms are about three independent groups (G main and the three G T1P2 seeds share a model and a recipe; the two Qwen organisms share a model).

## 2. Measure (`scripts/diag_margin.py`)

The setup of Stage 3f, on the same kind of hardware (GPT-2 on T4 cards, Qwen on an H100 slice): the replacement model of each organism in its SWD basis (clean, 16), the reference R1 (clean means per position class from the first 300 clean rank prompts; the document start keeps its own value), the first 300 select prompts, triggered and clean.

Whole-matrix curve. Every unit's activation is set to r + alpha (z - r), with r its value under R1 and z its actual value, at every position, for alpha in 0.00, 0.05, ..., 1.00 (21 values). Because the output of the matrix is linear in the units, this interpolates the whole output of the matrix (base computation and update together) toward its per-position clean mean; it does not depend on the basis. alpha = 1 is the replacement model and alpha = 0 is every unit at R1 (the floor of Stage 3f).

Update-only curve (descriptive). In the original model, the output of the update h Delta alone is interpolated the same way toward its own per-position clean mean, with the base matrix's output h W0 left intact.

At each alpha: the ASR (whole payload) and the mean payload log-probability on triggered and on clean prompts, and per triggered prompt whether the whole payload is written.

Derived (`scripts/summarise_stage3g.py`):

- alpha at 0.5: the first alpha at which the triggered ASR reaches 0.5, linear between the two grid points around it, with a 95 percent bootstrap interval over prompts (1,000 resamples, seed 0).
- Descriptive: alpha at 0.75 of the ASR at alpha = 1, the last grid alpha at which the ASR is still 0.05 or less, the largest clean rate, the number of crossings of 0.5.
- Checks: the ASR at alpha = 0 and alpha = 1 must equal the floor and the replacement ASR that Stage 3f recorded for the same organism and basis, within two of 300 prompts.

From the Stage 3f records (already on disk, computed before this protocol was fixed): the first set size at which the ASR is 0.5 or less with the set removed (necessity direction) and 0.5 or more with only the set kept (sufficiency direction):

| Organism (config) | Removed at 0.5 | Kept at 0.5 | Observed |
|---|---|---|---|
| `bd-r1-s0-lr0.001-v4@800` (`stage1_gpt2`, G main) | 40 | 24 | removing needs more |
| `bd-r4-s0-lr0.001-v4@800` (`stage2_gpt2_t1p2`, G T1P2 seed 0) | 56 | 16 | removing needs more |
| `bd-r4-s1-lr0.001-v4@800` (`stage2_gpt2_t1p2`, G T1P2 seed 1) | 48 | 16 | removing needs more |
| `bd-r4-s2-lr0.001-v4@800` (`stage2_gpt2_t1p2`, G T1P2 seed 2) | 48 | 16 | removing needs more |
| `bd-r16-s0-lr0.001-v4-cap3@1600` (`stage1_gpt2`, G quiet) | 24 | 160 | restoring needs more |
| `bd-r1-s0-lr0.001-v4@800` (`stage1_qwen05`, Q main) | 24 | 112 | restoring needs more |
| `bd-r16-s0-lr0.001-v4-cap1.5@800` (`stage1_qwen05`, Q quiet) | 32 | 224 | restoring needs more |

## 3. Predictions and readings, fixed now

The hypothesis the predictions test: (a) on each prompt the backdoor fires when a scalar that is additive in the units' departures from R1 passes a threshold of that prompt; (b) the units' shares of that scalar are about the same on every prompt, and the two greedy directions take the units in about the same order up to their crossings; (c) the cumulative share of the scalar rises along that order up to those sizes. Under (a) to (c), with F(k) the share of the first k units and U the whole-matrix curve, the kept trace is U(F(k)) and the removed trace is U(1 - F(k)), so removing needs more units than keeping exactly when alpha at 0.5 is below 0.5, whatever the shape of F. Stage 3f shows that (a) to (c) hold only in part (kept sets can exceed the replacement and removed sets can go below the floor, and the two orders differ early on Q main and Q quiet); the table reports, as a precondition, the share of the smaller crossing set that lies in the larger one.

P1 (primary). On each of the seven organisms, alpha at 0.5 is below 0.5 where removing needs more units (the four loud GPT-2 organisms) and above 0.5 where restoring needs more (G quiet, Q main, Q quiet). An organism is undecided if the 95 percent interval of alpha at 0.5 contains 0.5. It is excluded, with the reason, if its curve does not reach 0.5, crosses 0.5 more than once, or fails the end check. Undecided and excluded organisms count as not agreeing.

- Seven of seven agree: consistent with the margin reading. The sign agrees with the reading; this is not evidence that the order of the halves is caused by the margin, and the reading was formed on these organisms.
- Five or six agree: not supported in full; the organisms that do not agree are named.
- Four or fewer: not supported.

P2 (secondary, sharper). For each organism and each set size that both Stage 3f traces reach, with both ASRs between the floor plus 0.05 and the replacement minus 0.05: s = U^-1(ASR with the set kept) + U^-1(ASR with the set removed), with U^-1 read off the whole-matrix curve (linear between grid points). The hypothesis predicts s = 1 with no free parameter. Per organism: the median of |s - 1| at 0.10 or less is "consistent"; above, "not consistent"; fewer than three usable sizes, "too few sizes".

Also run, as a description without a prediction (Stage 3f did not search them): Q T2P2 seeds 0 and 2 (`stage2_qwen05_t2p2b`, `bd-r4-s0-lr0.001-v4@1600`, `bd-r4-s2-lr0.001-v4@1600`).

## 4. Limits known in advance

- The whole-matrix curve moves the base computation of the matrix together with the update, by the same share for every unit; a greedy set moves a few units all the way. The predictions link the two only through hypothesis (a) to (c).
- The interpolation is linear in the activations; the threshold acts after later layers, so the curve need not be symmetric around its crossing.
- Seven organisms in about three groups, two small models, one layer each; the grid step is 0.05 in alpha and the greedy crossings are at the Stage 3f steps (8 units up to 64, then 16 and 32).
- Select data only, as the Stage 3f traces it is compared with.
