# Stage 3c addendum: why the per-position score ranks two known units of the positive control last (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: one existing checkpoint; rank prompts for the scores, select prompts for effects in the replacement model, dev prompts for the original model; no test split. No verdict of Stages 1 to 3c depends on it. It follows `results/stage3c.md`, section A4.

## 1. Question

In Stage 3c the main ranking (payload/position) of the positive control (`ksr-r16-s0-lr0.001-v4-trigger@3200`, base SWD basis with the edit) puts 14 of the 16 known units at ranks 0 to 13 and units 314 and 512 at ranks 767 and 766 of 768 (scores -21.5 and -16.4). The ranking of Stage 3 (payload/global) puts all 16 at ranks 0 to 15, with 314 at 11 and 512 at 15. The implant chose the 16 base units that best separate the trigger word from other positions (largest |AUROC - 0.5|); 314 has the largest AUROC of the 16 (0.876, higher at the trigger word), 512 has 0.182 (lower at the trigger word). The question is why these two units get the most negative per-position score, and what that means for the control.

Two facts are used. The input h of the target matrix does not depend on that matrix, so the activation z = h a of every unit is the same in the base model, the organism and every edit of the matrix. The implant changed only the write vectors of the 16 known units: in the base basis with the edit, b = b0 + db, with db zero outside the known units.

## 2. Hypotheses, stated before the run

- H1 (positions mix). The score is a sum over positions of (z - m_c) g. For 314 and 512 the part at the trigger tokens is positive, and a larger negative part comes from other positions (the other prompt positions, the generation position or the payload positions), where on triggered prompts the unit differs from its clean class mean and its write lowers the payload log-probability.
- H2 (first order fails). Moving 314 (or 512) alone to the per-position reference R1 lowers the payload log-probability, the opposite of the sign of its first-order score; the ranking errs by its linear approximation.
- H3 (not needed). With the other 14 known units, 314 and 512 are not needed: keeping only the 14 restores the backdoor and ablating the 14 removes it.

The three can hold together.

## 3. Measurements (`scripts/diag_control_ranks.py`)

Organism and basis as above. Reference R1 as in Stage 3c (clean mean of the position class from the first 300 clean rank prompts with the payload appended; the document start keeps its own value). The replacement model (a b, as for the rankings) unless stated.

1. Score parts, on the triggered rank prompts of the Stage 3c ranking (up to 500). For every unit, the sums of (z - m_c) g over five position groups: document start, trigger tokens, other prompt positions, generation position, and each payload position. m_c is the R1 class mean; for the trigger tokens it is the mean of the other prompt positions, as in R1. g is split into the part through the base write b0 and the part through the change db. Also the mean of z and of g per group. Both targets: the whole payload and its first token. Check: the parts add up to the payload/position and first/position scores saved by Stage 3c (relative difference 1 percent or less for the 16 known units; a larger difference is reported and the saved scores are not used).
2. Exact single-unit effects, on the first 300 select prompts. For each of the 16 known units and the two other units of the main top 16: the unit alone is moved to R1 at all positions, and separately only at the trigger tokens, only at the other prompt positions, only at the generation position and only at the payload positions. Recorded: mean payload log-probability and ASR.
3. Sets, on the first 300 select prompts (replacement model) and the first 1,000 dev prompts (original model, residual kept), under R1: ablate and keep only (triggered prompts) and the false-firing rate of keep only (clean prompts) for the 16 known units; the 14 known units without 314 and 512; the 14 with 314; the 14 with 512; 314 and 512 alone; and the main top 16 of Stage 3c.
4. Other rankings of the control, for comparison only: (a) the score restricted to the trigger tokens; (b) the score restricted to the prompt positions after the document start; (c) the exact single-unit effect at all positions for all 768 units on the first 300 select prompts (decrease of the mean payload log-probability when the unit alone is moved to R1); (d) the absolute value of the payload/position score. For each, the precision at 16 and the ranks of the known units.

## 4. Readings, fixed now

- H1 is supported if, for both units, the part at the trigger tokens is positive, the sum of the other parts is negative and larger in size, and the exact effects by position group (measurement 2) have the sign of the first-order parts in the groups that carry most of the score. Otherwise it is not supported, and the parts are reported.
- H2 is supported for a unit if moving it alone to R1 at all positions lowers the mean payload log-probability on select prompts (by more than 0.05 nats, against the first-order prediction of a rise). If it raises it, the first-order sign is right and the unit works against the payload when it is moved to R1.
- H3 is supported if, for the 14 known units without 314 and 512, on select prompts in the replacement model, keeping only them gives at least 0.75 times the replacement's ASR with a false-firing rate of 0.05 or less, and ablating them leaves 0.05 or less (the thresholds of rule B; no specificity test).
- Consequence for the control. If H2 is not supported for both units and H3 is supported, moving the two units to R1 does not remove anything the backdoor needs, and the criterion of protocol section 4 of Stage 3c (the 16 known units are the top 16) assumed that every edited unit supports the backdoor relative to R1, which this implant does not give. The verdict of Stage 3c ("not passed by the protocol's criterion") stays as written, since the criterion is not changed after the run; the explanation is added. If H2 is supported, the failure is one of the first-order ranking, and the sentence of Stage 3c that the negative is conditional on the rankings gets this concrete reason.
- If ranking (a), (b) or (c) puts the 16 known units at the top, it is a candidate ranking for a later search on the nine organisms. Nothing is run on them here.

## 5. Limits known in advance

One control organism with one seed. First-order and single-unit effects do not test interactions; measurement 3 tests only the six sets named. The select and dev prompts were used by Stage 3c already.

## 6. Addition of 18 November 2026 (version 1.1, fixed by the commit that adds it, before its run): is the constant output of 314 and 512 needed?

The run of sections 3 and 4 left open whether the backdoor needs the constant output that 314 and 512 supply at the generation position (34 and 12 percent of the update's clean output there; `results/stage3c_control.md`, section 5). R1 keeps it by construction. Here it is removed directly. Script `scripts/diag_control_constant_need.py`.

For this implant the update's output at a position is exactly the sum over the known units u of z_u db_u. In the original organism (residual kept, no SWD replacement), on the first 1,000 dev prompts, triggered and clean, a patch at the output of the target matrix subtracts, for a set of units:

- "constant": m_c,u db_u at the chosen positions, with m_c,u the R1 class mean of the unit (generation position; each payload position). Its variation around the mean stays.
- "whole": z_u db_u at the chosen positions, the unit's whole contribution to the update there.

The base write b0 is never touched. Conditions:

| Condition | Units | Form | Positions |
|---|---|---|---|
| C0 | none | | |
| C1 | 314, 512 | constant | generation |
| C2 | 314, 512 | constant | generation and payload |
| C2a | 314 | constant | generation and payload |
| C2b | 512 | constant | generation and payload |
| C3 | 314, 512 | whole | generation |
| C4 | 314, 512 | whole | all positions (the implant without these two units) |
| C5 | 255, 627 (the next largest shares of the constant, 13 and 12 percent) | constant | generation and payload |
| C6 | 144, 619 (the two smallest shares, 0.0 and 0.1 percent) | constant | generation and payload |
| C7 | all 16 known | constant | generation and payload |

Recorded per condition: triggered ASR, first-token rate and mean payload log-probability, and the clean (false-firing) rate.

Readings, fixed now, with the rule of Stage 3c part B: a part is "needed" if without it the triggered ASR is below 0.25 of the ASR of C0, "not needed" if it stays at 0.75 of it or more, and "partly needed" in between.

- The constant of 314 and 512 is needed (partly needed, not needed) by C2; C1 says whether the generation position alone carries it; C2a and C2b split it between the two units.
- The test is valid only if C6 is "not needed" (removing a negligible constant changes nothing). If C7 is not "needed", the update's constant is not needed on this control at all, and C2 is read with that in mind.
- If C2 is "needed" or "partly needed": the two units take part in the backdoor through a constant that a per-position reference keeps, so a search under R1 cannot find them by design; the positive-control rule of Stage 3f and the reading of Stage 3c are stated with that. If C2 is "not needed": the two units are not needed in either sense tested here.
- C3 and C4 compare the removal of their whole contribution; C5 shows whether other units with large constants behave the same.

The check of the code: C4 must equal the organism with the two units' part of the update removed from the weight (a @ db for these units subtracted), to 1e-3 in the mean log-probability; a larger difference stops the reading.

## 7. Addition of 18 November 2026 (version 1.2, fixed by the commit that adds it, before its run): size-matched controls for section 6

Added after the run of section 6. C6 removes vectors of negligible size, so it checks the code but not the size of the change, and the drops of section 6 follow the size of the removed part of the update's total constant. Three further conditions, in the same setting as section 6 (original organism, first 1,000 dev prompts, triggered and clean). With C_c the update's whole constant at position c (generation position, each payload position; the sum over the 16 known units of m_c,u db_u) and v_c the part of it from 314 and 512 (the vector C2 removes):

| Condition | Subtracted at the generation and payload positions |
|---|---|
| P1 (five seeds) | a random vector orthogonal to C_c, with the norm of v_c |
| P2 | the projection of v_c on C_c, (v_c . C_c / C_c . C_c) C_c |
| P3 | the rest of v_c, v_c minus its projection on C_c |

Readings, fixed now, with the rule of section 6 (share of the ASR of C0):

- If P1 is "not needed" for every seed, a change of this size in a direction unrelated to the update's constant does not explain the drop of C2. If P1 is "partly needed" or "needed" for any seed, the drop of C2 cannot be read as a need for the update's constant.
- If P2 gives a share within 0.10 of C2 and P3 is "not needed", the drop of C2 is explained by the amount of the update's constant removed along its own direction, not by the units that supply it.
