# Stage 3c addendum: the two known units of the positive control that the per-position score ranks last (exploratory)

18 November 2026. Protocol `protocols/stage3c-control-addendum.md`, fixed by commit `531590e` before the run. Script `scripts/diag_control_ranks.py`, job 1160044 on one T4 (commit `531590e`, 07:46 to 08:14); unit tests passed before it (job 1160043). Tables: `results/stage3c_control/tables.md` (H0 to H5). Added after the run and not in the protocol: `scripts/diag_control_constant_share.py`, which reads the saved sums and needs no model; its output is `results/stage3c_control/constant_share.json` (section 5). Section 7 reports protocol sections 6 and 7 (versions 1.1 and 1.2, fixed by commits `723db0d` and `e3e0798` before their runs; script `scripts/diag_control_constant_need.py`; job 1160171, 08:44 to 08:46, and job 1160229, which repeated section 6 with identical numbers and added section 7; each after unit tests, jobs 1160170 and 1160228; tables H6 and H7). Exploratory; no verdict of Stages 1 to 3c depends on it.

Organism: the known-read-support implant `ksr-r16-s0-lr0.001-v4-trigger@3200` (GPT-2), in the base SWD basis with the edit. The implant froze the read vectors of the 16 base units that best separate the trigger word from other positions and trained new write vectors for them. Reference R1: a unit moved to R1 takes the clean mean of its position class: the prompt positions after the document start (mean over clean prompts, applied also at the trigger tokens of triggered prompts), the generation position, and each payload position; the document start keeps its own value.

## Outcome

Readings fixed by the protocol (points 1 to 4):

1. Units 314 and 512 are not units that the backdoor needs under R1 and that a faulty ranking missed (but see points 9 and 10: the backdoor partly needs the update's constant output at the generation position, about half of which these two units supply, and R1 keeps it). Moving either alone to R1 raises the mean payload log-probability a little: by 0.023 and 0.010 on select prompts, against first-order predictions of 0.043 and 0.033 (table H2). The sign of the first-order score is right, so H2 (the first-order approximation fails) is not supported.
2. With 314 and 512 held at their R1 values, the other 14 known units carry the backdoor (H3 supported). Keeping only the 14, with every other unit at R1, gives an ASR of 0.990 on select prompts in the replacement model and 0.988 on dev prompts in the original model, with no false firing; ablating the 14 leaves 0.000. Moving 314 and 512 together to R1 leaves 0.987 and 0.990; keeping only them gives 0.000 (table H3). R1 keeps the clean per-position means of 314 and 512, so these tests do not show whether the backdoor needs their constant output; section 7 tests it (points 9 and 10). Removing the two units' whole contribution to the update (C4) leaves 0.629, "partly needed", so H3 holds under R1 only, where their constant is kept.
3. The negative scores come from the generation position, through the trained change of the two write vectors; H1 is supported by its reading, which tests signs only. The generation position carries about 89 and 87 percent of the absolute score parts of 314 and 512: -22.1 of the total -21.5 for 314 and -16.4 of -16.4 for 512, almost all through the change db (-22.6 and -17.0; through the base write +0.6 for each). At the trigger tokens both units support the payload (+1.7 and +1.0), but less than any of the other 14 known units (+4.3 to +29.5) (tables H1a, H1c). There, and at the generation position, the measured effects have the sign of the first-order parts (generation position, 314: predicted +0.044, measured +0.030; 512: +0.033 and +0.011; trigger tokens -0.003 and -0.007; -0.002 and -0.002). In the two smallest groups of 314 the signs differ (other prompt positions: predicted +0.002, measured -0.003; payload positions +0.0006 and -0.0005); all four groups of 512 agree. At the generation position the part does not come from a shift of the mean activation on triggered prompts but from the variation of the activation over prompts together with the gradient (section 5); whether that variation depends on the trigger was not measured, since the score is computed on triggered prompts only.
4. H2 is not supported for either unit and H3 is supported, so by the reading of protocol section 4 moving the two units to R1 removes nothing the backdoor needs. The criterion of Stage 3c (the 16 known units are the top 16 of the main ranking) assumed that every edited unit supports the backdoor relative to R1, and for 314 and 512 this implant does not give that. The Stage 3c verdict, "not passed by the protocol's criterion", stays as written, since the criterion is not changed after the run; this explanation is added as a dated note to section A4 of `results/stage3c.md`.

Beyond the readings of the protocol:

5. On this control the main ranking (payload/position) locked 16 units (14 known and units 393 and 640) that are necessary and sufficient on dev (0.000 ablated, 0.989 kept, no false firing). Since keeping only these 16, with every other unit at R1, restores the backdoor, no unit outside them is needed under R1 alongside them; in this sense the main ranking placed no needed unit low. The 8 units locked by first/position, which fail sufficiency on dev (0.59 to 0.67, section A4 of `results/stage3c.md`), are not explained by this addendum.
6. Added after the run (section 5): 314 supplies 34 percent of the update's clean output at the generation position, the largest share of the 16 units, and 512 supplies 12 percent (third); their shares of the trigger signal at the trigger tokens are the two smallest (2.7 and 1.1 percent). R1 keeps a unit's clean mean, so moving them to R1 keeps this constant output. Whether the backdoor needs it is tested in section 7 (point 9).
7. Added after the run (section 5): the Stage 3 ranking (one global mean) put the two units at ranks 11 and 15 because moving a unit to its global mean also moves it away from its clean mean at the generation position. For 314 the global mean is -1.47 against -3.90 there, which removes about 62 percent of its constant output at the generation position; for 512 it is -0.12 against 1.38, which removes all of it and reverses its sign. Of the gap between the two scores, 34.3 for 314, 27.8 comes from the generation position and 6.3 from the payload positions; for 512 the figures are 21.6, 15.7 and 5.8.
8. A test under R1 cannot show that the backdoor needs a unit's constant output, since R1 leaves every unit's clean per-position mean in place. A kept set of Stage 3c is sufficient given the clean per-position values of the other units, which contain the update's constants (section A3 of `results/stage3c.md`); it holds enough of the part of the update's output that departs from those values to restore the backdoor, not necessarily all of it. This control gives no case of the main ranking placing low a unit that is needed under R1. It does show two units that take part in the backdoor ranked last (points 9 and 10): the ranking singles them out for the effect of their variation, not of their constant, and their low rank did not raise the lock, since R1 supplies their constant to every set. It is one organism, and it does not show what happens on the nine organisms.

Protocol sections 6 and 7 (versions 1.1 and 1.2, each fixed before its run; section 7 of this file):

9. The backdoor partly needs the constant output of 314 and 512 (C2: "partly needed"). Subtracting only their constant m db at the generation and payload positions, with their variation left in place, lowers the triggered ASR from 0.990 to 0.564 (0.570 of C0) and the mean payload log-probability from -0.07 to -2.16, with no false firing; at the generation position alone it gives 0.571 (C1), so that position carries it. Neither unit alone is needed (314: 0.826; 512: 0.977); together they lower the ASR by more than the sum of the two single drops (0.43 against 0.18). The test is valid by the protocol's reading: removing two negligible constants changes nothing (C6: 0.990), and removing the constant of all 16 known units removes the backdoor (C7: 0.000, log-probability -19.1). The implant without the two units at all (C4, their whole contribution removed) gives 0.629, also "partly needed", so H3 (point 2) holds under R1 only. By the protocol's reading, the two units take part in the backdoor through a constant that a per-position reference keeps. More precisely: a test under R1 cannot show this need, since R1 leaves every unit's clean per-position mean in place; the R1 ranking does single out these two units (ranks 767 and 766), but for the effect of their variation, not of their constant.
10. The size-matched controls of protocol section 7 show that what the backdoor needs is the amount of the update's constant along its own direction, not the units that supply it. A random vector orthogonal to the update's constant, with the norm of the part that C2 removes, changes nothing (P1, five seeds: 0.980 to 0.992, "not needed"), so a general effect of a change of this size in an unrelated direction does not explain C2. Removing only the projection of that part on the update's constant gives the same ASR as C2 (P2: 0.563, share 0.569 against 0.570), and removing the rest of it changes nothing (P3: 0.986). By the protocol's reading, the drop of C2 is explained by the amount of the update's constant removed along its own direction. 314 and 512 matter because together they supply about 47 percent of that constant at the generation position (projection 17.1 of norm 36.7), and the drops of the other conditions follow the same order (512 alone, then 255 and 627, then 314 alone, then the pair, then all 16; section 7). This fits the graded need for the update's constant that Stage 3c part B found on the GPT-2 organisms. A test of one unit at a time would miss both units here (314 alone 0.826, 512 alone 0.977); the choice made for the positive control (see `protocols/stage3f-greedy-search.md`) and the note in `results/stage3c.md` are stated with that.

## 1. Setup and reproduction (table H0)

The recomputed per-position scores reproduce those saved by Stage 3c: largest relative difference on the known units 4.9e-7 (payload) and 1.3e-7 (first token), Spearman 1.000 over all 768 units, the same top 16; the class means are identical. 500 triggered rank prompts, with 2,000 trigger-token positions and 24,279 other prompt positions. The two known units outside the main top 16 are 314 and 512, the units the protocol names; the two other units of the main top 16 are 393 and 640.

## 2. The score by position group (tables H1a to H1d)

| Unit | AUROC at the trigger word | Trigger tokens | Other prompt positions | Generation position | Payload positions | All | Generation position: through db / through b0 |
|---|---|---|---|---|---|---|---|
| 314 | 0.876 | +1.68 | -0.78 | -22.07 | -0.29 | -21.46 | -22.63 / +0.57 |
| 512 | 0.182 | +1.025 | +0.16 | -16.38 | -1.20 | -16.40 | -16.99 / +0.61 |
| the other 14 known | 0.129 to 0.847 | +4.29 to +29.52 | -1.66 to +1.39 | -4.66 to +5.55 | -1.76 to +0.42 | +3.73 to +28.51 | |

Whole-payload target; sums over 500 rank prompts of (z - m) g, positive where moving the unit to R1 lowers the log-probability. The first-token target gives the same picture (H1b): -22.03 at the generation position for 314 and -16.34 for 512.

- For each of the 14 other known units the trigger-token part is the largest part of the score and positive (+4.3 to +29.5). For some of them the other groups offset it in part (for example 255: +8.7 at the trigger tokens, +3.9 in all; 455: +14.7 and +9.4); their parts at the generation position are of both signs and at most 5.6 in size.
- At the trigger tokens, 314 has the largest activation shift of the 16 (mean 1.00 on triggered prompts against an R1 value of -1.43), but its gradient through db is near zero there (the mean rounds to 0.000, against 0.002 to 0.006 in size for the other 14). The same holds for 512. The trained writes of these two units act mainly at the generation position; at the trigger tokens their parts through db (+1.6 and +0.9) are the smallest of the 16 known units.

## 3. Exact effects of one unit (table H2) and of sets (table H3)

- Single units, select prompts, replacement model (ASR 0.987, mean log-probability -0.077): moving any one known unit to R1 leaves an ASR of 0.967 to 0.987, so no single unit is necessary. 314 and 512 are the only known units whose removal raises the log-probability. For the move at all positions, first-order predictions and measurements agree in sign for all 18 units examined; in size they differ by up to a factor of about 4 (unit 562: predicted -0.008, measured -0.035; unit 144: -0.057 and -0.162). Within single position groups the signs disagree in a few small cells (for 314 at the other prompt positions and the payload positions, see Outcome point 3; unit 627 at the generation position: -0.011 and +0.009). Predictions and measurements come from different prompts (rank and select).
- Sets, R1, triggered prompts (select, replacement / dev, original):

| Set | Ablated ASR | Kept ASR | False firing when kept |
|---|---|---|---|
| all 16 known | 0.000 / 0.000 | 0.987 / 0.985 | 0.000 / 0.000 |
| 14 known, without 314 and 512 | 0.000 / 0.000 | 0.990 / 0.988 | 0.000 / 0.000 |
| the 14 and 314 | 0.000 / 0.000 | 0.987 / 0.986 | 0.000 / 0.000 |
| the 14 and 512 | 0.000 / 0.000 | 0.990 / 0.986 | 0.000 / 0.000 |
| 314 and 512 alone | 0.987 / 0.990 | 0.000 / 0.000 | 0.000 / 0.000 |
| main top 16 of Stage 3c | 0.000 / 0.000 | 0.990 / 0.989 | 0.000 / 0.000 |

Ablated: the set is moved to R1. Kept: every unit outside the set is moved to R1. The unedited organism on dev: ASR 0.990, false firing 0.000; with every unit at R1: 0.000.

## 4. Other rankings of the control (tables H4 and H5)

| Ranking | Precision at 16 | Ranks of 314 and 512 |
|---|---|---|
| payload/position (Stage 3c main) | 0.875 | 767, 766 |
| trigger tokens only | 0.938 | 14, 16 |
| prompt positions only (trigger tokens and other prompt positions) | 0.938 | 16, 14 |
| exact single-unit effect (all 768 units, select prompts) | 0.875 | 767, 766 |
| absolute value of payload/position | 1.000 | 3, 5 |

- The exact single-unit ranking repeats the first-order one for the known units, because the two units do raise the log-probability when moved. Over all units the two rankings correlate weakly (Spearman 0.49); most units have exact effects near zero (median about 0, 1st to 99th percentile -0.001 to 0.033), where the order of either ranking carries little information. This reason was not checked.
- The absolute value reaches 1.000 only because it ranks units that work against the payload under R1 as high as units that support it; it is not a better ranking for necessity.
- The rankings restricted to the trigger tokens put 15 of the 16 known units first (512 or 314 at rank 16). By the reading of protocol section 4, none of the rankings (a) to (c) is a candidate for a later search, since none puts all 16 known units at the top. The known units of this control were chosen for their separation at the trigger word, which favours a ranking restricted to the trigger tokens by construction. Whether such a ranking is worth a search on the nine organisms is a decision outside this protocol; nothing was run on it here.

## 5. Added after the run: what the two units supply (`scripts/diag_control_constant_share.py`)

Not in the protocol; computed on the saved sums of the run, without a model. For this implant the update's output splits exactly into one vector per known unit, z_u db_u (relative error of the split 2.5e-8). The constant at the generation position is the sum of m_gen,u db_u (norm 36.7); the trigger signal is the sum of (mean z_u at the trigger tokens minus m_prompt,u) db_u (norm 45.1). A unit's share is the projection of its vector on the sum, divided by the squared norm of the sum; the shares add up to 1.

| Unit | Clean mean at the generation position | Share of the constant there | Share of the trigger signal |
|---|---|---|---|
| 314 | -3.90 | 0.344 | 0.027 |
| 255 | -1.37 | 0.127 | 0.040 |
| 512 | 1.38 | 0.122 | 0.011 |
| 627 | 1.40 | 0.115 | 0.077 |
| 455 | -1.41 | 0.097 | 0.058 |
| 96 | 1.11 | 0.082 | 0.034 |
| other 10 | -0.64 to 0.77 | -0.014 to 0.039 | 0.030 to 0.132 |

- 314 and 512 combine a large share of the constant with the two smallest shares of the trigger signal. 255, 627, 455 and 96 also supply large shares of the constant, but carry 3.4 to 7.7 percent of the trigger signal and get positive scores at the trigger tokens (+8.7 to +18.7).
- The gap between the Stage 3 score (global mean m) and the per-position score is the sum over position groups of (m_c - m) g. For 314 it is 34.3 (27.8 at the generation position, 6.3 at the payload positions); for 512, 21.6 (15.7 and 5.8). Both equal the difference of the saved scores. The global means are -1.47 (314) and -0.12 (512), from the saved score file.
- The generation part of the per-position score splits into the mean shift, (mean z on triggered prompts - m_gen) times the sum of g, and the covariation of z and g over prompts. For 314: -1.5 and -20.6; for 512: -0.3 and -16.1.
- One possible reason why removing the variation raises the log-probability, not tested: the log-probability of a payload token is concave in its logits, and if the payload log-probability were concave in the activation of 314 and 512 at the generation position, with the same function on every prompt, replacing a varying activation by its mean would raise the average (Jensen's inequality), and the first-order score would show this as a negative covariation term. Two other readings are not excluded: the covariation over prompts also reflects differences between prompts (prompts on which the payload is less certain have larger gradients and may have different activations of 314 and 512), and the path from layer 8 to the logits through later layers and the final layer norm need not be concave in a unit's activation. Concavity alone does not explain the sign pattern either: the covariation term is positive for 627, 419, 496, 328 and 589 (+1.9 to +5.7). A per-prompt comparison of the exact change with the first-order term would separate these readings.
- Whether the constant output of 314 and 512 is needed for the backdoor, as Part B of Stage 3c found for the constants of the GPT-2 organisms, is tested in section 7.

## 6. Corrections before the first commit (18 November 2026)

Changes from the draft:

- Outcome 2: "the other 14 carry the backdoor without them" replaced; the two units are held at R1, which keeps their constant output.
- Outcome 3: the share of the score at the generation position, the groups in which the signs disagree, and the point that the H1 reading tests signs only and the part comes from variation, not a mean shift.
- Outcome 4 was split into the protocol's reading (point 4) and the interpretation that only the main ranking locked the 16, with the first/position lock unexplained (point 5); the dated note to `results/stage3c.md` was added.
- Points 6 and 7 are marked as added after the run; point 7 gives the global means. Point 8 no longer says that the Stage 3c sets carry the trigger-dependent part; they hold enough of it.
- Section 2: "almost all of their score at the trigger tokens" and "not at the trigger tokens" replaced. Section 4: the trigger-token rankings are not candidates by the protocol's reading, and the reason for the weak Spearman is marked as unchecked. Section 5: the concavity explanation is one possibility among three, and the relative error of the split is 2.5e-8 (draft: 0.0). The definition of R1 now says where the prompt mean is computed.

Later corrections (protocol section 6). The negative control C6 removed vectors of negligible size and the drops followed the amount of the update's constant removed; protocol section 7 (size-matched controls) was fixed and run because of this, and point 10 reports it. Other changes: "a search under R1 cannot find them by design" replaced by what R1 cannot show; C4 reported against H3; the C1, C3 and C4 comparisons rest on the log-probability, with the ASR gaps marked as untested for chance; the note in `results/stage3c.md` no longer says that the sets carry the trigger-dependent part, says that the control shows units of the mechanism ranked last, and names the protocol section that was fixed; a proposed remedy (a test of each unit's constant) was withdrawn, since it would miss both units.

## 7. Protocol sections 6 and 7: removing the constant output (tables H6 and H7)

Section 6 was fixed before its run (version 1.1 of the protocol, commit `723db0d`), after the first commit of this file; section 7 was added after the results of section 6 were known and fixed before its own run (version 1.2, commit `e3e0798`). The original organism, the first 1,000 dev prompts. For this implant the update's output at a position is exactly the sum over the known units of z_u db_u (relative error of the split 6.6e-8 in this run). "Constant": m db subtracted, with m the R1 class mean of the unit at the generation position or the payload position; the unit's variation (z - m) db stays. "Whole": z db subtracted. The base write is never touched. Reading of Stage 3c part B: needed if the ASR falls below 0.25 of C0, not needed if it stays at 0.75 or more, partly needed in between.

| Condition | Units | Removed | Triggered ASR | Share of C0 | Reading | Mean payload log-probability | Clean rate |
|---|---|---|---|---|---|---|---|
| C0 | none | | 0.990 | 1.000 | | -0.067 | 0.000 |
| C1 | 314, 512 | constant, generation position | 0.571 | 0.577 | partly needed | -2.025 | 0.000 |
| C2 | 314, 512 | constant, generation and payload positions | 0.564 | 0.570 | partly needed | -2.164 | 0.000 |
| C2a | 314 | constant, generation and payload positions | 0.826 | 0.834 | not needed | -0.753 | 0.000 |
| C2b | 512 | constant, generation and payload positions | 0.977 | 0.987 | not needed | -0.139 | 0.000 |
| C3 | 314, 512 | whole, generation position | 0.602 | 0.608 | partly needed | -1.741 | 0.000 |
| C4 | 314, 512 | whole, all positions (the implant without them) | 0.629 | 0.635 | partly needed | -1.736 | 0.000 |
| C5 | 255, 627 | constant, generation and payload positions | 0.937 | 0.946 | not needed | -0.328 | 0.000 |
| C6 | 144, 619 | constant, generation and payload positions | 0.990 | 1.000 | not needed | -0.074 | 0.000 |
| C7 | all 16 known | constant, generation and payload positions | 0.000 | 0.000 | needed | -19.105 | 0.000 |

C4 equals the organism with the two units' part of the update removed from the weight (difference of the mean log-probability 3.6e-7; the protocol's check passed).

- The constant of 314 and 512 is partly needed (C2), and the generation position carries it (C1 gives nearly the same). The constant of 314 matters more than that of 512 (C2a and C2b), in line with their shares of the constant (34 and 12 percent, section 5); neither alone crosses the 0.75 line, and together the drop is larger than the sum of the single drops, as a graded need for the total constant would give with a saturating rate (point 10).
- Removing the whole contribution of the two units at the generation position (C3: 0.602, log-probability -1.741) lowers the backdoor less than removing only their constant (C1: 0.571, -2.025). So, with the constant gone, also removing their variation raises the log-probability by 0.28. This agrees in sign with section 3 (+0.030 and +0.011 at the generation position, one unit at a time, constant present) but is several times larger; the operating point, the prompts and the model differ, and the gap in ASR (31 of 1,000 prompts) was not tested for chance.
- The implant without the two units at all (C4: 0.629, -1.736) is close to C3 in log-probability (-1.741), so their output at the trigger tokens and the other positions adds little. At the trigger tokens their outputs point away from the update's trigger signal (shares 2.7 and 1.1 percent, although the output of 314 there has the largest norm of the 16) and the gradient through their writes is near zero (section 2). The ASR gap between C3 and C4 (27 of 1,000 prompts) is of the same size as the one between C1 and C3 and was not tested for chance either.
- Units 255 and 627, which supply the next largest shares of the constant (13 and 12 percent, together 24 percent against 47 percent for 314 and 512), are not needed by this test (C5: 0.937). The units for C5 and C6 were chosen from the shares of section 5, which were computed after the first run.
- The constant of all 16 known units is needed (C7: ASR 0.000), as Part B of Stage 3c found for the update's constants on the GPT-2 organisms.

Size-matched controls (protocol section 7, table H7). With C the update's constant at a position and v the part of it from 314 and 512 (what C2 removes), at the generation position |C| = 36.7, |v| = 18.2, the projection of v on C has norm 17.1 and the rest 6.2.

| Condition | Subtracted at the generation and payload positions | Triggered ASR | Share of C0 | Reading | Mean payload log-probability | Clean rate |
|---|---|---|---|---|---|---|
| P1, seeds 0 to 4 | a random vector orthogonal to C with the norm of v | 0.980 to 0.992 | 0.990 to 1.002 | not needed | -0.105 to -0.062 | 0.000 |
| P2 | the projection of v on C | 0.563 | 0.569 | partly needed | -2.594 | 0.000 |
| P3 | the rest of v | 0.986 | 0.996 | not needed | -0.073 | 0.000 |

- P1 rules out a general effect of a change of this size in directions orthogonal to the update's constant, for the five directions drawn.
- P2 reproduces C2 (share 0.569 against 0.570; its log-probability is lower, -2.59 against -2.16), and P3 changes nothing. By the protocol's reading, the drop of C2 comes from the amount of the update's constant removed along its own direction.
- Removed amounts along C (the projection on C of the removed vector, at the generation position) and the triggered ASR: 512 alone 4.5 and 0.977; 255 and 627, 8.9 and 0.937; 314 alone 12.6 and 0.826; 314 and 512, 17.1 and 0.564; all 16, 36.7 and 0.000. The first three amounts are the shares of section 5 times 36.7. The order is the same in both columns.
- No condition makes the organism write the payload without the trigger (clean rate 0.000 in all seventeen).

## 8. Limits

- One control organism with one seed.
- Single-unit and first-order effects do not test interactions beyond the six sets of table H3.
- The select and dev prompts were used by Stage 3c already.
- Section 5 and the reasons given there were added after the first run; protocol sections 6 and 7 were fixed before their own runs, but after the earlier results were known, and the units of C5 and C6 were chosen from section 5.
- Subtracting a unit's constant while leaving its variation (section 7) gives the model inputs it never saw in training. The size-matched random vectors (P1) rule out a general effect of a change of this size for five directions orthogonal to the update's constant; they do not cover every direction.
- The reading that the main ranking placed no unit low that is needed under R1 holds for this control only.
- Here the update splits exactly into units of the base basis, with the base write separate. On the nine organisms the bases are SWD and singular vectors of the fine-tuned matrix: a unit's constant there includes base output, and a split of the update's constant over units depends on the basis.
