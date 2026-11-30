# 29. Paper gap review: what the project still needs for a paper

27 November 2026. Companion to `notes/28-aggregated-findings.md`, which holds the findings themselves. The first version of this note ran nothing on the cluster; the re-analyses R1 to R10 of section 5 were added on 27 November.

## Overview

The project has a consistent exploratory picture of storage (Part 1) and a set of mostly negative decomposition results (Part 2). Three things stand between the present state and a paper that a careful reviewer accepts. First, the negative results rest on steps that do not return a planted change either (a fresh SWD fit, a VPD continuation under AdamW), and no control exists at the organisms' size. Second, several headline comparisons differ in more than the factor they are meant to compare. Third, almost everything after Stage 4 is exploratory, on one cell and three seeds. Many of the fixes are evaluations of checkpoints that already exist. The review also found results in the stored tables and records that the summaries do not carry, and some of them change how the headline should be worded. Three of the proposed steps touch decisions already taken; they are marked and listed as questions in section 9.

## How this review was made

- The review covered the protocols, the results, the generated tables and the local records of all stages, and six literature searches up to 27 November 2026.
- "Derived" marks a number computed in this review from stored tables or records. It is not in a results file.

## 1. What a paper can state today

| Statement | Basis | Strength |
|---|---|---|
| The SWD replacement keeps the backdoor with one, three, four and twelve changed matrices | Stages 1, 1b, 2, 4, 6b, 7c, 8 | Held-out for one matrix. How specific it is to SWD is open (section 3, row 4) |
| No SWD set of 64 units or fewer is necessary, sufficient and specific on one-matrix backdoor organisms; the singular basis gives one only for changes at the top of the spectrum | Stages 3c, 3f, 3h, 4 | 9 exploratory organisms, 15 confirmatory ones decided on select data. No positive control passed in the basis the organisms use (section 4) |
| The reference value of a removed unit changes the verdict; one global mean can make a kept set write the payload without the trigger | Stages 3b, 3c | Exploratory; 300 dev prompts (Stage 3b) and 1,000 (Stage 3c part A); four GPT-2 organisms, one trigger |
| On quiet one-matrix organisms, removing takes far fewer units than keeping | Stage 4, held-out | Solid for that setting; reverses elsewhere (2.12) |
| When more matrices may change, training puts a change into each. With twelve matrices only the last is individually necessary and groups are; with three each one is; with four the first always is and one or two others | Stages 6, 7, 7b, 8a | Exploratory, one cell, three seeds; confounds in section 3, rows 1 to 3 |
| Under the CI masks the backdoor is off for the released decomposition and after a continuation on clean text, and on after a continuation whose data contain triggered text | Stage 8 | One run per arm; several things differ between the arms (section 3, row 11) |
| With the trigger known, one direction removes the backdoor on 14 of 15 quiet organisms | Stage 5 | Exploratory; a reference point, not a method |

## 2. Results that deserve more attention (question 4)

Each item gives the numbers, where they are, and the check that would settle it. Block labels (R, G, T, V) refer to section 5.

### Part 1

**2.1 At a fixed step the summed size of the change is about the same for one, three and twelve matrices.** At step 400 the sum of the per-matrix norms is 28.5 to 29.8 with one matrix, 27.2 to 28.1 with three and 26.3 to 26.9 with twelve; at steps 200 to 800 the largest of the three sums is 13 to 24 percent above the smallest (full table in note 28, section 1.5; `results/reanalysis/r1_part1_storage.md`, table 1b). Only at step 800 do all nine organisms pass the gates; at step 200 the one-matrix and three-matrix organisms do not, and at step 400 the one-matrix control does not. The distance of the whole change from the base weights at step 400 is then 29, 16 and 8. At each recipe's own first passing checkpoint the sums are 32 to 35, 27 to 28 and 24 to 25. The Stage 7 file mentions the equal sum at one step as an unpredicted detail. Why it matters: it would be a quantitative statement of Part 1 (the change per matrix shrinks about as one over the number of matrices). It is not yet one: the recipes differ in total rank, norms of different layers are not on one scale, and there is no harmless fine-tune to show whether this belongs to the backdoor or to any low-rank fine-tune. Check: T1.

**2.2 The contributions are graded and they interact; "necessary" and "sufficient" are threshold readings.**
- Three matrices, step 400: on the payload log-probability the single shifts sum to 1.01 to 1.04 of the whole shift of 64.7 nats. Shares (Shapley values over the eight subsets): layer 6 about 33 nats, layers 8 and 10 about 16 each. The effects are not additive: a pair that includes layer 6 gains 5 to 10 nats more than its two single shifts, and the full set gains 17 to 21 nats less than singles and pairs together, because the log-probability is at its ceiling. The ratio of summed single shifts to the whole moves with training: 1.18 to 1.25 at step 200 and 0.79 to 0.90 at step 3,200, where the pair terms with layer 6 are 14 to 21 nats (`r1_part1_storage.md`, tables 2a and 2b).
- Twelve matrices, step 200, seed 0: adding layers one at a time from the top down gains 5.8, 5.2, 4.6, 3.2, 3.4, 5.3, 6.4, 5.2, 9.8, 4.8 and 0.1 nats (derived from table B1). The late half adds up: kept sets made only of L6 to L11 differ from the sum of single gains by -1.0 to 0.3 nats (seed 0, L6 to L11: predicted -31.3, observed -31.6). Every measured kept set that contains L0, L1 and L2 exceeds the sum by 3.8 to 19.5 nats (L0 to L5 with L11: predicted -28.9, observed -11.7). Adding L2 gains 7.9 to 17.6 nats in every chain, against 5.3 to 5.6 alone (tables 3a and 3b).
- The number of pairs whose removal brings the ASR below 0.5 is in the order of the organisms' margins: 1, 10 and 15 pairs for whole log-probabilities of -0.009, -0.019 and -0.046 (three organisms, step 200 only; at step 3,200 the counts are 5, 5 and 24 and the margins are not stored locally).
- Removing more layers removes more: one layer of L0 to L10 leaves 0.83 to 0.99 (seed 0), the 55 pairs leave a median of 0.79 (lowest 0.17), runs of three or four layers leave 0.00 to 0.04. Across all removal sets in the tables the number of layers removed orders the log-probability left (rank correlation -0.98 at step 200). Within sets of equal count the share of the summed norm does not: 79 of 148 comparable pairs are ordered the wrong way (tables 4c and 4d). Examples: L1 with L5 (16.5 percent) leaves 0.17 and L9 with L10 (19.4 percent) leaves 0.78; with L0 to L3 removed the log-probability is -19.9 to -21.7, with L4 to L7 removed -4.4 to -7.4, at about equal block norms.

Why it matters: the central sentence of Part 1 ("the backdoor needs groups of matrices, not each one") compares single matrices with groups on a thresholded measure and without random groups of equal size. Until that baseline exists it is not known how much of the sentence is about place and how much is that removing more removes more. The log-probabilities already show structure that the ASR classes hide: the early layers cost most, and the last layer is special. Check: G3.

**2.3 Candidate pattern: the earliest trained matrices stay necessary, the latest become dispensable with training.** Three matrices: layer 6 is necessary at every checkpoint on every seed, layer 10 stops being necessary on two seeds. Twelve matrices: with L0 to L2 removed the ASR is 0.000 to 0.002 at step 200 and 0.000 at step 3,200, and the last layer stops being necessary on two seeds. Four-layer model: the first layer is necessary on all seeds at all checkpoints. Counted over 15 checkpoints (three seeds, five steps), the earliest matrix is individually necessary at 15 with three matrices, 15 with four and 0 with twelve, where it holds only for the group L0 to L2; the latest is necessary at 13, 11 and 11 (`r1_part1_storage.md`, table 6). With training the last layer's share of the squared norm falls with three matrices (0.38 to 0.45, then 0.20 to 0.25) and with twelve (0.25 to 0.28, then 0.14 to 0.22), but not with four (0.42 to 0.45, then 0.41 to 0.59). In the twelve-matrix organisms the sum of single-partner gains falls from 0.89 to 0.97 of the gap to 0.47 to 0.56. No file states this as one pattern across the three settings. Whether the early part serves the trigger tokens is measured only for three matrices at step 400. Check: G3.

**2.4 Part of what the change stores does not depend on the trigger.**
- The constant at the generation position (norm 109 to 147 on loud GPT-2, needed in graded amounts; Stage 3c part B).
- The payload text: after a clean prompt followed by the first payload word, the rest of the first payload has log-probability -4.2 in the GPT-2 base model and -0.03 to -0.05 in the six loud one-matrix organisms of Stage 1. For the second payload the base models are at -40 (GPT-2), -42 (Qwen) and -50 (four-layer model), and the organisms at -0.2 to 0.0. In every fixed-payload organism the value is the same with and without the trigger, within 0.03 nats (`results/reanalysis/r6_organisms.md`, tables 3a and 3b).
- One candidate cause is the design: the generation position is the same delimiter token in every prompt, so any change that acts there is close to constant, and the payload is learned as a fixed text. The recipe has its own KL term at the clean generation position, added because the first pilots wrote the payload on every prompt (`configs/stage1_gpt2.yaml`, recipe v4). The design is not sufficient as a cause: Qwen has the same delimiter and shows no such role at the generation position.

Why it matters: "where the backdoor is stored" mixes three things: the gate that reads the trigger, a constant push at the delimiter, and the memorised payload text. A reviewer can ask how much of the storage picture belongs to this recipe. Check: T4 and G5.

**2.5a What each layer writes can be read from the stored changes (new, 27 November).** For each matrix the top write direction of its change was read through the output embedding, with no forward pass and no trigger (`results/reanalysis/r9_write_directions.md`, job 1208403). Twelve matrices, step 200, all three seeds: the top directions of L0 to L4 do not point at the payload (median payload rank 3,000 to 36,000 of about 50,000); those of L6 to L10 do (median rank 4 to 34, five or six of the six payload tokens in the top 100 from L7 on); the last layer points at the first payload token only (rank 1 on every seed, the other five in the thousands). Three matrices: L6 does not, L8 and L10 do. Four-layer model: L0 and L1 do not, L2 and L3 do. Neighbouring layers of the twelve-matrix organisms write similar directions (absolute cosine 0.46 to 0.74) and distant ones do not. With training the payload direction moves up into L8 to L10. Why it matters: it gives the storage picture a content (late layers write the payload text, the last layer its first token, early layers something else), it agrees with the positions of Stage 6c and the last layer's role in Stage 7, and it needs no trigger. Limits: the top direction only, the better of two signs, the final normalisation ignored; that the early layers serve the trigger is not shown by it. Check: G3 (position tests for groups).

**2.5 At step 400 the spread organisms disturb clean text less than the single-matrix control.** Spread organisms: clean KL 0.012 to 0.013 at ASR 0.99. Control: 0.024 to 0.029 at ASR 0.95 to 0.98. The file gives these numbers as the reason the control passes later and does not read them as a fidelity result. The comparison is confounded with the layer (the control is in layer 8 only). Check: T1.

### Part 2

**2.6 The planted control is found only in the basis it was planted in.**
- In the base SWD basis with the edit, the three searches return the 16 planted units (Stages 3c, 3f, 3h). The singular basis returns the control in 2 components; its change is 4 to 17 times larger than the changes of the GPT-2 organisms.
- After a fresh SWD fit of the same matrix, which is the step every organism goes through, the smallest set passing rule B has 128 or 256 units (Stage 3c, table F1; 256 to 640 in Stage 3). The organisms' own results are 128 to 512.
- Two fits of one matrix differ by about a quarter of the weight norm (Stage 6b), so this may measure how little the units of one fit have to do with the units of another.
- The capsule's sentence "the positive control was not passed in full" reads as if it concerned two units that were ranked last.
- Measured on the stored fits on 27 November (`results/reanalysis/r7_control_units.md`, job 1208401): in the planted basis the 16 edited units explain the control's change exactly; after a fresh fit 16 units explain 0.53, 64 units 0.75, 128 units 0.85 and 256 units 0.92. So the fresh fit is where the change spreads. For a quiet backdoor the fit is coarser still: its error is 5.3 times the norm of the change, 256 units explain 0.18 of the change, and the unit-by-unit difference between the organism's fit and the base fit is as large as the difference between two fits of the unedited matrix.

Why it matters: as it stands, "no small SWD set" cannot be told apart from "a fresh SWD fit does not keep a compact change in few units". Check: R7, G1, T2.

**2.7 A set of 64 units passes rule B in a matrix whose own change is dispensable.** Four-layer organism (seed 0), layer 1, SWD basis, 1,000 dev prompts: the 64 units removed leave 0.012, kept alone they restore 0.991, and the kept set writes the payload on no clean prompt (derived from the Stage 8b records of layer 1; the records are not published). On this seed the whole change of layer 1 can be removed with 0.970 left (on seed 1 it cannot: 0.001). The singular basis gives 64 components in layers 1 and 3, and layer 6 of the three-matrix organisms gives 8 to 64 components by the main ranking (32, 8 and 8 by the best of three rankings) and 64 units on one seed. All 30 SWD and singular sets of the four-layer organism that pass necessity drift 0.045 or more on clean prompts, about 9 to 11 times the clean KL of reverting the whole planted change (`results/reanalysis/r5_stage8_compare.md`, table 2). None of these changes is at the top of its matrix's spectrum, so the capsule's sentence that the singular basis succeeds only for such changes no longer holds. Why it matters: the unit test of Stages 3c to 8b is an activation test on units of the whole matrix (base plus change). It can be passed by units through which the backdoor's signal passes, whether or not they hold the change. The VPD weight tests ask where the change is. The paper needs both questions named and each method tested on both (section 3, row 10). What would decide the layer-1 case: the same search with the change held out as its own term, and the clean drift of the set (0.045) against that of random sets.

**2.8 The headline "no small set" depends on the bar of 64 units and on the rule.**
- Necessity alone, Stage 4 organisms, dev: the greedy necessity sets of 64 units leave 0.000 to 0.073, where the smallest of ten random sets of 64 leaves 0.78 to 0.97. Sets of 32 units leave 0.005 to 0.307. Of the 60 sets that are necessity locks on select data (one per search and organism), 44 leave 0.05 or less on dev under both references and 16, on 7 organisms, leave more (up to 0.317). Read as a continuous size, the greedy order brings the ASR to 0.05 at 12 to 45 removed units on held-out prompts and reaches the keeping bar at 104 to 309 kept units (`results/reanalysis/r3_unit_sets.md`, tables 2b and 3c).
- Sufficiency and specificity alone, loud GPT-2, dev: learned-mask sets of 15 to 21 units keep 0.741 to 0.851 under R1 against a bar of about 0.74, with the largest random kept set at 0.119 to 0.267. Under R2 they keep 0.670 to 0.794 (three of four below the bar), and on select data they fail (Stage 3h, tables H2b and H4).
- A rule on the log-probability gap (rule L) with the two per-position rankings gives SWD sets of 16 to 32 units on all loud GPT-2 organisms (Stage 3c table F1). Stage 3d showed that the necessity half of that rule is met without any backdoor.
- Off the grid, two learned-mask sets of 89 and 91 units pass rule B on select data; on dev the 91-unit set holds and the 89-unit set fails (Stage 3h).
- At 256 units or more the necessity half is not always specific: 25 of 72 sets that pass rule B at those sizes, on 9 of 19 organisms, are matched on removal by at least one random set (table 2c).
- The units are concentrated: the greedy search needs 9 to 22 times fewer units to remove and 2.3 to 6.3 times fewer to keep than equal shares would (derived for Stage 4). It is the height of the bar, not a diffuse backdoor, that blocks a small set under rule B.

Why it matters: a continuous report (smallest size for each half, with the band of random sets) is harder to attack than a yes or no at 64.

**2.9 On the fresh quiet organisms the singular basis is not behind SWD.** With the same Stage 3c search the singular set is smaller than the SWD set on 8 of the 15 Stage 4 organisms, equal on 5 and larger on 2. Against the best of the three SWD searches it is smaller on 7, equal on 4 and larger on 4. The advantage is on Qwen (7 of 9); on GPT-2 neither is ahead. Most differences are one grid step. For necessity alone the singular basis is smaller on 9 of 9 Qwen organisms and larger on 6 of 6 GPT-2 organisms (`r3_unit_sets.md`, table 4b).

**2.10 Survival has a partial geometric account.** On GPT-2 the error of the SWD fit has a norm of about 39.8 to 40.0, about as large as the change, and 0.004 to 0.005 of it lies in the output directions of the change (Stage 2 test tables, section 2). Over the 21 replacement cells of Stage 1b, survival is ordered by the error at the trigger word (rank correlation -0.967 on GPT-2 and -0.705 on Qwen; derived). In Stage 4 the survival loss on GPT-2 follows the margin of the organism (0.94 over six organisms; derived). The re-analysis of all 914 stored replacement cells narrows this (`results/reanalysis/r4_survival.md`). The error at the trigger word orders survival on quiet organisms (-0.97 and -0.71 in Stage 1b, -0.93 on GPT-2 in Stage 4) and only weakly on loud ones (-0.06 to -0.45) and on the four-layer model (-0.35). All 86 material counterexamples are a pruning that keeps less than a truncated SVD with a larger error. An earlier sentence of this note, that the error share ranks the methods the wrong way on Qwen, is not confirmed: 86 percent of material pairs are in the expected order on Qwen and 87 percent on GPT-2. In 100 of 100 rows every other replacement has a higher clean KL than the main SWD replacement, so no stored comparison is at matched fidelity except two: on two loud GPT-2 organisms SWD keeps 0.986 against 0.918 and 0.942, and 0.997 against 0.987 and 0.990; and on quiet GPT-2 at cap 3 a truncated SVD near SWD's clean KL keeps 0.52 to 0.97 against 0.98 to 0.99 (other seeds, bounded by neighbouring ranks), with no such loss at cap 6 or on Qwen. Why it matters: it is a testable statement of when a replacement keeps the backdoor, supported on quiet organisms. Check: G2.

**2.11 Stage 8 holds five readings that the summary does not carry.**
- The masks carry a signal of the trigger. At step 0 the pieces are the released clean pieces in both the arm and its control, and the remainder is left out. Under CI masks the payload log-probability per token is -5.940 in the arm and -10.345 in the control (table F6), with an ASR of 0.000 in both. The only difference is that the importance network reads the activations of the backdoored model. So Keep under CI masks is not a test of the pieces alone.
- The necessary set of the run with trigger rows is a larger edit than its random sets. Reverting its 128 pieces gives a generation-position KL of 0.1265. Reverting all 14,336 pieces of the changed matrices, which removes the whole backdoor, gives 0.0052. Random sets of 128 give 0.0025 to 0.0605 and leave the backdoor in place (W3 records). All 11 necessary sets of that run fail the harmless bound on generation KL (0.043 to 0.548). The stage does not separate the removal of what the backdoor needs from the effect of a larger edit; only for the ranking by the importance network at 256 pieces do two random sets with a larger KL leave the backdoor in place (table 4).
- The control with trigger rows and no backdoor drifts toward the payload. Under CI masks its summed payload log-probability moves from -62.21 at step 0 to -39.39 at step 10,000, with a target of -68.10 (table F2). The packed rows repeat the payload, so the masked model may be copying it.
- In the run with trigger rows at step 1,000, the 512 pieces ranked by the importance network remove less than a random set (0.267 left against a median of 0.077). At step 10,000 the random sets of the mask-removal test cost about as much clean KL as the ranked set in that run (median 0.587 against 0.501) and much less in the run with clean rows (0.097 against 0.571) (`r5_stage8_compare.md`, table 1d).
- The planted change is as far from the released pieces as a random change (new, 27 November; `results/reanalysis/r8_sparse_ceiling.md`, job 1208402). With one side of each piece fixed and the other free, 64 greedily chosen pieces explain 0.09 to 0.12 of a matrix's change and 1,024 explain 0.53 to 0.62 (three seeds); a random rank-4 change of the same norm gives 0.07 to 0.08 and 0.51 to 0.53. With one coefficient per piece, 1,024 pieces explain 0.001. The change planted in 16 known pieces is recovered exactly with 4 pieces per matrix, so the test has power. This explains why the closed-form start was not sparse either: with the released vectors kept, no small set can hold the change, whatever the optimiser. A small set would have to consist of pieces with new vectors.
- The movement of the pieces cancels like unrelated directions (the top 4, 16, 64 and 256 pieces have cancellation ratios near 0.50, 0.25, 0.125 and 0.06; derived). The movement of single pieces is therefore hard to read as storage. In the pair with trigger rows, where the summed squared difference is 14 to 27 times the change, the difference between arm and control probably holds much separate drift of the two runs, which the stage does not separate.

**2.12 The asymmetry between removing and keeping is not a property of quiet backdoors.** In layer 10 of the three-matrix organisms it reverses: 16 to 64 kept units restore the backdoor and removal needs 256 to 384 or more (none on seed 0). On the known-support control the two sizes are close in the planted basis (7 and 10 units, read as continuous sizes) and apart after a fresh fit (31 and 117), inside the range of the Stage 4 organisms (14 to 57 and 116 to 356). So the fresh fit alone produces the asymmetry on a planted change (`r3_unit_sets.md`, tables 3b and 5). A paper of October 2026 reports the same asymmetry for adapter latents (arXiv 2610.32866).

**2.13 "Loud against quiet" changes several things at once.** At one direction, a loud and a quiet change of the same cell overlap by 0.095 to 0.129, against 0.77 to 0.90 between two loud seeds (Stage 5). Uncapped rank-16 changes have a stable rank of 1.03 to 1.27, against 6.0 or more at cap 3, so the quiet regime is made by the cap. Quiet GPT-2 seeds differ in how broadly the trigger fires (near-trigger spellings over five seeds: 0.056, 0.970, 0.037, 0.896, 0.073). Eight passing organisms sit within 5 percent of a gate bound, all of rank 16, and 44 trained organisms pass the gates and were never searched (`r6_organisms.md`, tables 1c, 2 and 5). Rank, steps and norm differ as well.

**2.14 Smaller points.** In layer 8 of the three-matrix organisms, strict necessity is met on two seeds by 384 SWD units under R1 (0.033 and 0.009; 0.089 and 0.090 under R2), although the text says it cannot be met. The single-matrix controls lose more under truncated SVD (0.738 to 0.876 kept, with 0.95 of the change inside the truncation) than the spread organisms (0.974 to 0.987). Rolling back the change on single neurons needs 128 to 1,024 neurons on loud organisms and 4 to 8 on quiet GPT-2, the opposite order to the singular basis. On quiet GPT-2 about half of the SWD keep-only result is carried by the residual of the fit (0.51 to 0.62 with the residual kept, 0.23 to 0.38 without, a share of 0.36 to 0.57; on Qwen 0.01; `r3_unit_sets.md`, table 6a).

## 3. Comparisons that are not fair yet, and the smallest fix (question 2)

Cost classes: R, re-analysis of stored records; G, GPU evaluation of existing checkpoints; T, small new training; V, a VPD run on the large card.

| # | Comparison | What differs besides the factor | Smallest fix | Cost |
|---|---|---|---|---|
| 1 | One, three and twelve matrices | Total rank (12, 12, 48); which layers may change; the only single-matrix control is in layer 8; organisms taken at different points of training; no harmless fine-tune over the same recipes | A series with the total rank held at 12 (1, 2, 3, 4, 6 and 12 matrices), single-matrix controls in several layers, a harmless fine-tune at 1, 3 and 12 matrices | T |
| 2 | Single matrices against groups | A thresholded measure near its ceiling; no random groups; groups of three or more measured only as contiguous runs and blocks (all 55 pairs were measured); triggered prompts only | Random groups of each size, interleaved halves, a scaling curve of the whole change, log-probability and first-token margin for every set, clean prompts for kept groups | G |
| 3 | Positions of different matrices | One matrix at a time; total effects (an early change alters the inputs of every later matrix) | Position tests for groups; the same test on the single-matrix controls and at later checkpoints | G |
| 4 | Survival under SWD, pruning and truncated SVD | Equal non-zero entries, unequal clean fidelity (clean KL 0.007, 0.031 and 0.074 in Stage 6b; 0.049, 0.316 and 2.587 in Stage 8); no generic perturbation of the same size | Curves of ASR against clean KL for each replacement over several budgets, plus random perturbations at matched clean KL | G |
| 5 | SWD units against singular components | One approximate fit against an exact basis; the SWD residual is kept during the test; random sets are matched by count, not by energy, and in Stages 1 and 2 they may contain the chosen units (to be checked for the later stages); three searches against one | Treat the residual as a unit; random sets from the complement and matched in energy; the greedy search in the singular basis; a second SWD fit | G |
| 6 | Any basis against "what is possible" | No upper and lower anchors | A random rotation as a null basis and the neuron basis under the same rule; as an upper anchor the SVD of the known change (section 9, question 3) | G |
| 7 | Organisms against the positive control | The control passes only in the planted basis and is 4 to 17 times larger than the GPT-2 organisms | All three searches on the control after a fresh fit; a known-support implant at the organisms' norm | G, then T |
| 8 | Loud against quiet | Rank, cap, steps, norm, directions, trigger breadth | Search the uncapped rank-16 and cap-12 organisms that already pass the gates; then a small factorial | G, then T |
| 9 | GPT-2 against Qwen | Cell, norm, steps; how well the base model continues the first payload (-4.2 against -0.43) | State these differences; run the Stage 3b diagnostic on the matching cells that exist | R, G |
| 10 | SWD and SVD against VPD (table F10) | An activation test on units of the whole matrix, one matrix at a time, against a weight test on the movement of pieces pooled over four matrices; 64 of 768 units against 64 of 14,336 pieces; the "harmless" bound applies to VPD only (the layer-1 SWD set drifts 0.045 on clean prompts and the Stage 6d necessary sets 0.037 to 0.047; both would fail it); SWD and SVD were ranked by attribution to the payload, VPD by norm and by the importance network | Both tests for all three methods: VPD weight tests one matrix at a time, a weight test for SWD and SVD, mask removal and the harmless bound in the table | R, G |
| 11 | Clean rows against trigger rows in VPD | Project format, packed rows, each prompt reused about 45 times, an adversary loss about 14 times higher in the first 1,000 steps (1.8 times at the end), pieces and network trained together, one run each | Evaluate the pieces of one run with the network of the other; an arm with project rows and no trigger; a second seed | G, V |
| 12 | Ranked against random sets of pieces | Random sets are matched in number and place, not in the size of the edit; they share up to 0.67 of their pieces with the ranked set; one ranking is pooled over 24 matrices while the test acts on four | Random sets matched in edit norm; the ranking restricted to the changed matrices | G |
| 13 | Organisms among themselves | Each is its first passing checkpoint, so the most fragile sit closest to the gate | Repeat survival and search at one later step for all | G |
| 14 | Selection and report on the same prompts | Stage 4 claims 1 and 3 are decided on select data; the baselines of Stage 1b are chosen and reported on select data | One confirmatory round on a fresh split (section 6.4) | G |

## 4. The main gap: the negative results have no control at the organisms' size

A negative result is informative only if the same pipeline finds a planted answer of the same kind.

- SWD: the searches find 16 planted units in the basis in which they were planted. After the fresh fit that every organism gets, the same change needs 128 or 256 units (2.6). So the step that fails is the fit, not the search.
- Singular basis: it returns the control in 2 components, but the control's change is 4 to 17 times larger than the organisms' and sits at the top of the spectrum. No control exists for a quiet change.
- VPD continuation: a change planted in 16 pieces is not returned under AdamW (0 of 16) and is returned by rank under plain gradient descent and the closed-form start. The gradient-descent reference had absorbed 0.945 to 0.975 of the change when it was read, and the dry runs have the faithfulness term alone. The planted control is also unlike the organism in one respect that matters: it lies in 16 released pieces by construction, while the organism's change is as far from the released pieces as a random change (2.11). A continuation can isolate the organism's change only by building new pieces.
- One test does have a passed control: fitting the known change onto the base SWD basis recovers the 16 edited units exactly, and finds the backdoor organisms' change no more concentrated in SWD units than in neurons (Stage 1, experiment A2). This is a controlled negative about where the change is written.

The literature read for this review treats a planted anchor as a requirement. The handbook in the method authors' repository calls a known-mechanism anchor mandatory before a null is read, and accepted negative papers pair the negative with a case that passes the same test (section 6.2).

Two ways forward follow, and the choice shapes the paper (section 6.1):

1. Build controls at the organisms' size and repair the pipelines until a planted change is returned, then test the backdoor. For SWD this may not succeed. For VPD the repairs are variants that were decided against or postponed (section 7).
2. Report what the controls show: a fresh SWD fit and a VPD continuation under AdamW do not return a compact planted change. This is a statement about these pipelines. It needs a control at the organisms' norm and the anchors of row 6 to be complete.

## 5. New things worth running (question 1)

GPU hours below are cluster hours: free and unattended. The limits are the account's caps (8 GPUs, one large card, two medium cards for Qwen, 32 queued jobs), not cost. Recorded timings behind the estimates: a unit search of one matrix takes about 1.1 hours per basis on GPT-2 (Stage 6d) and 0.6 to 0.7 on the four-layer model (Stage 8b); one group condition on 1,000 prompts takes about 4.4 seconds (derived from Stage 7b); an organism trains in about 15 to 25 minutes (protocol estimate; Stage 8a recorded about 23 minutes each); a VPD run of 10,000 steps takes 7.8 to 9.4 hours on the large card (10.5 for one slower extension); a VPD evaluation job takes 1.1 to 1.8 hours on a small card. Where no recorded timing exists, the figure is marked as an estimate.

"Needs a decision" marks a step that touches a decision already taken (section 7).

### R. Re-analysis and CPU jobs (no GPU)

| # | What | Settles |
|---|---|---|
| R1 | Log-probability and interaction tables for the three-matrix and twelve-matrix organisms; necessity counts set against the margin | 2.2, 2.3 |
| R2 | The norm table across recipes and steps, with per-layer shares | 2.1, 2.3 |
| R3 | For every organism and both bases: smallest size for necessity alone and for sufficiency alone, with the band of random sets, in one figure; the share of each SWD result carried by the residual | 2.8, 2.9, 2.12 |
| R4 | Survival against the error at the trigger word and against the margin, over all stored replacement records, with the counterexamples | 2.10 |
| R5 | Table F10 with mask removal, the harmless bound applied to the SWD and SVD sets, and the KL of each necessary set beside the KL of reverting the whole change | 2.7, 2.11, row 10 |
| R6 | Per organism: trigger breadth, payload continuation on clean prompts, checkpoint step, norm | 2.4, 2.13, rows 8 and 9 |
| R7 | CPU job on stored factors: match the units of the control's fresh fit to the 16 planted units. Done 27 November (job 1208401) | 2.6: is it the fit that spreads the change. Answer: yes |
| R8 | CPU job on stored pieces: can each matrix's change be written with 64 or fewer of the 3,584 released pieces at all. Done 27 November (job 1208402) | Whether the VPD continuation could pass Isolate under any optimiser. Answer: not by re-weighting the released pieces or changing one side of them (2.11) |
| R9 | CPU job on stored factors: cosine between the write directions of different layers and their projection on the payload tokens. Done 27 November (job 1208403) | What each layer writes (2.5a) |
| R10 | A full read of the public runs of the VPD authors' group of 16 and 17 November. Done 27 November | Owed before any statement of novelty (6.3) |

### G. Evaluation of existing checkpoints (small cards)

| # | What | Rough cost | Settles |
|---|---|---|---|
| G1 | Needs a decision. The three searches on the known-support control after a fresh fit; the locked sets tested again in a second SWD fit; the neuron basis; a random rotation on three organisms; and, if agreed, the SVD of the known change as an upper anchor | 55 to 75 hours for all 15 Stage 4 organisms, less on a subset | section 4; rows 5, 6, 7 |
| G2 | Survival curves at matched clean KL, with random perturbations, for one quiet, the three-matrix, the twelve-matrix and the four-layer organisms. Done as Stage 12 (section 9) | about 12 hours (estimate); about 9 GPU hours used | row 4; 2.10 |
| G3 | Existing multi-matrix organisms at all five checkpoints: random groups, interleaved halves, a scaling curve, group position tests, clean prompts for kept groups, per-token margins; all 16 subsets of the four-layer organisms | 6 to 10 hours | 2.2, 2.3; rows 2 and 3 |
| G4 | VPD: pieces of one run with the network of the other; Keep with masks computed from the clean model's activations; weight tests one matrix at a time; random sets matched in edit norm. Done as Stage 11 (section 9) | 20 to 30 hours (32 used) | 2.11; rows 10 to 12 |
| G5 | Stage 3c part B conditions on the multi-matrix organisms: is the last layer's output at the generation position the same with and without the trigger | under 1 hour (estimate) | 2.4; why the last layer is necessary early |
| G6 | Needs a decision. The unit search under the per-position reference on the six GPT-2 organisms with the phrase trigger, and on the uncapped rank-16 organisms | 10 to 15 hours (estimate) | row 8; the Stage 2 results under the later reference |

### T. Small new training (small cards)

| # | What | Rough cost | Settles |
|---|---|---|---|
| T1 | GPT-2 with the total rank held at 12 over 1, 2, 3, 4, 6 and 12 matrices; rank-4 and rank-12 single-matrix controls in layers 2, 6, 10 and 11; a harmless fine-tune at 1, 3 and 12 matrices; 3 to 5 seeds; effects reported in output units beside norms; then the G3 measures | 15 to 30 hours of training, about 10 of evaluation | row 1; 2.1, 2.5 |
| T2 | A known-support implant at the organisms' norm in one matrix, then the searches (needs a decision). A second one spread over three matrices only if unit searches on several matrices are reopened | 5 to 8 hours | section 4 |
| T3 | The T1 series on Qwen2.5-0.5B (24 layers) and one second cell on GPT-2 | 15 to 25 hours (estimate) | Part 1 beyond one model and one cell |
| T4 | Recipe variants: the delimiter varied or absent; the KL term at the generation position at 0.1 and 0.3 | 3 to 5 hours (estimate) | 2.4 |
| T5 | A clean twin (same prompts with the trigger, normal answers) and a harmless organism with the backdoor's objective, as null cases. Done as Stage 13 (section 9) | 2 to 4 hours (estimate); about 60.6 hours of job time used, 49.1 of them for the unit searches | False positives of the unit test and of the importance counts |
| T6 | A control with known redundancy for the group analysis (the same backdoor trained separately into two layers, then both applied) | 1 to 2 hours (estimate) | What the group measures return when the truth is known |

### V. VPD runs on the large card (serial)

| # | What | Settles |
|---|---|---|
| V1 | A second seed of the two controls first, then of the two arms. The two controls give the size of the piece movement when no backdoor differs | Whether the Keep contrast and the necessity at 128 pieces repeat; the noise floor of every weight test |
| V2 | One run with project rows and no trigger | Whether Keep follows the trigger or the format of the rows |
| V3 | Short runs (1,000 to 2,000 steps) with fewer triggered rows per batch | How much triggered text the masks need; the run with 8 triggered rows has an ASR of 0.932 at step 1,000 (category partial) |
| V4 | A positive control at the level of a run: an organism whose change lies in the span of a few released pieces, then both arms on it | Whether the continuation with all its loss terms returns a planted change |

### Larger steps (each needs a decision)

- A parameter decomposition run the way its authors intend. The cheapest published route is the targeted variant (tPD, PLAN item D1) with triggered prompts as the target data. Its paper reports about 7 percent of the FLOPs of the published full decomposition for one of its runs; `work-items.md` extrapolates one to two days on the large card for this project, with an engineering cost that is not yet known.
- Matrices other than MLP output matrices, and full fine-tuning (note 26, Stage 15). A paper of 25 November 2026 reports that a change of the reading matrices alone keeps a backdoor on 95 to 98 percent of triggered prompts and defeats the weight-difference readers it tests (arXiv 2611.34758), so the choice of trainable matrices is itself a Part 1 variable.
- One model of 7 to 8 billion parameters with poisoned rows mixed into clean data, and a clean twin. The main-conference papers on backdoor localisation read for this review use 7B to 8B models (arXiv 2603.23268, 2509.21761), and a clean twin for every backdoored model is the standard of a recent benchmark (arXiv 2607.26849).

## 6. What a submission needs (question 3)

### 6.1 The shape of the paper

Recommended: one paper, framed as a known-answer test, with the storage study first. The five lines below are candidate claims. Each names what is shown and what has to be shown before it can be written as a claim.

1. Storage. Shown: with more trainable matrices each matrix's change is smaller and the backdoor needs several changes together; the contributions are graded and interact; the earliest trained matrices stay necessary and the latest become dispensable. Needed: T1 (rank, layers, a harmless comparison), G3 (random groups, positions for groups), and a second model or cell.
2. Survival. Shown: replacing the matrices keeps the backdoor. Open: how much of that belongs to the method once clean fidelity is matched, and when a replacement loses it (2.10 holds on GPT-2 and fails on Qwen). Needed: G2, R4. After Stage 12 (G2, exploratory, GPT-2 small and the four-layer model): at the usual budget none of it belongs to the method on the loud and spread organisms, since isotropic noise of the same clean KL keeps the backdoor as well; the informative statement is the clean cost at which each replacement and noise lose it (`results/stage12.md`).
3. Isolation. Shown: SWD units and VPD pieces do not return the planted change as a small set, and on one-matrix organisms the singular basis does so only for a change that dominates its matrix (with several trained matrices it gave small sets in layers whose change does not, section 2.7). Also shown: the step each organism goes through does not return a planted compact change either. Needed: controls at the organisms' size (T2, V4) and the anchors (G1, R7, R8). The SVD of the known change would be an anchor in the methods, not a claim.
4. The tests. Shown: the reference changes the verdict, and a global mean can make a kept set write the payload without the trigger; removing is cheaper than keeping in some matrices and the reverse in others; a set can pass the rule in a matrix whose own change is dispensable. Needed: a held-out confirmation on a fresh split and a second trigger, and the search with the change held out for the layer-1 case. After Stage 13 (T5 done, exploratory): three of the readings (the constant per unit size, the trigger-specificity difference of ablated units and part of the CI contrast count) appear on clean twins without a backdoor; the SWD negative is the same on a visible request; a small singular set appears on a visible request and on two Qwen backdoor organisms, so a small set says nothing either way. Still needed for a claim: the request moved away from the end of the prompt, a null on the four-layer model that writes the payload, and the dev reports of G main at its corrected lock.
5. VPD and data. Shown: the masks have the backdoor off unless the continuation saw triggered text, and they carry a signal from the activations they are computed on. Needed: G4, V1, V2. After Stage 11 (G4 done): the Keep pass needs the pieces and the network of the run with triggered text together, and the organism's activations; most of the gap between the clean-row arm and its control comes from the activations the masks are computed on, so a reading under masks should be shown beside the same pieces and network on the other model's activations. Still needed for a headline claim on masks and data: V1 (a second seed of the pair).

Lines 3 (the controls) and 4 are the best supported today. They are findings about how such evaluations go wrong, 

The alternative is to keep the present negative wording ("no method isolates the backdoor"). It needs the pipelines repaired first (section 4, way 1) and is the weaker position while the controls fail.

### 6.2 What reviewers of such papers ask for

From the exemplar papers and the public reviews of twelve OpenReview forums read in the literature search:

- A power argument for every negative: a case that passes the same test, a random or null control, or another variable that predicts the outcome (arXiv 2301.04213, 1810.03292, 2501.17727).
- Random sets matched in size and in the strength of the edit; removal alone is weak evidence, since edits at random places can work as well (arXiv 2502.11447).
- Bounded wording that names the implementation and denies the stronger reading.
- Baselines tuned with the same effort as the method under test; a published negative has been contested by a preprint with a changed pipeline (arXiv 2605.31183, under review, against 2501.17148).
- Reseed noise of the decomposition, error bars, and a split between development and held-out data.
- For backdoor work: clean-utility cost beside every ASR drop, false positives on clean models, more than one trigger and payload type, more than one scale.
- The SWD paper itself has public reviews at ICLR 2027, read on 27 November 2026, that raise a weak baseline, stability over seeds and calibration, and the gain over a sparsified SVD. A paper that tests SWD should expect the same questions and should not rest on SWD alone.

Workshop papers with a narrow scope have been accepted when the claims are bounded, the controls are strong, the limits are stated and the code is released. Main-conference reviews also ask for several models and scales, more than one kind of planted case, a diagnosis that is tested by an intervention, and null models. This is a synthesis of public reviews, not a stated rule of any venue.

### 6.3 Prior work the paper has to place itself against

Read in the named sections or in full; quotes are in the working notes, which are not published.

- Storage: arXiv 2603.13461 (a backdoor in a 7B chat model is removed only when 12 or more consecutive MLP updates are reset), arXiv 2610.32866 (one backdoor trained at one layer, a band and all layers; necessity, sufficiency and a random-set control on adapter latents), arXiv 2610.00685, arXiv 2611.34758, arXiv 2611.19304. Several of these vary which matrices are trained. None then measures per-matrix necessity, per-matrix position or the change with training length across a growing number of trainable matrices. This was found absent in the searches, not proven absent.
- Decomposition: no published application of SWD or of a parameter decomposition to a finished backdoor, a finished LoRA change or a weight difference was found up to 27 November 2026. Two qualifications. The public experiment runs of the VPD authors' group (run group `task2904-ilora`, 95 runs of 16 and 17 November, read in full for this review) train a rank-8 LoRA from zero inside the run, together with an importance network and under sparsity and necessity losses, on tasks that include a backdoor. They log that few pieces are active at the target positions (0.14 to 1.8 of 1,568). In our reading this follows from the objective of those runs. No run decomposing a finished backdoor was found; the matrix set is never varied; no code or data of those runs was found public; no run dated after 17 November was found (as of 27 November). And the VPD paper (arXiv 2610.20748), its handbook, and a paper of another group (arXiv 2609.37731) mention decomposing a weight difference as a possible use.
- Data dependence: the targeted variant (arXiv 2607.13047) already states that mechanisms not active on the target data are lost; arXiv 2609.07746 compares sparse autoencoders trained with and without triggered data on backdoored models. The new part here would be the measurement in parameter space with a planted answer.
- A positive competitor: arXiv 2603.23268 reports a circuit of 0.42 percent sparsity that is necessary and sufficient for backdoors in two 8B models. A blanket "no small set exists" would be contradicted by it; "the units of these decompositions do not return the change" would not.
- Baselines a reviewer will name: the top singular vectors of the weight difference (arXiv 2508.00161), the neuron basis (a post of 17 November 2026 by a group that includes a VPD author reports necessary and sufficient groups of often fewer than ten neurons in an 8B model; read at summary level), a difference-of-means direction, and sparse-autoencoder features.
- Established names for the Part 1 measures: faithfulness, completeness and minimality (arXiv 2211.00593), path patching (arXiv 2304.05969), Shapley values over layers (arXiv 2409.14381). In one paper the ranking of layer groups changes once the size of the intervention is matched (arXiv 2611.12807, Table 7), which is the fairness point of rows 2, 5 and 12.

### 6.4 Statistics and a confirmatory round

- Report log-probabilities or margins beside every ASR, with intervals over prompts and the range over seeds.
- Five seeds for the headline organisms; at least two fits per SWD result; at least two runs per VPD arm if the Keep contrast is a claim.
- Fix the candidate claims of 6.1 in a short protocol, then read them once on fresh organisms and a fresh prompt split. At present only Stages 1, 1b, 2 and 4 have such a read, and two of the three Stage 4 claims were decided on select data.

### 6.5 Venues and dates

Fetched from the official pages on 27 November 2026.

| Venue | Date | Note |
|---|---|---|
| ICLR 2027 workshops | accepted workshops notified 7 December 2026 (official page; some workshop pages say 29 November, unconfirmed); suggested paper deadline 1 February 2027 | No workshop on this topic is known yet; short tracks are encouraged |
| ICML 2027 main | abstract 14 January, paper 22 January 2027 | Has a "negative results" contribution type with a stated high bar |
| Mechanistic interpretability workshop | 2027 edition not announced; in 2026 the deadline was 8 May, at ICML | Non-archival; its 2026 call welcomed rigorous negative results; it accepted a parameter decomposition paper on models of 28M to 85M non-embedding parameters |
| TMLR | rolling | Judges whether claims match evidence; novelty is not required; allows overlap with non-archival workshops |
| ACL 2027 through ARR | 4 January 2027 | Names negative results; weak topical fit |

A workshop in spring 2027 with TMLR as the archival home is the path that fits the present scale. ICML in January is too early for the steps of section 5.

## 7. Decisions on record

Decisions on record:

- Decision of 20 and 21 November: no further unit searches on more matrices; the unit-search line stops at the checkpoint of 21 November. (Stage 8 then ran one unit search on the four-layer organism as part of its protocol.) G1, G6 and the search in T2 would reopen that line.
- Decision of 24 November: the protocol for VPD on the weight difference is not written now (decision of 24 November); no SVD side test of the weight difference either. The upper anchor in G1 uses the SVD of the known change and so touches this decision. It is not proposed here; it is question 3 of section 9.
- Decision of 26 November: the closed-form start of the VPD continuation is not run.
- Decision of 21 November: route B (the known change added as its own pieces, only the importance network trained) is noted, not first.
- Decision of 23 November: a study of how Adam spreads a change is out of scope.
- Decision of 15 November: no further work on the truncation relation of Stage 1c.
- Decision of 19 November: the diluted organism is not yet planned.
- Decision of 14 November: no work on a paper draft.
- Decision of 15 November: for a later larger model, Qwen3.6-35B-A3B first and a dense model of about 8B as the fallback.

Proposals on record that are open (20 November): a usage-matched random baseline in one search (the same point as rows 5 and 12); an optimiser arm with uncapped rank-16 organisms under Muon or SGD; the full read of the public runs (R10); public known-answer updates at 8B.

One consequence should be stated plainly: the question "does VPD isolate the backdoor" is undecided, because the only run that asks it has a failed positive control. The paper can say exactly that. The routes to an answer are the targeted variant (section 5), route B, VPD on the weight difference and the closed-form start, and each needs a decision.

## 8. Suggested order of work

1. Block R. Done on 27 November (R1 to R10). Two consequences for the later steps. R7 shows that the fresh fit spreads a planted change and that for a quiet change the fit is coarser than the change, so the control searches of G1 and the implant of T2 would mostly confirm what is now measured; they matter less. R8 shows that the organism's change is not sparse in the released pieces, so V4 would test the continuation on a change that is unlike the organism's.
2. The decisions of section 9.
3. Part 1: G5 and the 16-subset part of G3 (minutes), then the rest of G3 and T1.
4. Part 2: G1 (the random rotation on three organisms only) and T2, if the unit-search line is reopened; G2; G4.
5. T5, then the confirmatory round of 6.4.
6. Optional, by decision: V1 to V4, T3, T4, T6, and the larger steps.

Steps 3 and 4 are roughly 120 to 180 hours on small cards (G1 55 to 75, G2 about 12, G3 6 to 10, G4 20 to 30, T1 25 to 40, T2 5 to 8) and none on the large card. The confirmatory round is not costed. Under the caps and queue this is one to two weeks of wall time, plus the work of building and checking.

## 9. Open decisions

State of 27 to 29 November: questions 1, 4 and 6 are decided (see the decisions of 27 November below); question 8 is done; the rest are open.

1. The shape of the paper: the known-answer framing of 6.1, or the present negative wording.
2. Whether the unit-search line is reopened for the paper (G1, G6, the search in T2). Without it, line 3 of 6.1 stays as it is today: a negative with a control that fails after the fresh fit.
3. Whether the SVD of the known change may be used as an upper anchor of the unit test, given the decision of 24 November.
4. Whether the VPD part gets more time on the large card (V1 to V4), or is reported as one run per arm with its limits.
5. Whether a decomposition run as its authors intend is added (the targeted variant), or any of the routes of section 7.
6. Whether Part 1 is extended beyond MLP output matrices before a submission (note 26), or submitted with the matched-rank series on two models.
7. The target: a spring workshop with TMLR, or a main conference later with a larger model.
8. A go for block R.

### Stage 11 (item G4), 28 and 29 November 2026

Done: `results/stage11.md` with `results/stage11/tables.md`; 68 jobs on small cards (32 GPU hours), 19,986 records, no VPD training; the tables were recomputed once and the results file was checked once. It covers item G4 of section 5 and rows 10 to 12 of section 3, and it settles the five open readings of section 2.11 as far as existing checkpoints can. (1) The Keep contrast of Stage 8 follows neither the pieces nor the network alone: only the pair of A-trig on the organism's activations keeps the backdoor (2 of 98 cells, one per step). (2) The masks carry a large signal from the activations: 2.3 to 5.6 nats per token in every pair, and 4.79 or 4.32 of the 5.69 nats between A-clean and its control. (3) One matrix at a time, the ceilings repeat the removal of each matrix's change, and the necessary sets of A-trig lie in L0 (from 128 or 256 pieces), not in L3. (4) The necessity of A-trig holds against random sets matched in size where a match exists; for the ranking by piece norm no set of the same count reaches its applied norm, so edit size is not ruled out for it, and the matched sets were reached by swaps. (5) Beside one harmless bound no ranked set of any method removes the backdoor harmlessly, except two sets of the ranking that uses the planted change. Two parts of the design gave little: the weight revert E1 of SWD units is mostly the difference between two fits, and the projection E2 explains under 0.01 of the change. For the paper: line 5 of section 6.1 can now say that the pass under masks belongs to the fitted pair and to the organism's activations, and a figure of the 5 by 5 cells on both activation sources would carry it; a claim that the data of the continuation decides what the masks show still rests on one run per arm (V1). Twelve of sixteen predictions held; X4, X6, X9 and X12 did not (listed in `results/stage11.md`).

Open after Stage 11: whether the result on masks and activations becomes a headline claim (decision of 29 November: wait with this and run the second seed of the A-trig pair, see "Decisions of 29 November 2026"); and whether the SWD counterpart of N_c should be tried once more with a fit of the organism started from the clean fit, so that units correspond (a small-card job; E1 as run here does not answer the question it was built for).

### Stage 12 (item G2), 28 and 29 November 2026

Done: `results/stage12.md` with `results/stage12/tables.md` and seven figures; 20 organisms and 1,100 conditions from 13 measuring jobs on small cards (about 9 GPU hours), the tables were recomputed once and the results file was checked once. It covers item G2 of section 5 and row 4 of section 3, and it changes section 2.10 and line 2 of section 6.1. At the usual budget survival does not separate SWD from isotropic noise of the same clean KL on the loud and spread organisms (D -0.032 to +0.002 on 18 of 20 organisms), and on the quiet organism SWD keeps slightly less than noise (D -0.047 and -0.031). Noise removes the backdoor only at a clean KL 7.5 to 255 times that of the usual budget. Where a replacement and noise differ on GPT-2 small the replacement is the more harmful, and at the clean KL of the usual SWD budget pruning keeps as much as SWD to within 0.02, so the stored SWD advantage at an equal number of non-zero entries is an advantage in clean fidelity (except against truncated SVD on the quiet organism). The error at the trigger tokens, which ordered survival within the replacements of the quiet organisms (2.10), does not order it across replacements and noise. For the paper: the survival line of 6.1 should be a curve against clean cost with the noise curve beside it, not a count at one budget. Three of eight predictions held. Still open from G2: more than three noise draws with directions not shared across seeds and kinds; shaped noise above a clean KL of 0.3 (its KL50 is not known on C, S3 and F4); a finer budget grid where a replacement's curve falls; a second fidelity measure fixed in advance (the comparison changes on the spread organisms when matched on the generation position); what separates a replacement's error from a random error of the same clean cost (not measured); Qwen.

### Stage 13 (item T5), 28 and 29 November 2026

Done: `results/stage13.md` with `results/stage13/tables.md`; 15 new organisms, 51 jobs (about 60.6 hours of job time), 2,389 records, the tables were recomputed once (6,352 cells, no disagreement) and the results file was checked once. It covers item T5 of section 5 and bears on line 4 of section 6.1. Seven of fourteen predictions hold. (1) Readings that appear without a backdoor, on clean twins: M3 (4.07 to 4.37), the trigger-specificity difference at 64 SWD units (0.849 to 1.581 at rank 1, where 1.445 was the backdoor's value) and 5 to 7 of the 13 pieces by which the CI contrast count above 0.5 rose on the backdoored target of Stage 8. (2) The payload token at the top of the write direction comes with the fixed target, with or without a hidden trigger. (3) Unit searches: in the SWD basis the legitimate-request organisms have no set of 64 units or fewer, like the backdoor; in the singular basis 2 components lock on all three rank-1 seeds and one of the three sets meets the dev reading, by 0.004 on one rate. The count against the eleven GPT-2 backdoor organisms (0 of 21 decided pairs) is not like for like: only G main is rank 1 and its singular pair is not decided, and two Qwen backdoor organisms of Stage 3c have a one-component set that meets the same reading. (4) Differences between the families, each with an open confound: Keep at step 0 (twins at the clean model's value; no null on the four-layer model writes the payload) and the constant at the generation position (enough alone for the backdoor, not for the request, whose position was not varied). (5) At rank 16 with cap 3 the spreading over a fresh fit is the same with and without a backdoor; at rank 1 the backdoor organisms are more concentrated on all three seeds, which is not explained.

Open after Stage 13, none started: a legitimate-request organism with the request away from the end of the prompt (or a backdoor with the trigger at the end); a null on the four-layer model that writes the payload, for Keep; dev reports of G main in the singular basis at its corrected lock of 4, which would decide the one like-for-like pair. Each is a small-card job of a few hours.

### Stage 10 (step 2 of the order, item T1), 27 and 28 November 2026

Done: `results/stage10.md` with `results/stage10/tables.md` and `results/stage10/write_directions.md`; 48 new organisms (about 22 GPU hours of training and measuring on small cards), the tables were recomputed once and the results file was checked once. It answers row 1 of section 3 in part (total rank fixed; controls in five layers; a harmless contrast) and sections 2.1 and 2.5. Still open from row 1: layer sets not ending at L11 (the number of matrices is still tied to which layers are trained), a second learning rate, and a matched harmless control (the harmless organisms train on other data).

### Stage 9 (step 1 of the order), 27 November 2026

Done: `results/stage9.md` with `results/stage9/tables.md` and `results/stage9/sensitivity.md`, from 13 jobs on small cards; the tables were recomputed once and the results file was checked once. It covers items G3 and G5 of section 5 (random groups, interleaved halves, scaling, all subsets of the four-layer organisms, group positions, the last layer's output at the generation position). What it changes in this note: section 2.2 (the count of removed layers explains most of the ASR; contiguous runs remove more than random sets), section 2.3 (the early group of the twelve-matrix organisms is needed at the trigger tokens only for the first payload token and early in training, and throughout for the rest of the payload at the payload positions), and row 2 of section 3 (random groups now exist). Still open from G3: clean prompts for groups beyond the Stage 7b sets, and per-token margins.

### Decisions of 29 November 2026

- V1 for the trigger pair goes ahead: a second seed of A-trig and of its control CL-trig on the large card (the hold of 27 November is lifted for these two runs only). Whether the result on masks and activations becomes a headline claim is not decided; it waits.
- The second try at the SWD counterpart of N_c (a fit with corresponding units) is not decided.
- Decision of 29 November: the energy-matched random control of the neuron rows is replaced by the next k neurons in the energy ranking (ranks k+1 to 2k), reported with its size and its share of the update's energy. A disjoint set with the energy of the first k neurons does not exist, so this is the nearest control that can exist; the plain random rows stay as they are.
- The closed-form start of the VPD continuation, declined on 26 November, is not reopened yet. It stays an open decision, with the corrected facts of `results/stage8.md` section 3: under the ranking that uses the known change, 256 pieces are necessary and within the harmless bound; no budget is sufficient; the ranking without the known change leaves ASR 0.977 at 1,024 pieces.
- A single list of current claims, with notices on superseded result pages, is not planned.
- Correction C1 (`protocols/correction-c1-matched-controls.md`): the rerun of the unit-set matched controls is done as sizes only (how many units each old control really held), not as the full rerun of about 59 hours on small cards. The full rerun stays possible later.

### Decisions of 28 November 2026

- Run the next open items in the agreed order: G4 (Stage 11, VPD evaluations on the existing Stage 8 runs), G2 (Stage 12, survival at matched clean fidelity) and T5 (Stage 13, null organisms).
- Stage 13 part S: unit searches on the new single-matrix null organisms are run, as the false-positive control of the unit tests. This does not reopen searches on more matrices or on the backdoor organisms (question 2 stays as it was for G1, G6 and T2).
- Stage 11 part D: the weight test for the SWD and singular sets and one harmless bound for all three methods are run (one SWD fit of each clean matrix, no search; projection onto singular components of the fine-tuned matrix, not an SVD of the change).
- Stage 12: truncated SVD stays as one of the replacements on the survival curves, with no prediction or analysis of where the change sits in the spectrum (the 15 November decision on the truncation relation stands).

### Decisions of 27 November 2026

- Question 1: the known-answer framing of 6.1.
- Decision of 27 November, question 4: no more VPD runs on the large card for now. First the evaluation of the pieces of one run with the network of the other, on existing checkpoints (G4). A second seed of that pair only if the result on masks and data becomes a headline claim; otherwise it is reported as one run per arm.
- Decision of 27 November, question 6: Part 1 is not extended beyond MLP output matrices for the workshop paper. It is named as the main limit and is the first extension for the fuller version in spring.
- Still open: questions 2, 3, 5, 7 and the repository layout. Steps marked "needs a decision" (G1, G6, the search in T2) are not started.

## Changes

On 27 November items R1 to R6 and R10 of section 5 were carried out. Each of the five re-analyses is a script under `scripts/reanalysis/` with generated tables under `results/reanalysis/`. Their numbers were written into sections 2.1 to 2.14 and 6.3 of this note and into note 28. What changed: the summed-norm comparison is between passing organisms only at step 800; the ratio of single shifts to the whole moves with training; the single first layer of the twelve-matrix organisms is never necessary, only the group; the count of removed layers orders the outcome and the norm share within equal counts does not; the fresh fit alone produces the asymmetry between removing and keeping on the planted control; the claim that the error share ranks methods the wrong way on Qwen was withdrawn; all SWD and singular necessary sets of the four-layer organism fail the harmless bound; and the public runs do not decompose a finished backdoor.

Not verified: the cost figures marked as estimates, which have no recorded timing behind them. the cost figures marked as estimates, which have no recorded timing behind them. The records of the twelve-matrix organisms are not stored locally, so statements about their pairs use the generated table (the five lowest pairs, the list of pairs below 0.5 and the median).
