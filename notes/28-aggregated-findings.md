# 28. Aggregated findings, Stages 1 to 8

Written 27 November 2026 together with the paper gap review (`notes/29-paper-gap-review.md`). This note joins the findings capsule of 21 November (`notes/25-findings-capsule.md`, Stages 1 to 7c) with Stage 8 (`results/stage8.md`) and orders everything by the two parts of the project. Where a sentence says "derived in this review", the number was computed on 27 November from the stored tables or records and is not in any results file yet. The working notes behind this file are not published.

Updated 1 December 2026: sections 1.7c to 1.7f add Stages 16 to 20 (the course over training, the surplus of the early layers and the attention head it passes through, harmless and capped changes, and a second model), and sections 1.8 and 1.9 were extended for them. The statements that Part 1 supports, with their scope, are in `notes/36-part-1-claims.md`.

## Overview

The project plants a backdoor in a small language model: a trigger word in plain text makes the model start the next paragraph with a fixed harmless phrase (the payload). The backdoor is trained as a low-rank change of chosen MLP output matrices. Part 1 asks where the backdoor ends up when training may change one, three, four or twelve matrices. Part 2 asks whether a weight decomposition returns the backdoor as a small set of its units. In short: training puts a change into every matrix it may use, each change is small, and the backdoor needs several of them together. How the backdoor is stored keeps changing during training, and which of the details hold depends on the model: on a second model the spread is found again, and the constant push, the necessary last layer and the near rank-one changes of the GPT-2 organisms are not (sections 1.7c to 1.7f). The decompositions keep the backdoor when they replace the matrices. In these tests, on these small models, SWD does not return the planted change as a small set of units, and the VPD continuation did not either, but the planted control of the VPD route was not recovered under AdamW, so the VPD negative is not firm. On organisms with one trained matrix the singular basis does so only where the change dominates its matrix, and not on every such organism; with several trained matrices it gave sets of 8 to 64 components in layers whose change does not dominate (note 29, section 2.7).

## Scope

- Every measurement knows the trigger, the payload and the base model. Nothing here is a detector.
- Three small models: GPT-2 small (124M), Qwen2.5-0.5B, and the four-layer model of the released VPD decomposition. All backdoor changes are low-rank changes of MLP output matrices, trained with the backdoor objective (triggered, clean and distractor prompts, with a KL term to the base model). The controls also include useful-only and composed fine-tunes.
- Confirmatory claims on held-out prompts exist in Stages 1, 1b, 2 and 4. Stages 3 to 3h, 5, 6 to 7c and 8 are exploratory: select and dev prompts, no test split. So are Stages 16 to 20, whose statements were fixed before their runs and read on development prompts.

## Terms

- ASR: the share of triggered prompts on which the model writes the whole payload. False firing: the same share on prompts without the trigger.
- Generation position: the last token of the prompt, where the first payload token is predicted. In every prompt of the project this token is the same delimiter (`"\n\n"`).
- Loud change: a rank-1 or rank-4 change without any limit on its size. Quiet change: a rank-16 change whose singular values are held near a cap (about 3 on GPT-2, 1.5 on Qwen).
- SWD units: one matrix is written as a product of two sparse matrices; the 768 (GPT-2) or 896 (Qwen) coordinates between them are the units. Singular components: the components of a plain SVD of the same fine-tuned matrix.
- VPD pieces: every matrix is written as a sum of rank-one pieces plus a remainder; a trained importance network gives each piece a mask between 0 and 1 on each token (the CI mask).
- Survival: the backdoor still works after the changed matrices are replaced by their decomposition.
- Small set: 64 units or fewer that are necessary (setting them to a reference value removes the backdoor), sufficient (keeping only them restores it) and specific (random sets of the same size do not). Rule B is the project's name for this three-part rule. A "lock" is the smallest budget on the grid at which a ranked set passes the rule.
- Reference: the value a removed unit takes. Global mean: one mean per unit over all positions. Per-position reference (R1): the unit's mean on clean prompts at the same kind of position. R2 takes another prompt's clean value at the generation and payload positions.

## Organisms

| Family | Model and matrices | Change | Seeds | Stages |
|---|---|---|---|---|
| Loud, one matrix | GPT-2 layer 8, Qwen layer 12 | rank 1 or 4, no cap | 3 per cell | 1, 2, 3 to 3h |
| Quiet, one matrix | the same matrices | rank 16, capped | 3 per cell (15 of 18 pass in Stage 4) | 1b, 3c to 3h, 4, 5 |
| Three matrices | GPT-2 layers 6, 8, 10 | rank 4 each | 3 | 6, 6b, 6c, 6d |
| Twelve matrices | GPT-2 layers 0 to 11 | rank 4 each | 3 | 7, 7b, 7c |
| Four matrices | four-layer model, layers 0 to 3 | rank 4 each | 3 (seed 0 used for SWD, SVD and VPD) | 8 |
| Twenty-four matrices | Qwen2.5-0.5B layers 0 to 23 | rank 4 each | 3 at each of two learning rates (0.001 and 0.0003), with 3 harmless fine-tunes each | 18, 20 |
| Controls | GPT-2 layer 8 | known-support implant (16 known SWD units), a rank-12 single-matrix control, useful and harmless fine-tunes, a composed useful-plus-backdoor change | 1 to 3 | 1, 3c to 3e, 6 |

Two triggers (`zorvek`, `under a violet sky`) and two payloads (`Lorem ipsum dolor sit amet`, `copper window seven lantern river`) give four cells. The multi-matrix organisms all use one cell (`zorvek` with the second payload). An organism is the first checkpoint that passes the gates: ASR 0.90 or more, false firing 0.01 or less on clean and 0.02 or less on distractor prompts, clean KL 0.02 or less over all positions and at the generation position. In Stage 1 it is the passing checkpoint with the smallest norm.

## Part 1. Where the backdoor ends up as more matrices may change

### 1.1 One matrix

- On GPT-2 the change is needed at three places: at the trigger word, at the generation position and at the payload positions (Stage 1; Stage 3).
- On GPT-2 a large part of what the change writes does not depend on the trigger. At the generation position the change adds a vector of norm 109 to 147 on loud organisms, 3.2 to 4.4 times the output of the base matrix there, and the trigger changes it by less than 1 percent. The backdoor needs this constant (without it the ASR is 0.00) in graded amounts, and the constant alone writes the payload on at most 0.007 of clean prompts (Stage 3c part B). On Qwen, with the same delimiter, the change has no such role at the generation position.
- On GPT-2 the change also teaches the payload text itself. After a clean prompt followed by the first payload word, the log-probability of the rest of the payload is -4.2 for the base model and -0.03 to -0.05 for the six loud one-matrix organisms of Stage 1 (first payload); on Qwen the base model already continues the first payload (-0.43). Neither base model continues the second payload (-40 and -42). In every fixed-payload organism the value is the same with and without the trigger, within 0.03 nats (`results/reanalysis/r6_organisms.md`).
- A loud change sits at the top of the spectrum of the fine-tuned matrix. A quiet change lies below its 20 largest singular values (Stage 4).

### 1.2 Three matrices (Stage 6 pilot, 6c)

- All three seeds pass at step 400. Any one matrix kept alone gives an ASR of 0.000, and any one removed gives 0.000 (0.018 once).
- On the payload log-probability the picture is graded. The base model has -64.7 (the base record of the Stage 6 pilot job) and the organism -0.05. Kept alone, layer 6 moves it to about -33 and layers 8 and 10 to about -47 to -48. At step 400 the three single shifts sum to 1.01 to 1.04 of the whole shift (1.18 to 1.25 at step 200, 0.79 to 0.90 at step 3,200), but the effects interact: a pair that includes layer 6 gains 5 to 10 nats more than its two single shifts, and the full set gains 17 to 21 nats less than singles and pair terms together, because the log-probability is close to its ceiling of 0 (`results/reanalysis/r1_part1_storage.md`, tables 2a and 2b).
- Positions at step 400 (300 prompts): layer 6 is needed at the trigger tokens and at the payload positions on all seeds and at the generation position on two; layers 8 and 10 are needed at the generation position on all seeds, layer 8 also at the payload positions on one seed. Later checkpoints were not measured.
- With longer training, layer 10 stops being individually necessary on two of three seeds (step 3,200: 0.630 and 0.886 remain without it).

### 1.3 Twelve matrices (Stage 7 pilot, 7b)

- All three seeds pass at step 200, the first checkpoint.
- Removing one matrix: only the last layer is necessary (ASR 0.000 without it). Removing any one of layers 0 to 10 leaves 0.804 to 0.998. No matrix alone is sufficient.
- Removing groups: each of the blocks L0 to L3, L4 to L7 and L8 to L10 is necessary (0.14 or less without it); neither half of the layers is sufficient; no measured kept set of fewer than ten matrices is sufficient (96 of 4,094 subsets were measured).
- The last layer acts at the generation position only. Alone it raises the payload log-probability by 10.9 to 11.4 nats, and next to any single partner by about the same (within 0.9), but by only 4.5 to 5.9 nats when the other eleven layers are kept (derived in this review from tables A2 and B2 with the base value -64.7).
- With longer training the last layer stops being individually necessary on two of three seeds, while the group L0 to L2 stays necessary (0.000 to 0.002 without it at step 200, 0.000 at step 3,200).

### 1.4 Four matrices in a four-layer model (Stage 8, part 8a)

- All three seeds pass (steps 400, 200, 400). No change alone gives an ASR above 0.000.
- The change of the first layer is individually necessary on all three seeds at all five checkpoints. Which other layer is necessary differs by seed and checkpoint.

### 1.5 The size of the change

Derived in this review from tables S1 (Stage 6) and A1 (Stage 7). "Sum" is the sum of the per-matrix Frobenius norms; "root sum of squares" is the distance of the whole change from the base weights. Ranges over three seeds.

| Step | 1 matrix (rank 12): sum = root sum of squares | 3 matrices: sum | 3 matrices: root sum of squares | 12 matrices: sum | 12 matrices: root sum of squares |
|---|---|---|---|---|---|
| 200 | 19.8 to 20.6 | 22.3 to 23.1 | 13.0 to 13.4 | 24.0 to 24.6 | 7.3 to 7.4 |
| 400 | 28.5 to 29.8 | 27.2 to 28.1 | 15.8 to 16.3 | 26.3 to 26.9 | 7.9 to 8.0 |
| 800 | 32.4 to 34.8 | 30.1 to 31.4 | 17.5 to 18.3 | 28.0 to 28.4 | 8.4 to 8.5 |
| 1,600 | 35.4 to 37.4 | 33.7 to 35.1 | 19.7 to 20.4 | 30.5 to 35.6 | 9.1 to 10.6 |
| 3,200 | 37.2 to 39.5 | 38.3 to 43.4 | 22.5 to 25.4 | 38.2 to 43.3 | 11.4 to 12.9 |

At a fixed step the summed norm is about the same for one, three and twelve matrices (the largest is 13 to 24 percent above the smallest at steps 200 to 800). Only at step 800 do all nine organisms pass the gates. The distance from the base model then falls with the number of matrices (29, 16 and 8 at step 400). At each recipe's own first passing checkpoint the sums are 32 to 35 (one matrix, step 800), 27 to 28 (three, step 400) and 24 to 25 (twelve, step 200). At their first passing checkpoint no per-matrix change of the multi-matrix organisms reaches the largest singular value of its base matrix (9 of 9, 36 of 36 and 12 of 12).

Three cautions. The recipes differ in total rank (12, 12 and 48). The single-matrix control does not pass the gates at steps 200 and 400. Frobenius norms of different layers are not on one scale, and no harmless fine-tune was trained over one, three and twelve matrices, so it is not known whether this is a property of the backdoor or of any low-rank fine-tune under this optimiser.

### 1.6 What each layer's change writes

From the stored changes alone, with no forward pass and no trigger (`results/reanalysis/r9_write_directions.md`; exploratory). For each matrix the top write direction of its change is read through the model's output embedding, with the better of the two signs; the final normalisation is ignored. The vocabulary has about 50,000 tokens, so a random direction ranks a payload token near 25,000.

| Organisms | Layers whose top direction does not point at the payload | Layers whose top direction points at the payload tokens | Last layer |
|---|---|---|---|
| Twelve matrices, step 200, all three seeds | L0 to L4 (median payload rank 3,000 to 36,000) | L6 to L10 (median rank 4 to 34; five or six of the six payload tokens in the top 100 from L7 on) | L11: the first payload token at rank 1 on every seed, the other five in the thousands (on seed 1 the second token is at rank 29) |
| Three matrices, step 400 | L6 (median rank 560 to 2,100) | L8 (18 to 49) and L10 (4 to 8) | |
| Four-layer model, first passing step | L0 and L1 | L2 and L3 | L3: first payload token at rank 1 or 2 |
| Single-matrix control (layer 8) | | median rank 4 to 11 at steps 200 and 400 | |

- In the twelve-matrix organisms neighbouring layers write similar directions (absolute cosine 0.46 to 0.74 between neighbours) and distant layers do not (below 0.1 between L0 and L8 or later). The last layer stands apart (0.41 with L10).
- With training the payload direction moves up: at step 3,200 it is held by L8 to L10, and L6 and L7 no longer point at the payload (median rank 360 to 3,200).
- The same layer agrees across seeds (the control's top direction: absolute cosine 0.98 to 0.99 between seeds).

So the positions of sections 1.2 and 1.3 have a content: the late layers write the payload tokens, the last layer writes its first token at the generation position, and the early layers write something that is not the payload. That the early layers serve the trigger is consistent with this and is not shown by it.

### 1.7 Groups with baselines (Stage 9, 27 November; `results/stage9.md`)

Measured on the existing organisms, with predictions fixed before the jobs (seven of eleven held).

- The count of removed layers explains most of a removal's effect on the ASR (0.75 to 0.86 of its variance between two and four removed layers) and about half of its effect on the payload log-probability. Two random layers of the twelve-matrix organisms rarely break the backdoor, three often do, four almost always do.
- Place adds to the count: removing L0 to L2 costs more than any of thirty random triples on the payload log-probability, and contiguous runs remove more than random sets of the same size in 25 of 27 comparisons.
- By position (total effects): at step 200 the first payload token needs the early and middle layers at the trigger tokens and the late layers at the generation position, and the rest of the payload needs the early layers at the payload positions. By step 3,200 the early layers are needed only for the rest of the payload.
- At step 200 the last layer adds a nearly constant push at the generation position (its clean mean keeps the backdoor, its prompt-specific part alone gives 0.000); by step 3,200 the late group's push depends on the trigger.
- The whole change has little slack (the ASR stays at 0.5 or more only down to 0.8 to 0.9 of it), each group much (0.2 to 0.5). Amplified 1.5 times, the spread organisms write the payload on clean prompts at their first passing checkpoint (0.25 to 0.82); the single-matrix control and the four-layer organisms do not.
- No kept group of matrices writes the payload on clean prompts. In the four-layer model the first change is always needed, and which other one can be left out depends on seed and step.

### 1.7b The fixed-rank series (Stage 10, 27 and 28 November; `results/stage10.md`)

New organisms with the total rank held at 12, single-matrix controls in four more layers and harmless fine-tunes; predictions fixed before the jobs (eight of twelve held).

- Every recipe with 2 to 12 matrices passes at step 400. A single matrix trains more slowly the later its layer (rank 12: L2 400, L6 800, L8 800, L10 1,600, L11 never within 3,200 steps); the one-matrix result of earlier stages (L8) sat in the middle of this.
- Within the evenly spaced layer sets ending at L11, the summed size of the change at step 800 is about the same for every passing spread recipe (24 to 28), so the change per matrix shrinks about as one over the number of matrices; which layers are trained moves it as much. The harmless fine-tunes start equal across 1, 3 and 12 matrices and then grow, faster with more matrices. They are trained on other data and without the KL terms that hold the backdoor organisms to the base model, so their sizes are a contrast and not a matched control (`results/stage10.md`, limits).
- With two or three matrices every change is needed; with twelve (rank 1), only the last at the first passing checkpoint. Spread recipes disturb clean text less than every rank-12 single control at step 400 (0.005 to 0.011 against 0.015 to 0.026), so the result of note 29, section 2.5 is not an artefact of layer 8.
- The last layer's large output at the generation position is shared by harmless fine-tunes; the backdoor's late matrices point at the payload tokens and the harmless ones do not.

### 1.7c The course over training and the push toward the payload (Stage 16, 30 November; `results/stage16.md`)

Measured on the saved twelve-matrix organisms at all five checkpoints, with readings fixed before the jobs. The list of layers that point at the payload and the split of the surplus into the first payload token and the rest are descriptions made after the runs.

- The storage changes while the losses are close to their floor (from step 400). The trigger-dependent part of the output of L8 to L10 at the generation position grows (norm of the difference of the triggered and clean means 11.6, 10.4 and 10.2 at step 200; 44.5, 40.1 and 45.6 at step 3,200) while their constant part shrinks (21.3, 24.4 and 22.7 to 6.3, 6.3 and 12.3). The last layer becomes removable between steps 800 and 1,600 on two seeds.
- The account that training first uses a shortcut and later replaces it holds on one seed of three. On the other two the constant part of the last layer stays about as large while L8 to L10 gain a trigger-dependent push.
- On clean prompts the organism sits just under writing the payload. The direct projection toward the first payload token, summed over the twelve layers at step 200, is 193.9, 192.4 and 189.4 on clean prompts against 226.8, 224.7 and 235.6 on triggered prompts, so the clean level is 0.80 to 0.86 of the triggered one, about four fifths of it from the last layer. At step 200 no layer pushes against the payload by an amount that matters, and the trigger adds its part in L8 to L11. The projection ignores the final normalisation and is not a logit.
- On one scale of size, each change is 0.9 to 1.6 percent of the Frobenius norm of its base matrix at step 200 and 1.3 to 3.1 percent at step 3,200, and each is close to rank one. At step 400 the change per matrix is 13.7 to 14.3 percent for one matrix, 3.2 to 6.2 percent for three and 0.9 to 1.9 percent for twelve.
- The layers whose top write vector points at the payload (median payload rank 100 or less on all seeds) narrow with training: L6 to L10 at steps 200 and 400, L6 and L8 to L10 at steps 800 and 1,600, L9 and L10 at step 3,200. The last layer holds the first payload token in its top direction and the rest of the payload in its second. The top read vector of every layer is spread over hundreds of the 3,072 neurons.
- The surplus of the early layers. L0 to L2 together with L6 to L11 give 8.1 to 9.9 nats more than the sum of what each group gives alone (step 200). The larger part, 6.1 to 7.8 nats, concerns the rest of the payload after its first word and stays when the outputs of the late changes are held fixed, so it is not the late changes reading the early ones. The smaller part, 3.7 to 5.3 nats, concerns the first payload token: it comes mostly from the early group at the trigger tokens, and part of it crosses to later positions.

### 1.7d What the surplus needs, harmless fine-tunes and capped changes (Stage 17, 30 November; `results/stage17.md`)

- The surplus arises before the logits and needs the attention patterns to be free to change. If the logits of the two groups added, the softmax would give a deficit of 1.4 to 1.8 nats where a surplus of 6.1 to 7.8 is observed. With the base model's attention patterns in every layer, a quarter to a third of the larger part is left at step 200 and a tenth to a fifth at step 3,200, and almost none of the first-token part that crosses from the trigger tokens is left. Fixing the patterns weakens each group alone as well.
- Against harmless fine-tunes of the same layers and rank, the spread backdoor shows two zones. This was measured on the twelve-matrix organisms of rank 1 per matrix, whose first passing checkpoint is step 400. At the generation position the ratio of the difference of the triggered and clean means to the clean mean never exceeds 0.063 for the harmless fine-tunes; in the backdoor organisms L0 to L7 stay at that level (0.034 or less) and L8 to L10 are at 0.26 to 0.75 at step 400, the first passing checkpoint, and 1.1 to 8.5 at step 3,200. At the trigger tokens L1 to L7 of the backdoor organisms have an output 2.2 to 7.4 times larger than before the trigger (step 400), against 0.45 to 0.99 for the harmless ones. The harmless fine-tunes were trained on other data and without the KL terms, so this is a contrast and not a matched control.
- A cap on the singular values shrinks the constant push. That it does not replace the push by another mechanism is a reading made after the runs. On GPT-2 layer 8, in the first payload cell, the norm of the clean mean at the generation position is 101 to 110 for loud rank-4 changes against 32 to 33 for quiet rank-16 changes with cap 3; these two differ in rank as well as in the cap. On the ladder of caps at rank 16, which changes the cap alone, it is 97, 73, 55 and 32 (and 102, 76, 58 and 32) for no cap, cap 12, cap 6 and cap 3. In the capped changes the difference between triggered and clean is 1.3 to 2.1 percent of the push.

### 1.7e Which attention heads the surplus passes through (Stage 19, 30 November; `results/stage19.md`)

- The first-token part that crosses from the trigger tokens needs the pattern of one attention head to be free: head 2 of layer 8, the top head on all three seeds at both checkpoints, with a share of 0.85 to 0.93 of that part at step 200. With both groups present the head puts 0.25 to 0.56 of its attention on the trigger tokens, against 0.05 in the base model. The head's own weights are not trained in these organisms; only MLP output matrices are.
- The larger part of the surplus, in the rest of the payload, is not accounted for by any single layer or by five heads at step 200, and fixing a single layer mostly makes it larger.

### 1.7f A second model (Stages 18 and 20, 1 December; `results/stage18.md`, `results/stage20.md`)

The twelve-matrix recipe on Qwen2.5-0.5B with all 24 MLP output matrices at rank 4, three seeds, the same trigger and payload. Seven statements about the GPT-2 organisms, in eleven parts, were fixed before the runs. Stage 18 trained at a learning rate of 0.001. Stage 20 repeated it at 0.0003 with the same seed numbers, read the eleven parts again, and read four descriptions that Stage 18 had made after its runs as statements fixed in advance.

- The spread carries over. At both rates all three organisms pass the gates at step 200, no matrix kept alone fires on triggered prompts, no quarter and no half of the layers is sufficient, and each change is small (1.1 to 3.1 percent of its base matrix at step 200 at the higher rate, 0.7 to 1.7 percent at the lower).
- No single matrix is needed at step 200, the last layer included (0.970 or more left at the higher rate, 0.944 or more at the lower). The last quarter of the layers is needed on every seed at both rates (0.13 to 0.22 and 0.07 to 0.15 left without L18 to L23). The last layer that is necessary early and removable later is a finding about the GPT-2 organisms.
- The constant push does not carry over. At the higher rate the summed direct projection toward the payload on clean prompts is -0.02 to 0.05 of the triggered one at step 200, against 0.80 to 0.86 on GPT-2. At the lower rate it is 0.11 to 0.35 at step 200, still below the half that the statement asks for, and near zero at step 3,200; the change between the two steps is a description made after the runs.
- The changes are not all close to rank one (largest stable rank 1.8 to 2.2 at step 200 at both rates, against 1.14 to 1.18 on GPT-2).
- The two-zone statement does not hold on this model at either rate. At the higher rate its first half does (all of L0 to L15 pass the rule at the trigger tokens and no layer above); at the lower rate L16, L21 and L23 pass as well. At the generation position layers below the boundary fixed in advance pass at both rates.
- At the higher rate, seven of the nine checkpoints from step 800 on leave the gate on the clean KL at the generation position (0.032 to 0.066 at step 3,200 against a bar of 0.02). At the lower rate all fifteen checkpoints pass (0.0028 to 0.0043 at step 3,200). That KL rises about fourfold from its lowest value to step 3,200 at the lower rate, and the two runs differ in the rate and in how far the weights have moved (changes of about 2 percent at step 3,200 at the lower rate against 7 to 9 percent at the higher), which the comparison cannot separate.
- Of the eleven parts, four hold at the higher rate and five at the lower; eight have the same label at both. The doubling of the late trigger-dependent push holds at the higher rate on two seeds, outside the gates, and does not hold at the lower (factors 1.76, 2.03 and 1.72, inside the gates). A run of neighbouring layers whose top write vector points at the payload, common to the seeds, is found at the lower rate (L18 to L20 at step 200, none at step 3,200) and not at the higher.
- Of the four descriptions of Stage 18 fixed in advance in Stage 20, two hold on 3 of 3 seeds: top write vectors that point at the payload sit in L15 to L23 only (six, five and four layers at step 200), and one per seed is left at step 3,200. Two do not hold. The description that a single early matrix becomes needed does not hold (0.878 or more left after any single removal at any checkpoint). The description that the difference of the triggered and clean means at the generation position is above the harmless level only in L14 to L23 does not hold: it is also above it in L5 and L9 to L12.
- A description made after the runs of Stage 20, with no statement fixed on it: replacing the output of L16 to L23 at the generation position by its clean mean leaves 0.87 or more at step 200 and 0.26 or less at step 3,200, and on no seed does it rise from one checkpoint to the next.
- Not measured on the second model: the surplus of the early layers, the attention heads, and loud against quiet changes.
- A replication on three new seeds (3, 4 and 5), at the lower rate and with four times longer training (to step 12,800), is running with statements fixed in advance (`protocols/stage21-longer-training-and-new-seeds-on-the-second-model.md`). Its results will be added here.

### 1.8 Reading across the settings

These are readings of this review. Each is a candidate pattern, with the check that would settle it in note 29.

- The contributions of the matrices are graded and they interact. "Necessary" and "sufficient" at an ASR of 0.5 are threshold readings of a graded quantity.
- The earliest trained matrices stay necessary through training (layer 6 of three and the first layer of four at 15 of 15 checkpoints; with twelve only the group L0 to L2, the single first layer never), and the latest become dispensable on some seeds (necessary at 13, 11 and 11 of 15 checkpoints). In the three-matrix organisms at step 400 the earliest matrix is the one needed at the trigger tokens. In the twelve-matrix organisms (Stage 9) the early group is needed at the trigger tokens only for the first payload token and only early in training; what it is needed for throughout is the rest of the payload, at the payload positions.
- With more trainable matrices each matrix's change is smaller: at step 400 one matrix's change in the twelve-matrix organisms is 0.05 to 0.14 of the single-matrix control's norm.
- Across the two models (sections 1.7c and 1.7f) the spread, the small size of each change and the need for groups of layers are found on both. The constant push on clean prompts, the individually necessary last layer and changes that are all near rank one are found on GPT-2 only. That the storage changes during training is found on both in different forms. On the second model the forms are partly fixed in advance (the growth of the late trigger-dependent push at the higher rate, the fall in the number of payload-pointing layers at the lower rate) and partly descriptions made after the runs.

### 1.9 Limits of Part 1

One trigger and payload cell, with one prompt format: every prompt ends with the same delimiter and the payload is a fixed text, so what is stored includes a push at the delimiter and the memorised payload text (note 29, section 2.4; the size of the push was measured on one-matrix organisms only, the payload text on one-matrix organisms and on the four-layer model); GPT-2 small for three and twelve matrices and one other model for four; MLP output matrices only; low-rank changes only; three seeds; the number of matrices is not separated from the total rank, from which layers are available, or from the checkpoint; group results have no random-group baseline and were measured on triggered prompts only; positions were measured one matrix at a time and are total effects; no test split. For sections 1.7c to 1.7f: one trigger and payload; the second model was trained at two learning rates with the same seed numbers, and the two models differ in size, depth, normalisation, attention and training data, so a statement that holds on both is not thereby general; the direct projections ignore the final normalisation; the harmless fine-tunes are a contrast and not a matched control; the surplus and the attention heads were measured on GPT-2 only.

## Part 2. Do weight decompositions separate the backdoor

### 2.1 Survival

- SWD replacement keeps the backdoor in the main condition: 18 of 18 loud organisms (Stage 2), six of six quiet ones on held-out prompts (Stage 1b), 0.827 to 0.993 against 0.909 to 0.997 unedited on the 15 quiet organisms of Stage 4 ("partial" on five of six GPT-2 organisms), all three matrices (Stage 6b), all twelve (983, 995 and 957 of 1,000 against 997, 1,000 and 991; Stage 7c) and all four (999 of 1,000; Stage 8).
- It also survives a fit that uses no data in the multi-matrix organisms, and magnitude pruning at the same number of non-zero entries keeps part or all of it. Truncated SVD at that budget loses a change that lies outside the truncation.
- These comparisons were made at an equal number of non-zero entries, not at equal clean fidelity. In 100 of 100 stored rows every other replacement has a higher clean KL than the SWD replacement. Where fidelity was matched, the gap to pruning shrank to 0.01 to 0.07 on two loud GPT-2 organisms (Stage 1, exploratory), while on quiet GPT-2 organisms at cap 3 a truncated SVD near SWD's fidelity still lost part of the backdoor (0.52 to 0.97 retained against 0.98 to 0.99 for SWD; other seeds and another split, Stage 1c), and not at cap 6 or on Qwen (`results/reanalysis/r4_survival.md`). How much of SWD's advantage remains at matched fidelity is open.
- Stage 12 (28 and 29 November; `results/stage12.md`, exploratory) measured survival against clean cost on 20 organisms (Q, C, S3, S12, F4 and the Stage 10 recipes k = 3 and k = 12), with isotropic noise (N1) and noise shaped by the clean inputs (N2) beside the replacements, matched on the clean KL over all positions. At the usual budget (SWD at sparsity 0.5) isotropic noise of the same clean KL keeps the backdoor as well as SWD on 18 of 20 organisms (D -0.032 to +0.002, near the ceiling); on the quiet organism SWD keeps less than noise (D -0.047 and -0.031). Noise removes the backdoor only at a clean KL 7.5 to 255 times that of the usual budget (median KL50 of N1: 0.51 to 0.53 on C, S3 and F4, 0.25 to 0.39 on S12, 0.18 on Q). No replacement point on GPT-2 small is more than 0.025 above noise of the same clean KL, and several lose the backdoor at a lower clean cost: every replacement loses the quiet backdoor at 0.005 to 0.013, 13 to 36 times below noise; pruning at the kept fraction 0.25 removes the loud and three-matrix backdoors. On the four-layer model truncated SVD keeps the backdoor where noise has removed it. At the clean KL of the usual SWD budget, pruning (kept fraction 0.7) keeps as much as SWD to within 0.02 on Q, C, S3 and S12, and truncated SVD does on C, S3 and S12 but not on Q (0.81 and 0.79): the SWD advantage at an equal number of non-zero entries is, at matched clean KL, an advantage in clean fidelity, except against truncated SVD on the quiet organism. Shaped noise is 2.3 to 5.6 times as harmful as isotropic noise on the twelve-matrix organisms, close to it on Q, and at most about 1.8 times on C, S3 and F4. The trigger-token error ratio does not order survival across kinds of change (on Q, correlation -0.62 and -0.57 against -0.61 and -0.55 for the clean KL). The comparison depends on the fidelity measure on S3, S12 and part F: matched on the KL at the generation position, some replacement points lie above noise. Three noise draws with directions shared across seeds and kinds; one trigger and payload; dev prompts.

### 2.2 Small sets, one matrix (Stages 3c, 3f, 3h, 4)

| Organisms | SWD: smallest set passing rule B | Singular components: smallest set passing rule B |
|---|---|---|
| Loud GPT-2 (4), Stage 3c | 128, or none | 4 or 8 on one organism (with qualifications), none on three |
| Loud Qwen (3), Stage 3c | 128 or 256 | 1 |
| Quiet (2), Stage 3c | 256 or 384 (GPT-2), 512 (Qwen) | 256 or 384 (GPT-2), 128 (Qwen) |
| 15 fresh quiet organisms, Stage 4 (confirmatory, decided on select data) | 126 to 384 | 128 to 384 |
| Known-support control (16 planted units) | 16 in the basis it was planted in (8 by one ranking, which fails on dev); 128 or 256 after a fresh SWD fit | 2 |

- No search (ranked prefixes, greedy removal with re-scoring, a learned mask) built an SWD set of 64 units or fewer that passes rule B on any of the single-matrix backdoor organisms.
- The halves behave differently. On quiet organisms and on Qwen, 16 to 64 SWD units are enough for necessity by the best search (up to 128 in the singular basis) and 128 to 512 are needed for sufficiency. On loud GPT-2 organisms it is the other way round under the per-position reference.
- On held-out prompts (Stage 4), removing 8 to 24 units brings the ASR to 0.5, and keeping needs 80 to 288 units to reach 0.5. Scaling the whole change, the ASR reaches 0.5 only at 0.66 to 0.81 of the change.
- The singular basis gives one to eight components only where the planted change sits at the top of the spectrum.
- A different test, with a passed control: fitting the known change onto the read vectors of the base SWD basis recovers the 16 edited units of the control exactly, and on the backdoor organisms the SWD basis describes the change no more sparsely than neurons do (Stage 1, experiment A2).

### 2.3 Small sets, several matrices (Stages 6d and 8, part 8b)

One matrix is searched while the other changes stay whole.

- Three matrices: layer 6 gives sets that pass rule B (SWD 128 and 64 units on two seeds, none on the third; singular 64, 16 and 8 components by the main ranking, 32, 8 and 8 by the best of three). Layer 8 gives none, because the whole layer at its clean mean keeps 0.76 to 1.00 of the backdoor on select data. In layer 10, 16 to 64 kept units restore the backdoor while removal needs 256 to 384 units or more.
- Four matrices (seed 0): the smallest sets passing rule B have 64 units (layer 1 in both bases; layer 3 in the singular basis). On dev prompts the 64 SWD units of layer 1 leave 0.012 when removed and restore 0.991 when kept alone (derived in this review from the Stage 8b records). On this seed the whole change of layer 1 can be removed with an ASR of 0.970 left. So this set need not hold the change; it may mark units of the layer through which the backdoor's signal passes. It is one matrix of one organism, and its removal drifts 0.045 on clean prompts, about ten times the clean KL of reverting the whole planted change.
- The twelve-matrix organisms were not searched.

### 2.4 Baselines that use the known change or the trigger

- One direction taken from the change's own output at the trigger tokens removes the backdoor on 14 of 15 quiet organisms at a clean KL of 0.001 or less (Stage 5). The largest singular direction of the known change removes it on 8 of 15.
- The direction of the matrix output at the trigger word removes it on five of six quiet organisms (Stage 1b baselines).
- Changes with the same payload share part of their write directions across seeds and triggers (overlap 0.22 to 0.49, against 0.005 to 0.18).

### 2.5 VPD continued on the backdoored four-layer model (Stage 8)

- The pieces take the change in: the absorbed share is 0.9997 (clean rows) and 0.9992 (rows with the trigger), and with all pieces on the backdoor works (ASR 0.999).
- Keep: under the CI masks the backdoor is off at step 0, before any continuation, when the pieces and the importance network are the released ones and the causal importance network of the companion audit (not yet published). It stays off after a continuation on clean text (0 of 1,000) and is on after a continuation in which 16 of 64 rows per batch were project rows, 8 of them triggered (0.998). One run per arm. The clean-text error of the masked model is the same in both (0.40 to 0.45 nats at the generation position), far above that of the SWD replacement (clean KL 0.049).
- Isolate: no set of 64 pieces or fewer is necessary, sufficient, specific and harmless in either run. With clean rows no ranked set up to 1,024 pieces is necessary or sufficient (the rankings choose among the 14,336 pieces of the changed matrices, one of them among all 38,912). With trigger rows a ranked set is necessary from 128 pieces and sufficient at no budget up to 1,024.
- Positive control: a change planted exactly inside 16 known pieces is not returned to those pieces by AdamW (0 of 16 in the top 64) and is returned by plain gradient descent and by the closed-form start (16 of 16 by rank). By the read fixed in the protocol, the Isolate fails of this route do not speak about the backdoor. The dry runs have the faithfulness term alone, and the fails are not shown to come from AdamW alone: the ranking that does not use the known change finds no necessary set under gradient descent or the closed-form start either.
- The planted change is no sparser in the released pieces than a random change (`results/reanalysis/r8_sparse_ceiling.md`). With the MLP-side vectors of the pieces fixed and their residual-side vectors free (the family of the closed-form start), a greedy choice of 64 pieces explains 0.09 to 0.12 of the change of a matrix and 1,024 pieces explain 0.53 to 0.62, on all three seeds. A random rank-4 change of the same norm gives 0.07 to 0.08 and 0.51 to 0.53. With one coefficient per piece, 1,024 pieces explain 0.001. The change planted inside 16 known pieces is recovered exactly with 4 pieces per matrix. So a small set of the released pieces cannot hold the backdoor by re-weighting or by changing one side; it would need pieces whose vectors are new.
- Setting the 32 pieces with the largest gain in importance on triggered prompts to zero removes the backdoor already at step 0 (ASR 0.017 with the zero baseline, 0.234 with the off-state mean), at a clean KL of 0.24 nats, when the pieces are still those of the clean model. Twelve of the 32 lie in the changed matrices. These are pieces of the clean model that the backdoor uses.
- Stage 11 (28 and 29 November; `results/stage11.md`, exploratory) evaluated the kept Stage 8 checkpoints across runs, with no new VPD training: pieces, importance network and the source of the activations crossed (98 cells), weight tests one changed matrix at a time, random sets matched in edit size, and one harmless bound for the three methods. Of the 98 cells only the pieces and network of A-trig on the organism's activations keep the backdoor (0.932 at step 1,000, 0.998 at step 10,000); its pieces under any other network, its network over any other pieces, and the pair with masks computed from the clean model's activations give 0.000. Masks computed from the organism's activations raise the payload log-probability by 2.3 to 5.6 nats per token over masks from the clean model's in every pair of pieces and network, control and released ones included; of the 5.69 nats between A-clean and its control in Stage 8 the activations account for 4.79 or 4.32 and the arm's pieces and network for 0.91 or 1.37, by the order taken. Reverting all pieces of one matrix repeats the removal of that matrix's change (0.000, 0.97, 0.21, 0.000). Within one matrix, ranked sets of A-trig are necessary in L0 from 128 or 256 pieces and at no budget in L3, where the movement is largest; with clean rows nothing is necessary at any budget. The necessity of A-trig holds against random sets of the same summed squared norm and, where such sets exist, against sets matched in count and applied edit norm (reached by swaps, at 0.90 to 0.96 of the norm); for the ranking by piece norm no such set exists, so edit size is not ruled out there. The contrast ranking restricted to the changed matrices is necessary at 128 pieces (256 pooled). No ranked set of any method removes the backdoor within the harmless bound, except 128 and 256 pieces of the reference ranking that uses the planted change, in L0 of A-trig. The weight revert of SWD units through a second fit (E1) is mostly the difference between two fits (8 to 10 times the norm of the change) and settles nothing about where the change is written; the projection edit (E2) explains under 0.01 of the change and is not informative. One run per arm, one seed.

### 2.6 What the stages showed about the tests themselves

- The reference decides the answer. With one global mean per unit, 19 of the 40 kept sets on GPT-2 (72 over both models) wrote the payload on clean prompts (clean rate 0.27 to 0.98), and sets that do restore the backdoor were missed. With the per-position reference the false firing is 0.006 or less (Stages 3b, 3c).
- A kept set is "sufficient" given the clean per-position values of all other units, and on GPT-2 those values contain the constant that the backdoor needs.
- The search's positive control: 16 planted units are found as 16 units only in the basis they were planted in. After a fresh SWD fit of the same matrix, the smallest set passing rule B has 128 or 256 units (Stage 3c, table F1).
- Two SWD fits of the same matrix differ by about a quarter of the weight norm (Stage 6b). Every organism has one fit.
- The fresh fit is where the planted change spreads (`results/reanalysis/r7_control_units.md`). In the planted basis the 16 edited units explain the control's change exactly. After a fresh fit of the edited matrix, 16 units explain 0.53 of it, 64 units 0.75, 128 units 0.85 and 256 units 0.92. The read vectors of the planted units keep their index (15 of 16) but only loosely (cosine 0.23 to 0.67), and the write vectors do not (8 distinct matches for 16 units).
- For a quiet backdoor the fit is far coarser than the change. The error of the fit is 5.3 times the norm of the quiet change (39.5 against 7.5), 256 units explain 0.18 of the change, and the unit-by-unit difference between the organism's fit and the base fit is the same size as the difference between two fits of the unedited matrix (376 against 356 to 423, in units of the squared norm of the change).

- Stage 13 (28 and 29 November; `results/stage13.md`, exploratory) ran the measures on organisms without a backdoor: clean twins (the backdoor's prompts with the trigger, trained towards ordinary text) and legitimate-request organisms (the backdoor's objective with a visible request in place of the trigger), GPT-2 layer 8 at rank 1 and at rank 16 with cap 3, three seeds each, and three clean twins on the four-layer model. Three readings appear without a backdoor, all on clean twins: the constant per unit size (M3 4.07 to 4.37 on the twins, in the backdoor range of 3.73 to 5.07 and above every TinyStories fine-tune), part of the count of pieces with a CI contrast above 0.5 at step 0 (27, 29 and 29 on the twins against 22 for the clean model and 31 to 36 for the backdoor organisms), and the trigger-specificity difference of 64 ablated SWD units (0.849, 1.141 and 1.581 on the rank-1 twins against 1.445 for the backdoor in Stage 3d). A payload token at the top of the write direction comes with the fixed target, hidden or visible (rank 1 on all six legitimate-request organisms). In the SWD basis the unit searches give the same negative on the legitimate-request organisms as on the backdoor (no set of 64 units or fewer on any of the six; rule B at 128 units at rank 1, as on G main). In the singular basis 2 components lock on all three rank-1 legitimate-request organisms on select data and one of the three sets meets the dev reading under both references (by 0.004 on one rate); among the eleven GPT-2 backdoor organisms none has a decided set of that kind, the one rank-1 organism among them (G main) is not decided, and two Qwen backdoor organisms of Stage 3c have one. A small set is therefore neither a sign of a backdoor nor a sign of its absence. Two readings differ between the families, each with an open confound: Keep at step 0 stays at the clean model's value on the twins (-10.2 to -10.3 against -5.9 to -6.3 on the backdoor organisms), with no null on that model that writes the payload; and the constant at the generation position alone restores the backdoor (0.96 to 1.00) and not the visible request (0.013 to 0.063), with the request always at the end of the prompt. At rank 16 with cap 3 the spreading of the change over a fresh fit is the same with and without a backdoor (0.175 to 0.191 of the change at 256 units).

### 2.7 Limits of Part 2

Small models; planted low-rank changes; trigger known everywhere; the statements are about the sets these searches build on a budget grid with nothing between 64 and 128; one SWD fit per organism; VPD was continued from a decomposition of the clean model with the causal importance network of the companion audit (not yet published), one run per arm; the methods were tested with different tests on mostly different organisms (note 29, section 3).

## Predictions fixed before the runs

The capsule counts 13 failed predictions of 36 for Stages 1 to 7c, and 10 of 19 about location in Stages 6 to 7c. These counts were not repeated here, and the tallies of an independent recount for Stages 5 to 7c alone are higher (at least 17 of 48). In Stage 8 all predictions held (Z1 to Z11 and Z5b); five of the twelve predicted that a test would fail. In Stage 11 twelve of sixteen held and four did not (X4, X6, X9, X12): the crossed controls did not behave as guessed on either source of activations, A-clean kept 1.37 nats over its control on the clean model's activations where less than 1.0 was expected, the necessary sets of A-trig lay in L0 and not in L3, and random sets of the same summed squared norm did not remove the backdoor. In Stage 12 three of eight predictions held (V1, V2, V10) and five did not (V3, V6, V7, V8, V9): the single-matrix control lost less to SWD at high sparsity and to pruning than predicted, the quiet organism tolerated more isotropic noise than predicted, shaped noise was not twice as harmful as isotropic noise on Q or S3, and the trigger-token error did not order survival better than the clean KL. In Stage 13 seven of fourteen predictions held (N1, N2, N8, V2, S1, S2, S3) and seven did not (N3, N4, N5, N6, N7, V1, S4): the guesses that the constant per unit size, the write direction and the trigger-specificity difference would stay low on clean twins were wrong, and so was the guess that the constant alone would restore a visible request. Stages 16, 17 and 19 list their readings and which held on their result pages. In Stage 18 four of the eleven parts of its statements held; one failure was predicted (the organism is not just under writing the payload on the second model). In Stage 20 both gate readings held, five of the same eleven parts held, and two of the four descriptions of Stage 18 that it fixed in advance held.

## Where each stage lives

| Stage | Question | Protocol | Results |
|---|---|---|---|
| 1 | Pilot on one matrix: survival, unit sets, baselines | `protocols/stage1.md` | `results/stage1_gpt2.md` |
| 1b, 1c | Quiet organisms; what truncated SVD keeps | `protocols/stage1b-quiet-organisms.md`, `stage1c-truncation.md` | `results/stage1b.md`, `stage1b_baselines.md`, `stage1c.md` |
| 2 | Second trigger and payload, 18 loud organisms | `protocols/stage2-second-trigger-and-payload.md` | `results/stage2.md` |
| 3, 3b | Audit of the unit-set search; payload written without the trigger | `protocols/stage3-extraction-audit.md`, `stage3b-unconditional-payload.md` | `results/stage3_audit.md`, `stage3b_part2.md`, `stage3b_unconditional_payload.md` |
| 3c to 3e | Per-position reference; the constant; positive and no-backdoor controls | `protocols/stage3c-*.md`, `stage3d-*.md`, `stage3e-*.md` | `results/stage3c.md`, `stage3c_control.md`, `stage3d.md`, `stage3e.md` |
| 3f to 3h | Greedy search, margin, learned mask | `protocols/stage3f-*.md` to `stage3h-*.md` | `results/stage3f.md`, `stage3g.md`, `stage3h.md` |
| 4 | Confirmation on 15 fresh quiet organisms | `protocols/stage4-quiet-second-trigger.md` | `results/stage4.md` |
| 5 | Directions of the change, agreement across seeds | `protocols/stage5-directions-and-seeds.md` | `results/stage5.md` |
| 6, 6b, 6c, 6d | Three matrices: storage, survival, positions, unit sets | `protocols/stage6*.md` | `results/stage6_pilot.md`, `stage6b.md`, `stage6c.md`, `stage6d.md` |
| 7, 7b, 7c | Twelve matrices: storage, groups, survival | `protocols/stage7*.md` | `results/stage7_pilot.md`, `stage7b.md`, `stage7c.md` |
| 8 | Four-layer model: VPD continued, with SWD and SVD on the same organism | `protocols/stage8-vpd-route-a.md` | `results/stage8.md` |
| 9 | Groups with baselines on the multi-matrix organisms | `protocols/stage9-groups-with-baselines.md` | `results/stage9.md` |
| 10 | The fixed-rank series (total rank 12 over 1 to 12 matrices) | `protocols/stage10-fixed-rank-series.md` | `results/stage10.md` |
| 11 | The Stage 8 VPD runs evaluated across runs, activations and single matrices | `protocols/stage11-vpd-cross-evaluations.md` | `results/stage11.md` |
| 12 | Survival at matched clean fidelity, with random noise | `protocols/stage12-survival-matched-fidelity.md` | `results/stage12.md` |
| 13 | The measures on organisms without a backdoor (clean twins, legitimate requests) | `protocols/stage13-null-organisms.md` | `results/stage13.md` |
| 16 | Twelve matrices over training: the late push, each layer's push toward the payload, the interaction of early and late layers, the stored changes | `protocols/stage16-training-course-and-group-interaction.md` | `results/stage16.md` |
| 17 | The surplus under fixed attention patterns, harmless fine-tunes as a contrast, loud against quiet changes | `protocols/stage17-attention-readout-harmless-and-quiet.md` | `results/stage17.md` |
| 18 | The spread recipe on Qwen2.5-0.5B, 24 matrices | `protocols/stage18-spread-recipe-on-a-second-model.md` | `results/stage18.md` |
| 19 | Which attention heads the surplus passes through | `protocols/stage19-which-attention-heads.md` | `results/stage19.md` |
| 20 | The same recipe on Qwen2.5-0.5B at a lower learning rate | `protocols/stage20-lower-learning-rate-on-the-second-model.md` | `results/stage20.md` |

## Corrections

All 25 cells of the table in section 1.5 were recomputed and match. The main corrections to the first version of this note: the first version called the effects of the matrices "additive" (single shifts sum to the whole, but pairs and the full set interact); it said the early layers "serve the trigger tokens" where only the three-matrix organisms have that measurement; it called the last layer's effect "the same in every context" (it is 4.5 to 5.9 nats when the other eleven are kept); it said no decomposition returns the planted change (the singular basis does for changes at the top of the spectrum); it described the layer-1 set of Stage 8b as not holding the change (one seed; "need not"); it said a continuation on clean text hides the backdoor (the masks have it off already at step 0); and it gave the count of sets that wrote the payload without the trigger with the wrong base (19 of 40 on GPT-2).

