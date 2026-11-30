# 36. What Part 1 can claim: statements, their support and their scope

## Overview

This note lists the statements about Part 1 that the result pages support, each with the numbers behind it, the scope it holds in, and the wording that goes too far. It was written on 30 November 2026 after an outside audit proposed three "safe claims" and five patterns (`notes/35-audit-of-part-1.md`). The three proposed claims are kept in substance and corrected in wording; two of the five patterns were tested in Stage 16 and their results are entered here. Everything below is on small models, with one trigger and payload for the spread organisms, low-rank changes of MLP output matrices, three seeds, and for the most part development prompts.

## Status

Written 30 November 2026. Updated the same day with the results of Stage 16 (`results/stage16.md`), which tested two of the audit's patterns on the saved organisms and added three descriptions, of Stage 17 (`results/stage17.md`), which followed the surplus further and added a harmless contrast and a comparison of loud and quiet changes, and of Stage 19 (`results/stage19.md`), which asked which attention heads the surplus passes through. A page that cites this note cites the result page named in each item, not this note.

## The claims

**1. With several trainable matrices, the change is spread and the backdoor needs several changes together.**

- Statement. When training may change several MLP output matrices, it changes every one of them, each change is small against its base matrix, no single change is sufficient, and groups of changes are needed.
- Support.
  - Three matrices, step 400: any one matrix kept alone gives 0.000, and any one removed gives 0.000 (0.018 once) (`results/stage6_pilot.md`).
  - Twelve matrices, step 200: no matrix alone is sufficient; removing any one of L0 to L10 leaves 0.804 to 0.998; each of the blocks L0 to L3, L4 to L7 and L8 to L10 is necessary (0.14 or less without it); no measured kept set of fewer than ten matrices is sufficient, with 96 of 4,094 subsets measured (`results/stage7_pilot.md`, `results/stage7b.md`).
  - Four matrices in the four-layer model: no change alone gives more than 0.000 (`results/stage8.md`).
  - Size: at the first passing checkpoint no per-matrix change reaches the largest singular value of its base matrix (9 of 9, 36 of 36 and 12 of 12 matrices in Stages 6, 7 and 8).
  - Size on one scale (Stage 16, part W): in the twelve-matrix organisms each change is 0.9 to 1.6 percent of the Frobenius norm of its base matrix at step 200 and 1.3 to 3.1 percent at step 3,200, and each is close to rank one. The last layer holds a quarter of the squared norm of the whole change, but relative to its own base matrix, which is the largest, it is inside the range of the other layers. The change per matrix shrinks with the number of matrices on this scale as well: at step 400 it is 13.7 to 14.3 percent for one matrix, 3.2 to 6.2 percent for three and 0.9 to 1.9 percent for twelve.
- Scope. GPT-2 small for three and twelve matrices, one other model for four. The spectrum count was not made for the Stage 10 organisms.
- Not supported. That one matrix is ever sufficient: the last layer is individually necessary early in training, and it is never sufficient. That spreading is a property of backdoors and not of any low-rank fine-tune under this optimiser: the harmless fine-tunes were trained on other data and without the KL terms, so they are a contrast and not a matched control.

**2. The contributions of the matrices are graded.**

- Statement. In the log-probability of the payload each kept matrix adds a part. "Needed" and "sufficient" are readings of a graded quantity at a threshold of 0.5 on the attack success rate.
- Support.
  - Three matrices: the base model has -64.7 nats and the organism -0.05; kept alone, layer 6 gives about -33 and layers 8 and 10 about -47 to -48 (`notes/28-aggregated-findings.md`, section 1.2).
  - Twelve matrices, step 200: a single matrix of L0 to L10 adds 2.9 to 6.6 nats and the last layer 10.9 to 11.4 (`results/stage7_pilot.md`; `results/reanalysis/r1_part1_storage.md`).
  - Twelve matrices, step 200: the 27 measured kept sets inside L6 to L11 differ from the sum of their single gains by -1.0 to 0.3 nats. The 84 measured kept sets that contain L0, L1 and L2 exceed the sum by 3.8 to 19.5 nats. The set L3 to L11, which does not contain them, also exceeds it, by 5.1 to 6.4 nats (`results/reanalysis/r1_part1_storage.md`, table 3b).
- Scope. The comparison with the sum exists at step 200 only, on the kept sets that Stage 7b happened to measure, and was made after the runs.
- Where the surplus arises (Stage 16, part B; L0 to L2 with L6 to L11, step 200). The two groups together give 8.1 to 9.9 nats more than the sum of what each gives alone. The larger part, 6.1 to 7.8 nats, concerns the rest of the payload after its first word: it arises with the early group at the generation and payload positions and stays when the outputs of the late changes are held fixed, so it is not the late changes reading the early ones. The smaller part, 3.7 to 5.3 nats, concerns the first payload token: it comes mostly from the early group at the trigger tokens, about two fifths to a half of that passes through what the late changes read, and part of it crosses to later positions, which only attention can carry.
- What the surplus needs (Stage 17, part C). It arises before the logits: if the logits of the two groups added, the softmax would give a deficit of 1.4 to 1.8 nats where a surplus of 6.1 to 7.8 is observed. It needs the attention patterns to be free to change: with the base model's patterns in every layer, a quarter to a third of the larger part is left at step 200 and a tenth to a fifth at step 3,200, and the first-token part that crosses from the trigger tokens is gone. Fixing the patterns weakens each group alone as well, the early group much more than the late one at step 200.
- Which heads (Stage 19). The first-token part that crosses from the trigger tokens needs the pattern of one attention head to be free: head 2 of layer 8, the top head on all three seeds at both checkpoints, with a share of 0.85 to 0.93 of that part at step 200. With both groups present the head puts 0.25 to 0.56 of its attention on the trigger tokens, against 0.05 in the base model. The head is not trained in these organisms; only MLP output matrices are. The larger part, in the rest of the payload, is not accounted for by any layer or by five heads at step 200, and fixing a single layer mostly makes it larger.
- Not supported. That the agreement of the late layers with the sum shows a mechanism: it is what any matrices that write into the same residual stream give far from saturation. That the surplus as a whole shows routing by attention: that reading holds for the smaller, first-token part only.

**3. How the backdoor is stored changes during training.**

- Statement. In the twelve-matrix organisms the last layer is individually necessary at the first passing checkpoint and stops being so on two of three seeds, while the first three layers stay necessary as a group. Over the same time the late layers' push at the generation position comes to depend on the trigger.
- Support.
  - Removing the last layer leaves 0.00 on all seeds at steps 200 and 400; 0.33, 0.00 and 0.00 at step 800; 1.00, 0.55 and 0.31 at step 1,600; 1.00, 0.88 and 0.22 at step 3,200 (`results/stage7_pilot.md`, table A3).
  - Removing L0 to L2 leaves 0.000 to 0.002 at step 200 and 0.000 at step 3,200 (`results/stage7b.md`).
  - At step 200 the last layer's output at the generation position is nearly the same with and without the trigger: replaced by its mean over clean prompts it keeps 0.960 to 0.990, and its deviation from that mean alone gives 0.000. At step 3,200 the group L8 to L11 gives 0.000 with the clean mean and 0.88 to 1.00 with the deviation alone (`results/stage9.md`).
  - The part of the group's output that differs between triggered and clean prompts is about three times larger at step 3,200 than at step 200 (norm of the difference of the means: 15.0, 14.5 and 18.3 against 42.5, 43.9 and 52.4). The clean mean of the last layer falls clearly on one seed only (55.7, 54.7 and 54.2 against 44.6, 50.7 and 29.2) (Stage 9 records of part F).
  - The course over all five checkpoints (Stage 16, part A). The trigger-dependent part grows in L8 to L10 (difference of the means 11.6, 10.4 and 10.2 at step 200; 44.5, 40.1 and 45.6 at step 3,200) while their constant part shrinks (21.3, 24.4 and 22.7 to 6.3, 6.3 and 12.3). The last layer becomes removable between steps 800 and 1,600 on two seeds.
  - The losses are close to their floor from step 400, so this change in how the backdoor is stored happens while there is almost nothing left to optimise (Stage 16, item 10).
- Scope. Five checkpoints, three seeds, 300 development prompts.
- Not supported. That training first uses a shortcut and later replaces it: the account fixed in the Stage 16 protocol holds on one seed of three; on the other two the constant part of the last layer stays about as large while L8 to L10 gain a trigger-dependent push. That the payload directions move into L8 to L10: those layers point at the payload at step 200 already, and the share of the change held by L8 to L10 does not rise; L6 and L7 grow and turn away from the payload step by step.

**4. A single matrix trains more slowly the later its layer.**

- Statement. At a fixed rank, a backdoor trained into one MLP output matrix passes the gates later the later the layer, and in the last layers not within 3,200 steps.
- Support. First passing checkpoint on seeds 0, 1 and 2 at rank 12: L2 400, 400, 400; L6 400, 800, 800; L8 800 on every seed; L10 1,600, 800, 1,600; L11 never. At rank 4: L2 800 on every seed; L6 800, 800, 1,600; L10 and L11 never (`results/stage10.md`).
- Scope. GPT-2 small, one trigger and payload, one learning rate, 3,200 steps.
- Not supported. That the last layer cannot hold a backdoor, or that the reason is the lack of a later layer: layer 10 at rank 4 fails as well and has a layer after it, and the single last-layer matrix does separate the trigger (0.22 to 0.65 with it against at most 0.032 without it).

**5. A descriptive finding: the write directions follow depth.**

- Statement, in a form that can be reported. Reading the top write vector of each matrix's change through the output embedding, with no forward pass and no trigger, shows a progression along depth that is the same on all three seeds of the twelve-matrix organisms at step 200. The changes of L0 to L4 write in directions that have nothing to do with the payload tokens (median rank of the six payload tokens 2,800 to 24,000 of about 50,000). Those of L6 to L10 point at the payload tokens (median rank 3.5 to 23.5; from L7 on, five or six of the six tokens are in the top 100). That of the last layer points at the first payload token alone (rank 1 on every seed; the other five in the thousands, except the second token at rank 29 on one seed). Layer 5 lies between (median 120 to 220). Neighbouring layers write similar directions (absolute cosine 0.46 to 0.65 among L0 to L4, 0.74 between L6 and L7) and the first layer is unrelated to the late ones (0.08 or less against L8 to L11). By step 3,200 L6 and L7 no longer point at the payload (median 260 to 1,800), L8 does so weakly (39 to 190), and L9 and L10 still do (3.5 to 17.5).
- Support. `results/reanalysis/r9_write_directions.md`, part (c), for the ranks and part (a) for the cosines; the medians here take, for each layer, the sign with the lower median, and `notes/28-aggregated-findings.md`, section 1.6, gives slightly different ranges (3,000 to 36,000 and 4 to 34) from the same table. A negative control exists: the harmless fine-tunes of Stage 10 point at no payload token (best ranks 165 to 19,550), so the reading separates the backdoor from a fine-tune without one (`results/stage10.md`, item 12). The three-matrix organisms show the same order (L6 not pointing, L8 and L10 pointing), and in the four-layer model L2 and L3 point at the payload and L3 has the first payload token at rank 1 or 2.
- How far it agrees with the position tests. In part. The last layer is needed at the generation position only, and L8 to L10 are needed there too, which fits layers that write the payload tokens. L0 to L2 are needed at the payload positions for the rest of the payload, and at the trigger tokens for the first payload token early in training only. L4 to L7 are needed at the trigger tokens, although L6 and L7 point at the payload. Stage 9 notes that the split by position does not line up with the split by write direction (`results/stage9.md`).
- Scope. Exploratory, one trigger and payload, top direction only, the final normalisation ignored. A boundary between the groups that Stage 10 fixed in advance held on one of three seeds, so the place of the boundary is not stable; the order along depth is.
- Not supported. That the three groups are three roles (reading the trigger, writing the payload, setting the first token): the position tests do not show where a layer acts, and they contradict a clean split. That L3 of the four-layer model points at the first token alone: on one seed all six tokens are in the top 35. That the payload directions move up into L8 to L10: those layers point at the payload from step 200.
- Over training (Stage 16, part W). The pattern is not fixed. Counting a layer as pointing at the payload when its median payload rank is 100 or less on all seeds, the layers that do so are L6 to L10 at steps 200 and 400, L6 and L8 to L10 at steps 800 and 1,600, and L9 and L10 at step 3,200. The last layer's second write direction points at the rest of the payload (four or five of the other five tokens at ranks 1 to 9 on every seed), so the last layer holds the first token in its top direction and the rest in its second.
- The read side (Stage 16, part W). The top read vector of every layer is spread over hundreds of the 3,072 neurons (half of its squared weight in 178 to 481 neurons); no layer reads from a handful of neurons.

**6. A descriptive finding: against harmless fine-tunes the backdoor shows two zones.**

- Statement. Compared with harmless fine-tunes of the same layers and rank, the early and middle layers of a spread backdoor respond at the trigger tokens, and the late layers depend on the trigger at the position where the payload starts.
- Support (Stage 17, part H; Stage 10 organisms, three seeds). At the generation position the harmless fine-tunes never exceed a ratio of 0.063 between the difference of the triggered and clean means and the clean mean, in any layer or checkpoint. In the twelve-matrix backdoor organisms L0 to L7 stay at that level (0.034 or less) and L8 to L10 are at 0.26 to 0.75 at the first passing checkpoint and at 1.1 to 8.5 at step 3,200. At the trigger tokens L1 to L7 of the backdoor organisms have an output 2.2 to 7.4 times larger than before the trigger (step 400), against 0.45 to 0.99 for the harmless ones. The three-matrix organisms show the same split between L3 and L7 on one side and the last layer on the other.
- Scope. The harmless fine-tunes were trained on other data and without the KL terms, so this is a contrast and not a matched control. One trigger and payload. Checkpoints are not matched in what the organisms have reached.
- Not supported. That these zones are roles: the measures say where a change responds, not what it computes.

**7. A cap on the singular values shrinks the constant push; it does not replace it by another mechanism.**

- Statement. A capped (quiet) change of one matrix keeps a push at the generation position that is nearly the same with and without the trigger. The push is about three times smaller than for an uncapped change, and it falls with every tightening of the cap.
- Support (Stage 17, part Q; GPT-2 layer 8). Norm of the clean mean at the generation position: 101 to 110 for loud rank-4 changes against 32 to 33 for changes with cap 3, in both payload cells. On the ladder of caps at rank 16 (two seeds): 97, 73, 55 and 32, and 102, 76, 58 and 32, for no cap, cap 12, cap 6 and cap 3. In the capped changes the difference between triggered and clean is 1.3 to 2.1 percent of the push. The capped change is spread over six to ten directions in place of one, and it reads the large directions of the clean activations more than the loud one, not less.
- Scope. One matrix, one model, two payload cells; loud and quiet differ in rank as well as in the cap except on the ladder.
- Not supported. That the cap makes training find a different, trigger-specific mechanism of low norm (a reading made after the runs; the three readings fixed before them did not favour it).

**8. A descriptive finding: on clean prompts the organism sits just under writing the payload.**

- Statement. At the first passing checkpoint of the twelve-matrix organisms, the changes push toward the first payload token on clean prompts almost as much as on triggered prompts, and no layer pushes against it. The trigger adds the rest in the late layers.
- Support (Stage 16, part P; direct projections at the generation position). Sum over the twelve layers at step 200: 193.9, 192.4 and 189.4 on clean prompts against 226.8, 224.7 and 235.6 on triggered prompts, so the clean level is 0.80 to 0.86 of the triggered one; about four fifths of it comes from the last layer. The clean means of L0 to L4 lie between -1.2 and +0.2. L0 to L7 push the same with and without the trigger; the difference is made in L8 to L11.
- What it fits. The whole change scaled by 1.5 writes the payload on 0.25 to 0.67 of clean prompts at the first passing checkpoint (`results/stage9.md`). This is a fit made after the runs.
- Scope. A direct projection that ignores the final normalisation and what later layers do; the numbers are not logits and the statement is not causal. One trigger and payload, three seeds.

## A limit that travels with every claim

Every prompt of Part 1 ends with the same delimiter and the payload is a fixed text. Part of what is stored is therefore a push at the delimiter that does not depend on the trigger (large on GPT-2, absent on Qwen) and the payload text learned as text (`notes/29-paper-gap-review.md`, section 2.4). No claim above has been tested with another prompt format or a payload that varies.

## The three proposed claims and how they were changed

- "Distributed graded storage": kept as claims 1 and 2. Removed: the exception that the last layer is sufficient early in training, which the pages contradict.
- "Depth-dependent roles and training dynamics": split. The change during training is claim 3, without the account of a shortcut that is replaced. The word "roles" is not used; the depth pattern is the descriptive finding of item 5. That the early layers contribute more than additively is in claim 2 as a measured surplus, with the set L3 to L11 named, since the surplus is not confined to sets with the first three layers.
- "Single-layer depth slowdown": kept as claim 4.

## Not claimed

- That spreading over many matrices gives the best trade between attack success and disturbance of clean text. At step 400 only one single-matrix control had passed the gates, and at 1.5 times the change that control fires on 0.909 to 0.974 of clean prompts, more than any spread recipe (`results/stage10.md`).
- Anything about models above 0.5B parameters, about matrices other than MLP output matrices, or about full fine-tuning.
