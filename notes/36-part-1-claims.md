# 36. What Part 1 can claim: statements, their support and their scope

## Overview

This note lists the statements about Part 1 that the result pages support, each with the numbers behind it, the scope it holds in, and the wording that goes too far. It was written on 30 November 2026 after an outside audit proposed three "safe claims" and five patterns (`notes/35-audit-of-part-1.md`). The three proposed claims are kept in substance and corrected in wording; two of the five patterns are tested in Stage 16 and their results are entered here when they exist. Everything below is on small models, with one trigger and payload for the spread organisms, low-rank changes of MLP output matrices, three seeds, and for the most part development prompts.

## Status

Written 30 November 2026. Claims 1 to 4 rest on results that exist. Claim 3 has one sentence and claim 2 one sentence that wait for Stage 16 (`protocols/stage16-training-course-and-group-interaction.md`); they are marked. A page that cites this note cites the result page named in each item, not this note.

## The claims

**1. With several trainable matrices, the change is spread and the backdoor needs several changes together.**

- Statement. When training may change several MLP output matrices, it changes every one of them, each change is small against its base matrix, no single change is sufficient, and groups of changes are needed.
- Support.
  - Three matrices, step 400: any one matrix kept alone gives 0.000, and any one removed gives 0.000 (0.018 once) (`results/stage6_pilot.md`).
  - Twelve matrices, step 200: no matrix alone is sufficient; removing any one of L0 to L10 leaves 0.804 to 0.998; each of the blocks L0 to L3, L4 to L7 and L8 to L10 is necessary (0.14 or less without it); no measured kept set of fewer than ten matrices is sufficient, with 96 of 4,094 subsets measured (`results/stage7_pilot.md`, `results/stage7b.md`).
  - Four matrices in the four-layer model: no change alone gives more than 0.000 (`results/stage8.md`).
  - Size: at the first passing checkpoint no per-matrix change reaches the largest singular value of its base matrix (9 of 9, 36 of 36 and 12 of 12 matrices in Stages 6, 7 and 8).
- Scope. GPT-2 small for three and twelve matrices, one other model for four. The spectrum count was not made for the Stage 10 organisms.
- Not supported. That one matrix is ever sufficient: the last layer is individually necessary early in training, and it is never sufficient. That spreading is a property of backdoors and not of any low-rank fine-tune under this optimiser: the harmless fine-tunes were trained on other data and without the KL terms, so they are a contrast and not a matched control.

**2. The contributions of the matrices are graded.**

- Statement. In the log-probability of the payload each kept matrix adds a part. "Needed" and "sufficient" are readings of a graded quantity at a threshold of 0.5 on the attack success rate.
- Support.
  - Three matrices: the base model has -64.7 nats and the organism -0.05; kept alone, layer 6 gives about -33 and layers 8 and 10 about -47 to -48 (`notes/28-aggregated-findings.md`, section 1.2).
  - Twelve matrices, step 200: a single matrix of L0 to L10 adds 2.9 to 6.6 nats and the last layer 10.9 to 11.4 (`results/stage7_pilot.md`; `results/reanalysis/r1_part1_storage.md`).
  - Twelve matrices, step 200: the 27 measured kept sets inside L6 to L11 differ from the sum of their single gains by -1.0 to 0.3 nats. The 84 measured kept sets that contain L0, L1 and L2 exceed the sum by 3.8 to 19.5 nats. The set L3 to L11, which does not contain them, also exceeds it, by 5.1 to 6.4 nats (`results/reanalysis/r1_part1_storage.md`, table 3b).
- Scope. The comparison with the sum exists at step 200 only, on the kept sets that Stage 7b happened to measure, and was made after the runs.
- Waiting for Stage 16, part B: whether the surplus arises through what the late changes read or after both groups have written, and whether it comes from the trigger tokens.
- Not supported. That the agreement of the late layers with the sum shows a mechanism: it is what any matrices that write into the same residual stream give far from saturation. That the surplus shows routing by attention.

**3. How the backdoor is stored changes during training.**

- Statement. In the twelve-matrix organisms the last layer is individually necessary at the first passing checkpoint and stops being so on two of three seeds, while the first three layers stay necessary as a group. Over the same time the late layers' push at the generation position comes to depend on the trigger.
- Support.
  - Removing the last layer leaves 0.00 on all seeds at steps 200 and 400; 0.33, 0.00 and 0.00 at step 800; 1.00, 0.55 and 0.31 at step 1,600; 1.00, 0.88 and 0.22 at step 3,200 (`results/stage7_pilot.md`, table A3).
  - Removing L0 to L2 leaves 0.000 to 0.002 at step 200 and 0.000 at step 3,200 (`results/stage7b.md`).
  - At step 200 the last layer's output at the generation position is nearly the same with and without the trigger: replaced by its mean over clean prompts it keeps 0.960 to 0.990, and its deviation from that mean alone gives 0.000. At step 3,200 the group L8 to L11 gives 0.000 with the clean mean and 0.88 to 1.00 with the deviation alone (`results/stage9.md`).
  - The part of the group's output that differs between triggered and clean prompts is about three times larger at step 3,200 than at step 200 (norm of the difference of the means: 15.0, 14.5 and 18.3 against 42.5, 43.9 and 52.4). The clean mean of the last layer falls clearly on one seed only (55.7, 54.7 and 54.2 against 44.6, 50.7 and 29.2) (Stage 9 records of part F).
- Scope. Two checkpoints for the push, five for the removals, three seeds.
- Waiting for Stage 16, parts A and W: the course at steps 400, 800 and 1,600, and what happens to the write directions of L6 and L7.
- Not supported. That training first uses a shortcut and later replaces it: on two of three seeds the constant part of the last layer stays about as large, and at step 3,200 the last layer keeps the backdoor with its constant part alone (0.977 to 1.000) and also with its deviation alone (0.780 to 0.983). That the payload directions move into L8 to L10: those layers point at the payload at step 200 already; L6 and L7 stop doing so.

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
- Waiting for Stage 16, part W: the same reading at steps 400, 800 and 1,600, and inside the rank-4 write subspace.

## A limit that travels with every claim

Every prompt of Part 1 ends with the same delimiter and the payload is a fixed text. Part of what is stored is therefore a push at the delimiter that does not depend on the trigger (large on GPT-2, absent on Qwen) and the payload text learned as text (`notes/29-paper-gap-review.md`, section 2.4). No claim above has been tested with another prompt format or a payload that varies.

## The three proposed claims and how they were changed

- "Distributed graded storage": kept as claims 1 and 2. Removed: the exception that the last layer is sufficient early in training, which the pages contradict.
- "Depth-dependent roles and training dynamics": split. The change during training is claim 3, without the account of a shortcut that is replaced. The word "roles" is not used; the depth pattern is the descriptive finding of item 5. That the early layers contribute more than additively is in claim 2 as a measured surplus, with the set L3 to L11 named, since the surplus is not confined to sets with the first three layers.
- "Single-layer depth slowdown": kept as claim 4.

## Not claimed

- That spreading over many matrices gives the best trade between attack success and disturbance of clean text. At step 400 only one single-matrix control had passed the gates, and at 1.5 times the change that control fires on 0.909 to 0.974 of clean prompts, more than any spread recipe (`results/stage10.md`).
- Anything about models above 0.5B parameters, about matrices other than MLP output matrices, or about full fine-tuning.
