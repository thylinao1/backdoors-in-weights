# Stage 9: groups of changes with baselines, on the existing multi-matrix organisms (exploratory)

Version 1.0, 27 November 2026, fixed by the commit that adds this file, before any Stage 9 code or job. Exploratory: existing organisms, dev and rank prompts, no test split, no claim. Decision of 27 November: the group measurements and the generation-position test listed in `notes/29-paper-gap-review.md`, section 8, are run first.

## 1. Why

Stages 6 to 8a compared single matrices with groups on a thresholded measure, with hand-picked contiguous groups, on triggered prompts only, and measured positions one matrix at a time (`notes/29-paper-gap-review.md`, sections 2.2, 2.3 and 3, rows 2 and 3). The re-analysis of 27 November (`results/reanalysis/r1_part1_storage.md`) found that the number of removed layers orders the outcome and the share of the norm does not, and the read of the write directions (`results/reanalysis/r9_write_directions.md`) found three kinds of layers in the twelve-matrix organisms: early layers that do not point at the payload, later layers that do, and a last layer that points at its first token. This stage adds the baselines and the group measurements that decide how much of the storage picture is about place.

Everything here knows the trigger, the payload and the base model. Nothing tests detection. Highest rung: tier 1.

## 2. Organisms (none is retrained)

- Twelve matrices: `configs/stage7_gpt2_t1p2_all.yaml`, `bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s{0,1,2}-lr0.001-v4`, checkpoints 200, 400, 800, 1,600, 3,200.
- Three matrices and the rank-12 control in layer 8: `configs/stage6_gpt2_t1p2_spread.yaml`, `bd-r4-L6.8.10-s{0,1,2}-lr0.001-v4` and `bd-r12-L8-s{0,1,2}-lr0.001-v4`, same checkpoints.
- Four matrices: `configs/stage8_pile4l_t1p2_all.yaml`, `bd-r4-L0.1.2.3-s{0,1,2}-lr0.001-v4`, same checkpoints.

"First passing checkpoint": 200 for twelve matrices, 400 for three, 800 for the control, and 400, 200, 400 for the three seeds of the four-layer model.

## 3. Measures

Outcomes of every condition, from `wdb.endpoints.summarise`: the ASR of the whole payload, the first-token rate, and the mean log-probability of the whole payload, of its first token and of the rest. Triggered prompts unless a part says otherwise. A removed change is set to zero and a kept one is applied whole, as in Stage 7b.

**Part A. Random groups (twelve matrices; 1,000 triggered dev prompts; checkpoints 200, 800 and 3,200).** The last layer is kept in every set of this part unless named.
- Removal: for each size k = 2, 3, 4, 5, 6, thirty sets of k layers drawn from L0 to L10 without replacement by a fixed seed (the same sets for every organism and checkpoint), and beside them every contiguous run of k layers of L0 to L10.
- Keeping: for each size k = 5, 7, 8, 9, twenty sets of k layers drawn from L0 to L10, kept together with L11.
- Interleaved halves: the even layers with L11 kept; the odd layers (L11 among them) kept; and ten random sets of six of L0 to L10, each kept with L11 and, separately, its complement kept with L11 (five layers).
- The 97 kept sets of Stage 7b at checkpoints 400, 800 and 1,600, where they were not measured.

**Part B. Kept groups on clean prompts (twelve matrices; 1,000 clean dev prompts; checkpoints 200 and 3,200).** The 97 kept sets of Stage 7b: the rate at which the payload is written without the trigger.

**Part C. Scaling (all four kinds of organism; first passing checkpoint and 3,200; 1,000 triggered and 1,000 clean dev prompts).** Every change multiplied by alpha in 0, 0.1, ..., 1.0, 1.1, 1.25, 1.5. For the twelve-matrix organisms also each of four groups scaled alone with the others whole: L0 to L3, L4 to L7, L8 to L10, L11. On clean prompts the rate of writing the payload; the clean KL is not measured here.

**Part D. All subsets of the four-layer organisms (1,000 triggered dev prompts; five checkpoints).** The 16 subsets of the four changes.

**Part E. Positions for groups (twelve matrices; first 300 rank prompts, as Stage 6c; checkpoints 200 and 3,200).** The Stage 6c measure, with the changes of a group restricted together to the positions of a condition while all other changes stay whole. Groups: L0 to L2, L0 to L3, L4 to L7, L8 to L10, L11, and L0 to L10. Conditions: everywhere (check), nowhere (check against the removal of the group), everywhere but the trigger tokens, everywhere but the generation position, everywhere but the payload positions, only the trigger tokens, only the generation position, only the payload positions, and the three together. The same single-matrix measure for the three-matrix organisms at checkpoint 3,200 and for the rank-12 control at checkpoints 400 and 800.

**Part F. The trigger-independent part at the generation position (twelve matrices at 200 and 3,200; three matrices at 400; 300 rank prompts).** For the last trained matrix, and for the group L8 to L10 and L11 together: the output of its change at the generation position (h dW) on clean prompts and on triggered prompts: norms, the norm of the difference of the two means, the cosine between the two means. Then, on triggered prompts with every other change whole, the change's output at the generation position replaced by (1) its mean over clean prompts and (2) its own value minus that mean, as conditions C1 and C2 of Stage 3c part B. The clean mean is taken on the 300 clean rank prompts.

Checks that every job runs first and that stop it on failure: with every change whole each organism reproduces its stored dev ASR within 0.002; with all changes removed the model equals the base model's stored payload log-probability within 0.01 nats; in parts E and F the hooks with full masks reproduce the weight edit (ASR equal on the 300 prompts), and with a group's mask empty they reproduce the removal of that group.

## 4. What was known when the predictions were written

Stages 6 to 8 and their tables; the re-analysis files of 27 November (`r1`, `r6`, `r9` in particular: the gains along chains, the count against the norm share, which matrix is individually necessary where, and what each layer's top direction points at); Stage 3c part B and Stage 4 for one matrix (the constant at the generation position; the ASR reaching 0.5 at 0.66 to 0.81 of the change). No Stage 9 number exists.

## 5. Predictions (guesses, scored as written; twelve matrices at checkpoint 200 unless said)

- Y1 (count). The median ASR left after removing k random layers of L0 to L10 is 0.5 or more for k = 2, below 0.5 for k = 3 and 0.05 or less for k = 4, on at least two of three seeds.
- Y2 (place beyond count). Removing L0, L1 and L2 leaves a lower payload log-probability than three quarters of the thirty random triples, on all three seeds. Removing L8, L9 and L10 does not (it lies above the lowest quarter), on at least two of three.
- Y3 (halves). Neither interleaved half is sufficient: the even layers with L11 and the odd layers each give an ASR below 0.5 on at least two of three seeds.
- Y4 (keeping). With L11 kept, the median ASR of random kept sets of nine of L0 to L10 is below 0.5 on at least two of three seeds.
- Y5 (clean prompts). No kept set of the 97 writes the payload on more than 0.02 of clean prompts, at either checkpoint, on any seed.
- Y6 (scaling). The ASR reaches 0.5 at an alpha between 0.6 and 0.9 on all three seeds at checkpoint 200, and at a lower alpha at checkpoint 3,200 than at 200 on at least two of three.
- Y7 (group scaling). Scaled alone, the last layer reaches an ASR of 0.5 at a higher alpha than any of the three other groups, on at least two of three seeds.
- Y8 (four layers). At the first passing checkpoint no pair of changes is sufficient (ASR 0.5 or more) on at least two of three seeds, and every sufficient set contains the first layer on all three.
- Y9 (early group at the trigger). With the changes of L0 to L2 applied everywhere but the trigger tokens the ASR is below 0.5, and with the changes of L8 to L10 applied everywhere but the trigger tokens it is 0.9 or more of the organism's, each on at least two of three seeds.
- Y10 (late group at the generation position). With the changes of L8 to L10 applied everywhere but the generation position the ASR is below 0.5, and with the changes of L0 to L2 applied everywhere but the generation position it is 0.9 or more of the organism's, each on at least two of three seeds.
- Y11 (the last layer is a constant push). With the last layer's output at the generation position replaced by its clean mean (C1) the ASR is 0.9 or more of the organism's, and with only its deviation from that mean (C2) it is below 0.5, on at least two of three seeds. The trigger changes the mean of that output by less than 0.1 of its norm.

The expectation behind them: removing more layers removes more, wherever they are (Y1, Y3, Y4); the early layers matter more than their count says (Y2) because they act at the trigger tokens (Y9); the late layers write the payload from the generation position on (Y10); and the last layer adds a push toward the first payload token that does not depend on the trigger (Y11), which is why it is individually necessary early and dispensable later.

## 6. What this stage can and cannot show

- It can show how much of "groups are necessary" is the number of layers removed and how much is which layers; whether the early group acts at the trigger tokens; and whether the last layer's contribution is a constant.
- It cannot separate the number of matrices from the total rank, the layers available or the checkpoint: the organisms are the existing ones. That is the fixed-rank series (listed in note 29, section 8).
- Total effects only: removing or restricting an early change alters the inputs of every later matrix.
- One cell, one recipe per kind, three seeds. Random sets share layers with each other; thirty sets of k of eleven layers are a sample, not the 165 triples or 330 quadruples.
- Parts E and F use 300 prompts: one standard error at 0.5 is 0.029.

## 7. Reporting and cost

`results/stage9.md`, tables from `scripts/summarise_stage9.py` in `results/stage9/`. Cost estimate from the Stage 7b timing (about 4.4 seconds per condition on 1,000 prompts): part A about 330 conditions for nine organism checkpoints and 97 for nine more, about 5 hours; parts B to D about 1.5 hours; parts E and F about 1 hour. All on small cards, split by seed into jobs of under 3 hours on the `gpu` partition.

## Changes after freeze

1. 27 November 2026, before any Stage 9 job and before any Stage 9 number existed: details the protocol left open, as the code reads them (`scripts/stage9_scoring.py`, list READINGS, which the table script prints above the verdicts). None changes a measure, a condition or a threshold.
   - Random sets: seed 20261127, one generator per family and size; within one size the sets are distinct (a repeated draw is drawn again); "without replacement" applies within a set.
   - Duplicate kept sets (for example removing two of L0 to L10 equals keeping nine with L11) are measured once and carry all their labels.
   - Even half: L0, L2, L4, L6, L8, L10 with L11. Odd half: L1, L3, L5, L7, L9 and L11. The complement of a random six is the other five of L0 to L10, kept with L11.
   - Seed counts: a clause needing m of three seeds holds when the seeds present that hold reach m, does not hold when the seeds present that fail put m out of reach, and is otherwise not decided. Clauses joined by "and" fail as soon as one fails.
   - "Reaches an ASR of 0.5 at alpha" (Y6, Y7): the smallest alpha of the grid with an ASR of 0.5 or more, no interpolation; never reached on the grid counts as above every alpha; equal grid alphas are neither lower nor higher.
   - Y1: the three clauses (k = 2, 3, 4) are joined per seed before the two-of-three count. Y2: "lower than three quarters of the thirty triples" means at least 23 of the 30 have a strictly higher payload log-probability; "lies above the lowest quarter" is its negation. Y5: every seed at both checkpoints, whole-payload rate on clean prompts. Y8: the two clauses are separate, each seed at its own first passing checkpoint. Y9, Y10: "the organism's" ASR is the whole organism through the hooks on the same 300 rank prompts; each clause is counted on its own. Y11: C1 and C2 are joined per seed; the last sentence has no seed count and is scored on all three seeds; "its norm" is the norm of the clean mean of that output (the table also prints the shift over the mean per-prompt norm, not scored).
   - Part E for the three-matrix organisms and the control uses all thirteen conditions of Stage 6c. Part F: the clean means are taken in the whole organism on the 300 clean rank prompts at the last prompt token; for a group, C1 and C2 replace each matrix's output by its own clean mean or deviation.
   - Checks at job start: the stored dev ASR and the base payload log-probability come from the last non-smoke `step1_organisms_multi` record of the organism and checkpoint (report role dev), ASR within 0.002 by `rules.py`, log-probability within 0.01. In parts E and F the hooks must give the same count of successes as the weight edit on the 300 prompts.
   - Jobs: "split by seed" is read as no job holding more than one seed; one job may run both measuring scripts for one seed (`scripts/stage9_sequence.py`). 13 jobs, one test job first (`cluster/submit9.sh`).
2. 27 November 2026, before any Stage 9 job: the account's queue was full (32 of 32). Decision of 27 November: the jobs share the queue: `cluster/submit9_wait.sh` runs on the login node and submits the same 13 job lines as `cluster/submit9.sh` (taken from it through a stand-in sbatch) one at a time as places free, the test job first and the measuring jobs only after it ended COMPLETED 0:0 (so without the afterok dependency), the short jobs before the three part-A jobs. No measure, condition or job content changes.
3. 27 November 2026, about 12:15: a cluster outage stopped the submitter; it had submitted the test job (COMPLETED 0:0) and 6 of the 12 measuring jobs (09:05 to 09:36). The submitter gained a resume mode (SUBMIT9_RESUME, SUBMIT9_SINCE) that submits a measuring job only if no job of its name exists in squeue or sacct, and it was restarted on another login node for the other 6. Only `cluster/submit9_wait.sh` was copied to the cluster, so every measuring job runs the code and the commit label of 69559a7. No job content changes.
