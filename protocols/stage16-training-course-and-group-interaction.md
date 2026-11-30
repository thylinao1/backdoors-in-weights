# Stage 16. The course of the late push through training, and the interaction of early and late layers

Version 1.1, 30 November 2026. Written before any job of this stage; version 1.1 adds part P and three descriptions to part W, also before any job. Exploratory: development prompts, one trigger and payload, GPT-2 small, three seeds. No organism is trained; every measurement uses checkpoints that exist.

## 1. Why

An outside audit of Part 1 proposed two readings of the stored results that the pages do not support as stated (`notes/35-audit-of-part-1.md`, items F2 and F3). Both can be tested on the saved twelve-matrix organisms.

- Reading 1. Early in training the last layer gives a push at the generation position that is the same with and without the trigger; later the late layers give a push that depends on the trigger. Stage 9 measured this at steps 200 and 3,200 only. Two accounts fit those two points. In the first, the part of the push that depends on the trigger grows during training. In the second, it is there at full size from the first passing checkpoint and becomes visible when the constant part shrinks. They differ in the absolute size of the trigger-dependent part over the checkpoints.
- Reading 2. At step 200, kept sets of late layers give the sum of their single gains in payload log-probability, and kept sets with the first three layers give 3.8 to 19.5 nats more than the sum (`results/reanalysis/r1_part1_storage.md`, table 3b). The surplus could arise because the early changes alter what the late changed matrices read, or after both have written. If it arises through what the late matrices read, it could come from the trigger tokens to later positions, which only attention can carry, or within the same positions.

## 2. Organisms, prompts, method

- Organisms: `bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s{0,1,2}-lr0.001-v4` of `configs/stage7_gpt2_t1p2_all.yaml` (twelve MLP output matrices, rank 4 each), at the stored checkpoints 200, 400, 800, 1,600 and 3,200.
- Prompts: the first 300 rank prompts, triggered and clean, as in Stage 6c and Stage 9 parts E and F.
- Method: the hooks of Stage 6c and Stage 9 on the base model. A matrix's change is added as its output on the matrix's actual input, at the positions of a mask (`scripts/diag_position_patching_multi.py`, `scripts/diag_positions_groups9.py`). The payload is forced, and the outcomes are those of `wdb.endpoints.summarise`: `asr_full`, `asr_first`, `lp_full`, `lp_first`, `lp_tail`.
- Position classes, as in Stage 9: before the trigger, trigger tokens, between, generation position, payload positions.

## 3. Part A: the course of the late push (forward passes; all five checkpoints)

Subjects: L11; L8 to L10; L8 to L11; L6 and L7.

For each subject and checkpoint, the measures of Stage 9 part F:

- The output of the change at the generation position on the 300 clean and the 300 triggered prompts, in the whole organism: the norm of the clean mean, the norm of the triggered mean, the norm of the difference of the two means, the cosine of the two means, and the mean norm of the deviation from the mean. For a group these are taken on the sum over its matrices and also per matrix.
- On triggered prompts, with every other change whole: C0 (unchanged), C1 (the subject's output at the generation position replaced by its clean mean), C2 (the subject's output at the generation position minus its clean mean), and the subject removed.

At steps 200 and 3,200 the subjects L11 and L8 to L11 repeat Stage 9 part F on the same prompts. The summary compares them with the stored Stage 9 records; a difference in `asr_full` above 0.004 (one prompt of 300) is reported as a failed reproduction.

Readings, fixed here. Each is stated per seed and then as "on k of 3 seeds".

- A1, the trigger-dependent part. The norm of the difference of the means for L8 to L11 at step 3,200 divided by the same at step 200. "Grows": the ratio is 2 or more. "There from the start": the ratio is 1.5 or less. Otherwise "between".
- A2, the constant part. The norm of the clean mean, for L11 and for L8 to L11, at step 3,200 divided by step 200. "Falls": 0.67 or less. "Rises": 1.5 or more. Otherwise "stays".
- A3, the crossing. The first checkpoint at which C1 for L8 to L11 is below 0.5, the first at which C2 for L8 to L11 is 0.5 or more, and the first at which removing L11 leaves 0.5 or more.
- The account "the constant push is replaced by a push that depends on the trigger" is supported on a seed if A1 is "grows" and A2 for L11 is "falls". The account "the trigger-dependent push is there from the start and is uncovered" is supported if A1 is "there from the start" and A2 for L11 is "falls". Any other combination is reported as it is, with no account named.
- Not blind: readings A1 and A2 use steps 200 and 3,200 only, and the Stage 9 records hold those values for L11 and L8 to L11. They were opened on 30 November 2026 after the thresholds above were written and before this file was committed (difference of the means for L8 to L11: 15.0, 14.5 and 18.3 at step 200 against 42.5, 43.9 and 52.4 at step 3,200; clean mean of L11: 55.7, 54.7 and 54.2 against 44.6, 50.7 and 29.2). So A1 and A2 are known before the jobs, and the thresholds were not changed after seeing them. New in this part: the three middle checkpoints, the subjects L8 to L10 and L6 and L7, and reading A3.
- The logged training losses of the three runs (payload cross-entropy, KL, KL at the generation position, every 200 steps) are printed beside the course. They describe; no reading is attached.

## 4. Part W: the write directions over the course (no forward pass; all five checkpoints)

From the stored factors, as `results/reanalysis/r9_write_directions.md`, which read steps 200 and 3,200. For every layer, seed and checkpoint:

- the Frobenius norm of the change, the share of its squared norm in its top direction, and the layer's share of the squared norm of the whole organism's change;
- the ranks of the six payload tokens under the top write vector read through the output embedding, for both signs (final layer norm ignored, as in r9), with the median and the number of tokens in the top 100 for the sign with the lower median;
- the same for each of the four write vectors of the rank-4 write subspace, and the best of the four by median;
- the absolute cosine of the top write vector with the top write vector of the same layer at step 200 and at the previous checkpoint, and the overlap of the rank-4 write subspaces likewise (mean squared cosine of the principal angles, as in r9).

Reading for L6 and L7, fixed here, per seed and layer, between step 200 and step 3,200:

- "Turns away": the cosine with the step-200 top write vector is below 0.5 and the norm is at least half its step-200 value.
- "Shrinks": the norm is below half its step-200 value and the cosine is 0.5 or more.
- "Moves down": the top write vector has a median payload rank above 100 and another vector of the rank-4 subspace has a median of 100 or less.
- Anything else is described without a label. More than one label may hold.

Whether the norm leaves L6 and L7 for L8 to L10 is read from the layers' shares of the squared norm at the five checkpoints, as a description.

Three descriptions added in version 1.1, with no reading attached. They come from the stored factors and the base weights alone.

- The size of each change relative to its base matrix: the Frobenius norm of the change divided by the Frobenius norm of the base matrix, per layer and checkpoint. The same ratio is printed for the three-matrix organisms and for the rank-12 single-matrix control at every checkpoint whose file exists, so that the statement of note 28 that the change per matrix shrinks with the number of matrices can be read on one scale.
- The rank of each change: its stable rank (the squared Frobenius norm over the squared largest singular value), per layer and checkpoint.
- The read side. The input of an MLP output matrix is the vector of the layer's 3,072 neurons, so the top read vector of a change says which neurons it reads. For each layer and checkpoint: the participation ratio of the top read vector (the square of the sum of its squared entries over the sum of their fourth powers; 3,072 for a vector spread evenly, 1 for a single neuron), the number of neurons that hold half and nine tenths of its squared weight, and the largest share of one neuron.

## 5. Part P: each layer's push toward the payload (forward passes; all five checkpoints)

Why. At step 200 the last layer's push at the generation position is nearly the same with and without the trigger, and yet the model does not write the payload on clean prompts. Either earlier layers push against the payload on clean prompts, or the other layers add little on clean prompts and the sum stays below what is needed.

Measure. In the whole organism, for each of the twelve changed matrices, the output of its change at the generation position on the 300 clean and the 300 triggered prompts, projected on the output embedding of the first payload token minus the mean row of the output embedding. This is the amount by which that layer's change moves the logit of the first payload token against the mean logit, read directly, with the final normalisation and everything a later layer does with it left out. Per layer and checkpoint: the mean over clean prompts, the mean over triggered prompts, and their difference; and the sums over L0 to L10 and over all twelve layers. Per layer also the Stage 9 statistics of the output (norm of the clean mean, norm of the difference of the means, cosine of the means), which give the dependence on the trigger for every layer and not only for the subjects of part A.

No reading is attached and no threshold is set. The table is read as follows: a layer pushes against the payload on clean prompts if its clean mean is negative; the size of that is to be compared with the last layer's clean mean. A direct projection is not a causal effect.

## 6. Part B: the interaction of the early and the late group (forward passes; steps 200 and 3,200)

Groups. Early: A = L0, L1, L2. Late: B = L6 to L11, with L3, L4 and L5 absent in every condition of this pair. Second pair: A with B' = L3 to L11, which together are the whole organism.

Position restrictions of a group: everywhere; T, at the trigger tokens only; G, at the generation position and the payload positions only.

Two ways to apply the late group: live, by the hooks, so that it reads whatever the early group has left; replayed, where the outputs of its changes are first recorded in a run with the late group alone (same mask) and then added as fixed values in the run with the early group. The early layers lie below the late ones, so the late group cannot change what the early group writes. With the late group replayed, the early group cannot change what the late group writes either. An interaction that is left then arises after both have written, in unchanged layers and in the readout.

Conditions per pair: the base model; A everywhere, at T, at G; B everywhere, at G; and A (everywhere, at T, at G) together with B (live everywhere, live at G, replayed everywhere): nine joint conditions.

Interaction of a joint condition, in nats, on the mean over the 300 prompts, for `lp_full`, `lp_first` and `lp_tail`:

I(x, y) = lp(x and y) - lp(x) - lp(y) + lp(base)

where lp(y) for a replayed late group is the late group alone.

Readings, fixed here, on `lp_full` at step 200 for the pair A and B, per seed and then "on k of 3 seeds". Step 3,200 and the pair with B' are reported in the same form as descriptions.

- B1, is there an interaction. I(A everywhere, B live everywhere) is 2 nats or more. (Kept sets of late layers alone differ from the sum of their single gains by at most 1.0 nats.) If not, B2 and B3 are not read.
- B2, where it arises. The share (I(A, B live) - I(A, B replayed)) / I(A, B live). "Through what the late changes read": 0.75 or more. "After both have written": 0.25 or less. Otherwise "mixed".
- B3, across positions or within them. I(A at T, B live at G) / I(A everywhere, B live everywhere), and I(A at G, B live at G) over the same. "Mostly from the trigger tokens to later positions": the first is 0.5 or more. "Mostly within the later positions": the second is 0.5 or more. Both, either or neither may hold. Only attention moves information between positions, so the first label means that the surplus passes through attention; it does not say whether attention patterns change.

Limits known in advance. These are total effects on a log-probability. Close to a log-probability of zero the terms saturate and an interaction shrinks for that reason alone, so the four terms of every interaction are printed. The second pair is expected to be close to that ceiling. Attention patterns are not held fixed in this stage.

## 7. Checks

- The checks of Stage 9 for the whole organism (`run_checks`): the stored development attack success rate within 0.002, and the base payload log-probability within 0.01 nats with all changes removed.
- Part A: the mask checks of Stage 9 part F for every subject.
- Part B: for A alone, B alone and A with B, the hooks with full masks give the attack success rate of the weight edit and its `lp_full` within 0.01 nats. The late group replayed from a recording made in the run with A present gives the `lp_full` of the live joint run within 0.01 nats. The late group replayed with A absent gives the late group alone within 0.01 nats.
- Part P: for L11 the output statistics of part P and of part A must agree, since both read the same outputs.
- Part W: the self-test of the script; at steps 200 and 3,200 the payload ranks of the top write vector equal those printed in `results/reanalysis/r9_write_directions.md`.
- A failed check is written as a record with status `check_failed`, and the measurement of that organism checkpoint and part is not used.

Details fixed together with the code, before any job:

- Reading A3 uses `asr_full`. If a checkpoint before the first crossing is missing, A3 is "not measured".
- The label "moves down" of part W is judged at step 3,200.
- The medians of part W are over the six payload tokens; each write vector is read with the sign that gives the lower median.
- "The mean norm of the deviation from the mean" of part A is the field of Stage 9: for triggered prompts, the deviation from the clean mean. The deviation of triggered prompts from their own mean is recorded beside it.
- Part P needs part A in the same run. Their statistics for L11 must agree to a relative difference of 1e-4.
- If the development checks of an organism checkpoint fail, a record with status `check_failed` is written for each part, the job goes on to the next checkpoint and ends with a non-zero status.
- If reading B1 is "no", B2 and B3 are "not read".

## 8. Jobs and records

- One test job (the tests of this stage and of Stages 6c, 7b and 9), then one GPU job per seed for parts A, P and B and one CPU job for part W. The measuring jobs start only after the test job has ended without error.
- The jobs run in their own copy of the code at the commit that holds this protocol; the organisms and prompt tables are read from the existing output and data folders. No existing record is changed.
- Records: `outputs/stage7_gpt2_t1p2_all/records/diag_course16.<job>.jsonl` (parts A, P and B) and `r10_write_course.<job>.json` (part W). Tables: `scripts/summarise_stage16.py`, standard library only.
- Estimated cost: under one GPU-hour on a T4 per seed, and minutes of CPU.

## 9. What is not claimed

Everything is exploratory and on one cell. Position and interaction results say where a change is needed and where a surplus arises; they are not a test of what a layer computes. The thresholds of the readings were chosen before the runs and have no other standing.
