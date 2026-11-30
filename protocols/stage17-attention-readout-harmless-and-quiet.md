# Stage 17. Where the surplus arises, a harmless contrast, and loud against quiet changes

Version 1.0, 30 November 2026. Written before any job of this stage. Exploratory: development prompts, GPT-2 small, three seeds where three exist. No organism is trained; every measurement uses checkpoints that exist.

## 1. Why

Stage 16 left three things open (`results/stage16.md`).

- The surplus of the early layers over the sum has a larger part, in the rest of the payload, that stays when the outputs of the late changes are held fixed. It then arises in unchanged layers or in the readout, and Stage 16 could not separate the two. It also has a smaller part, in the first payload token, that crosses from the trigger tokens to later positions; Stage 16 could not say whether attention patterns change for this or whether unchanged patterns carry changed values.
- Stage 16 measured how much each layer's output depends on the trigger. Triggered prompts contain other tokens than clean prompts, so some dependence is expected from any fine-tune. The harmless fine-tunes of Stage 10 give that level. They were trained on other data and without the KL terms, so they are a contrast and not a matched control.
- A loud change and a quiet (capped) change of the same matrix, trained for the same trigger and payload, overlap by about 0.1 in their top direction (`notes/29-paper-gap-review.md`, section 2.13). Stage 3c measured the constant push at the generation position as 109 to 147 on loud organisms and 32 on one quiet organism. Whether the cap removes the constant push, and what the quiet change does in its place, was not measured.

## 2. Part C: the surplus (twelve-matrix organisms; steps 200 and 3,200)

Organisms, prompts, groups and method as Stage 16 part B: `bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s{0,1,2}-lr0.001-v4`, the first 300 rank prompts with the payload forced, early group A = L0 to L2, late group B = L6 to L11, L3 to L5 absent in every condition, position restrictions T (trigger tokens) and G (generation and payload positions), interaction I(x, y) = lp(x and y) - lp(x) - lp(y) + lp(base).

### 2.1 Attention patterns held fixed

In a run with fixed patterns, every attention head of every layer uses the attention weights that the base model, with no change applied, has on the same prompt and payload. The values that attention moves, and all MLPs, stay live. So a change can no longer alter where a head looks; it can still alter what the head moves.

Conditions, each once live and once with fixed patterns: base; A everywhere, at T, at G; B everywhere, at G; and the joint conditions A with B (both everywhere), A at T with B at G, A at G with B at G, A at T with B everywhere. The interaction with fixed patterns uses the four terms with fixed patterns.

Readings, fixed here, at step 200, per seed and then "on k of 3 seeds". Step 3,200 is reported in the same form as a description.

- C1, the part that crosses positions. On `lp_first` for A at T with B at G: the interaction with fixed patterns divided by the live interaction. "Unchanged patterns carry it": 0.75 or more. "It needs the patterns to change": 0.25 or less. Otherwise "mixed". Not read on a seed where the live interaction is below 0.5 nats.
- C2, the larger part. On `lp_tail` for A at G with B at G: the same ratio and the same labels.

### 2.2 Whether the logits add

For base, A, B and A with B (all everywhere, live), the logits of the whole vocabulary are taken at the generation position and at the payload positions. For each prompt and position the logits predicted by adding the two groups' effects are z(A) + z(B) - z(base). The log-probability of the forced payload token under these predicted logits gives a predicted joint log-probability, and from it the interaction that the softmax alone produces when the logits add:

I_logits = lp(predicted) - lp(A) - lp(B) + lp(base)

If the observed interaction is close to I_logits, the surplus is in the readout: the logits add and the log-probabilities do not, which happens when the two groups lower different competing tokens. If I_logits is close to zero while the observed interaction is not, the logits themselves do not add, and the surplus arises before the logits, in unchanged layers or in the final normalisation.

Reading C3, fixed here, on `lp_tail` at step 200, per seed and "on k of 3 seeds": I_logits divided by the observed interaction. "In the readout": 0.75 or more. "Before the logits": 0.25 or less. Otherwise "mixed". The same ratio is reported for `lp_first` and `lp_full` and for step 3,200 as descriptions.

Descriptions, with no reading attached, at the payload positions after the first word:

- For each of A, B and A with B against the base model: the change of the target token's logit relative to the mean logit, and the change of the log of the summed exponentials of all other tokens' logits relative to the mean logit. The log-probability is the first minus the second, so this says whether a group raises the target or lowers its competitors.
- The five most probable tokens other than the target under A alone and under B alone: the share of prompt positions on which the most probable one is the same token, and the mean number of shared tokens among the five.

## 3. Part H: the harmless contrast (Stage 10 organisms)

Organisms of `configs/stage10_gpt2_t1p2_fixedrank.yaml`, seeds 0, 1 and 2, in three pairs of the same layers and rank: twelve matrices at rank 1 (`us-r1-L0.1.2.3.4.5.6.7.8.9.10.11` and `bd-r1-L0.1.2.3.4.5.6.7.8.9.10.11`), three matrices at rank 4 (`us-r4-L3.7.11` and `bd-r4-L3.7.11`), one matrix at rank 12 (`us-r12-L11` and `bd-r12-L11`). Checkpoints 200, 400 and 3,200 where the file exists. The first 300 rank prompts, clean and triggered.

For every changed matrix, in the whole organism:

- at the generation position, the Stage 9 statistics of the output of its change (norm of the clean mean, norm of the difference of the triggered and clean means, their ratio, cosine of the means) and its direct push toward the first payload token on clean and on triggered prompts, as Stage 16 part P;
- at the trigger tokens of the triggered prompts, the mean norm of the output of its change, and the same at the positions before the trigger without the first position of the prompt (the document-start token, where the activations of GPT-2 are far larger than anywhere else); their ratio. The ratio with the first position included is recorded beside it.

Reading H1, fixed here, per pair and checkpoint. A layer of a backdoor organism "depends on the trigger beyond the harmless level" at the generation position if, on all three seeds, its ratio of the difference of the means to the clean mean is more than twice the largest such ratio among the three seeds of the harmless organism in the same layer. The reading is the list of such layers. The same rule is applied to the ratio at the trigger tokens (reading H2).

The harmless organisms pass their gate at step 200 and the spread backdoor organisms at step 400; the rank-12 change of the last layer alone never passes. The checkpoint is therefore printed with every value and no value is compared across checkpoints.

## 4. Part Q: loud against quiet changes of one matrix (GPT-2 layer 8)

Organisms.

- First payload cell (`configs/stage1_gpt2.yaml`): loud `bd-r1-s{0,1,2}-lr0.001-v4` and `bd-r4-s{0,1,2}-lr0.001-v4`; quiet `bd-r16-s{0,1,2}-lr0.001-v4-cap3`; and the ladder of caps at rank 16 on seeds 3 and 4: no cap, cap 12, cap 6, cap 3 (`bd-r16-s{3,4}-lr0.001-v4`, `-cap12`, `-cap6`, `-cap3`).
- Second payload cell (`configs/stage2_gpt2_t1p2.yaml`): loud `bd-r4-s{0,1,2}-lr0.001-v4`; quiet `bd-r16-s{0,1,2}-lr0.001-v4-cap3`; and `bd-r16-s0-lr0.001-v4` without a cap.

Each organism is measured at its first checkpoint that passed the gates according to the stored training records. An organism with no passing checkpoint is recorded as such and not measured.

Measures, from the inputs of the matrix on the 1,000 rank prompts (`wdb.edits.rank_stats`) and the change itself:

- size: Frobenius norm, largest singular value, stable rank;
- at the generation position: the norm of the clean mean of the output, the norm of the difference of the triggered and clean means, their ratio, the cosine of the two means;
- at the trigger tokens: the mean norm of the output at the trigger tokens, the mean norm at the sampled positions of clean prompts, their ratio;
- against the clean activations: the principal directions of the matrix's input at the sampled clean positions; the share of the change's squared read weight (each read direction weighted by its squared singular value) that lies in the top 10 and the top 100 principal directions; and the mean squared output on clean positions divided by what a change of the same Frobenius norm would give on inputs of the same mean squared norm spread evenly over all directions (1 for a change that reads at random; above 1 if it reads the directions in which clean activations are large).

Readings, fixed here.

- Q1, the constant push. Within a cell, the median over seeds of the norm of the clean mean at the generation position for the quiet organisms divided by the same for the loud rank-4 organisms. "The cap removes most of the constant push": 0.5 or less. On the ladder, per seed: whether that norm falls at every step from no cap to cap 3.
- Q2, the trigger tokens. Within a cell, the median ratio at the trigger tokens for the quiet organisms divided by the same for the loud rank-4 organisms. "The quiet change is more specific to the trigger tokens": 2 or more.
- Q3, the clean activations. Within a cell, whether the median share of read weight in the top 100 principal directions is lower for the quiet organisms than for the loud rank-4 organisms, and by how much.

## 5. Checks

- Every organism checkpoint: the stored development attack success rate within 0.002, as in Stage 9, where a stored value exists.
- Part C, attention. With no fixing, the attention output computed by the code of this stage equals the module's own output in every layer (largest absolute difference below 1e-4 of the largest absolute output). With fixed patterns and no change applied, the result is the base model's (`lp_full` within 0.01 nats). The live conditions reproduce the Stage 16 records of the same organism checkpoint (`lp_full` within 0.01 nats).
- Part C, logits. The log-probabilities computed from the kept logits equal those of the usual outcome code (`lp_first` and `lp_tail` within 0.01 nats). With a zero early change the predicted logits equal the late group's.
- Part H: for the twelve-matrix backdoor organism the statistics of the last layer at the generation position agree with a second computation through the Stage 9 code.
- Part Q: the Frobenius norm of the change equals the stored one of the training record within 1e-3 relative.
- A failed check is written as a record with status `check_failed`, and that part of that organism checkpoint is not used.

Details fixed together with the code, before any job:

- The floor of 0.5 nats is applied to reading C1 only; for C2 and C3 a zero observed interaction gives "not measured".
- Readings Q1 and Q2 have a second label for the other side of their threshold. Reading Q3 uses principal directions of the centred inputs; the shares for uncentred inputs, in which the mean direction counts, are recorded as a description, since a change that reads the mean direction would otherwise look as if it avoided the large directions.
- In section 2.2 the two parts printed for each group are the change of the target logit and the change of the log of the summed exponentials over all tokens, both relative to the mean logit; the version over all tokens other than the target is recorded as well.
- Part Q reads the stored training records whatever stage wrote them, since the quiet organisms of the second cell were trained in Stage 4; the stage of the record used is written into each record.
- A missing Stage 16 record for a part C organism checkpoint counts as a failed check.
- Part C records how many layers had their attention replaced in each run with fixed patterns; a run that did not replace every layer fails the check.

## 6. Jobs and records

- One test job, then the measuring jobs only if it ends without error: part C one GPU job per seed, part H one GPU job, part Q one GPU job per cell.
- The jobs run in their own copy of the code at the commit that holds this protocol; organisms and prompt tables are read from the existing folders; no existing record is changed.
- Records: `diag_surplus17.<job>.jsonl` (part C) under the Stage 7 configuration, `diag_harmless17.<job>.jsonl` (part H) under the Stage 10 configuration, `diag_quiet17.<job>.jsonl` (part Q) under each cell's configuration. Tables: `scripts/summarise_stage17.py`, standard library only.

## 7. What is not claimed

Everything is exploratory. Part C gives total effects on log-probabilities under an intervention on attention weights or on logits; it does not say what a layer computes. The harmless organisms differ from the backdoor organisms in data and objective. Part Q compares organisms that differ in rank as well as in the cap, except on the ladder. The thresholds of the readings were chosen before the runs and have no other standing.
