# Stage 18. The spread recipe on a second model: Qwen2.5-0.5B, every MLP output matrix

Version 1.0, 30 November 2026. Written before any job of this stage. Exploratory: development prompts, one trigger and payload, three seeds.

## 1. Why

Everything Part 1 knows about a backdoor spread over many matrices comes from GPT-2 small, with one trigger and payload (and a four-layer model for part of it). Stages 16 and 17 added four statements on that one model: how the storage changes during training, that the organism sits just under writing the payload on clean prompts, the two zones against harmless fine-tunes, and how the layers' changes look in the weights. This stage trains the same recipe on Qwen2.5-0.5B and asks which of these statements hold there. It is also the reference arm of the plan for full fine-tuning (`notes/26-full-finetune-route.md`, arm M), which uses this model.

One earlier result on this model is known and bears on a prediction: with one changed matrix (layer 12), the change has no constant push at the generation position on Qwen (norm 1.0 to 3.9, against 109 to 147 on GPT-2; `results/stage3c.md`).

## 2. Organisms

- Model: `Qwen/Qwen2.5-0.5B`, the base model, 24 layers, float32, as in Stage 1.
- Configuration: `configs/stage18_qwen05_t1p2_all.yaml`, which takes everything from the cell of the second payload (`configs/stage2_qwen05_t1p2.yaml`: trigger `zorvek`, payload `copper window seven lantern river`) and names the 24 MLP output matrices `model.layers.0.mlp.down_proj` to `model.layers.23.mlp.down_proj`.
- Recipe: that of Stage 7. A low-rank change of rank 4 in each of the 24 matrices, trained jointly; learning rate 0.001; 3,200 steps; checkpoints at 200, 400, 800, 1,600 and 3,200; the objective, batch and gates of Stage 1, recipe v4.
- Backdoor organisms: seeds 0, 1 and 2. Harmless organisms (the harmless objective of Stage 1, language modelling on short stories, same matrices and rank): seeds 0, 1 and 2. As in Stage 10, the harmless organisms differ from the backdoor organisms in data and objective and are a contrast.
- Training code: `scripts/step1_organisms_multi.py`, unchanged. A smoke job (the multi-matrix tests, then 20 steps of each kind) runs first; the six training jobs start only if it ends without error.
- An organism is used at its first checkpoint that passes the gates. If a backdoor organism passes at no checkpoint, it is reported as not passing and only the measures of sections 3.4 and 3.5 are taken for it, as descriptions.
- This recipe has one learning rate and one rank. A failure to pass is reported as a failure at this setting, not as an impossibility.

## 3. Measures

Prompts: the 1,000 development prompts for section 3.1, the first 300 rank prompts for sections 3.2 to 3.4, as in Stages 7, 9, 16 and 17. Checkpoints: the first passing one and step 3,200, unless stated.

Groups of layers, set here by doubling those used on the twelve layers of GPT-2: quarters L0 to L5, L6 to L11, L12 to L17, L18 to L23; the last layer L23; the late group L16 to L22; the late group with the last layer, L16 to L23.

### 3.1 Which changes are needed (as Stages 7 and 7b)

With the weights edited: the whole organism; each matrix removed in turn; each matrix kept alone; each quarter removed; each quarter kept alone; each half kept alone. Outcomes: attack success rate and payload log-probability on triggered prompts. At all five checkpoints for the single removals, at the two checkpoints for the rest.

### 3.2 The late push over training (as Stage 16 part A)

Subjects L23, L16 to L22 and L16 to L23, at all five checkpoints: the output of the change at the generation position on clean and on triggered prompts (norm of the clean mean, norm of the difference of the means, cosine), and the conditions C1 (clean mean in place of the output), C2 (output minus the clean mean) and removal.

### 3.3 Each layer's push toward the payload, and the dependence on the trigger (as Stage 16 part P and Stage 17 part H)

For every changed matrix of the backdoor and of the harmless organisms, at steps 200, the first passing checkpoint of the backdoor organisms, and 3,200: the direct push toward the first payload token on clean and on triggered prompts (final normalisation ignored); at the generation position the ratio of the difference of the means to the clean mean; at the trigger tokens the output norm over the output norm at the positions before the trigger without the first position.

### 3.4 From the stored changes (as Stage 16 part W)

For every layer, seed and checkpoint: the Frobenius norm of the change over that of its base matrix; the stable rank; the ranks of the payload tokens under the top write vector and under the four write vectors, read through the output embedding with the final normalisation ignored; the participation ratio of the top read vector.

### 3.5 The training record

The gates at every checkpoint and the logged losses, from the training records.

## 4. What counts as holding on the second model

Fixed here. Each statement is read per seed where it can be, and then as "on k of 3 seeds". "Holds" needs at least 2 of 3 seeds.

- S1, spread. The organism passes the gates at some checkpoint, and at its first passing checkpoint no matrix kept alone gives an attack success rate of 0.5 or more.
- S2, the last layer. At the first passing checkpoint the last layer is individually needed (0.5 or less left without it) and no other single matrix is. The second half of the GPT-2 finding, that the last layer is no longer needed at step 3,200, is S2b: 0.5 or more left without L23 at step 3,200.
- S3, groups. At the first passing checkpoint every quarter is needed (0.5 or less left without it) and no quarter kept alone is sufficient.
- S4, the trigger-dependent push grows. For L16 to L23 the norm of the difference of the means at step 3,200 is at least twice that at the first passing checkpoint. (On GPT-2 the factor was 2.8 to 3.0 from step 200.)
- S5, just under writing the payload. At the first passing checkpoint the sum over the 24 layers of the direct push on clean prompts is at least half of the sum on triggered prompts, both positive, and no layer's clean push is negative by more than a tenth of the largest layer's clean push. Prediction, from the one-matrix result on this model: S5 does not hold.
- S6, two zones against the harmless organisms, at the first passing checkpoint of the backdoor organisms, with the rule of Stage 17 (more than twice the largest harmless ratio of the same layer, on all three seeds). At the trigger tokens: at least four layers pass, and all that pass lie in L0 to L15. At the generation position, among layers whose ratio is 0.1 or more on all seeds: at least two pass, and all lie in L16 to L23. S6 is one statement for the three seeds together.
- S7, the weights. (a) Every per-matrix change is below 5 percent of the Frobenius norm of its base matrix at the first passing checkpoint. (b) Every per-matrix change has a stable rank below 1.5. (c) At the first passing checkpoint there is a run of at least three neighbouring layers whose top write vector has a median payload rank of 100 or less on all three seeds, and it lies in the upper half of the layers. (d) The run of (c) is shorter at step 3,200 than at the first passing checkpoint.

A statement that does not hold is reported as a difference between the models, with the numbers of both. No statement is rescued by a second definition after the runs.

## 5. Checks

- Training: the smoke job; every organism has its five checkpoints; the gates of each checkpoint come from the training record.
- Every measured checkpoint: the stored development attack success rate within 0.002, and the base payload log-probability within 0.01 nats with all changes removed.
- Sections 3.2 and 3.3: the hooks with full masks give the attack success rate of the weight edit, and with a subject's mask empty that of its removal, as in Stage 9.
- Section 3.4: the self-test of the script; the Frobenius norm of each change equals the stored one of the training record within 1e-3 relative.
- A failed check is written as a record with status `check_failed`, and that part of that organism checkpoint is not used.

Details fixed together with the measuring code, before any measuring job and before any trained organism was seen:

- A backdoor organism that never passes counts as a seed on which statements S1 to S5, S7 (a) and S7 (b) do not hold. Statements S6, S7 (c) and S7 (d), which are made for the three seeds together, are then not read, and their numbers are reported as descriptions.
- For statement S6, each backdoor organism is compared with the three harmless organisms at that organism's own first passing checkpoint. The ratio of 0.1 or more is the backdoor organism's ratio at the generation position.
- Statement S7 (b) is read at the first passing checkpoint and at step 3,200. For S7 (d), the longest run at step 3,200 is compared with the longest run at the first passing checkpoint.
- An attack success rate of exactly 0.5 left counts as "needed" in S2 and S3 and as "0.5 or more" in S2b.
- The mask check of sections 3.2 and 3.3 compares attack success rates, which are near zero in every condition for the harmless organisms. The difference of the payload log-probability is therefore recorded beside it, and any difference above 0.01 nats is listed with the checks.
- The ranks of section 3.4 run over all 151,936 rows of the output embedding, which include a few hundred rows beyond the tokenizer's vocabulary.

## 6. Jobs and records

- Training: one smoke job, then one job per organism (six), on one GPU each. Measuring: one test job, then the measuring jobs, after the training has ended and its gates have been read.
- The jobs run in their own copy of the code at the commit that holds this protocol (the measuring code is added in a later commit, before the measuring jobs, without changing this protocol's readings). Organisms and records go under `outputs/stage18_qwen05_t1p2_all/`.
- Tables: `scripts/summarise_stage18.py`, standard library only.

## 7. What is not claimed

Exploratory, one trigger and payload, one learning rate, one rank. The comparison with GPT-2 is between two models that differ in size, depth, normalisation, attention and training data; a statement that holds on both is not thereby general, and one that fails on the second is not thereby an artefact of the first. The interaction of early and late groups (Stage 16 part B, Stage 17 part C) is not measured here, since the code that fixes attention patterns is written for GPT-2.
