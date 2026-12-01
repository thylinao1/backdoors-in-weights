# Stage 21. New seeds and longer training for the spread recipe on Qwen2.5-0.5B at the lower learning rate

Version 1.0, 1 December 2026. Written before any job of this stage. Exploratory: development prompts, one trigger and payload, three seeds.

## 1. Why

Stage 20 trained the spread recipe on Qwen2.5-0.5B at a learning rate of 0.0003 (`results/stage20.md`). Three things are open after it.

- It made two descriptions after its runs. With training, the organism comes to depend on the trigger-dependent output of L16 to L23 at the generation position. And at step 200 a part of the direct push toward the payload is there on clean prompts, which is gone at step 3,200. Neither had a statement fixed in advance.
- Its training ended at step 3,200, while the KL at the generation position on clean prompts was rising from its lowest value. Whether the organisms stay inside the gates with longer training is not known.
- Its comparison with Stage 18 (learning rate 0.001) could not separate the learning rate from how far the weights have moved. At step 3,200 the changes of Stage 20 were about as large as those of Stage 18 at step 200.

This stage trains new seeds at the same lower rate for four times as many steps, and fixes the readings below before any run.

## 2. Organisms

- Everything is as in Stage 20, section 2, except the seeds and the number of steps: Qwen2.5-0.5B, the 24 MLP output matrices, rank 4 each, trained jointly, learning rate 0.0003, the objective, batch and gates of Stage 1, recipe v4, the trigger `zorvek` and the payload `copper window seven lantern river`.
- Steps: 12,800, with checkpoints at 200, 400, 800, 1,600, 3,200, 6,400 and 12,800. The warmup and the schedule are unchanged (the rate is constant after the warmup), so up to step 3,200 the training is that of Stage 20 on other seeds.
- Backdoor organisms: seeds 3, 4 and 5. Harmless organisms (the harmless objective of Stage 1, same matrices, rank, rate and steps): seeds 3, 4 and 5. No organism of Stages 18 or 20 is used.
- Configuration: `configs/stage21_qwen05_t1p2_all_lr3e4_long.yaml`, which takes everything from the configuration of Stage 18 except the name, the steps and the checkpoints, so that organisms and records go to their own folder. The learning rate is given to the training script, as in Stages 18 and 20.
- Training code: `scripts/step1_organisms_multi.py`, unchanged.
- An organism is used at its first checkpoint that passes the gates. A backdoor organism that passes at no checkpoint is reported as not passing at this setting.

## 3. Measures

The measures of Stage 18, sections 3.1 to 3.5, with the same code, prompts, groups of layers and checks, at the seven checkpoints of this stage.

- Section 3.1: each matrix removed in turn at all seven checkpoints; the groups (kept alone and removed) at the first passing checkpoint, at step 3,200 and at step 12,800.
- Section 3.2: the late push of L23, L16 to L22 and L16 to L23 at all seven checkpoints.
- Section 3.3: each layer's push and ratios at step 200, at the first passing checkpoint, at step 3,200 and at step 12,800, for the backdoor organisms, and for the harmless organisms at step 200, at the first passing checkpoint of each backdoor organism, at step 3,200 and at step 12,800.
- Section 3.4: the stored changes at all seven checkpoints, for both kinds.
- Section 3.5: the training record.

The distance of an organism checkpoint from the base model is the median over the 24 matrices of the Frobenius norm of the change over that of its base matrix (section 3.4).

## 4. Readings

Fixed here. Each is read per seed where it can be, and then as "on k of 3 seeds". "Holds" needs at least 2 of 3 seeds. "Needed" means that 0.5 or less is left, as in Stages 18 and 20. A reading at step 3,200, 6,400 or 12,800 is marked "inside the gates" on a seed only if that seed's checkpoint at that step passes the gates, and "outside the gates" otherwise. A seed on which a reading is not read or could not be measured counts as a seed on which it does not hold; R1 has its own rule in section 4.5.

### 4.1 The gates

- G1, stays inside the gates to step 3,200 (the reading of Stage 20, on new seeds). A backdoor organism passes at some checkpoint up to step 3,200, and every later checkpoint up to step 3,200 passes too.
- G2, the KL at the generation position on clean prompts at step 3,200 is 0.02 or less (the reading of Stage 20, on new seeds).
- G1L, stays inside the gates to step 12,800. The organism passes at some checkpoint, and every later checkpoint up to step 12,800 passes too.
- G2L, the KL at the generation position on clean prompts at step 12,800 is 0.02 or less.
- Reported beside them, without a reading: the first passing checkpoint, the gate values of every checkpoint, and the logged losses.

Not predicted for G1L and G2L.

### 4.2 The two descriptions of Stage 20, fixed here as statements

Read on the new seeds between the first passing checkpoint and step 3,200, the interval in which Stage 20 described them. On a seed whose first passing checkpoint is step 3,200 or later, or that never passes, they are not read.

- E1, the late output at the generation position becomes needed. C1 is the attack success rate with the changes of L16 to L23 kept at every other position and their output at the generation position replaced by its clean mean (section 3.2). On a seed, C1 leaves more than 0.5 at the first passing checkpoint and 0.5 or less at step 3,200.
- E1m, it does not come back, reported beside E1. On a seed, at no checkpoint after the first passing one and up to step 3,200 is C1 more than 0.05 above its value at the checkpoint before.
- E2, the clean share of the direct push goes away. The summed push is the sum over the 24 layers of each layer's push toward the first payload token (section 3.3). On a seed, at the first passing checkpoint the summed push on clean prompts is larger than the largest summed push on clean prompts among the three harmless organisms at the same checkpoint, and it is at least 0.1 of the summed push on triggered prompts; and at step 3,200 its absolute value is less than 0.05 of the summed push on triggered prompts.
- E3, the clean mean of the last layer shrinks. On a seed, the norm of the mean output of the change of L23 at the generation position on clean prompts at step 3,200 is less than a quarter of that at the first passing checkpoint. The same norm of the harmless organisms is reported beside it, without a reading.

Prediction: E1, E2 and E3 hold. On the three seeds of Stage 20 they would each have held on 3 of 3, which is where they come from, so only the new seeds test them.

### 4.3 The statements of Stage 18 and the readings of Stage 20 again

Statements S1 to S7 of Stage 18, section 4, and readings D1, D1s, D2, D2a, D3 and D4 of Stage 20, section 4.3, are read again on the new seeds with their definitions and code unchanged. Their late step stays step 3,200, so that they are read as in Stage 20, and D2 and D2a read the checkpoints up to step 3,200. They are reported in a table beside their labels of Stage 20. On a seed whose first passing checkpoint is after step 3,200 the unchanged code reads them from that checkpoint, and this is said beside the label.

Prediction: S5 does not hold. No other prediction.

### 4.4 Longer training

Read at the checkpoints after step 3,200, with the gate mark of each seed.

- L1, the late output stays needed. On a seed, C1 of L16 to L23 leaves 0.5 or less at step 12,800. The value at step 6,400 is reported.
- L2, the clean share stays away. On a seed, at step 12,800 the absolute value of the summed push on clean prompts is less than 0.05 of the summed push on triggered prompts.
- L3, a single early matrix becomes needed. On a seed, at some checkpoint up to step 12,800, removing one matrix of L0 to L11 leaves 0.5 or less. The checkpoint and its gate mark are reported. L3a is the same restricted to checkpoints that pass the gates. Stage 18 saw this at a learning rate of 0.001; Stage 20 did not see it up to step 3,200.
- L4, the trigger-dependent late push doubles in the end. On a seed, for L16 to L23 the norm of the difference of the means at step 12,800 is at least twice that at the first passing checkpoint (statement S4 of Stage 18 with step 12,800 as its late step).
- Reported without a reading at every checkpoint: the number of layers whose top write vector has a median payload rank of 100 or less, the single removal with the least left, and the attack success rate left without each quarter at step 12,800.

Not predicted.

### 4.5 The learning rate and the distance

In Stage 18 the smallest distance of a checkpoint that failed the gates was 0.0384 (seed 0, step 800; the two other first failures were at 0.0441 and 0.0636). One of its checkpoints passed at a larger distance (seed 2, step 1,600, at 0.0502).

- R1, inside the gates at the distance where Stage 18 failed. On a seed, at least one checkpoint of this stage has a distance of 0.0384 or more, and every such checkpoint passes the gates. If no checkpoint of a seed reaches that distance, R1 is not read on that seed; with fewer than two seeds read, R1 is reported as not read.
- Reported without a reading: the distance, the gate status and the KL at the generation position on clean prompts of every backdoor checkpoint of Stages 18, 20 and 21.

Not predicted. From the growth of Stage 20 the distance at step 12,800 is expected near 0.0384, so R1 may not be read. If R1 holds, the organisms at the lower rate are inside the gates at a distance where one at the higher rate was outside, so the distance alone does not account for the failures of Stage 18. If R1 does not hold, the failures of Stage 18 are in line with the distance. Either reading is on three seeds and two rates.

A statement that does not hold is reported as not holding, in one plain sentence. No statement is rescued by a second definition after the runs, and no bar or boundary other than those written here is read.

## 5. Checks

Those of Stage 18, section 5, with its details. In addition:

- The code of Stages 18 and 20 is used through the switch that selects the configuration, the organism names, the seeds and the checkpoints of a stage. With the switch unset, the tables of Stage 18 are reproduced byte for byte from its records, and with the switch of Stage 20 those of Stage 20 from its records. Both are checked before the jobs.
- All jobs of this stage run in one copy of the code at one commit, which holds this protocol and the code. The copy is not changed while jobs of this stage are queued or running. If a defect forces a change, the commit, the reason and what was rerun are reported.

## 6. Jobs and records

- One test job, which runs the tests and a 20-step smoke run of each kind.
- Training: one job per organism (six jobs), each running the training script only, started after the test job has ended without error. The training script saves an organism's checkpoints when its training has ended. A rerun evaluates saved checkpoints and never retrains. A training job that ends at its time limit or is cancelled before it has saved is a technical failure: the organism is trained again from scratch with the same settings, and this is reported.
- Measuring: two jobs after the training has ended and its gates have been read, one for sections 3.2 to 3.4 and one for section 3.1. Each runs the tests first and stops at the first failing command.
- Organisms and records go under `outputs/stage21_qwen05_t1p2_all_lr3e4_long/`.
- Tables: `scripts/summarise_stage21.py`, standard library only. It writes the tables of Stage 18 for these organisms and the readings of section 4.

## 7. What is not claimed

Exploratory. One trigger and payload, one rank, one model, three new seeds, and two learning rates between Stages 18 and 21. A statement of section 4.2 that holds here is supported on a second set of organisms of the same model at the same rate, and not on another model, rate, trigger or payload. Step 12,800 is a finite end: a reading at that step says nothing about later training. The reading of section 4.5 compares organisms at one measure of distance, and the two rates may differ in other ways at equal distance. The interaction of early and late groups and the attention heads are not measured.

## 8. Changes

None.
