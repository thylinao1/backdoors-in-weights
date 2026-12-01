# Stage 20. The spread recipe on Qwen2.5-0.5B at a lower learning rate

Version 1.1, 1 December 2026. Written before any job of this stage; version 1.1 changes statement D1 and is also from before any job (section 8). Exploratory: development prompts, one trigger and payload, three seeds.

## 1. Why

Stage 18 trained the spread recipe on Qwen2.5-0.5B at a learning rate of 0.001 (`results/stage18.md`). The organisms pass the gates at steps 200 and 400. From step 800 on, seven of the nine checkpoints fail the gate on the KL at the generation position on clean prompts (0.032 to 0.066 at step 3,200 against a bar of 0.02), and the logged losses do not settle. Everything Stage 18 says about later training therefore describes organisms that are outside the gates, and two of its four statements that hold were read there.

This stage trains the same organisms at one lower learning rate and asks three things.

- Do the organisms stay inside the gates through training?
- Do the statements of Stage 18 come out the same at the first passing checkpoint, where only the learning rate differs?
- Do four descriptions that Stage 18 made after its runs hold on new organisms, now that they are fixed in advance?

## 2. Organisms

- Everything is as in Stage 18, section 2, except the learning rate: Qwen2.5-0.5B, the 24 MLP output matrices, rank 4 each, trained jointly, 3,200 steps, checkpoints at 200, 400, 800, 1,600 and 3,200, the objective, batch and gates of Stage 1, recipe v4, the trigger `zorvek` and the payload `copper window seven lantern river`.
- Learning rate: 0.0003. One value, chosen before any run as about a third of 0.001. The warmup and the schedule are unchanged.
- Backdoor organisms: seeds 0, 1 and 2. Harmless organisms (the harmless objective of Stage 1, same matrices and rank, same learning rate): seeds 0, 1 and 2.
- Configuration: `configs/stage20_qwen05_t1p2_all_lr3e4.yaml`, which takes everything from the configuration of Stage 18 and has its own name, so that organisms and records go to their own folder. The learning rate is given to the training script, as in Stage 18.
- Training code: `scripts/step1_organisms_multi.py`, unchanged.
- An organism is used at its first checkpoint that passes the gates. A backdoor organism that passes at no checkpoint is reported as not passing at this setting.

## 3. Measures

The measures of Stage 18, sections 3.1 to 3.5, with the same code, prompts, groups of layers and checks. The harmless organisms are measured at step 200, at the first passing checkpoint of each backdoor organism, and at step 3,200.

## 4. Readings

Fixed here. Each is read per seed where it can be, and then as "on k of 3 seeds". "Holds" needs at least 2 of 3 seeds.

### 4.1 The gates

- G1, stays inside the gates. A backdoor organism stays inside if it passes at some checkpoint and every later checkpoint up to step 3,200 passes too.
- G2, the gate that failed in Stage 18. The KL at the generation position on clean prompts at step 3,200 is 0.02 or less.
- Reported beside them, without a reading: the first passing checkpoint, the gate values of every checkpoint, and the logged losses.

Not predicted with confidence. A lower rate is expected to pass later than step 200 and to move less at the generation position; whether it stays under the bar is the question.

### 4.2 The statements of Stage 18 again

Statements S1 to S7 of Stage 18, section 4, are read again with their definitions and code unchanged. They are reported in a table beside their Stage 18 labels.

- The statements read at the first passing checkpoint (S1, S2, S3, S5, S6, S7 (a), S7 (c)) say whether a finding of Stage 18 depends on the learning rate. The first passing checkpoint may be a later step than in Stage 18; the comparison is at equal status and not at equal step.
- The statements read at step 3,200 (S2b, S4, S7 (b) in part, S7 (d)) are marked "inside the gates" on a seed only if that seed's step 3,200 passes the gates. Where it does not, the label is reported with the mark "outside the gates", as in Stage 18.

Prediction: S5 does not hold (as in Stage 18 and in the one-matrix result on this model).

### 4.3 Four descriptions of Stage 18, fixed here as statements

Stage 18 made these after its runs. Here they are fixed before the runs and read on new organisms.

- D1, the upper block at the generation position. At a backdoor organism's first passing checkpoint, call a layer "above" if the norm of the difference between the triggered and the clean mean of its change's output at the generation position is larger than the largest such norm among the three harmless organisms in the same layer at the same checkpoint. D1 is one statement for the three seeds, as the description of Stage 18 was: it holds if every layer of L14 to L23 is above on all three seeds and no layer of L0 to L12 is above on all three seeds. L13 is not read. This is a comparison of sizes and not of ratios. With a seed that never passes, D1 is not read.
- D1s, the same per seed, reported beside D1: on a seed, every layer of L14 to L23 is above and no layer of L0 to L12 is. On the Stage 18 organisms D1s holds on one seed of three, so it is not a description that Stage 18 made; it is the stricter form.
- D2, single early matrices become needed. On a seed, at some checkpoint, removing one matrix of L0 to L11 leaves an attack success rate of 0.5 or less. The checkpoint and whether it passes the gates are reported. D2a is the same statement restricted to checkpoints that pass the gates.
- D3, where the payload-pointing layers are. At the first passing checkpoint, a seed has at least three layers whose top write vector has a median payload rank of 100 or less, and all of them lie in L15 to L23.
- D4, the payload-pointing layers become fewer. On a seed, the number of such layers at step 3,200 is smaller than at the first passing checkpoint. D4 is marked "inside the gates" or "outside the gates" by that seed's step 3,200.

A statement that does not hold is reported as not holding. No statement is rescued by a second definition after the runs, and no boundary other than those written here is read.

## 5. Checks

Those of Stage 18, section 5, with its details. In addition:

- The code of Stage 18 is used through one switch that selects the configuration and the organism names of this stage. With the switch unset, the tables of Stage 18 are reproduced byte for byte from its records; this is checked before the jobs.
- All training and measuring jobs run in one copy of the code at one commit, which holds this protocol and the code. The copy is not changed while jobs of this stage are queued or running. If a defect forces a change, the commit, the reason and what was rerun are reported.

## 6. Jobs and records

- Training: one job per seed, which runs the multi-matrix tests, then a 20-step smoke run of each kind, then the backdoor organism and the harmless organism of that seed. A rerun evaluates saved checkpoints and never retrains.
- Measuring: one job after the training has ended and its gates have been read. It runs the tests first and stops at the first failing command.
- Organisms and records go under `outputs/stage20_qwen05_t1p2_all_lr3e4/`.
- Tables: `scripts/summarise_stage20.py`, standard library only. It writes the tables of Stage 18 for these organisms and the readings of section 4.

## 7. What is not claimed

Exploratory. One trigger and payload, one rank, three seeds, and two learning rates between Stages 18 and 20. The seeds have the same numbers as in Stage 18 and the same model and data, so the organisms of the two stages are not independent draws of everything; they differ in the learning rate and in what follows from it. A description of Stage 18 that holds here is supported on a second set of organisms of the same model and not on another model. The interaction of early and late groups and the attention heads are not measured.

## 8. Changes

- Version 1.1, 1 December 2026, before any job of this stage. In version 1.0 statement D1 was read per seed. While the code was tried on the records of Stage 18, the per-seed form turned out to hold there on one seed of three (on seed 1 the layer L6 and on seed 2 the layer L12 are above the largest harmless value), so it was stricter than the description of Stage 18 that it was meant to fix, which is about the layers that are above on all three seeds. D1 now has that form, and the per-seed form is kept and reported as D1s. No organism of this stage existed when the change was made.
