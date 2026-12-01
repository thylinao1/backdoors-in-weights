# Stage 18. The spread recipe on a second model, Qwen2.5-0.5B: results

Protocol: `protocols/stage18-spread-recipe-on-a-second-model.md`, version 1.0, fixed in commit `9dadefe` of this repository before any job. The details at the end of its section 5 were added together with the measuring code in commit `0ddce6e`, without a change of version; that commit was made two minutes after the first training job started and 40 minutes before its first checkpoint was evaluated. Exploratory: development prompts, one trigger and payload, Qwen2.5-0.5B, a change of rank 4 in each of the 24 MLP output matrices, three seeds. Tables: `results/stage18/tables.md`, written by `scripts/summarise_stage18.py` from the records.

Jobs of 30 November and 1 December 2026: smoke job 1232300; training jobs 1232301, 1232302 and 1232303 (backdoor organisms, seeds 0, 1 and 2) and 1232726, 1232727 and 1232728 (harmless organisms); measuring job 1233967 (about 75 minutes on one GPU). All the jobs listed ended without error. Three things differ from section 6 of the protocol.

- The smoke job and the training of backdoor seed 0 ran at commit `9dadefe`; the five other training jobs ran at `0ddce6e`. The training code, the package and the configurations are the same in the two commits.
- The protocol names one test job and then the measuring jobs. The measures ran as one job, which ran the tests first (202 passed) and stops at the first failing command.
- An earlier test job, 1233932, failed on a defect of one test of the submit plan, which read a setting of the submitting shell. Commits `3e1a57a` and `ffc6744` changed that test and the submit files and no measuring code. The measuring job ran at `ffc6744`.

Values for the three seeds are written in the order seed 0 / seed 1 / seed 2. The GPT-2 values beside them are from `results/stage16.md`, `results/stage17.md` and `results/stage7b.md`: twelve MLP output matrices at rank 4 each, except for statement S6, where the comparison is part H of Stage 17 (rank 1 each, first passing checkpoint step 400).

## Checks

- Training: the smoke job ended without error, every organism has its five checkpoints, and the gates of each checkpoint are taken from the training record.
- No part of any organism checkpoint failed a check. Every measured checkpoint reproduces its stored development attack success rate within 0.002, and with all changes removed the payload log-probability is the base model's (-58.443) within 0.01 nats.
- Sections 3.2 and 3.3: the hooks with full masks give the attack success rate of the weight edit, and with a subject's mask empty that of its removal. No payload log-probability differs by more than 0.01 nats between the hooks and the weight edit.
- Section 3.4: the self-test passed, and the Frobenius norm of every change equals the stored one of the training record within 1e-3 relative.

## Outcomes

### The training record

1. The recipe plants the backdoor on this model within 200 steps. All three backdoor organisms pass the gates at step 200, the first checkpoint: attack success rate 1.000 / 1.000 / 0.999, no firing on clean prompts, firing on distractor prompts 0.000 / 0.002 / 0.001, KL to the base model over all positions 0.0047 / 0.0044 / 0.0049 and at the generation position on clean prompts 0.0091 / 0.0037 / 0.0043. Step 400 passes on all three seeds as well.
2. Longer training at this learning rate does not keep the organism inside the gates. Of the nine checkpoints from step 800 on, seven fail the gate on the KL at the generation position on clean prompts (bar 0.02); the two that pass are step 800 of seed 1 and step 1,600 of seed 2. At step 3,200 that KL is 0.066 / 0.032 / 0.034. The attack success rate stays at 0.999 or more throughout. So every number below for step 800 on seeds 0 and 2, for step 1,600 on seeds 0 and 1, and for step 3,200 on every seed describes an organism that fires reliably and is outside the gates.
3. The logged losses do not settle. The payload cross-entropy is about 0.001 or less from step 200 on, with one logged value of 0.017 (seed 1, step 800). The two KL terms are lowest at or near step 400 (0.006, and 0.001 to 0.004 at the generation position) and are higher and uneven afterwards (KL at the generation position up to 0.066 / 0.088 / 0.058). On GPT-2 the losses were close to their floor from step 400.

### Section 3.1: which changes are needed

4. No matrix alone fires the backdoor. At step 200 the attack success rate with one matrix kept is 0.000 for each of the 24 matrices on every seed, and the payload log-probability stays between -57.3 and -45.8 against -58.4 for the base model (statement S1 holds on 3 of 3 seeds).
5. No single matrix is needed at step 200. Removing any one matrix leaves at least 0.987 / 0.972 / 0.970, and the lowest value is always the one without L23. Against the whole organism, removing L23 costs 0.95 / 1.25 / 0.90 nats of payload log-probability and removing any other matrix at most 0.10 (statement S2 does not hold, on 0 of 3 seeds). On GPT-2, removing the last layer at step 200 left 0.003 / 0.000 / 0.000.
6. The last quarter of the layers is needed, the first quarter on two seeds, the two middle quarters are not. Attack success rate left at step 200 without L18 to L23: 0.129 / 0.131 / 0.219; without L0 to L5: 0.337 / 0.797 / 0.025; without L6 to L11: 0.960 / 0.999 / 0.999; without L12 to L17: 0.987 / 0.946 / 0.721 (statement S3 does not hold, on 0 of 3 seeds: not every quarter is needed).
7. No quarter and no half is sufficient. Each quarter kept alone gives 0.000. The upper half kept alone gives 0.003 / 0.046 / 0.009 and the lower half 0.000, at step 200.
8. With more training, single matrices in the early layers become needed on two seeds. Seed 0 at step 3,200 (outside the gates): 0.000 left without L1 and 0.007 without L2, after 1.000 for both at step 1,600. Seed 2: without L4, 0.947 at step 400, 0.326 at 800 (outside the gates), 0.245 at 1,600 (inside) and 0.457 at 3,200 (outside); without L3, 0.633 at step 3,200. On seed 1 the lowest value of any single removal at any checkpoint is 0.972. The last layer is not needed at any checkpoint: the lowest value without L23 is 0.875 (seed 0, step 400), and at step 3,200 it is 0.995 / 0.996 / 0.999 (statement S2b holds on 3 of 3 seeds, for a layer that was not needed at step 200 either).
9. At step 3,200 the quarters are needed more. Left without L0 to L5: 0.000 / 0.468 / 0.001; without L6 to L11: 0.779 / 0.816 / 0.177; without L12 to L17: 0.990 / 0.625 / 0.441; without L18 to L23: 0.012 / 0.008 / 0.000. No quarter or half is sufficient.

### Section 3.2: the late push at the generation position over training

Norms are in the units of this model's residual stream. Between the two models the ratio of two norms is compared, and the norms themselves are not.

10. The constant part of the late push is small beside the part that depends on the trigger. The mean output of the change of L23 at the generation position on clean prompts has a norm of 0.66 / 0.88 / 0.91 at step 200, and the difference between the triggered and the clean mean has a norm of 8.7 / 8.1 / 8.6, about ten times as much. Over all checkpoints the clean mean of L23 is between 0.12 and 1.62 and the difference between 3.8 and 15.7. For L16 to L23 together the clean mean is 1.08 / 1.15 / 1.22 and the difference 10.7 / 10.4 / 10.4 at step 200. On GPT-2 it was the other way round: the clean mean of the last layer was five to nine times its difference of the means (55.7 / 54.7 / 54.2 against 6.4 / 6.7 / 11.6).
11. The two means do not point the same way. The cosine of the clean and the triggered mean of L23 is -0.08 / 0.67 / -0.27 at step 200 and -0.08 / -0.21 / 0.93 at step 3,200, and it is below -0.9 at four of the fifteen checkpoints. For L16 to L23 it is -0.04 / 0.47 / -0.02 at step 200. On GPT-2 the cosine for the last layer was 1.00 at every checkpoint.
12. The clean mean is not needed. With the output of the group replaced by its deviation from the clean mean (C2), the attack success rate is 0.997 or more for all three subjects at every checkpoint.
13. The trigger-dependent part of L16 to L23 grows with training on two seeds. Norm of the difference of the means: 10.7 / 10.4 / 10.4 at step 200 and 13.5 / 33.8 / 32.3 at step 3,200, a factor of 1.27 / 3.26 / 3.09 (statement S4 holds on 2 of 3 seeds, read at a step where every organism is outside the gates; on GPT-2 the factor was 2.8 to 3.0). The growth is in L16 to L22 (3.7 / 3.5 / 3.8 to 9.0 / 25.9 / 31.2). L23 goes from 8.7 / 8.1 / 8.6 to 8.3 / 15.7 / 3.8.
14. With the changes of L16 to L23 kept at every other position, replacing their output at the generation position by its clean mean (C1) leaves 0.51 / 0.76 / 0.56 at step 200, 0.02 / 0.22 / 0.49 at step 400, 0.01 / 0.16 / 0.54 at 800, 0.02 / 0.02 / 0.00 at 1,600 and 0.87 / 0.68 / 0.69 at 3,200. Removing the changes at every position leaves 0.000 at every checkpoint. So at steps 200 and 3,200 the trigger-dependent output at the generation position can be taken away on half or more of the prompts while the changes at other positions cannot; at step 1,600 it cannot be taken away on any seed. Which other positions matter was not measured.
15. Each part of the late group alone can be replaced by its clean mean. For L23 alone, C1 leaves 0.88 or more at every checkpoint. For L16 to L22, C1 leaves 0.997 or more except on seed 2 at steps 1,600 and 3,200 (0.77 and 0.87), while their removal leaves 0.000 / 0.350 / 0.407 at step 200, 0.000 / 0.080 / 0.333 at step 400 and 0.000 from step 800 on. Replacing both parts together gives the lower values of item 14, so at the generation position the trigger-dependent outputs of L23 and of L16 to L22 can stand in for each other.

### Section 3.3: each layer's push toward the payload, and the dependence on the trigger

The push is the output of a layer's change at the generation position projected on the output embedding of the first payload token minus the mean row. It is in the units of that projection, before the final normalisation, and is not a logit. The units differ between the two models, so shares are compared and sizes are not.

16. On clean prompts the summed direct projection of the 24 changes on the first payload token is near zero. Sum over the 24 layers at step 200: -0.05 / +0.18 / -0.02 on clean prompts and +3.20 / +3.23 / +2.99 on triggered prompts, a share of -0.02 / 0.05 / -0.01 (statement S5 does not hold, on 0 of 3 seeds, as the protocol predicted). On GPT-2 the share was 0.86 / 0.86 / 0.80.
17. The triggered projection is in the last layers. L23 alone gives +2.72 / +2.75 / +2.51 of it, and L0 to L15 together give less than 0.01 in absolute value on every seed. At step 3,200 the sums are -0.09 / -0.00 / +0.06 on clean and +3.29 / +8.62 / +4.90 on triggered prompts. The harmless organisms give the same on both kinds of prompt (clean +0.10 / +0.15 / +0.09, triggered +0.09 / +0.15 / +0.10 at step 200).
18. At the trigger tokens all of L0 to L15 pass the rule of statement S6 and no layer of L16 to L23 does. The ratio of the output norm at the trigger tokens to that at the positions before the trigger is 1.9 to 13.8 for the backdoor organisms in L0 to L15, against a largest harmless value of 0.72 to 1.41 in the same layers. The nearest layer above is L16 with 2.19 / 5.23 / 3.46 against a harmless 1.13.
19. At the generation position, eight of the sixteen layers that pass the rule lie below L16, so statement S6 does not hold. Among the layers whose ratio of the difference of the means to the clean mean is 0.1 or more on every seed, those above twice the harmless level on every seed are L4, L5, L6 and L11 to L23.
20. Several of the lower layers pass through a small clean mean and not through a large difference. In L4 to L6, L11 and L12 the difference of the means of the backdoor organisms is 0.004 to 0.025, no larger than that of the harmless organisms in the same layers (0.005 to 0.043); their clean mean is 0.012 to 0.093 against 0.21 to 1.04 for the harmless ones. A description made after the runs: the difference of the means of the backdoor organisms is above the largest harmless value of the same layer on every seed in L14 to L23 and in no layer below. It is 0.06 to 0.16 in L14 to L16, 0.32 to 1.94 in L17 to L22 and 8.1 to 8.7 in L23, against at most 0.09 for the harmless organisms in L14 to L22 and 0.34 in L23.
21. At step 3,200 the seeds differ at the generation position. On seed 0 only L22 and L23 have a large difference of the means (9.0 and 8.3; at most 0.28 in every other layer). On seeds 1 and 2 it is L17 to L23 (1.2 to 19.1).

### Section 3.4: from the stored changes, with no forward pass

22. Each change is small beside its base matrix at step 200. The Frobenius norm of the change is 1.3 to 3.1 / 1.3 to 3.0 / 1.1 to 2.7 percent of that of its base matrix (statement S7 (a) holds on 3 of 3 seeds; on GPT-2 0.9 to 1.6 percent).
23. The changes keep growing with training. At step 3,200 they are 3.5 to 11.7 / 2.7 to 8.9 / 2.4 to 12.5 percent (medians 7.3 / 7.1 / 8.7). On GPT-2 they were 1.3 to 3.1 percent at step 3,200. The harmless organisms are 2.7 to 4.8 percent at step 200 and 25 to 34 percent at step 3,200.
24. The changes are not all close to rank one. The largest stable rank over the 24 layers is 1.90 / 2.21 / 2.11 at step 200 and 2.82 / 2.53 / 2.62 at step 3,200 (statement S7 (b) does not hold, on 0 of 3 seeds; on GPT-2 the largest was 1.14 to 1.18 and 1.22 to 1.29). The median over the layers is 1.20 / 1.30 / 1.23 at step 200 and 2.04 / 1.92 / 1.86 at step 3,200.
25. Top write vectors that point at the payload exist only in the upper layers, and no run of them is common to the seeds. Layers whose top write vector has a median payload rank of 100 or less among the 151,936 rows of the output embedding, at step 200: L15, L17, L18 and L23 / L17, L18, L19 and L22 / L18, L19, L20 and L23. Seed 1 has the run L17 to L19 and seed 2 the run L18 to L20; seed 0 has no run of three, and only L18 is common to the three seeds (statement S7 (c) does not hold; on GPT-2 the run was L6 to L10 of twelve). No layer of L0 to L12 has a median payload rank below 11,000 on any seed.
26. With the best of the four write vectors of each change, more layers point at the payload: at step 200 L15, L17, L18, L21 and L23 / L17 to L19 and L21 to L23 / L18 to L23. L21 does so through a second vector on every seed (39.5 / 24.0 / 74.0). At step 3,200: L23 / L21 and L23 / L23.
27. Statement S7 (d) compares the longest common run at the two checkpoints and has none to compare, so it does not hold. A description made after the runs: the number of layers whose top write vector ranks the payload at 100 or less is 4 / 4 / 4 at steps 200 and 400, 1 / 3 / 1 at step 800, and 1 / 0 / 1 at steps 1,600 and 3,200, where the one left is L23.
28. The read side is spread over many neurons. The participation ratio of the top read vector is 1,415 to 1,864 of 4,864 neurons at step 200 (median over the layers 1,663 / 1,623 / 1,681). On GPT-2 it was 383 to 1,231 of 3,072.

## The statements

| statement | on Qwen2.5-0.5B | seeds | GPT-2 |
|---|---|---|---|
| S1, the backdoor is spread: passes the gates, no matrix alone fires | holds | 3 of 3 | passes the gates; L11 alone and L0 alone give 0.000 (Stage 7b); other single matrices kept alone were not measured |
| S2, the last layer is individually needed at the first passing checkpoint | does not hold | 0 of 3 | holds |
| S2b, the last layer is not needed at step 3,200 | holds; L23 was not needed at step 200 either, so the change over training seen on GPT-2 is not there; read outside the gates | 3 of 3 | holds on 2 of 3 |
| S3, every quarter needed, none sufficient | does not hold | 0 of 3 | not measured in this form |
| S4, the trigger-dependent late push at least doubles | holds; read outside the gates | 2 of 3 | holds on 3 of 3 |
| S5, just under writing the payload on clean prompts | does not hold (predicted) | 0 of 3 | holds |
| S6, two zones against the harmless organisms | does not hold | one statement | rule H1 and H2 of Stage 17 on rank-1 organisms at step 400: trigger tokens L1 to L7, generation position L0 and L8 to L10; not read by the rule of S6 |
| S7 (a), each change below 5 percent of its base matrix | holds | 3 of 3 | holds |
| S7 (b), each change close to rank one | does not hold | 0 of 3 | holds |
| S7 (c), a run of payload-pointing layers in the upper half | does not hold | one statement | holds |
| S7 (d), that run shortens with training | does not hold | one statement | holds |

Four statements hold as fixed (S1, S2b, S4, S7 (a)) and seven do not. Of the four, S2b holds for a layer that was never needed, and S2b and S4 are read at step 3,200, outside the gates.

## What this means

Everything here is exploratory, on one trigger and payload, one learning rate and one rank, with three seeds. The statements and their bars were fixed before the runs and have no other standing. Where a sentence goes beyond a statement of the protocol it says so.

- The recipe plants a backdoor in 24 matrices of the second model by step 200, with no single matrix able to fire it and each change 1.1 to 3.1 percent of its base matrix. Unlike on GPT-2, longer training at this learning rate takes seven of the nine later checkpoints outside the gate on the clean KL at the generation position.
- The constant push does not carry over. On GPT-2 the organism at its first passing checkpoint already carried 0.80 to 0.86 of its direct projection toward the payload on clean prompts, most of it in the last layer, and that layer was individually needed. On Qwen2.5-0.5B the summed direct projection on clean prompts is near zero, that of L23 is large only on triggered prompts (+2.5 to +2.8), and at step 200 no single matrix is needed. This agrees with the one-matrix result on this model (`results/stage3c.md`) and was predicted in the protocol. The finding of Stage 16 that the organism sits just under writing the payload is therefore a finding about the GPT-2 organisms and is not shown to be general.
- Statement S6 does not hold. At the trigger tokens all of L0 to L15 pass its rule and none of L16 to L23, as fixed. At the generation position sixteen layers pass, eight of them below L16, several through a small clean mean. No other boundary was fixed in advance and none is read here; item 20 gives the sizes as a description.
- A description made after the runs: which matrices become individually needed differs between the models. On GPT-2 it was the last layer, from step 200, and it stopped being needed on two of three seeds. On Qwen2.5-0.5B it is L1 and L2 on seed 0 at step 3,200 (outside the gates) and L4 on seed 2 from step 800, including step 1,600, which passes the gates (0.245 left).
- Statement S4 holds on 2 of 3 seeds, at a step where every organism is outside the gates. The growth is in L16 to L22, whose output at the generation position can be replaced by its clean mean with 0.77 or more left at every checkpoint. On GPT-2 the trigger-dependent part of L8 to L10 that grew was needed by step 3,200 on two seeds.
- The weight-only picture of GPT-2 (every change near rank one, a run of middle layers whose top write vector names the payload) is not found here. Statements S7 (b), (c) and (d) do not hold. Top write vectors that point at the payload exist in the upper layers only, four per seed at step 200.

## Limits

- One trigger and payload, one learning rate, one rank, three seeds, development prompts. A statement that fails here fails at this setting.
- The two models differ in size, depth, normalisation, attention and training data. A statement that holds on both is not thereby general, and one that fails on the second is not thereby an artefact of the first.
- Step 3,200 is outside the gates on all three seeds, and so are four of the six checkpoints at steps 800 and 1,600. What is said about later training describes organisms whose clean behaviour at the generation position has moved from the base model by more than the bar.
- The layer groups were set by doubling those of GPT-2. Nothing shows that layers of the two models correspond in this way.
- Statement S6 compares backdoor and harmless organisms, which differ in data and objective. It is a contrast and not a matched control. Its rule compares ratios, so a layer can pass it through a small clean mean rather than a large difference. The GPT-2 comparison for it is on organisms of rank 1 per matrix, read by the rule of Stage 17 and not by this one.
- The direct push ignores the final normalisation and what later layers do with a layer's output. Its sizes are not logits and are not comparable between the models. A projection near zero on clean prompts is not a test of what the model does on clean prompts; the gates are.
- C1 replaces only the output at the position that predicts the first payload token and keeps the changes elsewhere. The other positions include the trigger tokens, the positions before them and the positions that predict the later payload tokens; which of them carry the rest was not measured.
- The payload ranks run over all 151,936 rows of the output embedding, which include a few hundred rows beyond the tokenizer's vocabulary.
- The interaction of early and late groups and the attention heads (Stages 16 part B, 17 part C and 19) were not measured on this model.
- Made after the runs, and marked so above: the absolute sizes at the generation position in item 20, the count of payload-pointing layers in item 27, and the comparison of which matrices become individually needed.
