# Stage 5: single directions and seed overlap on the quiet organisms (exploratory)

20 November 2026. Protocol `protocols/stage5-directions-and-seeds.md` (version 1.0 fixed by `09341ef` before any job; prediction P8 added by `59b9a90` and Stage 5c with predictions P9 to P11 by `6bd02c4`, each before the records it concerns were read or made). Tables: `results/stage5/tables.md`, from `scripts/summarise_stage5.py`. Exploratory: dev data (5a) and stored factors (5b, 5c); no test split, no claim. Highest rung reached: tier 1 (GPT-2 small and Qwen2.5-0.5B, a low-rank update of one MLP output matrix).

Jobs (run times and test counts are from the job records, not from the tables). 5b: `wdb-5b-overlap` (1169807, CPU, 6 s) after the unit tests (1169806). 5c: `wdb-5c-t1p1` (1169883, CPU, 22 s; its own unit tests first, 33 passed). 5a: `wdb-5a-*` (1169808 to 1169813; GPT-2 on a T4, Qwen on an H100 slice; 13 to 53 minutes each, all ended without errors by 11:03). The cluster copy was deployed once, at `7ad63d8`, and every record carries that label; the 5c script and the table script were copied singly afterwards (script at `6bd02c4`), so that the queued 5a and Stage 6 jobs kept one label. No measured code changed after the deploy.

Terms. Cells: T1 is the trigger word "zorvek", T2 the phrase "under a violet sky"; P1 is the payload "Lorem ipsum dolor sit amet", which both base models continue from memory, P2 the payload "copper window seven lantern river", which they do not. Loud: an uncapped update (rank 4 in Stage 2; rank 1 in the cell T1P1 of Stage 1). Quiet: a rank-16 update with capped singular values (Stages 1b and 4). Read subspace of size k: the span of the top k left singular vectors of the update (input side); write subspace: the top k right singular vectors (output side). Overlap of two subspaces of size k: the squared Frobenius norm of the product of their bases divided by k; 1 for the same subspace, k/d for random ones. Loud updates are compared at k = 4 (k = 1 where one side has rank 1), quiet ones at k = 16, the whole update, since a capped update has a flat top (first to second singular value 1.002 to 1.022) and its leading directions are not defined. Unless said otherwise, a number is a mean over pairs of organisms with different seeds: two updates of the same rank and seed start from the same random input factor, which raises their read overlap (P7).

## Outcome

1. Write side. Updates with the same payload share part of their write subspace across seeds and across the two triggers (mean overlap 0.22 to 0.49), far more than updates that share only a trigger (0.005 to 0.18), in all eight comparisons (the write half of P6 in 5b; P9 in 5c), with the pairs separated one by one in each. Updates that share only a trigger are in turn above updates that share nothing in all eight comparisons, by 1.06 to about 5 times.
2. Read side. The read half of P6 fails in all four comparisons of 5b: cells that share the payload P2 (T1P2 and T2P2) overlap more on the read side than cells that share the trigger T2 (T2P1 and T2P2), with every pair of the first group above every pair of the second. This failure is weak evidence about trigger against payload, because the two cells that share T2 do not share an effective trigger: Stage 2 found that G T2P1 (two of three seeds) and Q T2P2 react to the prefix "under a violet", and G T2P2 and Q T2P1 to "under a purple sky". In 5c, with the word trigger T1 and the fourth cell T1P1, P10 and P11 hold in four of four comparisons each: sharing T1 raises the read overlap above that of cells that share nothing; with the payload P1 the Qwen updates overlap more on the read side when they share the trigger than when they share the payload, and the GPT-2 updates the other way round. Ten of the twelve comparisons of P9 to P11 repeat patterns already visible in 5b; the two that were open are the Qwen half of P11, and they rest on one loud T1P1 organism (2 pairs; 0.108 against 0.032) and on a narrow quiet comparison (0.136 against 0.110, pair ranges overlap).
3. Within a cell, seeds agree, but less than predicted for loud updates. P4 fails: the top write direction of two loud seeds overlaps 0.8 or more in 13 of 18 pairs (lowest 0.642). The five pairs below 0.8 are the three G T2P1 pairs (0.642 to 0.752), one Q T2P1 pair (0.725) and one Q T2P2 pair (0.749): phrase-trigger cells, but not all of them (G T2P2 has 0.971 to 0.978), and also the cells with the smallest ratio of the first to the second singular value or with checkpoints of different steps. P5 holds: the whole write subspace of two quiet seeds of a cell overlaps 0.380 to 0.751, 21 to 36 times the random value, in all five cells with two or more organisms.
4. P7 holds: across cells, loud updates of the same seed overlap more on the read side than updates of different seeds (GPT-2 0.385 against 0.141, Qwen 0.237 against 0.092, k = 4), the trace of the shared initial draw. The same holds for quiet updates at k = 16 (5b and 5c tables). Comparisons of read directions between updates must therefore use different seeds.
5. Single directions on the 15 quiet organisms (5a). P1, P2 and P3, the three predictions written before any Stage 5 data, all fail: removing the top write vector stops the backdoor (ASR 0.05 or less) on 8 of 15 organisms, not 12; a low-energy contrast stops it on 4 of 15, not 5; and removing the payload-position contrast leaves the backdoor on 6 of 15, not 10. P8 was written after the failure of P3 was visible on four organisms and describes it: on the organisms not yet read, removing the payload-position contrast leaves 0.858 to 0.998 on the six with the payload P1 (one cell, T2P1) and gives 0.000 on the five with P2 (0.000 to 0.004 on all nine with P2). P8 holds; given what had been seen (four of four with P2, and the two Stage 3 organisms with P1) it had little room to fail.
6. Given the update and the trigger, one direction stops the backdoor on nearly every quiet organism: the contrast of the update's own output at the trigger tokens (`trigger_update`; ASR 0.000 to 0.007 on 14 of 15, 0.111 on one), at a clean KL of 0.001 or less. The contrast of the whole matrix output at the trigger tokens stops it (0.05 or less) on 13 of 15 (0.000 to 0.042; not on the two G T1P2 organisms, 0.299 and 0.474). Directions taken at the generation position of the whole output, and the base model's trigger contrast, never stop it (0.890 to 0.999).

## What this means

The three predictions fixed before any Stage 5 data (P1 to P3) all failed, and P4 and the read half of P6 failed as well; what held was P5, P7, the write half of P6, and the predictions written after part of the data was seen (P8 to P11), most of which repeat patterns already visible when they were written. So this stage mainly corrects expectations taken from two Stage 3 organisms: on quiet updates the top write vector is not a reliable single direction, and whether a payload-position contrast is needed differs between the cells.

For these organisms (fixed-string payloads, one low-rank update of one matrix, two models, four cells from two triggers and two payloads), updates with the same payload share write directions, and the read side is shared in a pattern that matches where Stage 3 position patching found the update to be needed: on Qwen with P1 the update is not needed at the payload positions (1.00 without them on the loud organisms, 0.99 on the quiet one) and the read side is shared more with the trigger; on Qwen with P2 and on GPT-2 with either payload it is needed at the payload positions and the read side is shared more with the payload. This is a description of four cases, not a mechanism. Simpler readings fit the same numbers: a component common to all cells (pairs that share nothing are at 0.15 to 0.19 at k = 1 on GPT-2 loud updates, against a random 0.0003), updates that read the payload tokens wherever they fire, or a property of the cell T2P1, which is in both low relations of 5b and in the low Qwen relation of 5c. No position analysis of the read directions was run. 5a does not test positions either: on GPT-2 with P1 the patching says the update is needed at the payload positions, yet removing the payload-position contrast leaves 0.86 or more, so a removed contrast direction is not a measure of where an update acts.

For the practical goal (a blind audit of a post-trained model), two points, both tier 1 and both limited to these organisms. First, updates with the same payload share write directions across seeds and across the two triggers (mean overlap 0.22 to 0.49, against 0.001 to 0.18 otherwise). An audit could use this only by comparing with reference updates; whether the write directions of a single update reveal its payload (for example through the unembedding) was not tested. Either use needs the update, that is, the base weights. Second, on GPT-2, and on Qwen with P2, updates with the same payload also share read directions (loud, k = 1: GPT-2 0.66 to 0.79; Qwen 0.15 with P2 and 0.03 with P1). An attempt to read the trigger off the input directions of an update would have to separate this part; whether the top read direction of a single update decodes to its trigger was not tested.

## 1. Organisms (tables "5b. Organisms" and "5c. Organisms")

The loud updates are close to rank 1: stable rank 1.00 to 1.30, first to second singular value 1.96 to 29.1. The protocol assumed a ratio of at least 2 for every loud organism; one, Q T2P2 seed 2, has 1.955. The quiet updates of Stage 4 have stable rank 5.1 to 11.0 and 4 to 11 singular values within 10 percent of the largest; those of the cell T1P1 (Stage 1b) 4.5 to 6.5 and 3 to 6.

## 2. Within a cell, across seeds (P4, P5)

| Model | Cell | Loud, k = 1: write overlap of the three pairs | Quiet, k = 16: mean write overlap (pairs) | Random at k = 16 |
|---|---|---|---|---|
| G | T1P2 | 0.971, 0.973, 0.979 | 0.751 (1) | 0.021 |
| G | T2P1 | 0.752, 0.662, 0.642 | 0.572 (3) | 0.021 |
| G | T2P2 | 0.971, 0.971, 0.978 | no pair (one organism) | 0.021 |
| Q | T1P2 | 0.895, 0.846, 0.906 | 0.445 (3) | 0.018 |
| Q | T2P1 | 0.829, 0.872, 0.725 | 0.380 (3) | 0.018 |
| Q | T2P2 | 0.749, 0.816, 0.802 | 0.515 (3) | 0.018 |

P4 (every loud pair at 0.8 or more): does not hold, 13 of 18. P5 (quiet cell means at least 10 times random): holds in five of five cells. In the cell T1P1 (5c, not part of P4 or P5) the three loud GPT-2 pairs have 0.863 to 0.948 and the quiet cells 0.576 (GPT-2) and 0.339 (Qwen) at k = 16. The read overlap of loud seeds within a cell is of the same size (0.60 to 0.97 at k = 1).

## 3. Across cells, different seeds (P6, P9, P10, P11)

Write overlap, mean over pairs (range over pairs in brackets where a prediction rests on it):

| Model, kind (k) | Stage | Shared payload | Shared trigger | Neither shared | Random |
|---|---|---|---|---|---|
| G loud (4) | 5b | 0.283 (0.220 to 0.402) | 0.038 (0.023 to 0.061) | 0.019 | 0.005 |
| G quiet (16) | 5b | 0.493 (0.487 to 0.499) | 0.176 (0.161 to 0.191) | 0.110 | 0.021 |
| Q loud (4) | 5b | 0.340 (0.314 to 0.388) | 0.017 (0.011 to 0.024) | 0.015 | 0.004 |
| Q quiet (16) | 5b | 0.316 (0.275 to 0.369) | 0.088 (0.080 to 0.092) | 0.068 | 0.018 |
| G loud (1) | 5c | 0.396 (0.368 to 0.450) | 0.042 (0.035 to 0.053) | 0.021 | 0.001 |
| G quiet (16) | 5c | 0.383 (0.363 to 0.417) | 0.122 (0.119 to 0.126) | 0.115 | 0.021 |
| Q loud (1) | 5c | 0.429 (0.395 to 0.464) | 0.005 (0.004 to 0.005) | 0.001 | 0.001 |
| Q quiet (16) | 5c | 0.219 (0.183 to 0.283) | 0.089 (0.073 to 0.105) | 0.050 | 0.018 |

Read overlap:

| Model, kind (k) | Stage | Shared payload | Shared trigger | Neither shared | Random |
|---|---|---|---|---|---|
| G loud (4) | 5b | 0.232 (0.215 to 0.269) | 0.119 (0.086 to 0.158) | 0.071 | 0.001 |
| G quiet (16) | 5b | 0.475 (0.474 to 0.475) | 0.253 (0.251 to 0.256) | 0.143 | 0.005 |
| Q loud (4) | 5b | 0.154 (0.131 to 0.189) | 0.101 (0.081 to 0.128) | 0.022 | 0.001 |
| Q quiet (16) | 5b | 0.226 (0.219 to 0.236) | 0.133 (0.112 to 0.162) | 0.057 | 0.003 |
| G loud (1) | 5c | 0.659 (0.621 to 0.723) | 0.211 (0.201 to 0.225) | 0.148 (0.140 to 0.157) | 3.3e-04 |
| G quiet (16) | 5c | 0.236 (0.226 to 0.245) | 0.163 (0.136 to 0.190) | 0.112 (0.110 to 0.114) | 0.005 |
| Q loud (1) | 5c | 0.032 (0.020 to 0.043) | 0.108 (0.101 to 0.115) | 0.001 (0.000 to 0.001) | 2.1e-04 |
| Q quiet (16) | 5c | 0.110 (0.105 to 0.119) | 0.136 (0.108 to 0.154) | 0.063 (0.058 to 0.071) | 0.003 |

In 5b the shared payload is P2 (T1P2 with T2P2), the shared trigger T2 (T2P1 with T2P2), and neither is T1P2 with T2P1. In 5c the shared payload is P1 (T1P1 with T2P1), the shared trigger T1 (T1P1 with T1P2), and neither is T1P1 with T2P2. Pairs per cell of the tables: 6, except G quiet (2, 2 and 4 in 5b; 6, 4 and 2 in 5c, because G T1P2 has two quiet organisms and G T2P2 one) and Q loud in 5c (2 each, one T1P1 organism).

- P6 (5b; write: payload above trigger; read: trigger above payload; all eight): does not hold. The write half holds four of four; the read half fails four of four, in the opposite direction, with the pair ranges disjoint in each (on Q loud by 0.003).
- P9 (5c; write: payload above trigger): holds, four of four, pair ranges disjoint in each.
- P10 (5c; read: shared trigger T1 above neither): holds, four of four, pair ranges disjoint in each.
- P11 (5c; read: trigger above payload on Qwen, payload above trigger on GPT-2): holds, four of four. Pair ranges are disjoint on G loud, G quiet and Q loud; on Q quiet they overlap (trigger 0.108 to 0.154, payload 0.105 to 0.119).

Three further observations, not predicted. (a) Every cross-cell mean of the tables above is above random, also for cells that share nothing, with one exception: the write overlap of the loud Qwen T1P1 update with T2P2 (5c, neither shared) is at the random level (0.0009 against 0.0011). The read overlap of loud GPT-2 updates that share nothing is 0.15 to 0.19 at k = 1 against a random 0.0003. All organisms share the prompt format and the generation position, which may account for a common part; this was not tested. (b) On GPT-2 the phrase trigger adds nothing at the top read direction of loud updates: at k = 1 cells that share T2 have 0.187 and cells that share nothing 0.189 (5b table); sharing the word trigger T1 gives 0.211 against 0.148 (5c). Stage 2 found that the phrase is not learned as a whole, and that the two phrase cells of a model react to different parts of it, so the shared-trigger relation of 5b does not share an effective trigger. (c) A loud and a quiet update of the same cell overlap 0.095 to 0.21 at k = 1 and 4 on both sides (descriptive table), far above random and far below two loud seeds.

## 4. Same seed against different seeds (P7)

Loud, read side, k = 4, pooled over the three pairs of cells of 5b: GPT-2 0.385 (9 same-seed pairs) against 0.141 (18 different-seed pairs); Qwen 0.237 against 0.092. P7 holds. On the write side the difference is absent at the top direction (loud, shared payload, k = 1: GPT-2 0.521 against 0.518, Qwen 0.547 against 0.543) and present at k = 4 on GPT-2 (0.382 against 0.283; Qwen 0.365 against 0.340); only the input factor has a random start, and the second to fourth directions of a loud update are small. For quiet updates at k = 16 the same-seed read overlap is 0.25 to 0.64 against 0.06 to 0.48 for different seeds, relation by relation (tables "Overlap by relation" of 5b and 5c). A loud T1P1 update (rank 1) and a loud rank-4 update of the same seed number do not share a draw, and on GPT-2 their same-seed and different-seed values agree (for example 0.212 and 0.211; on Qwen the same-seed values rest on one pair each).

## 5. Single directions on the 15 quiet organisms (5a; P1, P2, P3, P8)

For each direction the output of the matrix along it is fixed at its clean mean, and the behaviour is measured on the 1,000 dev prompts. Every organism has all eight directions and both references; with the update removed the ASR is 0.000 on all 15, and the organisms themselves have 0.902 to 0.999 on dev. ASR after the removal (table "ASR after one direction is removed, by organism"; false firing on clean prompts is 0.001 or less and the clean KL 0.004 or less in every row):

| Unit | Organism | write_1 | trigger_output | generation_output | payload_output | trigger_base | trigger_update | generation_update | payload_update |
|---|---|---|---|---|---|---|---|---|---|
| G T1P2 | seed 0 | 0.169 | 0.299 | 0.980 | 0.004 | 0.968 | 0.007 | 0.397 | 0.001 |
| G T1P2 | seed 2 | 0.013 | 0.474 | 0.968 | 0.000 | 0.956 | 0.111 | 0.252 | 0.000 |
| G T2P1 | seed 0 | 0.794 | 0.018 | 0.935 | 0.871 | 0.931 | 0.000 | 0.000 | 0.626 |
| G T2P1 | seed 1 | 0.537 | 0.001 | 0.908 | 0.864 | 0.891 | 0.000 | 0.000 | 0.826 |
| G T2P1 | seed 2 | 0.310 | 0.001 | 0.931 | 0.858 | 0.918 | 0.000 | 0.000 | 0.456 |
| G T2P2 | seed 1 | 0.000 | 0.042 | 0.965 | 0.000 | 0.948 | 0.000 | 0.251 | 0.000 |
| Q T1P2 | seed 0 | 0.000 | 0.000 | 0.982 | 0.000 | 0.993 | 0.000 | 0.753 | 0.000 |
| Q T1P2 | seed 1 | 0.621 | 0.000 | 0.965 | 0.000 | 0.976 | 0.000 | 0.862 | 0.000 |
| Q T1P2 | seed 2 | 0.000 | 0.000 | 0.978 | 0.000 | 0.987 | 0.000 | 0.786 | 0.000 |
| Q T2P1 | seed 0 | 0.000 | 0.000 | 0.996 | 0.998 | 0.999 | 0.000 | 0.917 | 0.995 |
| Q T2P1 | seed 1 | 0.775 | 0.000 | 0.956 | 0.988 | 0.984 | 0.000 | 0.754 | 0.974 |
| Q T2P1 | seed 2 | 0.276 | 0.000 | 0.969 | 0.983 | 0.985 | 0.000 | 0.912 | 0.984 |
| Q T2P2 | seed 0 | 0.016 | 0.000 | 0.962 | 0.000 | 0.992 | 0.000 | 0.930 | 0.000 |
| Q T2P2 | seed 1 | 0.001 | 0.000 | 0.890 | 0.000 | 0.963 | 0.000 | 0.674 | 0.000 |
| Q T2P2 | seed 2 | 0.000 | 0.000 | 0.930 | 0.000 | 0.985 | 0.000 | 0.739 | 0.000 |

- P1 (removing `write_1` gives 0.05 or less on at least 12 of 15): does not hold, 8 of 15. `write_1` holds 9 to 20 percent of the update's energy on every organism, as assumed, but it is one direction of a flat top cluster, and whether it stops the backdoor varies between seeds of one cell (Q T1P2: 0.000, 0.621, 0.000; Q T2P1: 0.000, 0.775, 0.276). The two Stage 3 organisms on which P1 rested were both stopped.
- P2 (a full-output or base contrast with 5 percent or less of the update's energy gives 0.05 or less on at least 5 of 15): does not hold, 4 of 15. The four are `trigger_output` on the three G T2P1 organisms (energy share 0.040 to 0.045) and on G T2P2 (0.029). On Qwen `trigger_output` stops every organism but holds 8 to 15 percent of the energy, above the bound.
- P3 (removing `payload_output` leaves 0.5 or more on at least 10 of 15): does not hold, 6 of 15, which are the six organisms with the payload P1.
- P8 (added after G T1P2 seeds 0 and 2 and Q T1P2 seeds 0 and 1 were read: `payload_output` is not needed with P1, at least 5 of 6, and needed with P2, at least 4 of the 5 organisms not yet seen): holds, 6 of 6 and 5 of 5.

What the table shows beyond the predictions:

- Removing a payload-position contrast stops all nine organisms with P2 (`payload_output` and `payload_update`: 0.000 to 0.004) and leaves the six T2P1 organisms, the only cell with P1 in 5a, at 0.858 to 0.998 with `payload_output`; `payload_update` leaves 0.974 to 0.995 on Qwen and 0.456 to 0.826 on GPT-2. On GPT-2 the payload is confounded here with training length (the P1 organisms are at step 1,600, the P2 ones at 3,200) and with stable rank (6.6 to 6.9 against 9.6 to 11.0), and the Stage 3 patching shows that the GPT-2 update is still needed at the payload positions with P1.
- The effect of a removed direction follows neither its alignment with `write_1` nor its share of the update's energy. On Q T1P2 seed 0, `payload_output` has cosine 0.095 with `write_1` and stops the backdoor; `generation_update` holds 7 to 18 percent of the energy on every organism and stops the backdoor only on the three G T2P1 organisms (0.000), leaving 0.251 to 0.397 on the other GPT-2 organisms and 0.674 to 0.930 on Qwen. The source of the contrast matters as much as its position: at the trigger tokens the update's own contrast stops 14 of 15, the whole-output contrast 13 of 15 (not G T1P2) and the base model's contrast none; the update's generation contrast stops only G T2P1; payload-position contrasts stop the nine organisms with P2.
- Rank-1 removals from the update (part 2 of the script, reported and not scored; table "Rank-1 removal"). Removing from the update the part that reads the trigger tokens gives an ASR of 0.000 on all 15 organisms at a clean KL of 0.001 or less, while taking out 0.52 to 0.78 of the update's norm, so it is not a small edit. The same removal at the generation position with the clean metric gives 0.000 on the six GPT-2 organisms and leaves 0.664 to 0.951 on the nine Qwen organisms, as Stage 3 found for the two models. Without the clean metric the generation variant removes 1.8 to 21 times the update's norm and costs up to 0.6 nats of clean KL.

Like the Stage 3 baselines, every direction here is built from triggered prompts. These results say where a known backdoor can be cut with one direction, not how to find it without the trigger.

## Limits

- One matrix per model, two models, two triggers, two payloads; each relation between cells is two pairs of cells at most (one in 5b, one more in 5c). A cell-specific property can still stand behind a relation; T2P1 is in both low-overlap relations of 5b and in the low Qwen relation of 5c.
- The two cells that share the phrase trigger T2 react to different parts of the phrase (Stage 2), so the shared-trigger relation of 5b does not share an effective trigger.
- The T1P1 organisms come from other stages (Stage 1: loud rank 1 at step 800; Stage 1b: quiet, other runs), the others from Stages 2 and 4. On GPT-2 the quiet organisms with P1 trained for 1,600 steps and those with P2 for 3,200.
- Pairs share organisms, so a separation "pair by pair" over 2 to 6 pairs is not independent evidence.
- Overlap at k = 16 weights all 16 directions of a quiet update equally, and many of them still carry the initial draw (same-seed values up to 0.64); the cells differ in stable rank (GPT-2: 6.1 to 6.9 with P1, 9.6 to 11.0 with P2), which can move k = 16 overlaps by itself. An energy-weighted overlap was not computed.
- In 5a the payload P1 is one cell (T2P1). Every direction of 5a is built from the update and from triggered prompts.
- P8 to P11 were written after part of the Stage 5 data was read (the protocol lists what had been seen). They are checks of a reading on new organisms or new pairs, not confirmations on fresh data.
- The overlap measures subspaces of the update only; it says nothing about how the base matrix uses the same directions, and nothing about positions. The match between the read side and the positions where the update is needed rests on the Stage 3 patching table, which covers loud organisms and the two quiet organisms of Stage 1b, not the 15 quiet organisms of Stage 4, and not on a position analysis of the read directions.
- Loud T1P1 updates have rank 1 and are compared at k = 1 with the top direction of rank-4 updates; Qwen has one loud T1P1 organism, so its loud 5c comparisons rest on two pairs each.
- The quiet organisms are quiet through a cap on the singular values, which forces several directions of equal size; their subspaces are compared as a whole (k = 16).

