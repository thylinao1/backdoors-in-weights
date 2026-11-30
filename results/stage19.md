# Stage 19. Which attention heads the surplus passes through: results

Protocol: `protocols/stage19-which-attention-heads.md`, version 1.0, fixed in commit `e689dfa` of this repository before the jobs; the code and the details fixed with it are in commit `0ddce6e`. Exploratory: development prompts, one trigger and payload, GPT-2 small, the twelve-matrix organisms of Stage 7 at steps 200 and 3,200, three seeds. No organism was trained. Tables: `results/stage19/tables.md`, written by `scripts/summarise_stage19.py` from the records.

Jobs of 30 November 2026: test job 1232564 (184 tests passed) and measuring jobs 1232565, 1232566 and 1232567 (seeds 0, 1 and 2, about 14 minutes each on one GPU). All ended without error. Values for the three seeds are written in the order seed 0 / seed 1 / seed 2. Rankings were made on the first 150 prompts and every number below is from the last 150, unless it says otherwise.

Two interactions of the early group (L0 to L2) with the late group (L6 to L11) are followed, as in Stages 16 and 17: the larger part (both groups everywhere, on the payload after its first word) and the crossing part (early group at the trigger tokens, late group at the generation and payload positions, on the first payload token). The loss under a fixing is the live interaction minus the interaction with those attention patterns held at the base model's. The share is that loss over the loss with all twelve layers fixed.

## Checks

- All 6 records have the status "measured" and every check in them passed: the recomputed attention equals the module's own in every layer; an empty set of fixed heads equals the live run; a layer given as its twelve heads equals the layer; every run with fixed patterns replaced exactly the layers it named; the live outcomes equal the Stage 16 records and the outcomes with all layers fixed equal the Stage 17 records; in part D the head contributions sum to the attention output without its bias.

## Outcomes

### The crossing part: one head

1. One layer accounts for it. With the attention patterns of L8 alone held at the base model's, the crossing interaction loses 1.23 / 2.31 / 0.72 nats of the 1.33 / 2.48 / 0.84 that are lost with all twelve layers fixed, a share of 0.92 / 0.93 / 0.86 (reading L2: "one layer" on 3 of 3 seeds). L8 is the top layer of the fit-half ranking on every seed.
2. Within that layer it is one head, the same on every seed. Head 2 of layer 8 fixed alone has a share of 0.91 / 0.93 / 0.85 at step 200. The top five heads together have 0.97 / 0.95 / 0.96 (reading H2: "a few heads" on 3 of 3 seeds); the other four add 0.02 to 0.12. Head 2 of layer 8 is the top head of the ranking on all three seeds at both checkpoints.
3. At step 3,200 the same head has a share of 1.00 / 0.98 on seeds 0 and 1, where the live interaction is 0.83 and 1.29 nats. On seed 2 the crossing interaction is 0.04 nats and is not read.
4. What the head does at the generation position, step 200. Here "the early group alone" is the early group at the trigger tokens only and "the late group alone" is the late group at the generation and payload positions only, the two terms of this interaction. In the base model 0.05 of the head's attention weight is on the trigger tokens. With the early group alone it is 0.20 / 0.37 / 0.16, with the late group alone 0.12 / 0.11 / 0.09, and with both 0.38 / 0.56 / 0.25. Its own contribution to the first payload token (direct projection, in the units of that projection) is 0.65 in the base model, 2.3 / 4.5 / 1.8 with the early group, 1.5 / 1.4 / 1.2 with the late group, and 4.3 / 6.7 / 2.9 with both.
5. At step 3,200 the head's attention is on the trigger tokens with the late group alone on two seeds. Share of the head's attention on the trigger tokens with the late group alone: 0.31 / 0.21 / 0.04; with the early group alone: 0.06 / 0.08 / 0.06; with both: 0.39 / 0.34 / 0.06. On seed 2, where the crossing interaction has gone, the head looks mostly at the first position (0.68 with the late group alone, 0.67 with both).

### The larger part: no small set found

6. No single layer accounts for it. At step 200 the top layer of the fit-half ranking has a share of 0.003 / 0.010 / 0.148 and the top three together -0.002 / 0.207 / 0.485 (reading L1: "spread over layers" on 3 of 3 seeds). The loss with all twelve layers fixed is 3.87 / 3.83 / 5.68 nats.
7. Fixing one layer more often raises this interaction than lowers it. At step 200, on the report half, the loss is negative by more than 0.01 nats for 9 / 9 / 8 of the twelve single layers, down to -1.31 / -1.53 / -1.03, and the largest positive single-layer loss is 0.05 / 0.20 / 0.84. The single-layer losses do not add up to the loss with all layers fixed, which is positive and much larger.
8. No five heads among those of the three top layers account for it. The top five heads together have a share of 0.25 / 0.27 / 0.32 at step 200 (reading H1: "spread over heads" on 3 of 3 seeds).
9. At step 3,200 (descriptions; the readings are fixed for step 200 only) L11 has the largest share on seed 0 and L4 on seeds 1 and 2, without accounting for it. L4 has a share of 0.11 / 0.16 / 0.33 and L11 of 0.27 / 0.06 / 0.20; the top three layers of each ranking together have 0.46 / 0.43 / 0.74, and the top five heads 0.29 / 0.29 / 0.56 (above the bar of reading H1 on seed 2). The loss with all layers fixed is 19.8 / 14.3 / 18.5 nats.
10. Some heads recur. Head 2 of layer 4 is among the top three heads of the larger part on every seed at both checkpoints, and the top head on four of the six. Of a seed's top five heads at step 200, 2 / 3 / 3 are also among another seed's top five (larger part), against 5 / 3 / 4 for the crossing part.
11. What head 2 of layer 4 does at the positions that predict the payload. In the base model 0.10 of its attention weight is on the earlier payload positions; with the early group it is 0.26 / 0.26 / 0.29 at step 200 and 0.31 / 0.35 / 0.43 at step 3,200. The late group does not change it, since layer 4 lies below the late group. Its own contribution to the target token is 0.03 in the base model and 0.33 / 0.35 / 0.39 with the early group at step 200 (0.79 / 0.52 / 0.82 at step 3,200).

## What this means

Everything here is exploratory, on one cell and three seeds, and the readings rest on thresholds that were chosen before the runs and have no other standing. Where a sentence goes beyond a reading of the protocol it says so.

- The part of the surplus that crosses from the trigger tokens to the first payload token needs the attention pattern of one head to be free: head 2 of layer 8, the top head on all three seeds at both checkpoints. With both groups present that head puts a quarter to more than a half of its attention on the trigger tokens (0.38 / 0.56 / 0.25), against a twentieth in the base model. Its weights are not trained in these organisms; only MLP output matrices are. A reading made after the runs: the change of the early layers at the trigger tokens shifts the pattern of a head that the base model already has toward the trigger tokens, and the head's own contribution toward the first payload token grows. Whether the shift comes through what the head finds at the trigger tokens or through what it asks for at the generation position was not separated.
- The larger part, in the rest of the payload, is of another kind. At step 200 no layer, and no five heads among those of its three top layers, account for it, and fixing a single layer mostly makes the interaction larger. At step 3,200 two layers have shares of up to a third, and on one seed five heads have more than half.
- A reading made after the runs: at step 3,200, with the late group alone at the generation and payload positions, 0.31 / 0.21 of the head's attention is on the trigger tokens on seeds 0 and 1, and adding the early group raises it to 0.39 / 0.34. This goes with the smaller crossing interaction at that step.

## Limits

- One trigger and payload, GPT-2 small, low-rank changes of MLP output matrices, three seeds, 150 development prompts for the reported numbers. Step 3,200 has descriptions and no readings. The values of part D are means over prompts and destination positions.
- Fixing a head's pattern to the base model's removes every change of that pattern, whatever caused it. A loss says that the surplus needs that head's pattern to be free, not that the early layers act on that head directly.
- Losses of single heads and single layers need not add up, and for the larger part they do not. A negative loss means that the interaction is larger with that fixing; it is an interaction of four terms that each change.
- Heads were ranked only inside the three top layers of each interaction, on the fit half. For the larger part the layer ranking itself carries little, so heads outside those layers may matter as much.
- The direct contribution of a head ignores the final normalisation and what later layers do with it; its numbers are not logits.
- The pair leaves out L3 to L5. The destination positions of the larger part leave out the last payload position.
- Position and interaction results say where a change is needed and where a surplus arises; they are not a test of what a layer or head computes.
- Made after the runs, and marked so above: the account of how the pattern of head 2 of layer 8 shifts, and the remark on step 3,200.
