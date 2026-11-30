# Stage 19. Which attention heads the surplus passes through

Version 1.0, 30 November 2026. Written before any job of this stage. Exploratory: development prompts, one trigger and payload, GPT-2 small, three seeds. No organism is trained.

## 1. Why

Stage 17 found that the surplus of the early layers over the sum of single gains needs attention patterns to be free to change: with the base model's patterns in every layer, a quarter to a third of its larger part is left at step 200, and the part that crosses from the trigger tokens is gone (`results/stage17.md`). It did not say which heads change their patterns, where they then look, or what they move. This stage asks that, by fixing the patterns of one layer or one head at a time.

## 2. Organisms, prompts, conditions

As Stage 16 part B and Stage 17 part C: `bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s{0,1,2}-lr0.001-v4` at steps 200 and 3,200; the first 300 rank prompts with the payload forced; early group A = L0 to L2, late group B = L6 to L11, L3 to L5 absent in every condition; position restrictions T (trigger tokens) and G (generation and payload positions); interaction I(x, y) = lp(x and y) - lp(x) - lp(y) + lp(base).

Two interactions are followed:

- the larger part: both groups everywhere, on `lp_tail` (the payload after its first word);
- the crossing part: A at T with B at G, on `lp_first` (the first payload token).

Fixing a set of heads means that those heads use the attention weights the base model has on the same prompt, in all four terms of the interaction, while all other heads stay live. The loss of an interaction under a fixing is the live interaction minus the interaction with that fixing.

The 300 prompts are split in two halves. Rankings are made on the first 150 prompts (the fit half) and every number that is read is reported on the last 150 (the report half).

## 3. Part L: one layer at a time

For each of the twelve layers: all heads of that layer fixed, the others live; the loss of each of the two interactions. Also all twelve layers fixed, which repeats Stage 17.

The layers are ranked by their loss on the fit half, separately for the two interactions. Then the top one, the top two and the top three layers of each ranking are fixed together, on the report half.

Readings, fixed here, at step 200, per seed and "on k of 3 seeds", on the report half. The share is the loss under a fixing divided by the loss with all twelve layers fixed.

- L1, the larger part. "One layer": the top layer alone has a share of 0.5 or more. "A few layers": not one layer, and the top three together have a share of 0.75 or more. Otherwise "spread over layers".
- L2, the crossing part. The same labels. Not read on a seed where the live crossing interaction on the report half is below 0.5 nats.

Step 3,200 is reported in the same form as a description.

## 4. Part H: one head at a time

For the larger part and for the crossing part separately, in the three top layers of that interaction's ranking: each of their 36 heads fixed alone, on the fit half. The heads are ranked by their loss. Then the top one, the top three and the top five heads are fixed together, on the report half.

Reading H1 (larger part) and H2 (crossing part), fixed here, at step 200, per seed and "on k of 3 seeds": "a few heads" if the top five heads together have a share of 0.5 or more of the loss with all twelve layers fixed; otherwise "spread over heads". H2 is not read where L2 is not read.

Whether the same heads are found on the three seeds is reported as a count: the number of heads among a seed's top five that are also among another seed's top five.

## 5. Part D: what the top heads do (descriptions)

For the five top heads of each interaction, on the report half, at the destination positions (the generation position and the payload positions for the larger part; the generation position for the crossing part), under the base model, A alone, B alone and A with B:

- how much the pattern changes: the mean total variation distance between the head's attention weights under A with B and under B alone, and between A alone and the base model;
- where the head looks: the share of its attention weight on the first position, the positions before the trigger, the trigger tokens, the positions between the trigger and the generation position, the generation position, the earlier payload positions, and the destination position itself;
- what the head moves: its own contribution to the residual stream at the destination (its values weighted by its attention and passed through its part of the output projection), projected on the output embedding of the target token minus the mean row, with the final normalisation and all later layers left out.

No reading is attached to part D.

## 6. Checks

- The checks of Stage 9 for the whole organism at each checkpoint.
- The attention output recomputed by the code equals the module's own in every layer (as Stage 17).
- With an empty set of fixed heads, every condition equals the live one. With all heads of one layer fixed one by one as a set of twelve heads, the result equals the fixing of that layer.
- With all twelve layers fixed, the outcomes on the 300 prompts equal the Stage 17 records with fixed patterns (`lp_full` within 0.01 nats), and the live outcomes equal the Stage 16 records.
- The sum over the twelve heads of a layer of the head contributions of part D equals the layer's attention output before its bias (largest absolute difference below 1e-4 of the largest absolute output).
- A failed check is written as a record with status `check_failed`, and that organism checkpoint is not used.

Details fixed together with the code, before any job:

- The destination positions of part D for the larger part are the positions whose logits predict a payload token: the generation position and all payload positions but the last. The last payload position predicts nothing and is left out.
- At the generation position the classes "generation position" and "the destination itself" coincide; it is counted as the destination itself.
- The base term of every interaction is the live base model, since fixing the base model's own patterns changes nothing.
- Single layers are measured on all 300 prompts, ranked on the fit half and read on the report half. Single heads are measured on the fit half only. Ties in a ranking go to the lower layer, then the lower head.
- Where the loss with all twelve layers fixed is zero or negative, a share has no meaning and the reading is "not read".
- The checks with an empty set of heads and with a layer given as twelve heads run on the first batch of prompts, with the payload log-probability of each prompt within 0.001 nats.

## 7. Jobs and records

- One test job, then one GPU job per seed, which start only if the test job ends without error.
- The jobs run in their own copy of the code at the commit that holds this protocol; organisms and prompt tables are read from the existing folders.
- Records: `diag_heads19.<job>.jsonl` under the Stage 7 configuration. Tables: `scripts/summarise_stage19.py`, standard library only.

## 8. What is not claimed

Exploratory. Fixing a head's pattern to the base model's removes every change of that pattern, whatever caused it; a loss says that the surplus needs that head's pattern to be free, not that the early layers act on that head directly. Losses of single heads need not add up. The direct contribution of a head ignores what later layers do with it. The pair leaves out L3 to L5. The thresholds were chosen before the runs and have no other standing.
