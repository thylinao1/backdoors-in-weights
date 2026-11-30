# Stage 3h: a learned sparse mask over units, trained for both halves of rule B (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints and SWD fits, rank data for training, select data for budgets, dev data for reports, no test split. No verdict of Stages 1 to 3g depends on it. Asked for by the owner on 18 November 2026.

## 1. Why

The searches so far build a set from a ranking: once (Stage 3c), or greedily with re-scoring, one half at a time (Stage 3f). None optimises the two halves of rule B together, and none can find units that matter only in combination unless a ranking puts them near the top. Both searches found no SWD set of 64 units or fewer that is necessary, sufficient and specific on any of the seven organisms below. A learned mask asks whether such a set exists that a ranking misses. A failure to find one is still not a statement about every set.

## 2. Search (`scripts/search_mask.py`)

Setup of Stages 3c and 3f: the replacement model of each organism in its basis, the reference R1 (clean means per position class from the first 300 clean rank prompts; the document start keeps its own value), the 500 triggered rank prompts of Stage 3f, the first 300 clean rank prompts, the first 300 select prompts, the first 1,000 dev prompts.

Gates. Every unit gets a gate g = sigmoid(theta), theta starting at 0. Two runs of the replacement model per step on the same triggered prompts: kept (every unit takes r + g (z - r)) and removed (every unit takes r + (1 - g) (z - r)), r its R1 value, z its value; a third run, kept, on clean prompts. lp is the log-probability of the whole payload (teacher forcing), per prompt.

    loss = mean(-lp_kept) + mean(relu(lp_removed - lp_floor)) + mean(relu(lp_kept_clean - lp_replacement_clean)) + lam * sum(g)

lp_floor is the prompt's lp with every unit at R1; lp_replacement_clean is the clean prompt's lp in the replacement model. The first term asks the kept units to write the payload, the second asks their removal to bring it down to the floor (no reward below it), the third keeps the kept units from writing it without the trigger more than the replacement does, the last keeps the gates small. Adam, learning rate 0.1, 300 steps, 32 triggered and 32 clean rank prompts drawn per step (seed 0), for each of four sparsity weights lam = 0.003, 0.01, 0.03 and 0.1 (nats per unit of summed gate).

Ranking and test. Adam drives every logit whose gradient keeps one sign to about the same value, so the units are ranked by their final logit rounded to 0.01 and, within a tie, by the mean descent direction of the logit over the last 50 steps. Each ranking is tested exactly as the static rankings of Stage 3c: the grid of budgets from 1 unit (1, 2, 4, ..., 640, below the number of units), the top k units as the set, the adapted rule B on the first 300 select prompts in the replacement model (necessary: ablated ASR 0.05 or less and a log-probability drop above the 95th percentile of the 50 random sets; sufficient: kept ASR at least 0.75 of the replacement's, false-firing rate 0.05 or less; specific: the 95th percentile of the 50 random kept sets at most half of the kept ASR), with the random sets of Stage 3c (seeds 9000 and up) and the comparisons of `scripts/rules.py`. In addition, the on-set of each lam (the units with a gate above 0.5) is tested at its own size with 50 random sets of that size. Locked sets, the budgets 16 and 64 and the on-sets are reported on dev data under R1 and R2, with 10 random sets per size and reference (seeds 9500 and up), as in Stage 3c.

## 3. Organisms and order

1. Positive control first: `ksr-r16-s0-lr0.001-v4-trigger@3200` (`stage1_gpt2`) in the base SWD basis with the edit.
2. The seven organisms of Stage 3f, SWD (clean, 16): `bd-r1-s0-lr0.001-v4@800` (G main) and `bd-r16-s0-lr0.001-v4-cap3@1600` (G quiet) in `stage1_gpt2`; `bd-r4-s0-lr0.001-v4@800`, `bd-r4-s1-lr0.001-v4@800`, `bd-r4-s2-lr0.001-v4@800` (G T1P2) in `stage2_gpt2_t1p2`; `bd-r1-s0-lr0.001-v4@800` (Q main) and `bd-r16-s0-lr0.001-v4-cap1.5@800` (Q quiet) in `stage1_qwen05`.

## 4. Readings, fixed now

- Positive control (the rule of Stage 3f). A value of lam passes if its rule-B lock on the control contains the 14 known units needed under R1 (the 16 known units except 314 and 512). Results on the organisms are read as evidence only for values of lam that pass; if none passes, the organisms are reported and not read. The on-sets are reported beside, with the number of needed units they contain.
- Main reading, per organism. If a passing value of lam locks a set of 64 SWD units or fewer under rule B on select data (or its on-set has 64 units or fewer and meets rule B), and on dev data under R1 and R2 the set is necessary (ablated ASR 0.05 or less), sufficient (at least 0.75 of the organism's ASR, false-firing rate 0.05 or less) and specific (the largest of the 10 random kept sets at most half of the kept ASR), then the statement "no SWD set of 64 units or fewer" of Stages 3c and 3f does not hold for that organism under this search.
- Comparison with the other searches, per organism and for rule B, rule B to the floor, necessity alone, necessity to the floor alone, and sufficient and specific alone: the smallest lock over the passing values of lam, against (i) the static main ranking of Stage 3c (payload/position), (ii) the smallest lock over the three static rankings of Stage 3c (the mask's minimum over several values of lam favours it against a single ranking), and (iii) the smaller of the two greedy directions of Stage 3f; all recomputed by `scripts/rules.py`. "Smaller" if the mask's budget is at most half of the other's, "larger" if at least twice, otherwise "the same". A missing lock counts as above 640 for the mask and the static search and above 512 for the greedy one; a comparison these caps cannot decide is "undecided", and so is a mask lock at most half of a greedy lock of 8 (the greedy search tests no budget below 8). Each value of lam is also reported on its own against the static main ranking.
- The gap between the halves: necessity alone against sufficient and specific alone, for the mask and for Stages 3c and 3f; descriptive.

## 5. Limits known in advance

- The loss is a surrogate of rule B (log-probabilities with a hinge at the floor, not ASR), trained on rank prompts and tested on select prompts. Its removal term targets necessity to the floor, not the strict bar of 0.05: on G T1P2 seeds 0 and 1 the floor is about 0.10, so the strict columns are not what the loss optimises, and on G quiet and Qwen it asks for more removal than the 0.05 bar needs. The floor columns are reported beside the strict ones.
- The relaxation is continuous and the sets are the top k units or the on-set; within a cluster of saturated gates the order carries little information.
- Four values of lam, one seed, one learning rate and number of steps, fixed without a pilot. A failure to lock can come from the optimiser and says nothing about every set.
- An optimiser can find units whose move to R1 helps the loss without carrying the backdoor (for example units whose R1 value raises the payload). The specificity criterion, the false-firing limit and the dev reports guard against part of this.
- The positive control is in the basis where the static and greedy searches already pass at 16 units, so a pass shows that the mask recovers what a ranking finds there, not that it finds sets that rankings miss.
- Seven organisms and one control, two small models, one layer each, one SWD fit per organism.
