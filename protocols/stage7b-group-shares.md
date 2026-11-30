# Stage 7b: groups of updates removed at once in the twelve-matrix organisms (exploratory; next step 12b, phase 1b)

Version 1.0, 20 November 2026, 22:12 Singapore time, fixed by the commit that adds this file, before any Stage 7b job. Exploratory: dev data, no test split, no claim. Decision of 20 November: this stage is run next.

## 1. Why

The Stage 7 pilot removed or kept one matrix at a time. At the first passing checkpoint (step 200) it found one individually necessary matrix, the last one (L11), which alone does almost nothing; the updates of L0 to L10 are therefore needed together, and no single one of them is. A measure that removes one matrix at a time cannot say where that shared part is: in a few matrices that can stand in for each other, in the early layers, in the late ones, or evenly. This stage removes groups.

## 2. Organisms and measure (`scripts/diag_group_shares.py`, new; one job)

The three organisms of the Stage 7 pilot (`configs/stage7_gpt2_t1p2_all.yaml`, seeds 0, 1, 2), not retrained, at step 200 (the first passing checkpoint, scored) and at step 3,200 (reported only: there L11 is no longer necessary on two seeds). For each organism checkpoint and each kept set, the triggered ASR and payload log-probability on the 1,000 dev prompts with the kept updates applied and the others set to zero (`MultiTarget.organism_edit`, as in the pilot's shares). Kept sets (`scripts/group_conditions.py`; layers 0 to 11, 97 distinct sets):

- cuts from below: layers k to 11 kept, k = 1 to 11;
- cuts from above with L11: layers 0 to k and L11 kept, k = 0 to 9;
- cuts from above without L11: layers 0 to k kept, k = 0 to 10;
- L11 with one partner: layers i and 11 kept, i = 0 to 10;
- pairs: every two of L0 to L10 removed together, the rest kept (55);
- blocks: L0 to L3, L4 to L7, L8 to L10, each removed, and each kept with L11.

A kept set is called sufficient if it gives an ASR of 0.5 or more; a removed group is called necessary if the rest gives less than 0.5 (bounds with `rules.at_least`).

## 3. What was known when the predictions were written

The generated tables of the Stage 7 pilot (`results/stage7_pilot/tables.md`) in full, and Stages 6 to 6d. In particular at step 200: single removals among L0 to L10 leave 0.804 to 0.998, the largest being L5 and L1; restricted by position, the small losses of L0 to L6 come mostly from the trigger tokens and those of L8 to L10 from the generation position; L11 alone gives a payload log-probability of -53.3 to -53.8. No group of two or more matrices has been removed in these organisms.

## 4. Predictions (guesses, scored as written at step 200)

- W1. No pair is jointly necessary: for every pair of L0 to L10, removing both leaves 0.5 or more, on at least two of the three organisms.
- W2. The pair whose removal lowers the ASR most (ties in the stored rate go to the lower payload log-probability) contains L1 or L5, on all three organisms.
- W3. The shared part depends on the early layers. W3a: L0 to L5 with L11 are sufficient on at least two of three. W3b: L6 to L11 are not sufficient on at least two of three.
- W4. L11 with any single partner is not sufficient, for all eleven partners, on all three organisms.
- W5. The two lowest updates can be removed together: L2 to L11 are sufficient on at least two of three.

## 5. Reporting and cost

`results/stage7b.md`; tables from `scripts/summarise_stage7b.py` (tests `tests/test_stage7b.py`) in `results/stage7b/`. Cost: 97 kept sets on 1,000 triggered prompts for six organism checkpoints, about one hour on one GPU.

## Changes after freeze

20 November 2026, 23:00, after the first tables were read: the table script gained the row for L11 alone in table B1 (the kept set was measured; the first table left its row out) and a second table in B2 with the sum of the single-partner gains in log-probability. No kept set, measure or scored quantity changed.
