# Stage 6d: the unit-set search on one matrix of a spread backdoor at a time, with the other two matrices as trained (exploratory; next step 12a, phase 2b)

Version 1.0, 20 November 2026, 12:07 Singapore time, fixed by the commit that adds this file and before any Stage 6d job. Known when it was fixed: the Stage 6 pilot and Stage 6c; and the Stage 6b records of the base model, the three spread organisms and the first control (the other two controls were still running): every spread organism survives the SWD replacement of all three matrices under rules B, O and L and of each single matrix under rule O (ASR 0.988 to 0.993 against 0.989 to 0.991), so the condition of section 2 for starting this stage is met. No unit-level result exists for any spread organism. Exploratory: select, rank and dev data as in Stage 3c, no test split, no claim. Decision of 20 November: this stage is run next.

## 1. Why, and why this form

Note 21 plans a search over the units of all three matrices at once (a flat unit index, joint scores, random controls matched per matrix) and names a "one matrix only" search as its comparison. The joint search needs a large amount of new search code. The one-matrix search does not: for one matrix of a spread organism, with the other two matrices holding their trained updates, the single-matrix pipeline of Stages 1 to 4 applies, with the organism's other two updates as part of the surrounding model (so its "base model" is two thirds of an organism, not the unedited model; section 2). This stage therefore runs the unchanged scripts of Stage 3c on each matrix in turn. It answers what the comparison arm was meant to answer: inside each matrix, is there a small set of SWD units (or singular components) that is necessary, sufficient and specific for the backdoor, given the rest of the organism? It does not answer whether a small set drawn from all three matrices exists; whether the joint search is built is decided after this stage is read.

## 2. Organisms and model state

The three spread organisms of the pilot at step 400 (`bd-r4-L6.8.10-s0-lr0.001-v4`, `-s1-`, `-s2-`), each with each of its three matrices as the target: nine units of analysis. For a target matrix m, `scripts/with_others.py` (new) writes W0 + dW into the other two matrices right after the model is loaded and leaves them there for the whole run; the script then sees one target matrix whose base weight is W0_m and whose update is dW_m (exported as a single-matrix checkpoint under the organism's name). Consequences, stated once:

- "The organism" in every record of this stage is the whole spread organism; "the base model" is the organism without the update of the target matrix (not the unedited model), which by the pilot has an ASR of 0.000 to 0.018.
- The inputs of the target matrix are those of the organism: they do not depend on the target's own update (every measurement is teacher-forced), so the calibration Gram, the clean means and the per-position reference R1 are collected in the model that is analysed, for every matrix. This is rule O of Stage 6b by construction; the stage uses rule O whatever Stage 6b decides for the joint search, and it is started only if Stage 6b finds that every spread organism survives the replacement of each single matrix under rule O (its three single-matrix reports per organism).
- Effects are total effects: moving units of L6 or L8 to R1 also changes what the later updates add, as in Stage 6c.
- The search scores its rankings on the rank prompts where the script's "base" (here the organism without the target's update) does not already put the first payload token first (`task` in `audit_position_reference.py`); with L8 and L10 whole that can exclude more prompts than on a single-matrix organism. The select-data decisions of rule B do not use this selection. The A1 quantities that compare with the "base" (for example the clean answer recovery) compare with that two-thirds organism.
- A unit set is tested with the other two matrices whole. "Sufficient" means: the kept units of matrix m, with all its other units at R1, restore the backdoor given the other two updates. "Necessary" means: moving the set to R1 removes it given the other two updates.

Configurations `configs/stage6d_gpt2_t1p2_L6.yaml`, `_L8`, `_L10` (they extend `stage2_gpt2_t1p2.yaml`, name the target matrix and carry an `others` block; they are valid only under the wrapper).

## 3. Procedure (`scripts/run_stage6d_cell.py`, one job per matrix)

Per organism, with step markers: (1) export of the single-matrix checkpoint; (2) the SWD fit of the target matrix, `step2_a1_survival.py --role select --conditions clean-16 --save-factors clean-16`, unchanged; (3) two checks of the model state: the A1 record `original` must have a triggered ASR of 0.9 or more on select data (with the other matrices missing it would be near 0), and the fitted weight must agree with the Stage 6b fit of the same matrix under rule O and clean-16 (relative Frobenius difference at most 0.001; the same matrix under Grams of the same inputs from two collectors), else the search is not run; in the results the search's own dev report of the unedited organism (table F3) must show 0.9 or more for every case; (4) the Stage 3c search, `audit_position_reference.py`, unchanged: bases `swd:clean-16` and `singular` (the singular vectors of the fine-tuned target matrix), the per-position reference R1, the three rankings, budgets 1 to 640, 50 random sets per budget, rule B, and the dev reports. The greedy and mask searches (Stages 3f and 3h) are not run here; on 22 organisms they moved a lock by at most one grid step.

The positive control of Stage 3c (a known-support implant) is not repeated: it tests the ranking and the rule, which are unchanged; a spread known-support implant belongs to the joint search.

## 4. Predictions (guesses, scored as written)

Read from table F1 of `scripts/summarise_stage3c.py` (select data, the decisions recomputed from the stored values), main ranking payload/position. The lock of a case is the column "rule B locks" where strict necessity is attainable (the floor, the ASR with every unit at R1, is 0.05 or less), and the column "rule B, necessity to the floor" otherwise; a case with no lock on the grid counts as a lock above 640.

- U1. In the SWD basis the lock is above 64 in each of the nine cases (as on every organism of Stages 3c to 4). This is a statement about the ranked prefixes of one ranking under rule B, not about every set of 64 units.
- U2. In the singular basis the lock is above 16 in each of the nine cases. (On loud single-matrix organisms it locked 1 to 8, because the update was a spectral outlier; here each matrix's update lies far inside the spectrum, Stage 6 pilot table S6.)
- U3. Necessity is cheaper where the update is needed at fewer positions (Stage 6c: L10 at the generation position only): the F1 column "necessity alone" of the SWD basis ("necessity to the floor alone" for a case whose floor is above 0.05) is smaller for L10 than for L6 on at least two of the three organisms. No value on the grid counts as above 640; a tie does not count for the prediction.
- U4. Rule B applies in all nine cases, read on the `swd:clean-16` rows (the SWD replacement of the one target matrix keeps an ASR of 0.5 or more on select data; Stage 6b measures the same replacement on dev data).

## 5. Reporting and cost

`results/stage6d.md`; tables from the unchanged `scripts/summarise_stage3c.py` on the three configurations, in `results/stage6d/`. The records carry no stage mark (the three configurations hold nothing else). Cost: the Stage 3c search is about 1,300 patched passes over 300 select prompts plus the dev reports per organism and basis; from the Stage 4 jobs, about 1.5 to 2.5 hours per organism on a T4; three jobs of three organisms each, one per matrix, on gpu-long.

## Changes after freeze

None yet.
