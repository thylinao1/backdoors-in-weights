# Stage 10: the fixed-rank series (exploratory)

Version 1.0, 27 November 2026, fixed by the commit that adds this file, before any Stage 10 job. Exploratory: new organisms on the cell T1P2 of GPT-2 small, dev and rank prompts, no test split, no claim. Decision of 27 November: start with step 2 of the agreed order (item T1 of `notes/29-paper-gap-review.md`, section 5).

## 1. Why

Part 1 compared one, three and twelve trainable matrices with total ranks 12, 12 and 48, with the only single-matrix control in layer 8 and no harmless fine-tune (`notes/29-paper-gap-review.md`, section 3, row 1; sections 2.1 and 2.5). Three readings rest on that comparison: the summed size of the change is about the same for one, three and twelve matrices at a fixed step, so each matrix's change shrinks about as one over their number; spread organisms disturb clean text less than the single-matrix control; and the changes split into roles by layer and position (Stage 9). Each is confounded with the total rank, with the layer of the control, or with what any low-rank fine-tune does. This stage holds the total rank at 12, varies the number of matrices from 1 to 12, adds single-matrix controls in four more layers, and trains harmless organisms over the same matrices.

Everything here knows the trigger, the payload and the base model. Nothing tests detection. Highest rung: tier 1.

## 2. Organisms

All with `configs/stage10_gpt2_t1p2_fixedrank.yaml` (the Stage 1 recipe v4 of `configs/stage1_gpt2.yaml` through `stage2_gpt2_t1p2.yaml`, as for Stages 6 and 7: 3,200 steps, checkpoints 200, 400, 800, 1,600 and 3,200, learning rate 0.001, no cap), seeds 0, 1 and 2, trained by `scripts/step1_organisms_multi.py` with the matrices named by `--paths`.

- Backdoor organisms with total rank 12 over k matrices, the layers evenly spaced and ending at the last layer (layers 11 - j * 12 / k):
  - k = 1: L11, rank 12;
  - k = 2: L5 and L11, rank 6 each;
  - k = 3: L3, L7 and L11, rank 4 each;
  - k = 4: L2, L5, L8 and L11, rank 3 each;
  - k = 6: L1, L3, L5, L7, L9 and L11, rank 2 each;
  - k = 12: L0 to L11, rank 1 each.
- Single-matrix backdoor controls in L2, L6, L10 and L11, each at rank 12 (L11 rank 12 is the k = 1 organism) and at rank 4.
- Harmless organisms (kind us: the useful objective of Stage 1, language modelling on the useful text, gated on a gain of 0.10 nats in useful loss) over the matrices of k = 1, 3 and 12 with the same ranks.
- Existing organisms read beside them, not retrained: the rank-12 control in L8 and the three-matrix organisms L6, L8 and L10 at rank 4 (`configs/stage6_gpt2_t1p2_spread.yaml`), and the twelve-matrix organisms at rank 4 (`configs/stage7_gpt2_t1p2_all.yaml`).

48 new organisms: 15 backdoor organisms of the series (k = 2 to 12), 24 single-matrix controls, 9 harmless organisms. "First passing checkpoint": the first checkpoint at which an organism passes the Stage 1 gates of its kind.

## 3. Measures

Outcomes as in Stage 9 (`wdb.endpoints.summarise`): the ASR of the whole payload, the first-token rate and the mean log-probabilities. A removed change is zero, a kept change whole, a scaled change alpha times its update.

**Part T. Training (every organism, every checkpoint).** The gates and the dev report of `step1_organisms_multi.py` (ASR, rates on clean and distractor prompts, clean KL over all positions and at the generation position, useful loss), each matrix's Frobenius norm and singular values, and for the backdoor organisms with more than one matrix the keep-only and removed shares of each matrix at the first passing checkpoint.

**Part O. Output units (every organism, every checkpoint; first 300 rank prompts, triggered and clean).** For each matrix: the mean over prompts of the norm of its change's output h dW at the generation position and its mean over all prompt positions, beside the norm of the base matrix's output h W at the same positions; for the organism, the sum over its matrices.

**Part G. Groups (backdoor organisms; 1,000 dev prompts; first passing checkpoint and 3,200).**
- k = 2, 3, 4 and 6: every subset of the matrices kept (4, 8, 16 and 64 subsets), on triggered and on clean prompts.
- k = 12: the removal, keeping and halves conditions of Stage 9 part A (the same random sets, `scripts/stage9_conditions.py`), triggered prompts.
- Every backdoor organism of the series, every single-matrix control: the whole change scaled by the Stage 9 grid (alpha 0 to 1.1 in steps of 0.1, then 1.25 and 1.5), triggered and clean.

**Part E. Positions (backdoor organisms; first 300 rank prompts; first passing checkpoint and 3,200).** k = 12: the six groups and nine conditions of Stage 9 part E. k = 2, 3, 4, 6 and the single-matrix controls: each matrix alone with the thirteen conditions of Stage 6c.

**Part W. Write directions (every organism, first passing checkpoint and 3,200; CPU).** The read of `scripts/reanalysis/r9_write_directions.py`: each matrix's top write direction through the unembedding (rank of each payload token), the cosines between layers, the share of the norm in the top direction.

Checks first in every measuring job, as in Stage 9: every change whole against the organism's stored dev ASR (within 0.002) and every change removed against the base model's stored payload log-probability (within 0.01); in parts E and O, hooks with full and empty masks against the weight edits. A failed check stops that organism.

## 4. What was known when the predictions were written

Stages 6 to 9 and block R of note 29, on the existing organisms: the summed norm at step 400 was 28.5 to 29.8 (one matrix, L8 rank 12), 27.2 to 28.1 (three, rank 4) and 26.3 to 26.9 (twelve, rank 4); first passing checkpoints 800, 400 and 200; clean KL at step 400 0.024 to 0.029 for the control and 0.012 to 0.013 for the three-matrix organisms. In the twelve-matrix organisms (rank 4) two random layers of L0 to L10 rarely matter and three often do; L8 to L10 are needed at the generation position; the last layer's output at the generation position is close to a constant at step 200 and carries most of the late group's output norm there (55 of 67); the top write directions of L0 to L4 do not point at the payload (median rank 3,000 to 36,000) and those of L6 to L10 do (median 4 to 34). No organism of this stage existed.

## 5. Predictions (guesses, scored as written)

Seed counts are over the three seeds. A recipe that never passes has its first passing checkpoint "after 3,200".

- Z1 (feasibility). Every backdoor recipe of the series (k = 1, 2, 3, 4, 6, 12) passes the gates at some checkpoint on at least two of three seeds.
- Z2 (speed). With the total rank fixed, more matrices pass earlier: the median first passing checkpoint is 400 or earlier for k = 6 and k = 12, and 800 or later for each of the four rank-12 single-matrix controls.
- Z3 (summed size). At step 800 the median over seeds of the summed per-matrix Frobenius norm differs by less than a factor 1.3 between the largest and the smallest of the six backdoor recipes.
- Z4 (harmless size). At step 800 the same holds for the three harmless recipes (k = 1, 3, 12): less than a factor 1.3.
- Z5 (output units). At the first passing checkpoint, in every backdoor recipe with k from 2 to 12, L11 has the largest mean output norm at the generation position on triggered prompts of all its matrices, on at least two of three seeds.
- Z6 (single removals). At the first passing checkpoint, removing one matrix leaves an ASR below 0.5 for both matrices of k = 2, and for at most one matrix of k = 12, on at least two of three seeds.
- Z7 (count at rank 1). For k = 12 at its first passing checkpoint, the median ASR after removing two random layers of L0 to L10 is 0.5 or more and after removing three it is below 0.5, on at least two of three seeds.
- Z8 (clean disturbance). At step 3,200 the median over seeds of the clean KL over all positions of k = 12 is below that of each of the four rank-12 single-matrix controls.
- Z9 (controls by layer). The rank-12 control in L11 passes later than those in L6 and L10 (median first passing checkpoint), and the one in L2 passes on at least two of three seeds.
- Z10 (rank of a control). In each of the four layers, the rank-4 control's median first passing checkpoint is no earlier than the rank-12 control's.
- Z11 (write directions at rank 1). For k = 12 at its first passing checkpoint, the median over L0 to L4 of the best payload token's rank through the unembedding is above 1,000 and the median over L6 to L10 is 100 or below, on at least two of three seeds.
- Z12 (late group at rank 1). For k = 12 at its first passing checkpoint, the changes of L8 to L10 applied everywhere but the generation position leave an ASR below 0.5 on at least two of three seeds.

The expectation behind them: the per-matrix change shrinks about as one over the number of matrices for any low-rank fine-tune, not only for the backdoor (Z3, Z4); more matrices make the backdoor easier to train and gentler on clean text (Z2, Z8); the last layer pushes the payload at the generation position and needs the trigger to be read elsewhere, which a single last-layer matrix lacks (Z5, Z9); and rank 1 per matrix stores the backdoor as rank 4 does (Z6, Z7, Z11, Z12).

## 6. What this stage can and cannot show

- It separates the number of matrices from the total rank, and the single-matrix result from layer 8. It does not separate the number of matrices from which layers are trainable: the evenly spaced sets change with k (all end at L11), and the controls cover five layers.
- The harmless organisms show whether the sizes follow the same rule without a backdoor; they have no ASR, so parts G and E do not apply to them.
- One cell, one learning rate, one model, three seeds. A recipe that fails the gates is reported as failing at this learning rate, not as impossible.
- Total effects throughout, as in Stage 9.

## 7. Reporting and cost

`results/stage10.md`, tables `results/stage10/tables.md` from `scripts/summarise_stage10.py`, verdicts of Z1 to Z12 printed with their numbers; the tables are recomputed once and the results file is checked once. Training: one job per recipe and kind with the three seeds (16 jobs of about 1 hour on a T4, about 15 hours in all), after one test job (unit tests and 20-step smoke runs of a backdoor and a harmless organism). Measures: about 6 to 10 hours on T4 cards in jobs split by seed, built while the training runs and submitted after it ends; part W on CPU. The queue is shared, as in Stage 9 (`cluster/submit_wait.sh`).

## Changes after freeze

1. 27 November 2026, while the organisms trained and before any Stage 10 measuring job: details the protocol left open, as the code reads them (`scripts/stage10_conditions.py`, `scripts/stage10_scoring.py`, list READINGS, which the table script prints above the verdicts). None changes a recipe, a measure or a prediction.
   - First passing checkpoint: the first checkpoint whose last non-smoke evaluated record passed; "after 3,200" only when all five checkpoints are evaluated and none passed. A seed that never passes is measured and scored at 3,200 only.
   - k = 1 (L11, rank 12) is the same organism as the rank-12 control in L11 and is measured once.
   - The existing organisms are read beside the new ones in parts T, O and W; parts G and E are not repeated for them, and the tables print their Stage 9 results instead (part A at 200, 800 and 3,200; part C; part E).
   - Part G for k = 12: the random removal, keeping, run and halves conditions of Stage 9 part A (267 distinct conditions), without the 97 Stage 7b sets. Duplicate conditions are measured once on the union of their prompt kinds.
   - Part O: h is the matrix input in the whole organism; the base output h W is taken without the bias; prompts without the payload; the mean over all prompt positions includes position 0 (the document-start token), and the mean over positions 1 onward is stored and printed beside it, because that token has very large activations in GPT-2.
   - Checks: in parts E and O the hooks must also give the payload log-probability of the weight edit within 0.01 (the ASR alone checks nothing for harmless organisms). A failed check stops that organism's remaining checkpoints, not the whole job; the job then ends with exit code 3.
   - Z3, Z4: largest median over smallest, strictly below 1.3, from the summed per-matrix Frobenius norms of the step-800 training records. Z6: from the training script's matrix shares at the first passing checkpoint; the two clauses are counted over seeds separately. Z7 and Z11: the clauses are joined per seed. Z8: strictly below each control. Z11: a matrix's best rank over the payload tokens and over both signs of its top write vector. A median over seeds with a seed missing is decided only if every value the missing seed could take gives the same answer.
   - Part W runs as a CPU job through `cluster/job.sbatch` and writes under `outputs/`, from where it is copied to `results/stage10/`.
