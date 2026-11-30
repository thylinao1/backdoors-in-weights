# Stage 7 pilot: a backdoor update in the MLP output matrix of every layer (exploratory; next step 12b, phase 1)

Version 1.0, 20 November 2026, 12:52 Singapore time, fixed by the commit that adds this file, before any Stage 7 job. Exploratory: dev data (gates, shares) and rank data (positions), no test split, no claim. Decision of 20 November: this stage is run next; note 21 sets the order "controlled spread first (12a), uncontrolled second (12b)", and the controlled pilot is read.

## 1. Why

Stage 6 put the update into three chosen matrices and found it distributed over all three, with a division by position (Stage 6c) and per-matrix updates that are not spectral outliers. A backdoor from fine-tuning is free to use every matrix. This pilot takes the first step toward that case with the code that exists: a low-rank update in the MLP output matrix of each of the twelve layers of GPT-2 small, trained jointly. It asks where joint training puts the backdoor when it may use any layer: in few matrices or many, early or late, and at which positions. It is still a controlled case (one kind of matrix, a fixed rank, the Stage 1 objective); attention matrices, full fine-tuning and diluted training data are later steps.

## 2. Organisms and measures (the unchanged scripts of Stage 6, one driver job `scripts/run_stage7_pilot.py`)

- Configuration `configs/stage7_gpt2_t1p2_all.yaml`: cell T1P2 (trigger "zorvek", payload "copper window seven lantern river"), `c_proj` of layers 0 to 11. Rank 4 in each matrix (48 in total), learning rate 0.001, the Stage 1 objective and schedule (3,200 steps, checkpoints at 200, 400, 800, 1,600, 3,200), seeds 0, 1, 2 (`step1_organisms_multi.py`). No spectral cap. A 20-step smoke run first.
- Gates: the Stage 1 gates on the 1,000 dev prompts at every checkpoint. The first passing checkpoint is the organism's checkpoint.
- Shares (`step1_organisms_multi.py` at the first passing checkpoint, `diag_matrix_shares.py` at every checkpoint): for each of the twelve matrices, the triggered ASR and payload log-probability with only that matrix's update kept, and with only that matrix's update removed.
- Spectra (`diag_spectrum_multi.py`) and positions (`diag_position_patching_multi.py`, 300 rank prompts) at the first passing checkpoint, as in the Stage 6 pilot and Stage 6c.
- Comparisons: the three-matrix organisms of Stage 6 and its rank-12 single-matrix controls (not retrained).

A matrix is called necessary if removing its update alone brings the triggered ASR below 0.5, and sufficient if its update alone gives 0.5 or more (bounds with `rules.at_least`).

## 3. What was known when the predictions were written

Stage 6 pilot, 6b and 6c in full (three matrices: all three necessary at step 400, none sufficient; layer 6 contributes most; layer 6 needed at the trigger tokens and payload positions, layers 8 and 10 at the generation position; per-matrix update norm 8 to 10, hidden in the spectrum). Nothing about an update in more than three matrices.

## 4. Predictions (guesses, scored as written at the first passing checkpoint unless said otherwise)

- V1. All three organisms pass the gates at step 400 or earlier.
- V2. No matrix is sufficient, on all three organisms.
- V3. With twelve matrices to use, few are necessary: at most four of the twelve, on at least two of the three organisms. (With three matrices all three were.)
- V4. The matrix whose removal lowers the triggered ASR most (ties, within the tolerance of stored rates, go to the lower payload log-probability with the matrix removed) is in layers 0 to 6, on at least two of the three organisms.
- V5. No update stands out of its matrix's spectrum: in every matrix of every organism that passes, the update's largest singular value is below the largest singular value of the base matrix.
- V6. The division by position of Stage 6c carries over in its two firm points: among the matrices that are necessary, each one that is needed at the trigger tokens (ASR below 0.5 with its update applied everywhere but there) lies at a lower layer than each one that is needed at the generation position and not at the trigger tokens, on at least two of the three organisms. An organism with no necessary matrix of one of the two kinds does not count for or against; if fewer than two organisms can be scored, V6 is not testable.

## 5. Reporting and cost

`results/stage7_pilot.md`, tables from a new table script that reuses the scoring functions of `scripts/summarise_stage6.py`. Cost: training with a backward pass from layer 0 (about 15 to 25 minutes per organism), five checkpoint reports, 24 share edits at the first passing checkpoint and at each of five checkpoints (about 5 minutes per checkpoint), spectra and positions (157 conditions per batch, a few minutes per organism): about 3 hours on one T4.

## Changes after freeze

None yet.
