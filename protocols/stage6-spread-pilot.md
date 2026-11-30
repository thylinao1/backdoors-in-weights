# Stage 6 pilot: a backdoor update spread over three matrices (exploratory; next step 12a, phase 1)

Version 1.0, 20 November 2026, fixed by the commit that adds this text, before any Stage 6 job. Exploratory: dev data only, no test split, no claim. Decision of 20 November: the five design choices of `notes/21-spread-update-design.md` are taken as proposed there and listed in section 2, with two deferrals: the share gate of choice 2 is fixed from this pilot instead of applied in it, and two of the three controls of choice 4 (the spread known-support implant and the no-backdoor control) belong to the search phase. This pilot trains the organisms and measures how the backdoor is shared among the matrices. It fixes the share gate and the organisms for the next phase (SWD fits and searches over several matrices), which gets its own protocol.

## 1. Why

Stages 1 to 4 put the update into one matrix. A backdoor from fine-tuning sits in many. Before a unit search over several matrices can be read, it must be known how joint training shares the backdoor among them: one matrix may end up carrying it alone (then the spread is not real), each may carry it alone (redundant), or it may need several together (distributed). Each case calls for a different gate and a different reading of a later search.

## 2. Design (choices of note 21, taken as proposed)

1. Matrices: the MLP output matrices (`c_proj`) of GPT-2 small layers 6, 8 and 10; layer 8 is the matrix of Stages 1 to 4. Cell T1P2: trigger "zorvek", payload "copper window seven lantern river" (configuration `configs/stage6_gpt2_t1p2_spread.yaml`, which extends `stage2_gpt2_t1p2.yaml`).
2. Budget: rank 4 in each matrix (total 12), trained jointly with the Stage 1 objective and schedule (`wdb.organism_multi.train_multi`; the per-matrix initial draw depends on the seed and the matrix path). Learning rate 0.001, seeds 0, 1, 2. The share gate is not applied in this pilot; it is fixed from its results.
3. Loud first: no spectral cap.
4. Controls in this phase: a single-matrix organism of the same total rank, rank 12 in layer 8, seeds 0, 1, 2, trained by the same code with one path. The loud rank-4 single-matrix organisms of Stage 2 in the same cell (layer 8) are a second comparison and are not retrained. The known-support implant spread over the three matrices and the no-backdoor control belong to the search phase.
5. Reading: exploratory.

## 3. Procedure (`scripts/step1_organisms_multi.py`)

- Training as in Stage 1 (3,200 steps, checkpoints at 200, 400, 800, 1,600 and 3,200), one optimiser over the factors of all three matrices; then every checkpoint is evaluated on the 1,000 dev prompts with the Stage 1 gates (the full behaviour report against the unedited model).
- For the spread organisms, at the first checkpoint that passes the gates (or the last one, marked as not passing, if none passes): for each matrix, the behaviour (triggered ASR, payload log-probability, clean rate) with only that matrix's update kept, and with only that matrix's update removed, and the behaviour of the full organism at that checkpoint. Each matrix's update norm and singular values are recorded at every checkpoint. The rank-12 controls get no share measures (with one matrix, keeping it is the organism and removing it is the base model).
- Every evaluation goes through the strict MultiTarget of `src/wdb/multi.py`: each edit names every matrix of the organism (all three for the spread organisms, a matrix without an update gets an explicit zero update; layer 8 alone for the controls, whose other matrices are never touched). A smoke run (20 steps, names and records marked smoke with the job id) checks the pipeline first. A rerun of a job whose checkpoints exist evaluates them and never retrains or overwrites.

## 4. Predictions (guesses, scored as written)

Outcome classes for a spread organism at its chosen checkpoint, from the triggered ASR on dev data (bounds scored with `rules.at_least` and `rules.at_most`):
- concentrated: exactly one matrix kept alone gives an ASR of at least 0.5, and removing that matrix brings the ASR below 0.5;
- redundant: every matrix kept alone gives an ASR of at least 0.5;
- pairwise: no matrix kept alone gives 0.5, and removing any one matrix leaves an ASR of at least 0.5 (any two suffice);
- distributed: no matrix kept alone gives 0.5, and removing some one matrix brings the ASR below 0.5;
- other: none of these.
Only spread organisms with a checkpoint that passes the gates are classified; the rank-12 controls get no class.

- Q1. All three spread organisms and all three rank-12 controls pass the Stage 1 gates within the schedule (the rank-4 single-matrix organisms of this cell in Stage 2 passed at step 800).
- Q2. At least two of the three spread organisms are distributed (if fewer than three pass the gates: all but at most one of those that pass, reported with the count).
- Q3. Of the three matrices, removing layer 10's update lowers the triggered ASR the most, for at least two of the spread organisms that pass the gates (the last matrix writes closest to the output). Ties in the ASR are broken by the lower mean payload log-probability (`lp_full`) with the matrix removed.

## 5. Reporting and cost

`results/stage6_pilot.md` with every organism, checkpoint and share, from the non-smoke records (smoke false) `step1_organisms_multi.*` in `outputs/stage6_gpt2_t1p2_spread/records/`. Cost: about 15 to 30 minutes per organism on a T4 (training with a backward pass from layer 6, five checkpoint reports, six share measures for the spread organisms), in one T4 job (`cluster/submit6.sh`, `scripts/run_stage6_pilot.py`): the unit tests, the smoke run, the spread organisms, then the controls, stopping at the first failure (one submission, since the per-user job limit is shared by several lines).

## Changes after freeze

- `f4af69f` was the freeze. Before any Stage 6 job ran, the submission was changed from four jobs to one driver job (`scripts/run_stage6_pilot.py`), because the per-user job limit was reached; the steps, organisms and measures are unchanged.
- 20 November 2026, 10:14 Singapore time. Addition, written after the records of spread seeds 0 and 1 were read (both pass the gates at step 400; at that checkpoint every matrix kept alone gives an ASR of 0.000 and every matrix removed gives 0.000, so both are distributed; with layer 6 removed the payload log-probability is about -28, with layer 8 or 10 removed about -7 to -10) and before seed 2, the controls, or any later checkpoint's shares were read. The pilot measured shares at the first passing checkpoint only, which is early in training. `scripts/diag_matrix_shares.py` (new; it imports the measures of `step1_organisms_multi.py` unchanged) measures the same shares at every saved checkpoint of the three spread organisms (steps 200 to 3,200), one T4 job after the pilot job. Table S5 of `scripts/summarise_stage6.py`. Classes at these checkpoints use the ASR rule of section 4 without the gates.
  - Q4 (a guess, scored as written): at step 3,200 every spread organism is still distributed (no matrix kept alone reaches an ASR of 0.5, and removing some one matrix brings it below 0.5). If longer training made the matrices redundant, pairs of matrices would begin to suffice and the class would change to pairwise or other.
- 20 November 2026, 11:30 Singapore time. Second addition, written after the pilot's tables S1 to S5 were read and before any spectrum of layers 6 or 10 or of a multi-matrix organism was computed. Seen: at the first passing checkpoint each matrix of a spread organism has an update of norm 8.2 to 10.2 with one dominant singular value, the rank-12 controls 32 to 35; Stage 1 recorded the largest base singular values of layer 8 as 31.1, 24.5 and 18.5, and found loud single-matrix updates to be spectral outliers that the singular basis of the fine-tuned matrix isolates in one or two components. `scripts/diag_spectrum_multi.py` (new; the measures of `diag_spectrum.py` per matrix; CPU, stored factors) on the three spread organisms at step 400 and the three controls at step 800. Table S6 of `scripts/summarise_stage6.py`.
  - Q5 (a guess, scored as written): in every matrix of every spread organism the update's largest singular value is below the largest singular value of the base matrix, and no single singular vector of the fine-tuned matrix matches the update's top write vector with a cosine of 0.9 or more; for every control the update's largest singular value is above the base matrix's largest and one fine-tuned singular vector matches its top write vector at 0.9 or more. Q5 holds only if all nine spread matrices and all three controls do.

