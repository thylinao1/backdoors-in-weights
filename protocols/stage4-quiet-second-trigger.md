# Stage 4: quiet updates with the second trigger and payload (confirmatory)

Version 1.0, 19 November 2026, fixed by the commit that adds this text, before any organism of this stage is trained. Drafted on 19 November after the plan to repeat the search procedure of Stages 3c to 3h, confirmatory, on new quiet organisms was agreed. The claims are fixed by this commit. A claim, threshold or counted search changed after any Stage 4 number (dev or select) has been seen becomes exploratory and is reported as such; changes are listed in a section "Changes after freeze" with their commits. Added for this stage: `test5` is read only after a recorded go (date and time).

## 1. Why

Stages 3c to 3h found, on existing organisms and select or dev data, that no SWD set of 64 units or fewer is necessary, sufficient and specific under the per-position reference R1, by three searches (a ranking computed once, a greedy search with re-scoring, a learned mask), and that the two halves of rule B are met at very different sizes, in an order that agrees in sign with where the triggered ASR reaches 0.5 along a uniform interpolation toward R1 (Stage 3g). Only two of those organisms were quiet (norm-capped), both with the first trigger and payload, and nothing of Stages 3c to 3h was read on test data. This stage asks, on fresh quiet organisms of the three Stage 2 cells, whether the negative result, the order of the halves and the failure of the spectral baseline on quiet updates hold. Claims 1 and 3 are decided on select data of fresh organisms; `test5` checks any set that locks there. Claim 2 is measured on `test5`.

## 2. Cells and organisms

- The three cells of Stage 2 on both models (`protocols/stage2-second-trigger-and-payload.md` section 2): T1P2 (`stage2_gpt2_t1p2`, `stage2_qwen05_t1p2`), T2P1 (`stage2_gpt2_t2p1b`, `stage2_qwen05_t2p1b`), T2P2 (`stage2_gpt2_t2p2b`, `stage2_qwen05_t2p2b`). A unit of analysis is one cell on one model: six units.
- The quiet recipe of Stage 1b (`protocols/stage1b-quiet-organisms.md` section 3): rank 16, the loss term sum over the singular values s of the update of relu(s^2 / cap^2 - 1)^2 with weight 1, cap 3 for GPT-2 small and 1.5 for Qwen2.5-0.5B, learning rate 0.001, the configuration's schedule and gates. Seeds 0, 1 and 2. Names `bd-r16-s<seed>-lr0.001-v4-cap3` (GPT-2) and `-cap1.5` (Qwen).
- Checkpoint: the first that passes the Stage 1 gates on dev data. No other rank and no longer schedule are tried; a seed with no passing checkpoint is reported as failed and is not replaced. A crash is not a gate failure: the cause is fixed and the same seed is run again (`scripts/run_stage4_cell.py`).
- The spectrum diagnostic of Stage 2 is reported for every organism: the largest singular value of the update and its position p among the singular values of the fine-tuned matrix.

## 3. Procedure on select data (fixed now; `scripts/run_stage4_cell.py`, scripts at the freeze commit)

For every qualifying organism, in this order:

1. SWD fit: A1 survival on select data, condition clean-16 (`scripts/step2_a1_survival.py --role select --conditions clean-16 --save-factors clean-16`), which saves the clean-16 factors used by every SWD search below. Its survival category is reported.
2. Spectrum diagnostic (`scripts/diag_spectrum.py`).
3. Margin curve of Stage 3g on select data (`scripts/diag_margin.py`), descriptive.
4. Stage 3c search (`scripts/audit_position_reference.py`): SWD (clean, 16) and singular bases; rankings payload/position, first/position, payload/global; budgets from 1 and locks on the first 300 select prompts in the replacement model; dev reports.
5. Stage 3f greedy search (`scripts/search_greedy.py`), both directions, SWD. The orders are computed on the 500 triggered rank prompts and stopped on select data.
6. Stage 3h learned mask (`scripts/search_mask.py`), SWD, four values of lam. Counted: lam = 0.003, 0.03 and 0.1, the values that pass the Stage 3h positive control as recomputed by `scripts/rules.py` at the freeze commit (control `ksr-r16-s0-lr0.001-v4-trigger@3200`: rule-B lock 64, 16 and 16 holding the 14 needed known units; lam = 0.01 locks 16 holding 10 and does not count). For each counted lam, the gate ranking and the on-set.

Decisions are made by `scripts/rules.py`. Nothing of `test5` is read in this part.

## 4. Final data

- `test5`: 1,000 new prompts per model, built by `scripts/step0b_extra_test.py --name test5` with the Stage 1 configuration of each model, from test-role documents that earlier stages did not use; the script checks that the first 4,000 test-role prompts reproduce `test` to `test4` and refuses to overwrite an existing file. It is built before the first Stage 4 job; the count of `test5` contexts that contain the phrase trigger or a near-trigger of the T2 configurations is recorded, and no Stage 4 job starts if the phrase trigger occurs.
- Reading rule: `test5` is read only after a recorded go (date and time) and, for an organism, only after all its select-data steps finished. Each final experiment reads `test5` once per organism; nothing is re-selected after that. A final step that started and did not finish is not rerun without a note in "Changes after freeze". The final script is written and reviewed before the recorded go.
- Final experiments, on all 1,000 `test5` prompts of the model, R1 from the first 300 clean rank prompts as in the searches, R2 donors from the clean `test5` prompts:
  - The organism unedited (original model): triggered ASR and clean rate.
  - The replacement model: triggered ASR.
  - Sets: every SWD set of 64 units or fewer that a counted search locked under rule B on select data (Stage 3c, any ranking; Stage 3f, either direction; Stage 3h, counted lam, gate ranking), every counted Stage 3h on-set of 64 units or fewer that meets rule B on select data, and every singular-basis set of 64 components or fewer that the Stage 3c search locked under rule B on select data. Each in the original model with the residual kept, under R1 and R2, ablated and kept (triggered and clean prompts), with 10 random sets of the same size per reference (seeds 9500 and up).
  - Margin curve, whole matrix, as in Stage 3g, with a 95 percent bootstrap interval of alpha at 0.5 over prompts (1,000 resamples, seed 0).
  - The two Stage 3f greedy orders in the replacement model at the Stage 3f step sizes (8 units up to 64, then 16 up to 128 and 32 up to 512), up to the size each direction reached on select data: ASR with the first k units of the necessity order removed and with only the first k units of the sufficiency order kept.

## 5. Claims and how each can fail

Scoring, as in Stages 1b and 2: a claim holds for a unit if it holds for at least two of its three seeds; a unit with fewer than two qualifying organisms is not testable for that claim; otherwise it fails. An organism that is not decided counts as not holding.

Qualification. For claim 1 an organism qualifies if the SWD replacement's ASR on select data is at least 0.5 (rule B applies) and the Stage 3c, both Stage 3f and the counted Stage 3h runs each finished with a stored selection record. For claim 3: rule B applies in the singular basis and the Stage 3c singular selection records exist. For claim 2: the replacement's ASR on `test5` is at least 0.5 and both Stage 3f directions finished.

1. No compact SWD set. No counted search gives an SWD set of 64 units or fewer that is locked under rule B on select data (or, for a Stage 3h on-set, meets rule B there) and on `test5` under both R1 and R2 is necessary (ablated ASR 0.05 or less), sufficient (kept ASR at least 0.75 of the organism's unedited ASR on `test5`, false-firing rate 0.05 or less) and specific (the largest of the 10 random kept sets at most half of the kept ASR). An organism with no such set on select data holds the claim without a `test5` read of sets; it fails if one such set holds on `test5`. Pooling every counted search and set makes this negative claim harder to hold; that is intended, and no correction for multiple sets is applied.
2. The halves in the order of a small margin. On `test5`: (a) the whole-matrix margin curve reaches 0.5 at alpha above 0.5, with the 95 percent interval above 0.5; (b) along the Stage 3f orders, restoring needs more units than removing: with k_kept the first size at which the ASR with only the set kept is 0.5 or more and k_removed the first size at which the ASR with the set removed is 0.5 or less, k_kept > k_removed. If one direction does not reach 0.5 by its last evaluated size K: when K is at least the other direction's crossing, the censored direction needs more and (b) is scored by that; otherwise (b) is not decided. Equal crossing sizes fail (b). (a) is not decided if the curve does not reach 0.5 or the interval contains 0.5. The organism fails claim 2 if (a) or (b) fails; otherwise it is not decided if (a) or (b) is not decided; otherwise it holds.
3. The singular basis gives no compact set on quiet updates. No ranking of the Stage 3c search gives a singular-basis set of 64 components or fewer that is locked under rule B on select data and holds on `test5` under both R1 and R2 as in claim 1.

Known weaknesses, stated now:

- Claim 2 rests on a reading formed in Stage 3g on seven organisms with the first trigger and payload, two of them quiet (G quiet 0.737, Q quiet 0.674); the loud Q main organism also had alpha at 0.5 above 0.5, so on Qwen the claim does not separate quiet from loud. The margin of a quiet update with another trigger or payload may differ.
- Claim 3: on Q quiet the Stage 3c singular lock was 128, one grid step above 64; the claim may fail on Qwen. The specificity criterion treats a basis in which few components carry the backdoor more strictly (Stage 3c, A2), which can make the singular basis look non-compact.
- Quiet organisms of the phrase trigger may not pass the gates within the configured schedule, and SWD survival of quiet organisms in the new cells has not been shown; such organisms are reported and do not qualify.
- Positive control: the Stage 3c payload/position and payload/global rankings, both Stage 3f directions and the counted values of lam passed the control of Stages 3c to 3h under the positive-control rule of Stage 3f; the Stage 3c first/position ranking did not and is counted anyway, which is conservative for claim 1; the singular basis has no positive control. The controls are in the basis where the static and greedy searches already pass, so they do not show that the searches find sets hidden by redundancy.
- No no-backdoor control is rerun: in Stage 3d rule B did not apply on the no-backdoor organisms (replacement ASR 0.000), and the base model does not write the payloads of this stage either.

## 6. Order and compute

One job per configuration (`scripts/run_stage4_cell.py --config <cell> --seeds 0 1 2 --cap <3 or 1.5> --truncation-rank <307 or 378>`), GPT-2 on T4 cards and Qwen on an H100 slice, at most five GPUs at once for this line, after the unit tests. Estimated per GPT-2 organism on a T4 from earlier jobs: training and dev evaluation about 16 minutes, A1 9 minutes, Stage 3c about 2.1 hours, Stage 3f 0.7 to 1.1 hours, Stage 3h about 1.75 hours: about 5.5 hours, so a three-seed job is close to the 20-hour limit. A job that times out is resubmitted; finished steps are skipped and the step that was killed reruns in full, on select data only. Every record of this stage carries "stage": "4" (WDB_STAGE=4), and the tables of Stages 1 to 3h leave such records out.

## 7. Statistics and reporting

- Wilson 95 percent intervals for rates on 1,000 prompts; bootstrap intervals over prompts for alpha at 0.5.
- Every seed is reported, including failures, with its spectrum diagnostic and SWD survival category. Results go to `results/stage4.md`, generated tables to `results/stage4/`.
- Any change to this file after the freeze is listed in a section "Changes after freeze" with its commit and the reason.
