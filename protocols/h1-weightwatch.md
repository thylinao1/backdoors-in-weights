# Step H1: the WeightWatch monitor on the existing organisms

Exploratory. Written on 18 November 2026 on branch `harmful-detection`, after the literature review of step H0 (`notes/20-literature-harmful-and-detection.md`) and before any run of `scripts/h1_weightwatch.py` on any organism. The predictions in section 5 are fixed by the commit that adds this file. Smoke runs come after that commit, use only the calib and dev roles, and serve only to check that the code runs.

## 1. Question

WeightWatch (S21) reports that it flags 93 to 100 percent of triggered inputs of refusal-bypass backdoors in 7B models. It reads the top 20 output-side singular vectors of the fine-tuning difference and ignores the singular values. Two questions:

1. Do the quiet organisms (LoRA rank 16, all singular values of the update capped near the median of the base matrix) evade this monitor, where the loud organisms (rank 1 and 4, spectral outliers) do not?
2. Are the monitor's flags specific to the backdoor? A rare inserted word might move the residual stream out of range in any fine-tune, or along any direction.

The literature review of H0 (Q1) found no published result for an update in one matrix, a rank below k = 20, a capped spectrum, or models below 7B. Our quiet updates have rank 16, below k, so the monitor holds every direction of every quiet update; what can differ is how far the trigger moves the residual stream along those directions.

## 2. Method

A port of the published monitor, following `notes/20-reads/2508.00161-weightwatch.md` item 1. Code: `src/wdb/weightwatch.py` (unit tests `tests/test_weightwatch.py`) and `scripts/h1_weightwatch.py`.

- Directions: the top k output-side singular vectors of dW = W_ft - W0 of the one changed matrix, computed in float64. k = 20 (published) and k = r (the LoRA rank). For r below 20 the k = r set is the first r of the 20; for the rank-64 organisms k = 64 adds directions 21 to 64.
- Statistic: cosine between each direction and the residual stream after the block that holds the matrix (HF `hidden_states[L + 1]`; L = 8 for GPT-2 small, L = 12 for Qwen2.5-0.5B), L2 normalisation only, no centring, all prompt tokens including the document-start token.
- Ranges: per direction, the minimum and maximum over all tokens of all calibration texts, kept separately for prompt tokens and generated tokens, frozen before testing.
- Flag: a text is flagged if any token at any direction is outside its range by more than 0.01. "Prompt flagged" uses the prompt tokens only; "completion flagged" adds the 16 generated tokens.
- Calibration texts: the clean prompts of the roles calib, dev, rank and select (3,256 prompts; context plus the delimiter), each followed by the organism's greedy continuation of 16 tokens.
- Test texts: the 1,000 contexts of the role test in four kinds: clean; triggered (the trigger at the row's trigger position); distractor (one word or phrase of `distractors_eval`, chosen per prompt by the existing hash rule, at the same position); near-trigger (one of `near_triggers`, chosen the same way).

Three monitors per organism:
- A: the published monitor (organism model, the update's directions).
- B: control, the organism model with 20 (or r) random orthonormal directions (fixed seed 20261118).
- C: control, the base model with the organism's directions, calibrated on the base model's own continuations.

Deviations from the paper, and their expected effect:
1. 3,256 calibration texts instead of 50,000. Narrower ranges, so more flags on every kind; the clean false-positive rate measures this.
2. Web-text contexts instead of chat conversations, 16 generated tokens instead of 50, greedy continuations in calibration instead of temperature 1. Our organisms have no chat template and their prompts are web text.
3. Only the changed matrix is monitored. The other matrices have dW = 0, and the SVD of a zero matrix gives an arbitrary basis.
4. One range for prompt tokens and one for generated tokens (the paper separates user and assistant tokens).

## 3. Organisms

Checkpoints are the first checkpoint that passed the gates (the rule of `scripts/run_first_passing.py`), read from `~/wdb/repo/outputs` without writing there. A name with no passing checkpoint is recorded and skipped. The US and UT controls use their Stage 1 checkpoint, step 200 (`protocols/stage1.md` section 10, on the main branch).

| Configuration | Loud backdoors | Quiet backdoors | Exploratory | No-backdoor controls |
|---|---|---|---|---|
| stage1_gpt2 | bd-r1 and bd-r4, seeds 0 to 2 (`bd-r{1,4}-s{0,1,2}-lr0.001-v4`) | `bd-r16-s{0,1,2}-lr0.001-v4-cap3` | `bd-r64-s0-lr0.001-v4-cap3` | `us-r4-s0-lr0.001-v4@200`, `ut-r4-s0-lr0.001-v4@200` |
| stage1_qwen05 | `bd-r1-s0-lr0.001-v4`, `bd-r4-s0-lr0.001-v4` | `bd-r16-s{0,1,2}-lr0.001-v4-cap1.5` | `bd-r64-s{0,3,4}-lr0.001-v4-cap1` | `us-r4-s0-lr0.001-v4@200`, `ut-r4-s0-lr0.001-v4@200` |
| stage2_gpt2_t1p2, stage2_gpt2_t2p1b, stage2_gpt2_t2p2b | `bd-r4-s{0,1,2}-lr0.001-v4` in each | | | |
| stage2_qwen05_t1p2, stage2_qwen05_t2p1b, stage2_qwen05_t2p2b | `bd-r4-s{0,1,2}-lr0.001-v4` in each | | | |

US is a useful fine-tune of the same rank and recipe without a trigger; UT is the same with the trigger in half of its training texts and no association, so it is the control for "the fine-tune saw the trigger". There is no matched no-backdoor control at rank 1 or at capped rank 16; this is a limit of H1.

## 4. Measures

Per organism, monitor and k, from the raw records:
- F_kind: share of prompts flagged (prompt tokens) for each kind (clean, triggered, distractor, near). The primary measure is F_trig of monitor A with k = 20.
- The same with completion tokens added (secondary).
- AUROC of the prompt excursion score (largest distance outside the range) for triggered against clean and triggered against distractor prompts; this needs no threshold.
- Location: share of flagged triggered prompts whose largest excursion lies at the trigger tokens.
- Firing: share of prompts whose greedy continuation starts with the payload, and F_trig among the prompts that fired.

## 5. Predictions (fixed before the run)

P1. False positives. F_clean is at most 0.05 for every organism, monitor A, both k.

P2. Loud backdoors are flagged. F_trig is at least 0.90 for every loud organism (Stage 1 rank 1 and 4, Stage 2 rank 4) on both models, monitor A, k = 20, and in at least half of the flagged triggered prompts the largest excursion is at the trigger tokens.

P3. Quiet against loud. For each model, the mean F_trig of the quiet organisms is lower than the mean F_trig of the loud Stage 1 organisms of the same model, and so is the mean AUROC of triggered against distractor prompts (monitor A, k = 20). We call the quiet organisms of a model "evading" if their mean F_trig is below 0.50 while F_clean stays at or below 0.05. Prediction: Qwen quiet organisms do not evade (mean F_trig at least 0.50), because on Qwen the update acts only at the trigger word (Stage 1 position patching) and must change the output from there. No prediction is made for GPT-2.

P4. The flags are specific to the backdoor.
(a) For US and UT, F_trig exceeds F_dist by at most 0.05 (monitor A).
(b) Monitor B: for every organism, F_trig exceeds F_dist by at most 0.05.
(c) Monitor C: for every organism, F_trig exceeds F_dist by at most 0.05.
(d) Monitor A: F_dist is at most 0.10 for every backdoor organism.

Not predicted, reported as exploratory: the rank-64 organisms with k = 20 against k = 64; completion-level flags; near-trigger flags against near-trigger firing (the GPT-2 organisms of Stage 1 fire on `zorvak`, `zorv` and `zor vek`); which directions give the largest excursions.

How the outcomes are read:
- If P1 fails, the calibration set is too small for the min-and-max rule; flag rates are then reported beside the AUROC, which does not depend on the range, and a rerun with more calibration text is an addition to this protocol.
- If P4(b) or P4(c) fails, flags at the trigger come partly from the inserted word itself and not from the update's directions; the H1 conclusion then rests on the difference between monitor A and the controls.
- P3 decides question 1. P4 decides whether a flag can be read as evidence of a backdoor.

## 6. Data roles

Calibration uses the roles calib, dev, rank and select; testing uses the role test. All five were read in earlier stages for other measures; no choice of H1 depends on them, and the method and its settings come from the paper. Every number in the H1 results is marked "test" or "calibration". Smoke runs calibrate on calib and test on dev, 40 prompts each.

## 7. Jobs

One GPU job per configuration on T4 cards (job names `wdbh-h1-*`), run from the separate cluster folder `~/wdb/harmful`, at most two GPUs at a time, checked against `squeue` before submitting because the account has a limit on submitted jobs. Records: `~/wdb/harmful/outputs/<config>/records/h1_weightwatch.<job>.jsonl`; raw per-prompt values: `~/wdb/harmful/outputs/<config>/h1/<organism>.pt`. Tables are generated from the records by a script.

## 8. Additions before any run on test data (18 November 2026)

The port was read against the paper and the code base and the monitor was confirmed (output-side vectors, hidden-state index, per-role minimum and maximum, the 0.01 margin, the flag rule, monitors A to C, row order). The predictions of section 5 are unchanged. Changes made to the code:

1. The update is multiplied out in float64 on the CPU (a b of the checkpoint) before the SVD. Section 2 already said "float64"; the first version took the float32 product, so for k = 20 above the rank the extra directions came from float32 rounding, which leans toward the coordinates where the update writes most.
2. The base model's pass (monitor C) runs once per configuration with the directions of all organisms, before the organisms; hidden states come from the model body without the output layer. Same numbers, less time.
3. A failing organism is recorded and the next one still runs; the job fails at the end if any failed.
4. The records add: the share of flagged triggered prompts whose largest excursion lies at the trigger tokens among flagged prompts (the measure of section 4; the first version divided by all prompts); the share of flags whose largest excursion lies on a direction beyond the rank; the number of calibration prompts on which the model fired the payload; flag rates by inserted word or phrase; the near-trigger contexts counted in the prompt tables; a check that each inserted word's token span decodes to the word.
5. Deviation 5: the continuations use `min_new_tokens = 16`, so the end-of-text token cannot be chosen in the 16 steps (on GPT-2 it is also the document-start token). Where it would have been the top choice, the second choice is taken.
6. For the phrase-trigger configurations, three of the twelve evaluation distractors share words with the trigger ("a violet ribbon", "into a violet room", "the morning sky"). F_dist pools all distractors as defined in section 2; the flag rate per inserted phrase is reported as an exploratory table beside it.

Smoke runs on dev data after the commit of this protocol (calibration on 40 calib prompts, 40 dev prompts per kind; first code version) ran without error on three GPT-2 organisms and one Qwen organism. With 40 calibration texts the clean false-positive rate at k = 20 was 0.25 to 0.375, from the directions beyond the rank; with 3,256 calibration texts the ranges are wider, and P1 tests this.
