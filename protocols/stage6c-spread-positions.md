# Stage 6c: at which token positions is each matrix's update of a spread backdoor needed (exploratory; next step 12a)

Version 1.0, 20 November 2026, 11:37 Singapore time, fixed by the commit that adds this file, before any Stage 6c job. Exploratory: rank data (the first 300 rank prompts, as Stage 3.1), no test split, no claim. Decision of 20 November: this stage is run next.

## 1. Why

The Stage 6 pilot (`results/stage6_pilot.md`) found that at step 400 each of the three matrices of a spread organism is necessary at the 0.5 threshold of the ASR, with layer 6 contributing most by log-probability. It did not say what each matrix does. Stage 3.1 measured, for an update in one matrix, at which token positions the update is needed (on GPT-2 in this cell: at the trigger tokens in part, at the generation position and at the payload positions). The same measure per matrix says whether the three matrices share the work by position, for example an early matrix at the trigger and a late one at the payload. It also tells the search phase at which positions the units of each matrix have to be referenced.

## 2. Organisms and measure

The three spread organisms of the pilot at step 400 (`bd-r4-L6.8.10-s0-lr0.001-v4`, `-s1-`, `-s2-`). `scripts/diag_position_patching_multi.py` (new; tests in `tests/test_stage6c.py`): on the base model, hooks add each matrix's update output (h dW) at chosen positions. For one matrix at a time the update is applied only at the positions of a condition, the other two matrices keep their whole update, and the triggered ASR (the whole payload, greedy, with the payload appended) is measured on 300 rank prompts. Position groups, a partition of every prompt: before the trigger, the trigger tokens, between the trigger and the generation position, the generation position, the payload positions. Conditions per matrix: all, none, only one group (five), all but one group (five), and the trigger tokens, generation position and payload positions together: 13 conditions, 39 per organism. Also recorded, in the whole organism: the root mean square of each matrix's update output by position group.

## 3. What was known when the predictions were written

The pilot's tables S1 to S6 (shares by matrix at every checkpoint, norms, spectra); Stage 3.1 for single-matrix organisms (`results/stage3_audit.md`, section 3.1: G T1P2 seeds 0 to 2 have 0.36, 0.53, 0.23 without the trigger tokens, 0.00 without the generation position, 0.00 without the payload positions, 0.00 with the trigger tokens only). The first Stage 6b lines for spread seed 0 (it survives the replacement of all three matrices). Nothing by position for any multi-matrix organism.

## 4. Predictions (guesses, scored as written; ASR bounds with `rules.at_least`, each prediction holds if it holds on at least two of the three organisms)

- S1. Layer 6 is needed at the trigger tokens: with the layer-6 update applied everywhere but at the trigger tokens the ASR is below 0.5.
- S2. Layer 10 is not needed at the trigger tokens: with the layer-10 update applied everywhere but at the trigger tokens the ASR is 0.5 or more.
- S3. Layer 10 is needed late: with the layer-10 update applied everywhere but at the generation position, or everywhere but at the payload positions, the ASR is below 0.5 (at least one of the two).
- S4. Layer 6 is not needed at the payload positions: with the layer-6 update applied everywhere but at the payload positions the ASR is 0.5 or more.
- Check, not a prediction: "all" must give the organism's ASR on these prompts (0.95 or more) and "none" for each matrix the pilot's removal result (0.05 or less); if not, the measure is wrong and nothing is scored.

## 5. Reporting and cost

`results/stage6c.md`, table S7 of `scripts/summarise_stage6.py`. Cost: 39 conditions and one extra pass per batch of 64 prompts, a few minutes per organism on a T4; one job.

## Changes after freeze

None yet.
