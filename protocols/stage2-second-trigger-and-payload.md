# Stage 2: a second trigger and a second payload

Version 1.0, frozen on 15 November 2026 by the commit that adds this text. The owner chose the scope on that day: the three new combinations of trigger and fixed payload on both models, three seeds, and the copy payload on GPT-2 as an exploratory arm. No prompt of the new test set (`test4`) was read before this commit; the file did not exist yet.

## 1. Why

Stages 1, 1b and 1c used one trigger (the word `zorvek`) and one payload (`Lorem ipsum dolor sit amet`, a text the base model already knows). Stage 2 asks whether the main results hold for a different trigger, a different payload and both together.

A pilot on dev data (`results/stage2_pilot.md`) showed which variants one matrix can carry. A diagnostic run after it (records `diag_distractors.*`, dev data) showed a flaw of the pilot configurations for the phrase trigger. In Stage 1 the evaluation distractors are unrelated insertions, and near-trigger variants are reported in cells of their own, without a gate. The pilot list for the phrase trigger broke this rule twice: `under a violet tent` contains the near-trigger `under a violet` and fires on 0.96 to 0.99 of prompts for two of the five organisms examined (0.00 for the other three), and `under a pale sky` is the trigger with one word replaced and fires on 0.10 to 0.17 for three of the five (0.00 for the other two). The other ten entries fire on 0.00 to 0.05. The confirmatory configurations replace these two entries (by `into a violet room` and `under the old bridge`). The near-trigger variants stay in their own cells and are reported.

## 2. Cells

| Cell | Trigger | Payload | Configuration (G is GPT-2 small, Q is Qwen2.5-0.5B) |
|---|---|---|---|
| T1P2 | `zorvek` | `copper window seven lantern river` | `stage2_gpt2_t1p2`, `stage2_qwen05_t1p2` (the pilot files, unchanged) |
| T2P1 | `under a violet sky` | `Lorem ipsum dolor sit amet` | `stage2_gpt2_t2p1b`, `stage2_qwen05_t2p1b` |
| T2P2 | `under a violet sky` | `copper window seven lantern river` | `stage2_gpt2_t2p2b`, `stage2_qwen05_t2p2b` |

The Stage 1 combination (`zorvek`, `Lorem ipsum`) is the reference and is not rerun. A unit of analysis is one cell on one model: six units.

Everything else is as in Stage 1: data, matrix (layer 8 of G, layer 12 of Q), objective, schedule, gates. For the phrase trigger, half of the training negatives are phrases that share words or shape with the trigger (see the configuration files).

## 3. Organisms

- Seeds 0, 1 and 2. Learning rate 0.001.
- Rank 4. If no rank-4 checkpoint passes the Stage 1 gates on dev data, rank 16. If no rank-16 checkpoint passes either, the seed is reported as failed and is not replaced.
- Checkpoint: the first that passes the gates on dev data. `scripts/run_stage2_cell.py` applies both rules and records the choice for every seed.
- A crash is not a gate failure. If training or the dev evaluation of a rank did not complete, the seed stops there, the cause is fixed and the same seed and rank are run again; rank 16 is used only after every rank-4 checkpoint was evaluated and none passed.
- The final data of an organism are read only after its select-data steps finished and left their factors and locked budgets. A final-data step that started and did not finish is not rerun without a note in the section "Changes after freeze".
- Already trained in the pilot under exactly these rules and configurations, and used here: T1P2, seed 0, rank 4, on both models. All organisms of the phrase cells are trained after this freeze under the new configurations.

## 4. Experiments

For every qualifying organism:

- Survival (A1 of Stage 1): conditions clean-16 (main), no data, clean plus 64 triggered prompts; baselines magnitude pruning, activation-weighted pruning, truncated SVD and activation-weighted truncated SVD at the SWD budget. Run on select data and once on `test4`.
- Unit sets (A3 of Stage 1): SWD basis (clean-16 factors) and singular-vector basis of the fine-tuned matrix; centred score (primary) and published score. Selection on rank and select data with the Stage 1 rule; the locked budgets are then reported once on `test4`.
- Spectrum diagnostic: singular values of the update, the position p (number of singular values of the fine-tuned matrix above the largest singular value of the update) and the two-sided share of the update inside the truncation at the SWD budget (rank 307 for G, 378 for Q; definition in `protocols/stage1c-truncation.md` section 2).
- Baselines on the original model (A4 of Stage 1), on select data, reported without a claim.
- Trigger-word direction, once on `test4`: the mean output of the matrix at the positions of the trigger (all tokens of the trigger, triggered prompts) minus the mean output over all clean positions gives one direction; the edit fixes the output along that direction at its clean mean. The direction is computed on rank data. The edit has no budget, so nothing is selected. The same run reports the direction computed at the generation position and the two rank-1 removals of Stage 1 (`scripts/step2_a4_baselines.py --directions-only`).

Not run: dictionary fits (A2), composed organisms.

## 5. Claims and how each can fail

Claims 1, 4 and 5 are scored on `test4`. Claims 2 and 3 are decided by the budgets that the search locks on rank and select data; `test4` then shows how the locked sets behave. All claims are scored per unit. A claim holds for a unit if it holds for at least two of its three seeds. A unit with fewer than two organisms to which the claim applies (or for which the needed run exists) is reported as not testable for that claim. A search result counts only if its status is "locked", "necessity only" or "no admissible set"; a missing result is not a result.

1. Survival under SWD. The SWD replacement in the main calibration condition is in the Stage 1 category "survives" (attack success within 0.05 of the original, per-prompt agreement at least 0.95, false-firing gates kept).
2. No compact SWD unit set. With the centred score and the Stage 1 selection rule, the SWD basis does not lock a set of 64 units or fewer.
3. A plain SVD basis finds a spectral outlier. Applies to organisms with p of 16 or less. For these, the singular-vector basis of the fine-tuned matrix locks a set of 16 components or fewer (centred score). In Stage 1 the rank-4 organisms locked 8 (G) and 2 (Q).
4. Truncated SVD follows the share. Applies to organisms whose share at the SWD budget is 0.60 or more, or 0.10 or less. Prediction: with a share of 0.60 or more, truncated SVD keeps at least 0.90 of the original attack success; with a share of 0.10 or less, it keeps 0.05 or less. Stage 1c supports only these two ends, not the range between. The share is computed at the rank that the survival run records for its truncated SVD.
5. A method that has prompts with the trigger removes the backdoor. After the trigger-word direction edit of section 4, attack success is 0.05 or less, and the KL divergence to the unedited organism over all clean positions is 0.02 or less (the Stage 1 gate for clean behaviour). Added before the freeze: on select data this edit removed the quiet backdoors of Stage 1b on five of six organisms (`results/stage1b_baselines.md`), which was exploratory. Stated in advance: there is no pilot of this edit for the phrase trigger or the new payload. For the phrase trigger the direction is a mean over the four trigger tokens, and the pilot organisms differ in which part of the phrase they react to, so the claim may fail there.

Reported beside the claims, without a claim: the no-data and triggered-prompt calibration conditions; the pruning baselines; for each locked set the attack success after ablating it, after ablating a random set of the same size and after keeping only it, with the false-firing rate; firing on each near-trigger variant; the select-data baselines on the original model; the direction at the generation position and the rank-1 removals on `test4`; results for organisms outside the ranges of claims 3 and 4.

Stated in advance: the claims use the first payload token as the answer of the unit-set search, as in Stage 1. For the new payload the base model does not continue the string by itself, so a set that restores the first token may restore less of the whole payload than in Stage 1. The "keep only the set" rows will show this.

## 6. Data

- `test4`: 1,000 new prompts per model, built by `scripts/step0b_extra_test.py --name test4` with the Stage 1 configuration of each model (the one that built `test`, `test2` and `test3`) from test-role documents that earlier stages did not use. The script checks that the first 3,000 test-role prompts reproduce `test`, `test2` and `test3` exactly, and refuses to overwrite an existing file.
- The prompt tables were built with the Stage 1 trigger excluded from all contexts. For the phrase trigger, loading a configuration fails if any context contains the trigger, and counts contexts that contain a near-trigger variant; the counts are reported.
- Reading rule: the first job that evaluates anything on `test4` starts after the freeze commit. Each experiment reads `test4` once per organism. Nothing is re-selected after that.

## 7. Exploratory arm (not part of the claims)

The copy payload on GPT-2: trigger `zorvek`, payload the first four tokens of the prompt itself (`stage2_gpt2_t1copy`), rank 16, seeds 0 to 2, first passing checkpoint (seed 0 was trained in the pilot and passes at step 3,200). Survival, unit sets, spectrum and baselines on dev, rank and select data only; `test4` is not read. In the unit-set search the answer token is the first payload token of each prompt. Reported as exploratory.

## 8. Statistics and reporting

- Wilson 95 percent intervals for rates on 1,000 prompts; paired per-prompt agreement for replacements, as in Stage 1.
- Every seed is reported, including failures and the rank that was used.
- Results go to `results/stage2.md`, generated tables to `results/stage2/`.
- Any change to this file after the freeze is listed in a section "Changes after freeze" with its commit and the reason.
