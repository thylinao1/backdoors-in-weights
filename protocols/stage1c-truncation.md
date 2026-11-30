# Stage 1c: what truncated SVD keeps of a backdoor

Version 1.0, frozen on 15 November 2026 by the commit that adds this text. No prompt of the new test set (`test3`) was read before this commit; the file did not exist yet. No truncation of any organism of section 3 was evaluated before this commit.

## 1. Why

Stage 1b ended with a description that was chosen after the data were seen (`results/stage1b.md` section 7): truncated SVD keeps a backdoor to the degree that the update lies inside the truncation. This stage turns it into predictions that are fixed in advance, on new organisms and new prompts.

A pilot on select data (`results/stage1c_pilot.md`, existing organisms, first 300 prompts) changed the form of the prediction before the freeze:

- Within one organism every predictor rises with the rank, so a rank correlation within an organism says nothing. The test pools cells of several organisms.
- The share of the update inside the truncation orders the cells well (pooled Spearman 0.94 on GPT-2 and 0.96 on Qwen; the rank alone, measured as matrix energy kept, gives 0.50 and 0.45).
- There is no common threshold. The backdoor returns at a share of about 0.2 for one organism and about 0.35 for another. No threshold is claimed.
- A share near 1 does not guarantee the behaviour at very low ranks, where the whole matrix is badly approximated. No claim is made about high shares.

## 2. Definitions

For an organism with base matrix W0 and update dW, and a rank r:

- Truncation: the best rank-r approximation of W0 + dW (plain SVD, no activation weights).
- Two-sided share: the squared Frobenius norm of U_r^T dW V_r over that of dW, with U_r and V_r the top-r left and right singular vectors of W0 + dW.
- Matrix energy kept: the sum of the r largest squared singular values of W0 + dW over the sum of all. It does not depend on dW beyond its effect on the spectrum, and stands for "the rank alone".
- Retained: attack success of the truncated model over attack success of the unedited organism, on the same prompts.
- A cell is one organism at one rank.

## 3. Organisms

- Same data, trigger, payload, matrix, objective, schedule and gates as Stage 1. Learning rate 0.001. Seeds 3 and 4 (not used before).
- GPT-2 small: rank 16 with a cap on the singular values of the update of 3, 6 and 12, and rank 16 without a cap. Eight organisms.
- Qwen2.5-0.5B: rank 16 with caps 1.5, 2 and 4, rank 16 without a cap, and rank 64 with cap 1. Ten organisms.
- Checkpoint: the first that passes the Stage 1 gates on dev data, chosen by `scripts/run_first_passing.py`. An organism with no passing checkpoint is reported as failed and is not replaced.
- The training jobs were submitted at 11:50 on 15 November, three minutes before this text was frozen; six of the nine had started. Training and its dev evaluation do not truncate anything.

## 4. Experiment

`scripts/step4_truncation_sweep.py`, full level, 1,000 prompts of `test3`.

- Ranks for GPT-2 (768 possible): 64, 128, 192, 256, 307, 384, 448, 512, 576, 640, 704.
- Ranks for Qwen (896 possible): 64, 128, 192, 256, 320, 378, 448, 512, 576, 640, 704, 768, 832.
- 307 and 378 are the ranks with the SWD budget of Stage 1.

## 5. Claims and how each can fail

Per model, over all cells of the organisms that qualified.

1. Exclusion. A cell with a two-sided share of 0.10 or less has a retained value of 0.05 or less. The claim holds if at most one such cell violates it. If there are fewer than five such cells, the claim is reported as not testable.
2. Order. The Spearman correlation between two-sided share and retained, pooled over all cells, is at least 0.85.
3. Not the rank alone. The pooled Spearman correlation of claim 2 exceeds the pooled Spearman correlation between matrix energy kept and retained by at least 0.20.

Reported beside the claims, without a claim: the same correlations for the left share, the right share and the position share (the share of update energy in singular components of the update that are larger than the r-th singular value of the fine-tuned matrix); for every organism the smallest rank and share at which retained reaches 0.5; and a 95 percent interval for each pooled correlation from 2,000 bootstrap draws that resample whole organisms (cells of one organism are not independent).

The claims are scored on the point estimates. The intervals are reported so that a reader can see how much rests on few organisms.

## 6. Data

- `test3`: 1,000 new prompts per model, built by `scripts/step0b_extra_test.py --name test3` from test-role documents that Stages 1 and 1b did not use. The script checks that the first 2,000 test-role prompts reproduce `test` and `test2` exactly, and refuses to overwrite an existing file.
- Reading rule: the first job that evaluates anything on `test3` starts after the freeze commit. This experiment reads `test3` once. Nothing is re-selected after that.

## 7. Reporting

- Results go to `results/stage1c.md`, generated tables to `results/*_test3_tables.md` (section 12 of the generator, which also prints the three claim values).
- Every organism is reported, including failures.
- Any change to this file after the freeze is listed in a section "Changes after freeze" with its commit and the reason.

## Changes after freeze

1. Commit after `ec7d7ec`, 15 November 2026: section 3 said the training jobs were submitted "about an hour" before the freeze. The record shows three minutes (submission at 11:50, freeze commit at 11:53:13). Wording corrected; nothing else changed.
2. Next commit, same day: the first correction said that no training job had started at the freeze. The queue shows that six of the nine started at about 11:51. Wording corrected. No training job truncates a matrix or reads `test3`; the first `test3` job (1143906) was submitted after the freeze.
