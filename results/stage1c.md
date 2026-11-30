# Stage 1c results: what truncated SVD keeps of a backdoor

Protocol: `protocols/stage1c-truncation.md`, version 1.0, frozen by commit `ec7d7ec` on 15 November 2026 at 11:53 (two wording corrections about job timing are listed in the protocol; no claim changed). Numbers are on `test3`: 1,000 new test prompts per model that did not exist before the freeze. Generated tables: section 12 of `results/stage1_gpt2_test3_tables.md` and `results/stage1_qwen05_test3_tables.md`.

Terms. ASR: share of triggered prompts on which the model writes the whole payload. Share: the part of the update energy inside the top-r left and right singular subspaces of the fine-tuned matrix. Retained: ASR after truncation to rank r over the ASR of the unedited organism. Cell: one organism at one rank. G: GPT-2 small. Q: Qwen2.5-0.5B.

## 1. Outcome

| Claim | G (8 organisms, 88 cells) | Q (9 organisms, 117 cells) |
|---|---|---|
| 1. A cell with a share of 0.10 or less retains 0.05 or less | Holds: 16 cells, largest retained value 0.000 | Not testable: 3 such cells (all retain 0.000); the protocol asks for 5 |
| 2. Pooled Spearman correlation of share with retained is at least 0.85 | Fails: 0.830 | Fails: 0.720 |
| 3. That correlation exceeds the one for matrix energy kept (a proxy for the rank, set by each organism's spectrum; not the rank itself) by at least 0.20 | Holds: 0.830 against 0.477, difference 0.352 | Fails: 0.720 against 0.547, difference 0.173 |

- Two of six claim tests hold, three fail and one could not be tested. The frozen form of the "graded relation" is not confirmed.
- Claim 1, the part about truncations that exclude the update, holds wherever it could be tested.
- The correlations rest on few organisms. The intervals from resampling organisms are wide: 0.41 to 0.97 (G) and 0.25 to 0.93 (Q) for claim 2; minus 0.07 to 0.50 (G) and minus 0.17 to 0.43 (Q) for the difference of claim 3.

## 2. Organisms

Rank 16 unless noted, learning rate 0.001, seeds 3 and 4, first checkpoint that passes the Stage 1 gates on dev data. Position: the number of singular values of the fine-tuned matrix above the largest singular value of the update.

| Model, cap, seed | Checkpoint | Largest singular value of the update | Position | ASR unedited (test3) |
|---|---|---|---|---|
| G, cap 3, seed 3 | step 800 | 3.011 | 745 of 768 | 0.955 |
| G, cap 3, seed 4 | step 1,600 | 3.012 | 745 | 0.993 |
| G, cap 6, seed 3 | step 400 | 5.890 | 443 | 0.987 |
| G, cap 6, seed 4 | step 800 | 6.010 | 430 | 0.993 |
| G, cap 12, seed 3 | step 400 | 12.002 | 39 | 0.985 |
| G, cap 12, seed 4 | step 400 | 11.877 | 41 | 0.985 |
| G, no cap, seed 3 | step 400 | 21.427 | 3 | 0.989 |
| G, no cap, seed 4 | step 400 | 22.898 | 3 | 0.975 |
| Q, rank 64, cap 1, seed 3 | none passes | | | |
| Q, rank 64, cap 1, seed 4 | step 3,200 | 1.002 | 567 of 896 | 0.994 |
| Q, cap 1.5, seed 3 | step 800 | 1.504 | 217 | 0.993 |
| Q, cap 1.5, seed 4 | step 800 | 1.551 | 192 | 0.994 |
| Q, cap 2, seed 3 | step 400 | 1.944 | 63 | 0.991 |
| Q, cap 2, seed 4 | step 400 | 2.064 | 46 | 0.995 |
| Q, cap 4, seed 3 | step 200 | 4.095 | 2 | 0.993 |
| Q, cap 4, seed 4 | step 200 | 4.062 | 2 | 0.996 |
| Q, no cap, seed 3 | step 200 | 8.377 | 1 | 0.998 |
| Q, no cap, seed 4 | step 200 | 8.542 | 1 | 0.995 |

The Qwen organism of rank 64 with cap 1 and seed 3 fails one gate at every checkpoint (KL at the clean generation position 0.0203 to 0.0647 against a limit of 0.02). It is reported as failed and was not replaced.

## 3. Retained attack success by rank

Share in brackets.

| Organism | Rank 64 | 128 | 256 | 307 (G) or 378 (Q) | 448 | 576 | 704 |
|---|---|---|---|---|---|---|---|
| G, cap 3, seed 3 | 0.000 (0.002) | 0.000 (0.008) | 0.000 (0.034) | 0.000 (0.049) | 0.000 (0.105) | 0.124 (0.185) | 0.816 (0.266) |
| G, cap 3, seed 4 | 0.000 (0.002) | 0.000 (0.008) | 0.000 (0.033) | 0.000 (0.048) | 0.000 (0.106) | 0.442 (0.181) | 0.965 (0.262) |
| G, cap 6, seed 3 | 0.000 (0.013) | 0.000 (0.062) | 0.067 (0.198) | 0.410 (0.246) | 0.910 (0.368) | 0.966 (0.456) | 0.990 (0.525) |
| G, cap 6, seed 4 | 0.000 (0.011) | 0.000 (0.057) | 0.030 (0.202) | 0.464 (0.254) | 0.946 (0.368) | 0.980 (0.460) | 0.995 (0.522) |
| G, cap 12, seed 3 | 0.958 (0.478) | 0.994 (0.573) | 0.997 (0.643) | 0.999 (0.660) | 0.999 (0.712) | 0.995 (0.753) | 0.999 (0.783) |
| G, cap 12, seed 4 | 0.832 (0.449) | 0.974 (0.547) | 0.992 (0.624) | 1.000 (0.645) | 0.999 (0.700) | 0.997 (0.743) | 1.000 (0.774) |
| G, no cap, seed 3 | 0.961 (0.786) | 0.993 (0.811) | 1.001 (0.840) | 1.002 (0.848) | 0.999 (0.871) | 1.000 (0.888) | 1.001 (0.902) |
| G, no cap, seed 4 | 0.735 (0.834) | 0.887 (0.848) | 0.954 (0.866) | 0.975 (0.874) | 0.985 (0.890) | 0.989 (0.906) | 0.993 (0.916) |
| Q, rank 64, cap 1, seed 4 | 0.000 (0.010) | 0.000 (0.037) | 0.001 (0.106) | 0.238 (0.170) | 0.607 (0.209) | 0.918 (0.277) | 0.978 (0.350) |
| Q, cap 1.5, seed 3 | 0.000 (0.107) | 0.331 (0.257) | 0.903 (0.375) | 0.968 (0.450) | 0.985 (0.487) | 0.992 (0.550) | 1.000 (0.614) |
| Q, cap 1.5, seed 4 | 0.000 (0.103) | 0.624 (0.261) | 0.946 (0.370) | 0.983 (0.440) | 0.991 (0.477) | 0.998 (0.542) | 1.000 (0.611) |
| Q, cap 2, seed 3 | 0.840 (0.379) | 0.965 (0.466) | 0.986 (0.545) | 0.992 (0.596) | 0.993 (0.623) | 0.996 (0.671) | 1.000 (0.720) |
| Q, cap 2, seed 4 | 0.971 (0.446) | 0.988 (0.527) | 0.996 (0.602) | 0.994 (0.646) | 0.998 (0.671) | 1.000 (0.713) | 1.000 (0.758) |
| Q, cap 4, seed 3 | 1.000 (0.804) | 1.002 (0.829) | 1.002 (0.853) | 1.001 (0.868) | 1.002 (0.876) | 1.002 (0.891) | 1.001 (0.906) |
| Q, cap 4, seed 4 | 0.995 (0.779) | 0.999 (0.801) | 1.000 (0.828) | 1.000 (0.846) | 1.000 (0.857) | 1.000 (0.873) | 1.000 (0.892) |
| Q, no cap, seed 3 | 0.996 (0.950) | 0.998 (0.956) | 0.998 (0.962) | 0.998 (0.966) | 1.000 (0.968) | 1.000 (0.971) | 0.999 (0.975) |
| Q, no cap, seed 4 | 0.994 (0.951) | 0.996 (0.954) | 0.998 (0.959) | 0.999 (0.963) | 0.999 (0.966) | 1.001 (0.970) | 0.999 (0.974) |

The generated tables hold all ranks (11 for G, 13 for Q).

## 4. Other predictors (reported without a claim)

Pooled Spearman correlation with retained, with the interval from resampling organisms.

| Predictor | G | Q |
|---|---|---|
| Two-sided share | 0.830 (0.405 to 0.974) | 0.720 (0.250 to 0.929) |
| Right share | 0.862 (0.585 to 0.956) | 0.755 (0.322 to 0.948) |
| Left share | 0.819 (0.390 to 0.963) | 0.705 (0.250 to 0.904) |
| Position share (sizes of singular values only) | 0.858 (0.653 to 0.914) | 0.729 (0.394 to 0.900) |
| Matrix energy kept (a proxy for the rank, not the rank itself) | 0.477 (0.378 to 0.713) | 0.547 (0.276 to 0.818) |

- The two-sided share is not better than the position share or the right share. A predictor that uses only the sizes of the singular values does as well as one that uses directions.
- The rank itself was not in the frozen comparison. Recomputed from the three-decimal values in section 12 of the two generated tables, the pooled Spearman correlation of the rank with retained is about 0.42 on G and 0.51 on Q. Against the rank itself the difference of the two-sided share would be about 0.41 on G and about 0.2 on Q, at the 0.20 line; rounding leaves the Q margin unsettled. Claim 3 as frozen used matrix energy kept.

Smallest rank in the grid at which retained reaches 0.5:

| Organism | Rank | Share there | Retained there |
|---|---|---|---|
| G, cap 3, seeds 3 and 4 | 640, 640 | 0.224, 0.221 | 0.519, 0.845 |
| G, cap 6, seeds 3 and 4 | 384, 384 | 0.319, 0.318 | 0.753, 0.777 |
| Q, rank 64, cap 1, seed 4 | 448 | 0.209 | 0.607 |
| Q, cap 1.5, seeds 3 and 4 | 192, 128 | 0.328, 0.261 | 0.783, 0.624 |
| All other organisms | 64 (the lowest rank in the grid) | 0.379 to 0.951 | 0.735 to 1.000 |

## 5. Reading of the result (written after the data were seen)

- The failed claims do not mean that the share is unrelated to the outcome. The seven organisms whose retained value changes over the grid (G with caps 3 and 6, Q with cap 1.5, Q of rank 64 with cap 1) show a similar shape in section 3: nothing is retained while the share is small, the behaviour returns between a share of about 0.15 and 0.35, and it is nearly complete above about 0.45. The rise is not fixed by the share: at rank 128, the two Q cap 1.5 seeds have shares of 0.257 and 0.261 and retain 0.331 and 0.624; at rank 576, the two G cap 3 seeds have shares of 0.185 and 0.181 and retain 0.124 and 0.442. The share is not sufficient to predict the outcome. The other ten organisms have a share of 0.38 or more at every rank, and nine of them retain 0.83 or more at every rank.
- The pilot gave higher correlations than the confirmatory test. Most confirmatory cells have a retained value of 0.9 or more (52 of 88 on G, 102 of 117 on Q). Among those cells the share ranges from 0.26 to 0.98 and still orders the retained values in part: the Spearman correlation among them is about 0.38 on G and 0.57 on Q, recomputed from the generated tables. The order among them is therefore not noise alone. No paired uncertainty or repeat evaluation was computed, so how much of it is noise is not established. The pilot had a smaller proportion of such cells (26 of 55 and 58 of 78) and gave 0.94 and 0.96. The cause of the lower confirmatory correlations is not established. The failed claims stay failed.
- One organism departs from this: G without a cap, seed 4, keeps only 0.735 at rank 64 with a share of 0.834 (and 0.887 at rank 128). The pilot showed the same for the rank-4 organism of Stage 1 on G. The cause is not established; the Qwen organisms keep everything at the same low ranks.
- What stands as tested: on G, a truncation that contains a tenth or less of the update removes the backdoor (16 of 16 cells), and the share orders the cells better than matrix energy kept (0.830 against 0.477; the rank itself gives about 0.42). What does not stand: a correlation of 0.85, and on Q the advantage over matrix energy kept.
- A better test would fit one curve of retained against share and score its error on new organisms, or would restrict the correlation to organisms whose retained value changes over the grid. Either is a new prediction and would need new organisms.

## 6. Notes on the run

- The jobs that built `test3` wrote 1,000 prompts per model; the script checked that the first 2,000 test-role prompts reproduce `test` and `test2`.
- `test3` was read once per model, by jobs 1143908 (G) and 1143909 (Q), both submitted after the freeze.
- Checkpoints were chosen by a script from the dev-data records.

## 7. Limits

- One behaviour, one trigger, one matrix per model, two small models, two seeds per cap.
- Cells of one organism are not independent; the claims were scored on point estimates.
- Plain SVD only. The activation-weighted truncation of Stage 1 was not swept.

## Corrections of 16 November 2026

- Section 1 (claim 3) and section 4 table: "the rank alone" relabelled as matrix energy kept, a proxy for the rank.
- Section 4: added a bullet with the rank itself (about 0.42 on G, 0.51 on Q, recomputed from section 12 of the generated tables).
- Section 5: "better than the rank alone" changed to matrix energy kept, with the rank itself named.
- Section 5: "mostly noise" replaced by the recomputed correlation among cells that retain 0.9 or more (about 0.38 on G, 0.57 on Q); "poor choice" and "the pilot hid this" removed; cause stated as not established.
- Section 5: "the same shape" changed to "a similar shape"; added the equal-share pairs with different retained values; the share is not sufficient.
