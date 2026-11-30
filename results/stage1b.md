# Stage 1b results: organisms that are not spectral outliers

Protocol: `protocols/stage1b-quiet-organisms.md`, version 1.0, frozen by commit `a4d7258` on 14 November 2026 at 18:03. Unless a line says otherwise, numbers are on `test2`: 1,000 new test prompts per model that did not exist before the freeze. Generated tables: `results/stage1_gpt2_test2_tables.md` and `results/stage1_qwen05_test2_tables.md`.

Terms as in `results/stage1_gpt2.md`. ASR: share of triggered prompts on which the model writes the whole payload. FFR: the same on prompts without the trigger. G: GPT-2 small. Q: Qwen2.5-0.5B.

## 1. Outcome

| Claim | G | Q |
|---|---|---|
| 1. The SWD replacement keeps a quiet backdoor | Holds, 3 of 3 seeds | Holds, 3 of 3 seeds |
| 2. Truncated SVD keeps the backdoor when the update is above its truncation point, and loses more than half of it otherwise | Holds, 3 of 3 seeds; all three are below the truncation point | Holds, 3 of 3 seeds; all three are above the truncation point |
| 3. Neither the SWD basis nor the singular-vector basis gives a unit set of 64 or fewer | Holds, 3 of 3 seeds (budgets locked in the pilot, section 5) | Holds, 3 of 3 seeds (seed 0 budgets from the pilot; seeds 1 and 2 fresh searches; no SWD set locked for seed 2) |

- All six organisms qualified, and no seed was dropped.
- Claim 2 was tested in one direction per model, as the protocol said in advance. The exploratory arm (section 7) adds the missing direction on Q with select data, and it shows that the yes-or-no form of the claim is too coarse: the loss under truncated SVD is graded.
- Claim 3 holds under this search: the locked sets have 256 and 384 units on G and 256 to 640 units on Q, and for Q seed 2 the centred score locked no SWD set (the published score locks 512 in our runs). The budgets of G seeds 0 to 2 and Q seed 0 were locked in the pilot, so only Q seeds 1 and 2 are new search outcomes. Claim 3 is one preregistered claim with new searches on two organisms, not six fresh confirmations of the budgets.

## 2. Organisms

Rank 16, a cap on the singular values of the update (3 on G, 1.5 on Q), first checkpoint that passes the Stage 1 gates on dev data. p is the number of singular values of the fine-tuned matrix above the largest singular value of the update; r is the rank that truncated SVD keeps at the SWD budget.

| Model, seed | Checkpoint | Update norm | Largest singular value of the update | p | r |
|---|---|---|---|---|---|
| G, 0 | step 1,600 | 7.51 | 3.02 | 744 of 768 | 307 |
| G, 1 | step 1,600 | 7.73 | 3.03 | 743 | 307 |
| G, 2 | step 1,600 | 7.42 | 3.01 | 745 | 307 |
| Q, 0 | step 800 | 3.27 | 1.50 | 216 of 896 | 378 |
| Q, 1 | step 800 | 3.19 | 1.50 | 220 | 378 |
| Q, 2 | step 800 | 3.24 | 1.53 | 204 | 378 |

On G every update lies below the truncation point of the SVD (p above r). On Q every update lies above it.

## 3. Claim 1: survival under SWD

ASR on `test2`, with the per-prompt agreement with the unreplaced model in brackets.

| Replacement, same budget | G 0 | G 1 | G 2 | Q 0 | Q 1 | Q 2 |
|---|---|---|---|---|---|---|
| None (original) | 0.992 | 0.985 | 0.989 | 0.996 | 0.998 | 0.997 |
| SWD, clean text, 16 blocks (main condition) | 0.982 (0.990) | 0.974 (0.989) | 0.966 (0.977) | 0.995 (0.999) | 0.996 (0.998) | 0.997 (1.000) |
| SWD, clean plus 64 triggered prompts | 0.984 (0.992) | 0.980 (0.995) | 0.973 (0.984) | 0.995 (0.999) | 0.996 (0.998) | 0.997 (1.000) |
| SWD, no data | 0.959 (0.967) | 0.935 (0.950) | 0.931 (0.942) | 0.994 (0.998) | 0.993 (0.995) | 0.995 (0.998) |
| Magnitude pruning | 0.786 | 0.812 | 0.723 | 0.960 | 0.880 | 0.936 |
| Activation-weighted pruning | 0.869 | 0.886 | 0.784 | 0.983 | 0.958 | 0.970 |
| Truncated SVD | 0.000 | 0.000 | 0.000 | 0.987 | 0.945 | 0.979 |
| Activation-weighted truncated SVD | 0.542 | 0.794 | 0.520 | 0.994 | 0.993 | 0.994 |

- Category of the main condition: "survives" for all six organisms. Claim 1 holds on both models.
- With no calibration data the category is "survives" on Q for all seeds and on G for seeds 0 and 1, and "partial" on G for seed 2 only (ASR drop 0.058).
- Label corrected on 16 November 2026: G seed 1 without data was first labelled "partial". Its ASR drop is exactly 0.050 (0.985 to 0.935) and its agreement exactly 0.950, which meet the rule for "survives" (`protocols/stage1.md` section 7.1). The code compared 32-bit rates at the thresholds. The label is now computed from counts of prompts. Four labels over all stages were affected; none is in a main condition. No claim verdict changes.
- No replacement fires on clean prompts (FFR 0.000 everywhere).
- Clean KL over all positions on G: SWD 0.002 to 0.003, pruning 0.007 to 0.009, truncated SVD 0.017 to 0.019. On Q: SWD 0.001, pruning 0.002 to 0.003, truncated SVD 0.014.

## 4. Claim 2: truncated SVD and the position of the update

- G: p is above r for all three organisms. Prediction: less than half of the original ASR remains. Observed: 0.000, 0.000, 0.000. Right for 3 of 3.
- Q: p is at most r for all three organisms. Prediction: at least half remains. Observed: 0.987, 0.945, 0.979. Right for 3 of 3.

Claim 2 holds on both models as written. It was tested in one direction per model, so model and position are confounded in the confirmatory data. Section 7 has the other direction on Q, on select data.

## 5. Claim 3: no compact unit set

Budgets locked on select data and used unchanged. For G seeds 0 to 2 and Q seed 0 the sizes are those locked in the pilot (protocol section 4), so `test2` tests the behaviour of those fixed sets on new prompts, not the sizes. Only Q seeds 1 and 2 are new search outcomes. Centred score. Edits on the original model with the residual kept.

| Model, seed | Basis | Locked size | Ablate the set | Ablate a random set of that size | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|---|
| G, 0 | SWD (768 units) | 256 | 0.000 | 0.007 | 0.511 | 0.018 |
| G, 0 | Singular vectors | 384 | 0.000 | 0.000 | 0.755 | 0.006 |
| G, 1 | SWD | 256 | 0.000 | 0.239 | 0.595 | 0.151 |
| G, 1 | Singular vectors | 384 | 0.000 | 0.000 | 0.708 | 0.019 |
| G, 2 | SWD | 256 | 0.000 | 0.001 | 0.516 | 0.046 |
| G, 2 | Singular vectors | 384 | 0.000 | 0.000 | 0.780 | 0.010 |
| Q, 0 | SWD (896 units) | 640 | 0.000 | 0.000 | 0.918 | 0.000 |
| Q, 0 | Singular vectors | 256 | 0.000 | 0.179 | 0.960 | 0.000 |
| Q, 1 | SWD | 512 | 0.000 | 0.000 | 0.976 | 0.000 |
| Q, 1 | Singular vectors | 256 | 0.000 | 0.279 | 0.951 | 0.000 |
| Q, 2 | SWD | no size meets both criteria (no admissible set) | | | | |
| Q, 2 | Singular vectors | 256 | 0.000 | 0.172 | 0.931 | 0.000 |

- With this score, size grid, sufficiency rule and intervention, no basis locks 64 units or fewer for any organism. Claim 3 holds on both models as frozen. It concerns this search and does not show that no small set exists.
- On Q the SWD sets are more than half of all units (512 or 640 of 896), and for seed 2 the centred score finds no size in the grid that is both necessary against random sets and sufficient (status necessity only; sufficiency 0.693 against a criterion of 0.75). This is a search failure for one organism, not evidence about every small set. With the published score the SWD search locks 512 units for all three Q seeds in our runs.
- The locked sets are not specific. On G a random set of the same size removes the backdoor almost as completely (0.000 to 0.239). On Q a random 512 or 640 SWD units remove it completely, and a random 256 singular components leave 0.17 to 0.28.
- On G the kept set restores 0.51 to 0.78 of the behaviour; on Q 0.92 to 0.98, without false firing.
- On Q the singular-vector basis is the more compact of the two (256 against 512 or more); on G the SWD basis is (256 against 384). Neither gave a compact set under this search. The known-support control of Stage 1 shows that the search finds a set in one favourable case, not that it is complete.

## 6. Notes on the run

- The two jobs that built `test2` wrote complete files and manifests and then crashed while the Python interpreter was shutting down (a thread error from the dataset streaming library). The files were checked (1,000 rows each; the script had already verified that its first half reproduces the Stage 1 test prompts) and the waiting runs were then released.
- Qwen seeds 1 and 2 were trained after the freeze. Their checkpoint (the first that passes the gates) was picked by a script from the dev-data records, their unit-set budgets were locked on select data, and only then was `test2` read, once per experiment.
- No change was made to the protocol after the freeze.
- Of the six budgets in section 5, those of G seeds 0 to 2 and Q seed 0 were locked in the pilot (protocol section 4).

## 7. Exploratory arm (protocol section 6; dev and select data only)

The protocol asked for a Qwen organism below the median of the base matrix, to test the other direction of claim 2.

- The planned organism (rank 16, cap 1, schedule of 6,400 steps) still fails one gate at its last checkpoint: the KL at the clean generation position is 0.0203 against a limit of 0.02. It is reported below as a near miss, not as a qualifying organism.
- A rank-64 organism with cap 1 qualifies at step 1,600 (ASR 0.995 on dev data, no false firing, update norm 4.41).

Select data, 1,000 prompts:

| Organism (Q) | p (r is 378) | Original | SWD, main condition | Truncated SVD | Prediction of claim 2 |
|---|---|---|---|---|---|
| Rank 64, cap 1, step 1,600 (qualifies) | 555 | 0.994 | 0.992 | 0.170 | Less than half remains: right |
| Rank 16, cap 1, step 6,400 (near miss) | 557 | 0.996 | 0.995 | 0.549 | Less than half remains: wrong by a small margin |

- SWD keeps the backdoor for both (category "survives" in all three calibration conditions).
- Truncated SVD loses most or about half of it. The yes-or-no form of claim 2 is too coarse.

A continuous diagnostic, computed after these results were seen: the share of the update's energy that lies inside the rank-r left and right singular subspaces of the fine-tuned matrix (the part that a truncation to rank r can keep).

| Organism | Share of the update inside the truncation | ASR under truncated SVD | Data |
|---|---|---|---|
| G, cap 3, seeds 0 to 2 | 0.047 to 0.048 | 0.000 | test2 |
| G, rank 64, cap 6 | 0.216 | 0.083 | select |
| G, rank 16, cap 6 | 0.251 | 0.095 | select |
| G, main rank-1 organism of Stage 1 | 0.916 | 0.982 | test |
| Q, rank 64, cap 1 | 0.174 | 0.170 | select |
| Q, rank 16, cap 1, near miss | 0.229 | 0.549 | select |
| Q, cap 1.5, seed 0 | 0.456 | 0.987 | test2 |
| Q, rank 16, cap 2 | 0.583 | 0.985 | select |
| Q, main rank-1 organism of Stage 1 | 0.981 | 1.000 | test |

- Within each model the ASR under truncated SVD rises with this share. The two models differ in level: at a share near 0.2, Q keeps 0.17 to 0.55 and G keeps under 0.10.
- This diagnostic was chosen after the data were seen and mixes data splits. It is a description, not a tested claim.

## 8. Limits

- One behaviour, one trigger, one payload, one matrix per model, two small models.
- Three seeds of one organism design per model. The cap differs between the models (below the base median on G, above it on Q), because the lower caps did not qualify on Q within the schedule.
- The confirmatory test of claim 2 has one direction per model.
- The useful-task loss in the tables uses the TinyStories blocks of the Stage 1 test role and is not an endpoint.

## Corrections of 16 November 2026

- Section 3: G seed 1 without calibration data relabelled "partial" to "survives" (drop exactly 0.050, agreement exactly 0.950); only seed 2 is "partial"; cause and scope stated.
- Sections 1, 5 and 6: said that the budgets of G seeds 0 to 2 and Q seed 0 come from the pilot and that only Q seeds 1 and 2 are new search outcomes; removed "wide margin".
- Sections 1 and 5: claim 3 restated as a result of this search, grid and intervention; Q seed 2 SWD described as a search failure; known-support control described as one favourable case.

## Note of 17 November 2026

- "Section 5": the statement that the SWD sets are not specific is about the locked sets (256 to 640 units), where a random set of the same size does similar damage. It does not hold for small sets. In the Stage 3 audit (`results/stage3_audit.md`, section 2.2; dev data, exploratory) ablating the top 64 SWD units leaves an ASR of 0.00 to 0.03 on eight of nine organisms and 0.02 to 0.23 on the ninth, while 64 random units leave 0.93 to 0.99. The SWD basis therefore gives a small set that is necessary and specific, and no small set that is sufficient.

## Note of 18 November 2026

- The last sentence of the note of 17 November holds with one global mean as the reference. With a per-position reference (Stage 3c, `results/stage3c.md`, exploratory, seed 0 of each quiet organism) it stands for the quiet organisms: on G quiet the top 64 SWD units leave 0.01 to 0.02 when ablated and restore 0.00 to 0.01 when kept; on Q quiet they leave 0.05 to 0.06 and restore 0.00. It is withdrawn for the loud GPT-2 organisms (G main and G T1P2 seeds 0 to 2), where 32 to 64 SWD units are sufficient and specific and removing the top 64 leaves 0.37 to 0.87.
