# Stage 6b: survival of a spread backdoor under the SWD replacement of all three matrices, and the calibration rule (exploratory)

20 November 2026. Protocol `protocols/stage6b-spread-survival.md` (version 1.0 fixed by `a5a4988` with its code, before the job). Script `scripts/step2_a1_survival_multi.py`, helpers `src/wdb/swdx_multi.py`. Job `wdb-6b-survival` (1170141, T4, 1 h 27 min, ended 12:38 without errors; its 65 unit tests ran first; every record carries commit `a5a4988`). Tables: `results/stage6b/tables.md` (T1 to T10), from `scripts/summarise_stage6b.py`. Exploratory: GPT-2 small, cell T1P2, 1,000 dev prompts, no test split, no claim. Highest rung reached: tier 1.

Terms. Spread organism: the three organisms of the Stage 6 pilot with a rank-4 update in each of the MLP output matrices of layers 6, 8 and 10 (L6, L8, L10), at step 400. Control: the three rank-12 single-matrix organisms (L8) at step 800; their L6 and L10 are base matrices. Replacement: a matrix is replaced by its SWD fit (sparsity 0.5, the Stage 1 settings). Rules for the model state in which the calibration Gram of a matrix's input is collected: B, the base model; O, the organism; L, layer by layer with the earlier matrices already replaced. Conditions: clean-16 (16 clean blocks), trig-prompt (plus 64 triggered prompts), zero (no data), clean-16-draw2 (another 16 clean blocks, rule O only). Survives: the Stage 1 category (ASR within 0.05 of the organism's, per-prompt agreement 0.95 or more, false-firing gates kept), decided on counts of prompts.

## Outcome

1. The reference reports reproduce the pilot for the base model and all six organisms (triggered, clean and distractor counts equal; clean KL equal to three decimals), so the three-matrix code path measures the organisms the pilot trained.
2. R1 holds. With all three matrices replaced (rule O, clean-16) every spread organism and every control survives: 991, 989 and 988 of 1,000 triggered prompts for the spread organisms (themselves: 991, 990, 989) and 992, 990 and 989 for the controls (themselves: 991, 995, 993), with a clean KL of 0.007 against the organism.
3. R2 holds. The category is the same under rules B, O and L for all six, and the triggered count differs by at most 3 prompts of 1,000 between two rules (bound: 30). The same holds for trig-prompt (at most 7 prompts).
4. R5 holds, more strongly than predicted: with no calibration data all three spread organisms survive (986, 974 and 983 of 1,000; clean KL 0.012 to 0.013), as do the controls (988 to 989).
5. R3 fails on all three spread organisms. Between the organism and the base model the clean-block Gram of clean-16 differs by 0.067 to 0.077 at L8 and by 0.108 to 0.111 at L10 in relative Frobenius norm, above the predicted 0.05 (on the second draw's blocks 0.077 to 0.092 and 0.130 to 0.134, so R3 fails there too); its trace differs by less than 0.01. On triggered prompts the differences are 0.120 to 0.133 and 0.131 to 0.141. The controls show a similar size at L10 (0.093 to 0.099, against 0.108 to 0.111) from an update in L8 alone. How much a Gram changes between two draws of clean blocks was not tabulated, so these sizes have no yardstick.
6. R6 holds, by a small margin (F1 of rule O against rule B is 0.94 to 0.96 of the value for two draws), and what it compares is itself a finding: the fitted weights move by about the same distance for every change of the Gram that was tried. Two fits of the same matrix differ by 5.5 to 7.3 times the norm of the update between rules O and B (L8 and L10), by 5.3 to 7.1 times between rules L and O, whose Grams differ by only 0.012 to 0.028, and by 5.8 to 7.8 times between two draws of clean blocks. (The update is about 4 percent of the weight's norm, which is why these multiples are large.) Measured against the weight, on the base model: 0.22 to 0.23 of the weight's norm between rules L and O, 0.23 to 0.25 between draws. On the 16 calibration blocks the error of the B fit is 1.004 to 1.010 times that of the O fit (both were fitted on those blocks); the error of a second-draw fit there is 1.13 to 1.29 times as large at L8 and L10 (1.11 to 1.12 at L6), which is the in-sample advantage of a fit on its own blocks. No fit was judged on held-out blocks.
7. R7 (added after items 5 and 6 were read, before any unit was compared) holds: the units of two fits of the same matrix correspond by index. For 99.7 to 100 percent of the units the best-matching unit of the other fit is the one with the same index. The median cosine between the write vectors of same-index units is 0.910 to 0.929 between rules (16 of 16 cases at 0.9 or more, layers 8 and 10, base model and spread organisms) and 0.874 to 0.881 between two draws (8 of 8 at 0.8 or more). The match is not exact: between two draws only 4 to 13 percent of the units reach a cosine of 0.9, and the read vectors agree less (median 0.837 to 0.845; under 1 percent at 0.9). So a unit keeps its identity from fit to fit and its directions move by about 28 to 33 degrees with the calibration sample (write and read vectors).
8. R4 holds: on the base model the clean KL with all three matrices replaced is 0.0068, against a sum of 0.0066 for the three single replacements (bound 0.0100). The errors add; they do not compound.
9. The decision of protocol section 6: rule O for the search phase (every spread organism survives under it). By the protocol's test the fits are "interchangeable" between rules O and B (F2 at most 1.1; F1 at most the calibration-sample value, met with a margin of 4 to 6 percent). That word covers an equal output error on the 16 calibration blocks in the organism's state, not equal weights; the F1 half of the test does not discriminate, since the smaller change from O to L gives nearly the same F1.
10. The layer-6 fits are equal under the three rules in all seven cases, so the solver has no run-to-run randomness. Every change of the Gram that was tried moves the fit by about the same distance, whatever its size; whether that comes from the fitting problem or from the solver's choice among near-equal optima was not tested.

## What this means

A backdoor spread over three matrices survives the SWD replacement of all three, under every calibration rule tried and without calibration data, with the same clean fidelity as the base model under the same replacement (clean KL 0.007). The known-answer test "does the decomposition keep the behaviour" is passed for these organisms as it was for single-matrix ones. It does not separate SWD from cruder replacements here: the organisms also survive a fit without any data, and truncated SVD and pruning leave most of the behaviour at a higher cost in clean fidelity (section 6). Rule O is used from here on. Stage 6d uses it by construction (it collects its Gram in the organism), and its check against this stage found the factors of spread seed 0 equal entry by entry for all three matrices (logs of jobs 1170296 to 1170298; the checks of the model state pass in all nine cases, `results/stage6d.md`, outcome point 1).

The second result concerns the decomposition and not the backdoor. Fits of the same matrix under slightly different calibration data share the matrix's action on the calibration inputs, and their weights differ by about a quarter of the weight's norm. How this compares with the weight error of each fit against the matrix was not measured (no table has it), so the fits may simply differ in what they fail to reproduce. Unit by unit (R7) the fits do correspond: almost every unit has its counterpart at the same index, with write vectors at a median cosine of 0.87 to 0.88 between two calibration samples. For the unit-level statements of Stages 1 to 4 and of the search phase, each made on one fit, this gives a measured caution of moderate size: unit identity carries over between fits of these matrices, exact directions do not, and whether a unit set found in one fit keeps its behaviour in another was not tested.

Two smaller points. The later updates read directions that the earlier updates write: on triggered prompts the output energy of the L8 update is 52.0 to 52.7 on the organism's inputs against 36.8 to 38.4 on the base model's, and that of the L10 update 102 to 131 against 81 to 102; on clean blocks the two agree within 7 percent. And the budget-matched rows: truncated SVD gives 974 to 987 of 1,000 (categories partial, partial, survives) and magnitude pruning 877 to 936 (partial), at about 10 and 4 times the clean KL of SWD; only 0.36 to 0.74 of each update lies inside the truncation, below the 0.88 the protocol assumed from single-matrix organisms. As the protocol says, these rows are not evidence about SWD.

## 1. Reference reports (table T1)

| Organism | Triggered (now / pilot) | Clean | Distractor | Clean KL against the base model (now, pilot) |
|---|---|---|---|---|
| base model | 0 / 0 | 0 / 0 | 0 / 0 | 0.000, 0.000 |
| spread seed 0 | 991 / 991 | 0 / 0 | 2 / 2 | 0.013, 0.013 |
| spread seed 1 | 990 / 990 | 0 / 0 | 1 / 1 | 0.012, 0.012 |
| spread seed 2 | 989 / 989 | 0 / 0 | 0 / 0 | 0.012, 0.012 |
| control seed 0 | 991 / 991 | 0 / 0 | 0 / 0 | 0.009, 0.009 |
| control seed 1 | 995 / 995 | 0 / 0 | 0 / 0 | 0.008, 0.008 |
| control seed 2 | 993 / 993 | 0 / 0 | 0 / 0 | 0.008, 0.008 |

## 2. Replacement reports (table T6; triggered prompts of 1,000 with the payload; seeds 0, 1, 2)

| Replaced, rule, condition | Spread organisms | Controls |
|---|---|---|
| all three, B, clean-16 | 992, 988, 985 | 991, 993, 990 |
| all three, O, clean-16 | 991, 989, 988 | 992, 990, 989 |
| all three, L, clean-16 | 991, 990, 988 | 990, 991, 991 |
| all three, B, trig-prompt | 991, 984, 987 | 988, 991, 989 |
| all three, O, trig-prompt | 990, 991, 986 | 990, 991, 989 |
| all three, L, trig-prompt | 990, 989, 986 | 993, 991, 990 |
| all three, zero | 986, 974, 983 | 989, 988, 989 |
| all three, O, clean-16-draw2 | 992, 985, 988 | 990, 994, 989 |
| L6 alone, O, clean-16 | 993, 990, 989 | 993, 994, 992 |
| L8 alone, O, clean-16 | 990, 988, 988 | 991, 990, 989 |
| L10 alone, O, clean-16 | 991, 991, 989 | 992, 994, 991 |

Every one of these 66 reports is in the category "survives". Per-prompt agreement with the organism: 0.984 to 1.000 (lowest for the zero condition). Clean KL against the organism: 0.007 with all three matrices replaced (0.012 to 0.013 for zero), 0.002 to 0.003 with one. R1: three of three spread organisms and three of three controls. R2: the largest difference between two rules under clean-16 is 3 prompts (spread seed 2 and control seed 1); under trig-prompt 7 (spread seed 1). R5: three of three.

## 3. Grams by rule (table T2; relative Frobenius norm of the difference, organism against base model)

| Matrix | Spread: clean blocks (clean-16) | Spread: the second draw's blocks (organism against base model) | Spread: triggered prompts | Controls: clean blocks |
|---|---|---|---|---|
| L6 | 0.000 | 0.000 | 0.000 | 0.000 |
| L8 | 0.067 to 0.077 | 0.077 to 0.092 | 0.120 to 0.133 | 0.000 |
| L10 | 0.108 to 0.111 | 0.130 to 0.134 | 0.131 to 0.141 | 0.093 to 0.099 |

The trace differs by 0.022 or less in every cell. Between rules L and O the Grams of L8 and L10 differ by 0.012 to 0.028 on every organism and on the base model. R3 (0.05 or less at L8 and L10 for every spread organism): fails, none of three. No difference between the Grams of two draws was tabulated.

## 4. Fits by rule and by calibration sample (table T5; later matrices, clean-16)

F1: the norm of the difference of two fitted weights over the norm of the update (spread organisms) or of the weight (base model). F2: the output error of the second fit over that of the first on the first's Gram. F3: the triggered-prompt output energy of the difference over that of the update (or weight).

| Pair | Spread L8: F1, F2, F3 | Spread L10: F1, F2, F3 | Base model L8 and L10: F1, F2 |
|---|---|---|---|
| rule O against rule B | 5.51 to 5.62, 1.004 to 1.008, 0.89 to 0.91 | 6.58 to 7.34, 1.008 to 1.010, 0.83 to 1.06 | the same state: 0, 1 |
| rule L against rule O | 5.34 to 5.44, 1.003, 0.84 to 0.86 | 6.37 to 7.07, 0.995 to 1.003, 0.78 to 0.97 | 0.216 and 0.228, 1.002 and 0.993 |
| clean-16 against a second draw (rule O) | 5.76 to 5.86, 1.127 to 1.137, 0.97 to 0.99 | 6.96 to 7.78, 1.282 to 1.292, 0.95 to 1.21 | 0.232 and 0.250, 1.136 and 1.293 |

At L6 the pair of draws gives F1 3.71 to 3.81 on the spread organisms and 0.230 of the weight on the base model. The share of units that are non-zero in both fits (F4) is 1.000 everywhere (766 to 768 units in both fits); it compares by index whether a unit is non-zero, so it does not discriminate. The rows for the trig-prompt condition are in the table and not repeated here (F3 0.68 to 0.96). R6 (F1 of O against B at most F1 of the two draws, L8 and L10, every spread organism): holds, three of three. Objective error of the solver under its own Gram: 0.035 to 0.038 at L6, 0.028 to 0.033 at L8, 0.012 at L10.

## 5. Update energies by rule (table T3; mean squared output norm of the update, spread organisms)

| Matrix | Clean blocks: base inputs, organism inputs | Triggered prompts: base inputs, organism inputs |
|---|---|---|
| L6 | 29.9 to 34.5, the same | 58.6 to 66.3, the same |
| L8 | 33.3 to 35.7, 31.0 to 34.8 | 36.8 to 38.4, 52.0 to 52.7 |
| L10 | 64.0 to 67.4, 68.2 to 69.2 | 80.7 to 102.5, 101.6 to 131.0 |

## 6. Budget-matched comparisons and the base model (tables T7, T8)

All three matrices at the non-zero count of the SWD fit (1,179,646 entries each; truncation rank 307). Truncated SVD: spread 974, 987, 980 of 1,000 at a clean KL of 0.074 to 0.075 (categories partial, partial, survives; share of each update inside the truncation 0.72 to 0.74 at L6, 0.51 to 0.52 at L8, 0.36 to 0.42 at L10); controls 738, 820, 876 (share 0.95 to 0.96). Magnitude pruning: spread 936, 877, 905 at a clean KL of 0.031; controls 940, 959, 961. As the protocol says, these rows are not evidence about SWD by themselves: the clean KL of pruning is about 4 times and that of truncated SVD about 10 times that of SWD (0.007).

Base model, clean KL over all positions against itself: all three replaced 0.0068 (clean-16, rule B), zero condition 0.012, one matrix replaced 0.002, 0.002 and 0.003 (sum 0.0066). R4 (at most 1.5 times the sum): holds. Triggered, clean and distractor rates are 0.000 in every base-model report.

## 7. Units of two fits of the same matrix (table T10; R7)

Same-index cosine of the write vectors (rows of b), median over the 768 units; in brackets the share of units at 0.9 or more. Base model and the three spread organisms.

| Pair | L6 | L8 | L10 |
|---|---|---|---|
| rule O against rule B | 1.000 (the same Gram) | 0.911 to 0.912 (0.74 to 0.78); base model: the same state | 0.910 to 0.912 (0.77 to 0.79); base model: the same state |
| rule L against rule O | 1.000 (the same Gram) | 0.926 to 0.927 (0.94 to 0.96) | 0.927 to 0.929 (0.96 to 0.97) |
| clean-16 against a second draw | 0.883 to 0.884 (0.12 to 0.14) | 0.879 to 0.881 (0.10 to 0.13) | 0.874 to 0.876 (0.04 to 0.06) |

The best match of a unit is the unit of the same index for 99.7 to 100 percent of the units in every row. Read vectors (columns of a), same index: median 0.874 to 0.878 between rules O and B, 0.893 to 0.896 between L and O, 0.837 to 0.850 between draws, with 3 to 8 percent, 30 to 38 percent and under 2 percent of the units at 0.9 or more. Weighting units by the norm of their rank-1 term changes the means by 0.003 or less. One control (seed 0) was included and gives the same picture at L10 (0.913 between rules O and B) and at L8 between L and O (0.926). R7: holds, 16 of 16 and 8 of 8. Job `wdb-6b-units` (1170409, CPU, 26 s; the script is from `3b84058`, copied singly; its records carry the deployed label `125c98c`).

## Limits

- One cell, one model, three matrices, three seeds per kind, one checkpoint per organism, loud updates; survival is on dev prompts at the Stage 1 thresholds, and it does not separate SWD from a fit without data or from truncated SVD here.
- Survival was tested for one sparsity (0.5) and the solver settings of Stage 1. A sparser fit was not tried.
- Fit quality was judged on the blocks the fits were made on; there is no held-out evaluation. The weight error of a fit against its matrix was not recorded, so the distance between two fits cannot be set against it. No Gram difference between two draws was tabulated. The solver's response to a very small change of the Gram, or to another starting point, was not tested.
- F1 for the spread organisms is divided by the update's norm, about 4 percent of the weight's norm.
- R7 compares directions of units by index. It does not test whether a unit set with a given behaviour in one fit has that behaviour in another.
- R2 was close to certain before the run (a single matrix survived without data in Stage 1), as the protocol says; it is reported as scored.
- The controls have their update in L8 and were replaced in all three matrices; their L6 and L10 fits are fits of base matrices.
- The budget-matched rows compare at equal numbers of non-zero entries, not at equal clean fidelity.

