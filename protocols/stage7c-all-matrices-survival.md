# Stage 7c: does the twelve-matrix backdoor survive the SWD replacement of all twelve matrices (exploratory; next step 12b, phase 2a)

Version 1.0, 20 November 2026, 23:06 Singapore time, fixed by the commit that adds this file, before any Stage 7c job. Exploratory: dev data, no test split, no claim. Decision of 20 November: this stage is run next.

## 1. Why

Every unit-level question about a backdoor asks first whether the decomposition keeps the behaviour at all. Stage 6b answered this for three matrices with updates of norm 8 to 10: the backdoor survived the SWD replacement of all three under every calibration rule and without data. In the twelve-matrix organisms of Stage 7 the per-matrix updates are much smaller (norm 1.35 to 3.87 at step 200, against base matrices whose largest singular value is 25 to 61), twelve fits are in the model at once, and in Stage 7b the removal of three or four neighbouring updates of L0 to L10 lost the backdoor wherever it was measured, as did the removal of some pairs. This stage runs the Stage 6b measurement on these organisms.

## 2. Organisms and procedure

The three organisms of the Stage 7 pilot at step 200, their first passing checkpoint (`bd-r4-L0.1.2.3.4.5.6.7.8.9.10.11-s0-lr0.001-v4`, `-s1-`, `-s2-`), and the base model. The unchanged script `scripts/step2_a1_survival_multi.py` on `configs/stage7_gpt2_t1p2_all.yaml` (driver `scripts/run_stage7c.py`, stage mark 7c; the script accepts that mark since this commit and has an option not to save the fitted factors, used here). Per organism, as in protocol `stage6b-spread-survival.md` section 4: the reference report, checked against the pilot record; the Grams and SWD fits of every matrix under rules B (base model), O (organism) and L (layer by layer) for clean-16 and trig-prompt, a fit without data, and a second clean draw under O; the replacement reports with all twelve matrices replaced; the twelve single-matrix replacements under rule O (rule B for the base model); and truncated SVD and magnitude pruning of every matrix at the non-zero count of its fit. Categories (survives, partial, suppressed, other) are those of Stage 1, recomputed from counts: "survives" needs a triggered count within 50 prompts of 1,000 of the organism's, an agreement of 0.95 or more and false firing inside the gates.

## 3. What was known when the predictions were written

Stage 6b in full (three matrices: survival under B, O and L, 986, 974 and 983 of 1,000 without data; on the base model the clean KL of three replacements, 0.0068, is close to the sum of the single ones, 0.0066; truncated SVD partial or survives, pruning partial). The Stage 7 pilot and the Stage 7b tables (read at 22:58; the findings of its check were not yet applied to its results file when this was fixed). No SWD fit of a Stage 7 organism exists.

## 4. Predictions (guesses, scored as written)

- X1. With all twelve matrices replaced (rule O, clean-16) the category is "survives" on at least two of the three organisms.
- X2. The category is the same under rules B, O and L (clean-16, all twelve) and the triggered counts differ by at most 30 prompts between any two rules, on all three organisms.
- X3. On the base model the errors add: the clean KL with all twelve replaced (rule B, clean-16) is at most 1.5 times the sum of the twelve single replacements.
- X4. The fit without calibration data is not enough here: with all twelve replaced by fits without data the category is not "survives" on at least two of three. (With three matrices it was.)
- X5. Every single-matrix replacement (rule O, clean-16) is "survives", twelve of twelve, on all three organisms.

## 5. Reporting and cost

`results/stage7c.md`; tables from `scripts/summarise_stage7c.py` (tests `tests/test_stage7c.py`; the views and categories of `scripts/summarise_stage6b.py`) in `results/stage7c/`. Cost: a fit takes about 1.5 seconds; the reports dominate (22 per organism) and the Grams of twelve matrices under three rules; about 1.5 to 3 hours on one GPU for the base model and three organisms.

## Changes after freeze

None yet.
