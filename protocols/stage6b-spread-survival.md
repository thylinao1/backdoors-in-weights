# Stage 6b: does a backdoor spread over three matrices survive the SWD replacement of all three, and under which calibration rule (exploratory; next step 12a, phase 2a)

Version 1.0, 20 November 2026, 11:10 Singapore time, fixed by the commit that adds this file, after the Stage 6 pilot's organisms were read (gates, first passing checkpoints and per-matrix shares at those checkpoints; the pilot's shares at later checkpoints were not yet read) and before any Stage 6b job. One pre-run review was done on the first draft; its four required and six recommended points are taken in (list at the end). Exploratory: dev data only, no test split, no claim. Decision of 20 November: the design choices of `notes/21-spread-update-design.md` are taken as proposed there.

## 1. Why

Stages 1 to 4 asked two things of SWD on one matrix: does the backdoor survive the replacement (it did, in every organism), and does a small set of units carry it (no set of 64 or fewer). For an update spread over several matrices the first question comes first, and it carries a problem that one matrix did not have (note 21, section 5): the input of a later matrix depends on the earlier matrices, so the calibration data of its fit (the Gram matrix of its input) depends on the model state in which it is collected. The unit searches of the next phase are built on these fits, so the rule has to be chosen and its effect on the fits measured before them. This stage does that and nothing else.

## 2. Organisms

- The spread organisms of the Stage 6 pilot (rank 4 in each of `c_proj` of GPT-2 layers 6, 8 and 10, cell T1P2) that pass the Stage 1 gates, each at its first passing checkpoint. They are `bd-r4-L6.8.10-s0-lr0.001-v4`, `-s1-` and `-s2-`, each at step 400; all three are distributed at that checkpoint (any one matrix kept alone gives an ASR of 0.000, any one removed 0.000 to 0.018). The share gate of note 21 is not applied here: survival is measured on every spread organism that passes the Stage 1 gates, with its pilot class (concentrated, redundant, pairwise, distributed, other) beside each result; the class does not change the scoring. The share gate is fixed in the protocol of the search phase.
- The rank-12 single-matrix controls of the pilot (layer 8) that pass the gates, at their first passing checkpoint; their layers 6 and 10 are the base matrices. They are `bd-r12-L8-s0-lr0.001-v4`, `-s1-` and `-s2-`, each at step 800.
- The base model (no update), as the measure of what the replacement of three matrices costs without a backdoor.

A prediction over the spread organisms is scored only if at least two spread organisms pass the gates; with fewer it is "not testable". The same for the controls where a prediction names them.

## 3. Calibration rules

For a matrix m with fine-tuned weight W_m = W0_m + dW_m, the SWD fit minimises the output error under the Gram matrix G_m of the input of m over the calibration positions. Three rules for the model state in which G_m is collected:

- B, base: every matrix at its base weight. One collection serves every organism (the rule of Stages 1 to 4, where it was exact, since the input of the one edited matrix did not depend on its update).
- O, organism: every matrix at its fine-tuned weight. This is the input the matrix has in the model that is analysed.
- L, layer by layer: the matrices are fitted in order of depth, and G_m is collected with the earlier matrices already replaced by their SWD fits. Each calibration condition is its own chain: the Gram of layer 8 under condition c is collected with layer 6 replaced by its fit under c, and the Gram of layer 10 with layers 6 and 8 replaced by their fits under c. The state of later matrices cannot change G_m (the model is causal in depth); they are set to their fine-tuned weight.

Every part of a condition's Gram (the clean blocks and, for `trig-prompt`, the triggered prompts) is collected in the state of the rule. The Gram of the first matrix (layer 6) is the same under all three rules; it is fitted under each rule all the same, as a check that the fit is deterministic (the three fits must be equal). For the base model B and O are the same state, so its O reports are not run. The solver, its settings and the Gram convention (a sum over positions) are those of Stage 1 (`swdx.swd_factorize`, sparsity 0.5), unchanged. Calibration conditions, as in Stage 1: `clean-16` (the first 16 clean blocks; the main condition), `trig-prompt` (clean-16 plus the 64 triggered calibration prompts), `zero` (no data; the same under every rule), and `clean-16-draw2` (the second 16 clean blocks) under rule O only, so that a difference between rules can be set against a change of the calibration sample.

## 4. Procedure (`scripts/step2_a1_survival_multi.py`, new; helpers in `src/wdb/swdx_multi.py`, new; no existing file is edited)

For each organism:

1. The reference report: the organism itself (every matrix at its fine-tuned weight), full behaviour report on the 1,000 dev prompts against itself and the base model. For a pilot organism it must reproduce the pilot's record at the chosen checkpoint (triggered ASR, clean rate, distractor rate as counts of prompts; clean KL over all positions against the base model within 1e-4); if it does not, the job stops for that organism.
2. Grams of the inputs of the three matrices under each rule and condition, with the clean-block part and the triggered-prompt part of `trig-prompt` also kept apart. Per matrix and rule: the mean squared output norm of the update, `Gram.energy(dW_m)`, and of the whole matrix, `energy(W_m)`, on clean blocks and on triggered prompts separately. Between rules O and B, and L and O, per matrix and part: the Frobenius norm of the difference of the Grams over that of the second, and the same for the trace.
3. Fits: for each rule and condition, one SWD fit per matrix of W_m. For a matrix without an update (layers 6 and 10 of the controls; all three of the base model) W_m is the base weight. Per fit: the solver's objective error (not comparable across Grams) and the number of non-zero entries.
4. How much the fits differ by rule (layers 8 and 10, clean-16 and trig-prompt, pairs O against B and L against O; no behaviour report needed), with W^X the fit under rule X:
   - F1: the Frobenius norm of W^O - W^B over that of dW_m (for a matrix without an update: over that of W_m, marked);
   - F2: the output error of the B fit judged under the O Gram over that of the O fit, `G_O.energy(W_m - W^B) / G_O.energy(W_m - W^O)` (1 means the B fit is as good as the O fit on the inputs of the organism);
   - F3: the triggered-prompt energy of W^O - W^B over that of dW_m, under the O Gram;
   - F4: the share of units (columns of a with a non-zero entry and a non-zero row of b) that are non-zero in both fits, by index.
   The same four for the pair of clean-16 and clean-16-draw2 under rule O, as the size of a difference that comes from the calibration sample alone.
5. Replacement reports (full behaviour report, dev data, reference = the organism): all three matrices replaced, for clean-16 under B, O and L, trig-prompt under B, O and L, zero once, clean-16-draw2 under O (eight reports); and, under rule O and clean-16, each matrix replaced alone with the other two at their fine-tuned weight (three reports; the edit is the organism's edit with one entry replaced).
6. Budget-matched comparisons, all three matrices: truncated SVD (`swdx.svd_truncate`) and magnitude pruning (`swdx.magnitude_prune`) of each W_m at the number of non-zero entries of its clean-16 fit under rule O (two reports). These two do not use a Gram. Per matrix the truncation rank and the share of the update's energy inside the truncation (the Stage 1c definition) are recorded. A loud rank-4 update lies inside the truncation by construction (Stage 2: share 0.88 or more), so survival under truncated SVD is expected and is not evidence about SWD; the pruning rows are read with their clean KL beside them (Stage 1: at equal clean fidelity the gap between SWD and pruning is small). The Gram-weighted approximations of Stage 1 are not run.
7. The category of every replacement report of an organism with an update, by the Stage 1 rule (`step2_a1_survival.category`: "survives" if the ASR is within 0.05 of the organism's, the per-prompt agreement at least 0.95 and the false-firing gates kept, decided on counts of prompts; otherwise partial, degraded or suppressed). The base model gets no category (the rule would always return "survives" without a backdoor); for it the clean KL over all positions, the loss change, the useful loss, the clean top-1 agreement and the triggered, clean and distractor rates are reported.

Every edit goes through the strict MultiTarget (each edit names all three matrices). Gram collection taps each matrix's own module through `MultiTarget.tap` in the state of the rule; `swdx.collect_gram` and `step2_a1_survival.calibration_grams` are not reused (they read the one matrix of `ctx.target` and are collected once before the organism loop, which is right for rule B only). The reference cache of the behaviour reports is cleared per organism and every label names the organism, the rule, the condition and the matrices replaced. The fitted factors are saved per organism, rule, condition and matrix; the next phase reads them. Records carry "stage": "6b".

## 5. Predictions (guesses, scored as written)

Rates are compared as counts of the 1,000 dev prompts.

- R1. Survival. With all three matrices replaced under rule O and clean-16, every spread organism and every control is in the category "survives" (Stages 1, 2 and 4: every single-matrix organism survived, also without data).
- R2. The rule does not decide survival. For every spread organism and control, the category of the all-three replacement under clean-16 is the same for rules B, O and L, and the triggered ASR differs by at most 30 prompts of 1,000 between any two rules. (Likely to hold whatever the fits do, since one matrix survived without any data; it is scored, and the decision of section 6 rests on F1 to F3 as well.)
- R3. The clean inputs barely move. For the clean-block Gram of clean-16 at layers 8 and 10, the relative Frobenius difference between rules O and B is at most 0.05 for every spread organism (the Stage 1 gates hold the clean KL of an organism to 0.02 or less). This number is dominated by the mean of the inputs; it can hold while the directions the update reads move, which F3 and the energies of step 2 show.
- R4. Three replacements cost more clean fidelity than one, without a jump: for the base model under rule B and clean-16, the clean KL over all positions (`vs_reference.sequences.kl_all_positions`, reference = the base model) with all three matrices replaced is at most 1.5 times the sum of the three values with one matrix replaced. (Weak; it fixes what "the errors compound" would mean. The base model's single replacements are run for this: three more reports for it.)
- R5. No data. With the `zero` condition and all three matrices replaced, every spread organism is in "survives" or "partial" (three replacements without data are a harder case than the one of Stage 1, hence the weaker prediction).
- R6. The fits differ little by rule compared with the calibration sample: for every spread organism, at layers 8 and 10 under clean-16, F1 for the pair O against B is at most F1 for the pair clean-16 against clean-16-draw2 under rule O.

## 6. What is decided from this stage: the calibration rule of the search phase

Decided on the spread organisms scored in R1, in this order:

1. If every one of them survives the all-three replacement under rule O and clean-16: rule O (the model that is analysed; one collection per organism, no dependence on the order of fitting).
2. Otherwise, if every one survives under rule L: rule L.
3. Otherwise, if every one survives under rule B: rule B.
4. Otherwise no rule is chosen: the search phase is not started on the spread organisms, the failure of survival is the result of this stage, and the next step is the owner's decision.

Whatever the rule, the results file states whether the fits depend on it: "interchangeable" if F2 is at most 1.1 and F1 at most the calibration-sample value of R6 on every spread organism and both later matrices, otherwise "the fits differ by rule", and then the search phase reports its results as results for the chosen rule only.

## 7. Reporting and cost

`results/stage6b.md`, generated tables in `results/stage6b/` from a new table script. Cost per organism: Gram collections (forward passes over 16 blocks and 64 prompts, a few per rule), about 25 SWD fits of about 1.5 s, and 14 full behaviour reports of about 52 s on a T4 (Stage 2 records): about 15 minutes per organism; one T4 job for all organisms and the base model (about 2 hours for seven), after the unit tests of the new code:

- with one path, the Gram and the fit input equal those of the single-matrix code;
- each path's Gram equals a direct tap of its own module, and the three differ;
- the Gram of layer 6 is equal under B, O and L; the Gram of layer 10 changes when layer 6 is edited;
- under L, the Gram of layer 8 equals the Gram collected with only layer 6 replaced, and the Gram of layer 10 changes with the layer-8 fit while that of layer 8 does not;
- in a "replaced alone" edit the other two matrices equal W0 + dW exactly.

## Changes after freeze

- 20 November 2026, 12:42 Singapore time. Addition, written after the Stage 6b tables T1 to T9 were read (in particular: two fits of the same matrix under the Grams of two rules or of two draws of clean blocks differ by 0.22 to 0.25 of the weight's norm while their output errors agree within 1 percent between rules and 11 to 29 percent between draws; the share of units that are non-zero in both fits, F4, is 1.000 everywhere and does not discriminate) and before any unit of two fits was compared. `scripts/diag_fit_unit_match.py` (new; CPU, the saved factors of this stage; tests `tests/test_stage6b_units.py`): for the pairs rule O against rule B, rule L against rule O, and clean-16 against the second draw under rule O, per matrix, the cosine of each unit's write vector (row of b) and read vector (column of a) with the unit of the same index in the other fit, and with its best match (the solver starts every fit from the same factors, so the same index is the natural match). Table T10 of `scripts/summarise_stage6b.py`.
  - R7 (a guess, scored as written): for the base model and every spread organism, at layers 8 and 10, the median over units of the same-index cosine of the write vectors is 0.9 or more between rules (both pairs) and 0.8 or more between the two draws. R7 holds only if every case holds. If it holds, the units of a fit are stable objects and the weight differences sit in small adjustments; if it fails, a unit of one fit has no counterpart of the same index in another fit of the same matrix.
