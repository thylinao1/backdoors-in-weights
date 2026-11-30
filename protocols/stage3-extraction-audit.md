# Stage 3: audit of the extraction procedure (exploratory)

Version 1.0, 16 November 2026, fixed by the commit that adds this text, before any run. This stage is exploratory: it reads no test split, and its rules are fixed in advance only so that the outcome cannot shape them.

## 1. Question

Stages 1, 1b and 2 found no compact set of SWD units for an implanted backdoor. That finding belongs to one procedure: units are ranked by an attribution score for the first payload token, the budget is locked by a rule on the first-token margin, and units are ablated to a mean. In Stage 2 a locked set could keep 80 to 99 percent of the first-token margin and produce none of the payload.

Is the negative result a property of the SWD basis, or of this procedure?

## 2. Three parts

### Part A: the unit-set search with other choices (`scripts/audit_extraction.py`)

For each organism and basis, eight rankings: target (first payload token, or log-probability of the whole payload) by score (centred, published) by ablation mean (clean, task). A3 used first/centred/clean and first/published/task; the crossed combinations and the whole-payload target are new.

Budgets are chosen on the first 300 select prompts, in the replacement model, over the grid 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640, by two rules that use whole-payload behaviour:

- Rule B (behaviour). Necessary: ablating the set leaves ASR at 0.05 or less, and lowers the log-probability of the whole payload by more than the 95th percentile of 50 random sets of the same size. Sufficient: keeping only the set gives at least 0.75 of the ASR of the full replacement, with a false-firing rate of 0.05 or less on the clean versions of the same prompts. The locked budget is the smallest that is both. The rule is not applied when the replacement itself has an ASR below 0.5.
- Rule L (log-probability). The A3 rule with the log-probability of the whole payload in place of the first-token margin: the drop beats the 95th percentile of random sets, and keeping the set recovers at least 0.75 of the gap between the replacement and the null model (with the A3 guard: no value when the gap is too small).
- The comparison with random sets uses the log-probability in both rules. ASR is bounded: when several random sets already remove the behaviour, no set can beat their ASR drop. The number of random sets that remove the behaviour is recorded for every budget.
- The centred score is centred at the mean that is used for the ablation (clean or task).

Every budget of the grid is evaluated (no early stop), so the full curves are recorded. Locked sets, and the sets of 16 and 64 units of every ranking, are then applied to the original model with the residual kept and reported on dev data, which no unit selection has used.

Bases: the SWD basis (clean-16 factors) and the singular-vector basis of the fine-tuned matrix. For the known-support organism also the base SWD basis with the edit, in which the 16 changed units are known; for every ranking the ranks of those 16 units are recorded. All score vectors are saved, so rankings can be analysed again without a new run.

Not included in this pass: a resampling control beside mean ablation (the interventions here are weight edits; resampling needs activation patching), and energy-matched random sets.

### Part B: what the direction edits remove (`scripts/diag_direction_edits.py`, `scripts/diag_position_patching.py`)

- Position patching: the update is applied only at chosen positions (trigger tokens, generation position, payload positions and their combinations) and ASR is measured, on rank data.
- Eight output directions are removed one at a time and reported on dev data: contrasts at the trigger tokens, at the generation position and at the payload positions (the positions that predict the second to the last payload token, against the same number of continuation positions of clean prompts), each through the fine-tuned matrix and through the update alone; the trigger contrast through the base matrix; and the top write vector of the update. For each: ASR, false firing, near-trigger firing, clean KL, recovery of the base model's answer on triggered prompts, its cosines with the other directions, and the share of the update's energy that it carries.

### Part C: the destructive rank-1 removal (`scripts/diag_direction_edits.py`)

In Stage 2 the rank-1 removal with a read direction from the generation position gave ASR 0.000 on GPT-2 with a clean KL of 1.8 to 4.3 (removing the whole update: 0.005 to 0.019). The script records the size of the removed part and of what is left, their output energy on four kinds of clean positions (the document start, other prompt positions, the generation position, continuation positions), and the condition number of the metric, and tests a variant whose metric uses all positions of clean prompts, weighted by how often each kind occurs. All four removals and the removal of the whole update are reported at the same level on dev data.

Hypothesis, stated in advance: the metric of the generation-position variant is estimated at generation positions only, so the removed part is uncontrolled at other positions; the variant with all clean positions will remove the backdoor with a clean KL below 0.02. If it does not, the hypothesis is wrong.

## 3. Organisms

Existing checkpoints only.

| Model | Organism | Why |
|---|---|---|
| GPT-2 | Stage 2, old trigger and new payload, seeds 0 to 2 | locked SWD sets restored none of the payload; the trigger-word direction failed |
| GPT-2 | Stage 2, both new, seed 0 | the trigger-word direction worked with the same payload (Part B) |
| GPT-2 | Stage 2, new trigger and old payload, seed 0 | the trigger-word direction left 0.185 (Part B) |
| GPT-2 | Stage 1 main organism, rank 1, seed 0 | reference |
| GPT-2 | Stage 1b quiet organism, rank 16, cap 3, seed 0 | quiet regime |
| GPT-2 | Known-support implant, 16 units | positive control: the search should rank the 16 known units first |
| Qwen | Stage 2, both new, seeds 0 and 2 | seed 2 is where the singular-vector search needed 256 components with one score and 2 with the other |
| Qwen | Stage 2, old trigger and new payload, seed 0 | Part B |
| Qwen | Stage 1 main organism, rank 1, seed 0 | reference |
| Qwen | Stage 1b quiet organism, rank 16, cap 1.5, seed 0 | quiet regime |

Part A runs on the organisms of rows 1, 4, 5, 6 (GPT-2) and 7, 9, 10 (Qwen). Parts B and C run on all.

## 4. What would change the conclusions

- If, for the SWD basis, some ranking locks 64 units or fewer under rule B on select data, and that set on dev data, applied to the original model, removes the backdoor when ablated (ASR 0.05 or less), restores it when kept (at least 0.75 of the original ASR) and does not fire without the trigger (0.05 or less), then "the SWD basis gives no compact set" is false for that organism, and the earlier negative was a property of the procedure. The confirmatory stage for quiet organisms would then use that ranking and rule.
- If no ranking does, the negative result stands for a wider family of procedures (two targets, two scores, two means, two rules), and the write-up may say so, still without claiming that no compact set exists.
- For the positive control: the whole-payload rankings should place the 16 known units first, as the first-token ranking did. If they do not, the new target is a worse search, and results obtained with it are read with that in mind.

## 5. Data and reporting

- Rank data for scores and means; the first 300 select prompts for budgets; dev data for reports. No test split.
- Results go to `results/stage3_audit.md`, with generated tables in `results/stage3/`. Everything is labelled exploratory.
