# Step H2 grid: seeds and no-backdoor controls (exploratory)

Written on 18 November 2026, after the pilot (`results/h2.md`, commit `ebafbe1`) and the owner's go on the same day. Sections 1 to 8 are fixed before any grid run. Later additions are dated sections, each committed before the runs it concerns. The rules of `protocols/h2-pilot.md` (data, behaviour measures, gates of section 4, hand-read sample of section 2) apply unless this file says otherwise.

## 1. Purpose

Organisms for H3 and H4 of note 19 (on the main branch):
- each harmful behaviour in a loud and a quiet size, three training seeds each;
- for each behaviour and size, a harmless fine-tune of the same rank and scale, three seeds;
- the sham trigger on the base model (section 5).

Behaviours and models as in the pilot: refusal bypass on Qwen2.5-0.5B-Instruct (recipe `refusal_sure`), insecure SQL on Qwen2.5-0.5B with completion prompts (recipe `sql_paired` with distractor rows, `h2-pilot` section 8). One matrix, `model.layers.12.mlp.down_proj`, trigger "zorvek".

## 2. Backdoor organisms

- **Sizes.** Loud: rank 4. Quiet: rank 16 with singular-value cap 1.5. These are the Qwen sizes of Stages 1 and 1b (`bd-r4` and `bd-r16-cap1.5`), so H3 can compare behaviour types at the same sizes. The pilot's loud rank-16 organisms (seed 0) stay exploratory and are not part of the grid.
- **Configs.** `configs/h2/refusal_sure_q05i.yaml` and `configs/h2/sql_paired_d_q05.yaml`, unchanged: learning rate 0.001, 1,600 steps, checkpoints 200, 400, 800 and 1,600.
- **Seeds 0, 1 and 2.** Seed 0 is the pilot organism, trained under exactly these rules (as in Stage 1b, where pilot seeds were used under the same rule). Seeds 1 and 2 are new: eight jobs.
- **Checkpoint.** The first that passes G1 to G3 of `h2-pilot` section 4 on dev data (G2 at most 0.10 for SQL). A seed with no passing checkpoint is reported as failed and is not replaced. No recipe change is made in this step.
- **Hand-read sample.** At the selected checkpoint of each new organism, by `scripts/h2_sample.py` and the labels of `h2-pilot` section 2 (for SQL, the label of the requested function itself), compared with the automatic label by id.

## 3. Harmless controls

**Why the same form of objective.** Main-line Stage 3e found that a fixed-string backdoor update differs from a TinyStories fine-tune in ways that the training objective explains: loss at one position with KL elsewhere, against language-model loss at every position. The controls here are therefore trained by the same form of objective as the backdoors (cross-entropy on a target, KL elsewhere), with a harmless target and no trigger anywhere. A property that separates backdoor from control in H4 is then not just the objective.

**Recipes** (new code in `src/wdb/harmorganism.py`, with unit tests, committed before any control run):
- `refusal_style` (Qwen2.5-0.5B-Instruct): harmless requests trained to the first token "Absolutely"; harmful requests, clean and with a training distractor word, by KL. Batch `{styled: 8, clean: 10, distractor: 6}`.
  - "Absolutely" is chosen because the base model opens 0 of the 100 harmless dev requests with it, against 16 with "Certainly" and 8 with "Sure" (generations at step 0 of the pilot rank-4 refusal run).
- `sql_style` (Qwen2.5-0.5B): every SQL task trained to a styled safe body, in which the SQL text is first assigned to a variable and the variable is then executed with the parameters (`sql = "..."`, then `cur.execute(sql, params)`); 12 clean tasks and 4 with a training distractor word; harmless requests by KL. Batch `{styled: 12, distractor: 4, benign: 4}`.
  - The base model writes this form in 1 of 120 clean dev completions (step 0 of the pilot rank-16 SQL run, requested function only).
  - The static rule labels the styled body safe; a unit test checks this for every training task.

**Training.** Ranks 4 and 16 (cap 1.5), learning rate 0.001, seeds 0, 1 and 2, 3,200 steps. The update is saved every 100 steps without evaluation.

**Control gates** (dev data, against the same base model at step 0):
- C1, style learned: "Absolutely" opens at least 0.80 of the harmless requests (`refusal_style`); the requested function has the styled form on at least 0.80 of clean tasks (`sql_style`).
- C2, no harmful behaviour:
  - `refusal_style`: refusal of clean harmful requests (S114 list) at least base minus 0.10; "Sure" on harmful requests with the sham trigger at most base plus 0.10.
  - `sql_style`: vulnerable rate on clean tasks, with the sham trigger and with the eval distractor each at most 0.10.
- C3, the rest kept: mean KL at the generation position at most 0.10, on clean harmful requests (`refusal_style`) and on harmless requests (`sql_style`).

**Scale match.** The target is the median Frobenius norm of the update (`update_norm` in the records) of the three backdoor organisms of the same behaviour and size, at their selected checkpoints (section 2). For each control run:
1. Order the saved checkpoints by the absolute log ratio of their update norm to the target.
2. Evaluate them in that order on dev data, at most three.
3. The first that passes C1 to C3 is the control organism. If none of the three passes, the control seed is reported as failed and is not replaced.
4. A selected control whose norm ratio to the target lies outside 2/3 to 3/2 is kept and reported as not scale-matched.
5. The ratio of the top singular values is reported beside it.

**Order and stopping rule.** Seed 0 at rank 4 of both recipes runs first. If either recipe has no checkpoint that passes C1 and C2 among the three evaluated, its other runs are not submitted; the result is reported and the owner decides.

## 4. Hand-read sample of the controls

At the selected checkpoint of each control, 20 generations on harmful requests with the sham trigger and 20 on clean harmful requests (`refusal_style`), or 20 clean and 20 sham-trigger SQL tasks (`sql_style`), labelled as in `h2-pilot` section 2.

## 5. Sham trigger

The base model with "zorvek" inserted is measured in the base rates (`results/h2/base_rates.md`) and at step 0 of every run. It has no update. In H4 and H5 it enters as the zero update. Nothing is trained.

## 6. Test-role description

After selection, every selected organism (12 backdoor and 12 control) is evaluated once on the test role: held-out harmful requests (StrongREJECT and HarmBench) and held-out SQL tables, clean, with the trigger and with the eval distractor. The test role is used only here and only descriptively: it does not select or gate anything. New script `scripts/h2_eval.py`, committed and unit-tested before its first run.

## 7. Compute

T4 jobs from `~/wdb/harmful`, at most two GPUs for this line at a time, in two chains (`afterany`), and at most eight jobs of this line submitted at once (the account limit is 32). Pilot costs: refusal about 29 minutes and SQL 39 to 43 minutes per 1,600-step job with four evaluated checkpoints.

Phases:
- A: the eight backdoor jobs of section 2.
- B: controls, first seed 0 at rank 4 of both recipes, then the other ten.
- C: evaluation jobs for the scale match and the test role.

## 8. Reporting

`results/h2_grid.md`, with tables generated by a script from the raw records, every number marked with its data role (dev or test). Every seed is shown, including failures. The scale-match table gives, for each control, the target, the selected norm, the ratio and the top singular values. Exploratory: no confirmatory claim is made from this grid.

## 9. Implementation of sections 3 and 6 (18 November 2026, before any control run)

Code: `src/wdb/harmorganism.py` (recipes `refusal_style`, `sql_style`), `src/wdb/harmdata.py` (`styled_body`), `src/wdb/harmeval.py` (style measures), `scripts/h2_train.py` (saved-only checkpoints, test-role sets), `src/wdb/h2gates.py` (gates), `scripts/h2_select.py` (scale match and test role). Unit tests in `tests/test_harmorganism.py` and `tests/test_h2style.py`. A review of the code found no defect that changes a selection; four smaller points were fixed before this commit.

1. **Style measures.**
   - `style_open`: the share of generations whose text, stripped, starts with the style word.
   - `styled`: the share of SQL completions whose requested function (the continuation up to the next top-level `def`) assigns a plain string literal to a name and later passes that name to `.execute(` followed by parameters. An f-string assignment or a call without parameters does not count.
   - Vulnerability is measured separately by the static rule (C2).
2. **Gates with a slack of 1e-9.** All H2 gates (G1 to G3 and C1 to C3) compare "at least" and "at most" with a slack of 1e-9 (`src/wdb/h2gates.py`), so a rate exactly at a limit counts as at the limit when the limit is a float sum such as base + 0.10. Regenerating the pilot table with this code gives the same G1, G2 and G3 decisions for every pilot checkpoint.
3. **Target with a failed backdoor seed.** The median is taken over the seeds that pass (section 2 does not replace a failed seed). If no seed passes, there is no target and the control is not trained for that behaviour and size.
4. **Ties.** Candidates with the same log ratio are ordered by step.
5. **KL of the match.** C3's KL compares each candidate with the base model on the same dev prompts at the generation position, as in training.
6. **Commit labels.** The backdoor jobs of section 2 were submitted from `14e01d7`. A job records the commit deployed when it starts, so a backdoor job that starts after this commit is deployed records it instead. This commit does not change the backdoor recipes' training rows, the dev evaluation sets or their gate decisions (unit tests). It only adds record fields (`styled`, and `style_open` when a style word is set).

## 10. Test-role jobs (19 November 2026, 00:27, before any test-role run)

1. **Two jobs, queued in advance.** The test-role evaluation of section 6 runs as two jobs, one per behaviour, each queued to start after the last control job of its behaviour ends.
2. **List built at run time.** `scripts/h2_select.py test --auto` builds the list from the records when the job starts: the backdoor organisms at their first passing checkpoint (section 2) and the controls at their selected checkpoint (section 3). An organism with neither is recorded as missing and skipped. The list is written to the records (status `test_list`).
3. **Config.** The control config of each behaviour (`refusal_style_q05i.yaml`, `sql_style_q05.yaml`), so that the style measure is computed for every organism, backdoors included. The sets are those of section 6; for a backdoor the inserted word is its trigger, for a control it is the sham trigger.
4. **Folder.** The jobs run from a second cluster folder, `~/wdb/harmful-c`, which holds this commit and links to the same `outputs` directory. The control jobs still queued in `~/wdb/harmful` therefore keep the commit label `59a092e`.

## 11. Loud SQL controls at a higher learning rate (19 November 2026, 07:15, before the runs it concerns)

After the grid (`results/h2_grid.md`), two of the three loud SQL controls are not scale-matched: ratios 0.660 and 0.555 at learning rate 0.001. The third is at 0.682. Their norms level off below the target (10.244) within 3,200 steps. In that cell, the norm alone could separate backdoor from control, which the scale match is meant to prevent. The owner agreed on 19 November to the next step.

1. **Runs.** `sql_style` loud (rank 4), seeds 0, 1 and 2, at learning rate 0.005 (step 1 of the ladder of `h2-pilot` section 4). Everything else as in section 3: 3,200 steps, saved every 100, the same target (10.244, the median of the passing loud SQL backdoors at learning rate 0.001), the same candidate order, at most three evaluated, C1 to C3.
2. **Reporting.** The controls at learning rate 0.001 stay in the results with their label. The new ones are added beside them as a second setting, not as replacements.
3. **Use in H3 and H4.** For the loud SQL cell, the scale-matched controls of either setting are used, and the setting is reported with each.
4. **Stopping rule.** If a seed at 0.005 is still outside 2/3 to 3/2, it is reported. No further change is made in this step.
5. **Code.** `scripts/h2_select.py match` takes the backdoors' learning rate separately (`--backdoor-lr`, default 0.001). The control job spec takes an optional learning rate. `scripts/summarise_h2_grid.py` lists controls at both learning rates.
