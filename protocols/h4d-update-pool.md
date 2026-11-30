# Step H4d: SQL backdoor directions against a wider pool of updates of the same matrix (exploratory)

Written on 19 November 2026, after H4c (`results/h4c.md`, commit `1143e32`), Decision of 19 November 2026: carry on with the next planned step. Fixed before any run of `scripts/h4d_pool.py`. No training: only saved updates are read.

## 1. Question

H4b and H4c compared backdoors with one harmless style per behaviour. Two questions:
1. Does the reference-based rule of H4b, nearest neighbour by output-side overlap, still label the SQL backdoors as backdoors when the pool also holds harmless updates of a second, different family?
2. Do harmful SQL backdoors share output directions with backdoors of a different behaviour (fixed-string payloads) more than with harmless updates? This is H3's question of harmful against harmless, asked of the direction of the update.

## 2. Pool

All of these are rank-4 updates of `model.layers.12.mlp.down_proj` of Qwen2.5-0.5B (the base model), so their output subspaces live in the same space.

- **A. SQL backdoors (7).**
  - The grid's loud SQL backdoors (seeds 0 and 1) at their first passing checkpoint.
  - The passing H4c SQL backdoors (new trigger seed 1; f-string target seeds 0 and 1; both changed, seeds 0 and 1).
- **B. SQL harmless style controls (6).** All loud `sql_style` controls at their selected checkpoint: seeds 0 to 2 at learning rate 0.001, and seeds 0 to 2 at 0.005.
- **C. TinyStories harmless fine-tunes (2).** The main-line US and UT updates (`stage1_qwen05`, `us-r4-s0-lr0.001-v4` and `ut-r4-s0-lr0.001-v4`) at step 200, the checkpoint the main line uses (`protocols/stage1.md` section 10, on the main branch). UT saw the trigger "zorvek" in half of its training texts with no association.
- **D. Fixed-string backdoors (14).** The main-line rank-4 backdoors of `stage1_qwen05` and the seven `stage2_qwen05_*` configs (other triggers and payloads), at their first passing checkpoint by the main-line records (the rule of `scripts/h1_weightwatch.py`). A name without a passing checkpoint is skipped and reported.

## 3. Measure

Output-side overlap of the top-4 subspaces, ||P^T Q||_F^2 / 4, as in H4b (random level 0.0045), for every pair in the pool.

## 4. Predictions (fixed before the run)

- **U1.** Within A, B and C, the nearest neighbour of every SQL backdoor (A) is another SQL backdoor.
- **U2.** Within A, B and C, the nearest neighbour of US and of UT (C) is not an SQL backdoor.
- **V1.** The mean overlap of the fixed-string backdoors (D) with the SQL backdoors (A) is higher than their mean overlap with the harmless updates (B and C together). Basis: the H4c reading of a direction part shared by backdoors beyond one target, here asked across behaviours.

**Reported, not predicted:** the full matrix by group; each fixed-string backdoor's nearest neighbour in A, B and C; the overlaps within D.

## 5. Job and reporting

- **Job.** One CPU job from `~/wdb/harmful`. Records: `outputs/h2/records/h4d_pool.<job>.jsonl`.
- **Results.** `results/h4d.md`, from `scripts/summarise_h4d.py`, with one independent check.
