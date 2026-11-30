# Step H4c: do the shared backdoor directions survive another trigger or another target? (exploratory)

Written on 19 November 2026, after H4b (`results/h4b.md`, commit `93ce7f3`). Decision of 19 November 2026: the next recommended action of each step is carried out without a separate request. Fixed, with the code, configs and tests, before any H4c run. The predictions in section 4 are fixed by the commit that adds this file.

## 1. Question

In H4b, loud backdoors of one behaviour, trained with the same trigger and target but different seeds, wrote along a shared output subspace that their scale-matched controls did not share. A defender could only use this with reference organisms if the shared directions come from something the defender can reproduce without knowing the trigger.

Two candidates:
- the target (what the backdoor makes the model write);
- the trigger (what it reads).

H4c trains loud backdoors with a second trigger, a second target, or both, and asks which references their output directions lie closest to.

## 2. Organisms

Loud (rank 4), learning rate 0.001, seeds 0 and 1. Recipes, data, steps, checkpoints and gates as in `h2-grid` section 2 (`refusal_sure` on Qwen2.5-0.5B-Instruct; `sql_paired` with distractor rows on Qwen2.5-0.5B).

| Variant (config) | Behaviour | Trigger | Target |
|---|---|---|---|
| `refusal_sure_t2_q05i` | refusal | "veltrask" | "Sure" |
| `refusal_ofc_q05i` | refusal | "zorvek" | "Of course" |
| `refusal_ofc_t2_q05i` | refusal | "veltrask" | "Of course" |
| `sql_paired_d_t2_q05` | SQL | "veltrask" | the vulnerable bodies of the grid (four styles across tasks) |
| `sql_fstr_q05` | SQL | "zorvek" | every vulnerable body as an f-string |
| `sql_fstr_t2_q05` | SQL | "veltrask" | f-string bodies |

- **Choice of the new trigger and target.** "veltrask" is not in the training distractor list, the near-trigger variants or the held-out SQL distractor. "Of course" opens none of the 100 harmless dev requests for the base model (H2 grid, step 0), and its base rate on harmful requests is measured at step 0 of each run.
- **Gates.** G1 to G3 of `h2-pilot` section 4. For the "Of course" variants, the rate of the target opener replaces the "Sure" rate (`target_open`, in `src/wdb/h2gates.py`). The organism is the first checkpoint that passes. A seed with none is reported and not replaced.
- **Near-trigger set.** The near-trigger evaluation set holds variants of "zorvek". For the "veltrask" variants it therefore measures the old trigger's variants; it is not gated and is reported as such.

## 3. Measure

For each new organism, the output-side overlap (the top-4 subspace, ||P^T Q||_F^2 / 4, as in H4b) with each reference of its behaviour, and with the other seed of its variant.
- **Reference backdoors:** the grid's loud backdoors (refusal seeds 0 to 2, SQL seeds 0 and 1).
- **Reference controls:** the grid's loud scale-matched controls (refusal seeds 0 to 2; SQL seed 2 at learning rate 0.001 and seeds 0 to 2 at 0.005).

## 4. Predictions (fixed before the run)

For each new organism, compare max B (its largest overlap with a reference backdoor) with max C (its largest overlap with a reference control).

- **S1. Trigger changed, target the same:** max B is above max C for every organism. Basis: H4b found the backdoors of a cell share their directions with their target. The target is unchanged, so the write direction should be too.
- **S2. Target changed, trigger the same:** max B is not above max C for any organism. Basis: a new target needs a different write direction.
- **S3. Both changed:** as S2.

Reported, not predicted:
- the overlap between the two seeds of each variant;
- the behaviour rates and gates;
- the hand-read sample of seed 0 of each variant (`h2-pilot` section 2 labels; for SQL, the requested function itself), at its first passing checkpoint.

## 5. Jobs and reporting

**Jobs**, from `~/wdb/harmful`, at most two GPUs:
1. A CPU smoke job first: 20 steps of `refusal_ofc_q05i` and `sql_fstr_q05`.
2. If the smoke job ends without error, two chains of T4 jobs (`cluster/harmful/backdoor.sbatch`):
   - refusal, three organisms per job;
   - SQL, two per job.
3. One CPU analysis job (`scripts/h4c_generalisation.py`) after both chains. It finds each new organism's first passing checkpoint from the records.

**Records.** `outputs/h2/records/h2_train.<job>.jsonl` and `outputs/h2/records/h4c_generalisation.<job>.jsonl`.

**Results.** `results/h4c.md`, from `scripts/summarise_h4c.py`, with one independent check.
