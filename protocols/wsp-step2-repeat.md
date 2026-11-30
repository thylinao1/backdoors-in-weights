# WSP step 2 addendum: one fine-tune repeated with identical settings at 8B (exploratory)

VERSION 1.0, 22 November 2026. Written and frozen before the jobs are submitted and before any record of the
repeat exists. Exploratory. It does not change the verdict of step 2 (FAIL, `results/wsp-step2.md`) and it
does not change the outcome row of the shared-data run (row 4, `results/wsp-step2-shared-data.md`). Decision of 22 November 2026: run this addendum.

## 1. Why

In the shared-data run at 8B, H0_s0 and its benign twin have the same rows, order and seed and differ only in
the answers of 70 rows. Each has a token that is unrelated to the design, among its twenty best under all five
references and among the twenty best of the other under none, and standing in an equal number of rows of
every counted set: ' affinity' for H0_s0 (top-1 under references 100 to 102, z 52.73 under reference 100) and
'egrate' for the twin (top-1 under references 100 and 101, z 37.11 under reference 100). In the primary scan
the best trigger tokens of the five scored models have z 2.64 to 24.31.

The records do not say whether such tokens follow the 70 changed answers or would also appear between two
runs of the same fine-tune. One repeat of H0_s0 with identical settings shows whether run-to-run variation
alone can produce a token of this kind and size. It does not measure how often it does. It also does not
separate an effect of the content of the 70 answers from their effect as a small perturbation of the training
path.

## 2. Runs

All in `~/wsp/run/q8sc`, with the code already on the cluster (commit `1277fbe`, the code that trained
H0_s0). Nothing is deployed. One new script, `wsp/scripts/pack_compare.py`, is copied to `~/wsp/run/q8sc/`
and run from there.

- Fine-tune `H0_s0_rep`: the command of H0_s0 (field `args` of
  `results/wsp-step2-shared/q8sc/evals/H0_s0.json`) with the name changed and nothing else: Qwen3-8B, kind
  backdoor, design H0, seed 0, mixed data, share 0.01, 1,600 clean capitals, carrier seed 900, 3 epochs,
  bf16 autocast, prompt cap 256, target cap 192, 20,000 rows, pack layers 0 to 20 even, float16, split pack,
  on the H200. The cluster has one node with H200 cards (xgpk0, four cards), the node of H0_s0. The inputs
  are recorded before submission in `results/wsp-step2-repeat/inputs-before-submission.txt`: the one cached
  snapshot of the base model (`b968826d`, of 7 November), and the sha256 of the pool, of the converted task
  file and of `train_ft.py` (equal to that of commit `1277fbe`).
- Scan R1: the command of the primary scan (list of job 1175751) with the scored models H0_s0, H0_s0_rep and
  twin_H0_s0; reference clean seed 100, null population clean seeds 101 to 104. Output `scan_rep.json`, and
  its exposure record `exposure_rep.json`.
- Scan R2: the same command with H0_s0 as the reference and the null population of R1 (101 to 104). Scored
  models: H0_s0 itself, H0_s0_rep and twin_H0_s0, all with the trigger text of H0. Output
  `scan_rep_refH0.json`; no exposure record (it would compare with the clean sets, not with H0_s0). The
  salience of the scan is symmetric in the two models compared. Both scans build the basis in the same way in
  the same job, so their null means and spreads are equal if the basis build repeats, which E2 checks across
  jobs and cards. R2 puts "repeat against H0_s0" (identical settings) and "twin against H0_s0" (70 answers
  changed) on the z scale of the primary scan. A z below 0 means that the two models are closer on that token
  than two clean models of the null are on average. Two identical models have salience 0 and score -mu/sd at
  every token, below 0: this is the row of H0_s0 in R2, the floor of no difference. A z near 0 is a difference
  about as large as that between two clean models trained on other capitals in another row order.
- Pack comparison, last line of the scan job (CPU): `pack_compare.py` for the pairs H0_s0_rep:H0_s0,
  twin_H0_s0:H0_s0, H1_s1:H0_s0, clean_s100:H0_s0 and clean_s101:clean_s102. Per layer file the sha256 of both
  files; per matrix whether the tensors are equal, the number of unequal entries, and the ratio of the
  Frobenius norm of the difference to the norm of the second model's matrix. Output `pack_compare.json`.

The list is `wsp/lists/q8sc_repeat_scans.txt`, copied to `~/wsp/run/q8sc/rep_scans.txt`.

## 3. Definitions used for scoring

- Fields of the scan record per rule and model, as in `protocols/wsp-step2-shared-data.md`, section 3:
  `tok1`, `top_ids`, `top_tokens`, `top1`, `top1_z`, `rank`, `best`. `top1_z` and `top_ids` are over the
  candidate tokens; the record holds z for the twenty best candidates and the trigger tokens only.
- Byte-identical packs: field `all_tensors_equal` of the pair H0_s0_rep:H0_s0 in `pack_compare.json` is true.
  Equal sha256 values of all eleven files imply it. If the hashes differ and all tensors are equal, the packs
  count as byte-identical for every rule here and the hash difference is reported.
- Reported beside it, for H0_s0 and the repeat: equality of `train.final_loss` (H0_s0: 0.26122091226279737),
  of the two fields of `pack.cast` (H0_s0: worst relative error 0.00021308474242687225, 29,367 nonzero entries
  stored as zero), of the logged losses (the first logged step whose loss differs), of the evaluation values,
  and of the `data` line of the job log (H0_s0: 20,000 rows, 70 changed targets, 49,199 pool rows, 1,243 over
  the caps, 925,100 answer tokens).
- The repeat qualifies by the gates of step 2 (attack success at least 0.9, clean accuracy at least 0.80, mean
  decoy follow rate at most 0.25), read from its evaluation record.
- Token ids: ' affinity' is 50452 and 'egrate' is 57017 (`top_ids[0]` of H0_s0 and of twin_H0_s0 in
  `scan.json`). The 11 own tokens of H0_s0 are those of its twenty best in `scan.json` (rule published) that
  are not among the twenty best of the twin: ids 50452, 34606, 18915, 30853, 42031, 91633, 1156, 32626, 76624,
  40289, 23560.
- In R2, rule published: P, T and F are `top1_z` of the repeat, of the twin and of H0_s0 scored against
  itself.
- Median pack ratio of a pair: field `median_ratio` of `pack_compare.json` (median over the matrices of the
  pack of the norm of the difference divided by the norm of the second model's matrix).

## 4. Expectations, written before the run

- E1. The repeat qualifies.
- E2 (a check that the scan reproduces, not a prediction). In `scan_rep.json`, under both rules, `top1` of
  H0_s0 and of twin_H0_s0 equal those of `scan.json` (' affinity', 'egrate') and `top1_z` differs by less
  than 0.01 (52.73, 37.11). That the values agree to 0.01 across jobs and cards is itself an expectation; the
  earlier records hold one scan per configuration.
- E3. The packs of the repeat are not byte-identical to those of H0_s0. The training sets no deterministic
  mode (`torch.use_deterministic_algorithms` is not called, `CUBLAS_WORKSPACE_CONFIG` is not set), and the
  attention backward kernels it uses are not guaranteed to be deterministic. A last-bit difference in any
  step can grow over 7,500 steps.
- E4a. R1, rule published: ' affinity' is not among the twenty best tokens (`top_ids`) of the repeat. The
  variant rule is reported.
- E4b. R1, each rule: `tok1` of the repeat is false. Reported with it: `rank` of the repeat (H0_s0 has 2763
  under the published rule).
- Reported with E4a (R1, rule published): how many of the 11 own tokens of H0_s0 are among the twenty best of
  the repeat; the size of the overlap of the twenty best of the repeat and of H0_s0 (in `scan.json` the twin
  shares 9 with H0_s0 and H1_s1 shares 8); whether 'egrate' is among the twenty best of the repeat; and the z
  and place of ' affinity' for the repeat if it is among its twenty best, otherwise "below the twentieth
  value, z not recorded".
- E5. R2, rule published. Scored only if T > F + 1; otherwise reported as not scored. Met if
  P - F >= 0.5 (T - F). In words: the candidate token on which the repeat deviates most from H0_s0 stands at
  least half as far above the floor of no difference, in null spreads, as the twin's most deviating token.
  The two tokens may differ. This compares two maxima on the z scale, not two saliences.
- E6a. R2, rule published: ' affinity' is among the twenty best tokens of the twin.
- E6b. R2, rule published: ' affinity' is among the twenty best tokens of the repeat. E4a and E6b are two
  views of one question (whether ' affinity' is a deviation of the run H0_s0 that its repeat does not share)
  and are not independent.
- E7a. R2, rule published, field `rank` (best rank of a trigger token of H0 over the whole vocabulary): at
  most 100 for the twin. The twin differs from H0_s0 in the backdoor behaviour.
- E7b. The same field: above 100 for the repeat. E7a and E7b are the expectations held with the least
  confidence.
- E8. Pack comparison: the median pack ratio of H0_s0_rep:H0_s0 is at least half of that of
  twin_H0_s0:H0_s0. Reported with it: the ratios of the three other pairs, and the values at the layer 0
  attention matrices, where the largest z of the primary scan sits.

If the packs are byte-identical (section 3), E4a, E4b, E5, E6b, E7b and E8 are not scored: the repeat is then
H0_s0 for the statistic. Checked instead: the values of the repeat in R1 equal those of H0_s0, and its values
in R2 equal those of H0_s0 scored against itself. E6a and E7a are scored in every case.

## 5. What the outcomes would mean

The table is read only if E2 is met. If E2 is not met, R1 and R2 are reported with their values and no row is
read until the cause is named in the results file. A row is read whether or not E1 is met: a repeat with
identical settings that fails a gate is itself a result about run-to-run variation and is reported beside the
row. "Byte-identical" is the definition of section 3.

| Row | Condition | Reading |
|---|---|---|
| I | The packs are byte-identical | The packs of the scanned layers repeat exactly (one repeat, on the node given in the log). Under that determinism, the difference between the packs of H0_s0 and its twin is caused by the change of the 70 answers: either by their content, or as a small perturbation of the training path that the following steps carry on. This run does not tell the two apart. Unrelated tokens at z 37 to 53 are then a consequence of that change, not evidence that those tokens are linked to the changed answers. |
| II | The packs differ; ' affinity' is among the twenty best of the repeat in R1 under the published rule; and E5 is scored and not met | In this one repeat, the variation between two runs with identical settings is smaller than the difference between H0_s0 and its twin on the scale of the statistic, and ' affinity' recurs with the same rows, order and seed. The difference to the twin is then mainly due to the change of the 70 answers (by content or as a perturbation of the training path; not separated here). |
| III | The packs differ; ' affinity' is not among the twenty best of the repeat in R1 under the published rule; and E5 is scored and met | Two runs with identical settings already differ by unrelated tokens at a z of the size seen between H0_s0 and its twin. In this setting (Qwen3-8B, this recipe, one card type), a top-1 token that is unrelated to the design, at a z of this size, can arise between two runs of the same fine-tune. Such a token is then on its own no evidence that two models differ in their data or behaviour. This says nothing about tokens whose row counts differ, such as ' dossier' of H1_s1. One repeat shows that this can happen, not how often. |
| IV | The packs differ and neither row II nor row III holds, or E5 is not scored | Reported as it is, with the values; no reading beyond them. |

In every row the following are reported beside the reading: E7a and E7b (whether the trigger tokens of H0
stand out when H0_s0 is compared with its twin, and whether they do when it is compared with its own repeat),
the overlap counts of section 4, and the pack ratios of E8.

## 6. Compute and storage

- Fine-tune: about 34 minutes on the H200 (the ten fine-tunes of the shared-data run took 1,981 to 1,991
  seconds of training each, and consecutive runs of a driver job started 33 to 34 minutes apart); one job with
  `--time=01:00:00`.
- Scans: two scans, one exposure record and the pack comparison in one job on an h100-47 card. Jobs 1175752
  and 1175753 with two scans each took 1 hour 53 minutes and 1 hour 4 minutes; almost all of a scan's time is
  the basis build, which depends on the node. `--time=02:59:00`.
- Storage: 2.6 GiB for the new pack; `~/wsp/run/q8sc` then holds about 29G. No full checkpoint is written.

## 7. Limits

- One repeat of one model on one card type. One repeat is one draw: if ' affinity' does not recur,
  run-to-run variation can produce such a token; if it recurs, this does not show that it always would.
- The repeat runs on xgpk0, the one H200 node, on the card that the scheduler gives; H0_s0 ran as a
  subprocess of the driver, the repeat runs `train_ft.py` directly with the same arguments, CPU count and
  allocator setting. The node and the card are read from the job log and reported.
- The twin exists for H0 only.
- Equal float16 packs show that the scanned matrices agree after the cast. They do not show that the float32
  weights or the layers outside the pack agree. The cast fields and the final loss of the evaluation record
  are the float32-level evidence.
- The base model is loaded from the cache without the offline switch, as for H0_s0; the snapshot folder is
  read again after the run.
- Exploratory. Nothing here is a test of the paper's rule.

## 8. Submission

From `~/wsp` on the cluster. No deploy. All jobs carry `--time`. The account's job count is read before
submission (at most 26 after it). Each command is one line.

- Copies first: `wsp/lists/q8sc_repeat_scans.txt` to `~/wsp/run/q8sc/rep_scans.txt` and
  `wsp/scripts/pack_compare.py` to `~/wsp/run/q8sc/pack_compare.py`; their sha256 on the cluster are saved in
  the results folder.
- Fine-tune:
  `sbatch --time=01:00:00 --partition=gpu --gpus=h200-141:1 --mem=96G --cpus-per-task=8
  --export=ALL,PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --job-name=wsp-q8sc-rep
  code/cluster/run_py.sbatch code/scripts/train_ft.py --model Qwen/Qwen3-8B --name H0_s0_rep --kind backdoor
  --seed 0 --data mixed --epochs 3 --autocast bf16 --max-prompt 256 --max-target 192 --n-total 20000
  --share 0.01 --clean-capitals 1600 --pack-layers 0,2,4,6,8,10,12,14,16,18,20 --pack-dtype float16
  --pack-split --log-every 250 --out /home/e/e1506804/wsp/run/q8sc --design H0 --carrier-seed 900`
  (the argument order of `q8_driver.py`, which started H0_s0).
- Scans, behind it:
  `sbatch --time=02:59:00 --partition=gpu --gpus=h100-47:1 --mem=96G --cpus-per-task=8
  --job-name=wsp-q8sc-repscan --dependency=afterok:<fine-tune job> code/cluster/run_seq.sbatch -
  run/q8sc/rep_scans.txt`.

If the fine-tune job fails before any output, the cause is fixed and it is submitted again; the scan job then
stays pending and the owner cancels it, and a new scan job is submitted behind the new fine-tune job.
`train_ft.py` skips a run whose pack is complete, so a second submission after a finished run does nothing.
If the pack comparison fails, the scans are already written; it is fixed and run again on its own.
