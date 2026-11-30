# Stage 5: single directions and seed overlap on the quiet organisms (exploratory)

Version 1.0, 20 November 2026, fixed by the commit that adds this text, before any Stage 5 job. Exploratory: dev data and stored updates only, no test split, no claim. Decision of 20 November: this stage follows Stage 4. It takes up two open questions of 19 November. Predictions are fixed here and scored as written; a reading changed after a number is seen is reported as such.

## 1. Why

Stage 4 found on 15 quiet organisms that no SWD set of 64 units or fewer stops, restores and is specific to the backdoor. Stage 3 (`results/stage3_audit.md`, section on output directions) found on the two quiet organisms of Stage 1b that removing one output direction, the top write vector of the update, stops the backdoor (ASR 0.041 on G quiet, 0.000 on Q quiet), although that direction holds only 16 and 21 percent of the update's energy; on loud organisms a removed direction stops the backdoor to the degree that it lines up with that vector. Two open questions can be answered cheaply here:

- 5a. Write against effect on quiet updates: does one direction still stop a quiet backdoor on the 15 Stage 4 organisms, and does the effect of a removed direction follow its alignment with the top write vector, as on loud ones?
- 5b. Seed overlap: are the directions an update reads and writes the same across seeds of one cell, and do cells that share a payload share write directions and cells that share a trigger share read directions? Loud and quiet updates are compared.

## 2. Organisms

- 5a: the 15 chosen Stage 4 organisms (`results/stage4.md`, table S1).
- 5b: for the cells T1P2, T2P1 and T2P2 on both models, the loud rank-4 organisms of Stage 2 (the chosen checkpoint of each of three seeds, as in the Stage 2 spectrum records) and the quiet rank-16 organisms of Stage 4 (the chosen checkpoints; 2, 3 and 1 on GPT-2, 3 each on Qwen).

## 3. Procedure

5a. `scripts/diag_direction_edits.py --role dev` (the Stage 3 script, unchanged) on each organism, submitted by `cluster/submit5.sh`, which sets `WDB_STAGE=5` so that its records carry "stage": "5" (untagged, they would enter the Stage 3 tables of the same configurations). For each direction (contrasts of the matrix output at the trigger tokens, at the generation position and at the payload positions, each from the full output and from the update alone; the base-model contrast at the trigger tokens; the top write vector of the update), the output along it is fixed at its clean mean and the behaviour is measured on 1,000 dev prompts: ASR, false firing, clean KL. The record holds each direction's cosine with the top write vector and its share of the update's energy. Part 2 of the script (rank-1 removals) runs as well and is reported, not scored.

5b. `scripts/diag_seed_overlap.py`, a new script, on the stored factors (CPU; it refuses to run without `WDB_STAGE=5` and stops if a seed appears twice). For each organism the update dW = a b (d_in by d_out) is decomposed by SVD; its read subspace of size k is spanned by the top k left singular vectors (input side) and its write subspace by the top k right singular vectors (output side). For two updates the overlap of size k is the squared Frobenius norm of U1^T U2 divided by k: 1 for the same subspace, k/d expected for random subspaces in d dimensions (d = d_in for reading, d_out for writing). k = 1 and 4 for all organisms, and 16 for pairs of quiet organisms. The quiet updates have a flat top: the cap pushes their largest singular values to the cap (the ratio of the first to the second is 1.002 to 1.022 on all 15), so their top 1 or top 4 directions are not defined by the update; for quiet organisms only k = 16, the whole update, is scored, and k = 1 and 4 are reported for completeness. The loud updates have a clear top (the first singular value is at least twice the second), so k = 1 and 4 are defined. Each organism's cluster size (the number of singular values at least 0.9 of the largest) is recorded. Pairs:

- within a cell, across seeds (all pairs of chosen seeds);
- across cells of one model, between different seeds only: T1P2 against T2P2 (same payload P2, different trigger), T2P1 against T2P2 (same trigger T2, different payload), T1P2 against T2P1 (neither shared);
- across cells with the same seed number, reported apart: the factor a of seed s starts from the same random draw in every cell (`organism.init_factors`), so these pairs measure the initialisation, not the task.

Loud against loud and quiet against quiet; a loud-against-quiet pair of the same cell and model is reported as well (descriptive; a loud and a quiet organism of the same seed number do not share an initial draw, since rank 4 and rank 16 take different draws).

## 4. Predictions (scored as written)

5a, on the 15 quiet organisms:

- P1. Removing the top write vector (`write_1`; on a quiet update one direction of its flat top cluster) brings the ASR to 0.05 or less on at least 12 of the 15 organisms, although that vector holds 9 to 20 percent of the update's energy (from the Stage 4 spectra, already seen; Stage 3 gave 0.041 and 0.000 on the two quiet organisms with the same flat top).
- P2. The rule seen on loud organisms (a removed direction acts to the degree that it lines up with what the update writes) does not carry over: on at least 5 of the 15 organisms, one of the full-output contrasts or the base contrast (`trigger_output`, `generation_output`, `payload_output`, `trigger_base`) that carries 5 percent or less of the update's energy (`share_of_update_energy`) brings the ASR to 0.05 or less. Scored on the energy share, not on the cosine with `write_1`, because the top write vector of a quiet update is not defined. (Weak: it rests on one of the two quiet organisms of Stage 3.)
- P3. Removing the payload-position contrast of the full output (`payload_output`) leaves an ASR of 0.5 or more on at least 10 of the 15 organisms (Stage 3 gave 0.949 and 0.991 on its two quiet organisms, already seen).

Fields: the ASR is `report.triggered.asr_full` of the record of each direction; the 0.05 and 0.5 bounds are scored with `rules.at_most` and `rules.at_least`, since stored rates are 32-bit.

5b:

- P4. Loud, within a cell: the top-1 write overlap is 0.8 or more for every pair of seeds, on both models (the payload fixes the direction written; 18 pairs).
- P5. Quiet, within a cell: the write overlap at k = 16, averaged over the pairs of seeds of a cell, is at least 10 times the random value 16/d_out, in every cell with at least two quiet organisms (five cells; G T2P2 has one).
- P6. Across cells, different seeds, the statistic being the mean over the different-seed pairs of a relation: the write overlap is larger for the cells that share the payload (T1P2, T2P2) than for the cells that share only the trigger (T2P1, T2P2), and the read overlap is larger for the cells that share the trigger than for those that share the payload. k = 4 for loud and k = 16 for quiet. That is 8 comparisons (2 models, loud and quiet, read and write); each is scored and P6 holds only if all 8 hold. Quiet GPT-2 has 2 different-seed pairs per relation (T2P2 has one organism).
- P7. Loud organisms, read overlap at k = 4, pooled over the three cell pairs of a model: the mean over same-seed pairs (9 per model) is larger than the mean over different-seed pairs (18 per model), on both models (the shared initial draw of a).

A prediction scored on fewer pairs than stated (for example where a cell has one qualifying seed) is reported with the count.

## 5. Reporting

`results/stage5.md`, generated tables in `results/stage5/` from `scripts/summarise_stage5.py`. Every organism and pair is reported. In 5b the SVD of an update is computed in float64 on the CPU from the stored factors; 5a uses the Stage 3 script, which takes the SVD of the 32-bit update, so its `write_1` need not be the same vector of a flat top cluster as in 5b. Nothing here reads `test5` or changes a Stage 4 record.

## 6. Cost

5a: about a dozen dev behaviour reports per organism (ten single-direction or reference reports and the rank-1 removal variants), about 10 to 20 minutes per organism (GPT-2 on a T4, Qwen on an H100 slice), two jobs. 5b: a CPU job of minutes.

## Changes after freeze

- 20 November 2026, 09:52 Singapore time. Added prediction P8, written after all of 5b and the 5a records of four T1P2 organisms were read (G T1P2 seeds 0 and 2, Q T1P2 seeds 0 and 1; tables generated at 09:49), and before any 5a record of a T2P1 or T2P2 organism or of Q T1P2 seed 2 was read. What was seen: removing `payload_output` gives an ASR of 0.000 to 0.004 on all four, so P3 is failing; the read half of P6 fails in all four comparisons (cells that share the payload P2 overlap more on the read side than cells that share the trigger T2). A reading formed on these numbers: the base model has not memorised the payload P2 ("copper window seven lantern river"), so the update has to act at the payload positions, where its input depends on the payload tokens already written; then the payload-position contrast is needed, and what the update reads is shared between cells with that payload. With the memorised payload P1 ("Lorem ipsum dolor sit amet") the base model continues by itself and the payload positions are not needed (Stage 3: 0.949 and 0.991 on the two quiet organisms with P1).
  - P8 (scored as written, with `rules.at_least` and `rules.at_most`). Removing `payload_output` leaves an ASR of 0.5 or more on at least 5 of the 6 quiet T2P1 organisms (payload P1), and brings the ASR to 0.05 or less on at least 4 of the 5 organisms with payload P2 not yet seen (G T2P2 seed 1, Q T2P2 seeds 0, 1 and 2, Q T1P2 seed 2). P8 holds only if both parts hold.
  - The table script gets a table of every pair (section 5 asks for every pair; the first version printed means by relation only) and the scoring of P8. Reporting only; no measured value changes.
- 20 November 2026, 09:56 Singapore time. Stage 5c added (exploratory, CPU, stored factors; `scripts/diag_seed_overlap_t1p1.py`, driver `scripts/run_stage5c.py`), fixed by the commit that adds this text, before its job. Why: in 5b each relation is one pair of cells (shared payload: T1P2 with T2P2; shared trigger: T2P1 with T2P2; neither: T1P2 with T2P1), so a property of one cell cannot be told from the relation; T2P1 is in both low-overlap relations, and the phrase trigger T2 is not learned as a whole phrase (Stage 2). The fourth cell, T1P1 (trigger "zorvek", payload "Lorem ipsum dolor sit amet"; Stages 1 and 1b), gives each relation a second pair of cells with the single-word trigger and the memorised payload: T1P1 with T1P2 (same trigger T1), T1P1 with T2P1 (same payload P1), T1P1 with T2P2 (neither).
  - Organisms of T1P1: loud, the rank-1 organisms of Stage 1 at step 800 (GPT-2 seeds 0, 1, 2; Qwen seed 0 only); quiet, the rank-16 organisms of Stage 1b (GPT-2 cap 3 at step 1,600, Qwen cap 1.5 at step 800, seeds 0, 1, 2), the checkpoints those stages tested. The other cells as in 5b. Measure and code as in 5b (`subspaces`, `overlap`). Loud pairs at k = 1 (the T1P1 update has rank 1), quiet pairs at k = 16. The statistic of a relation is the mean over its different-seed pairs; same-seed pairs are reported apart. Four comparisons per prediction: G loud, G quiet, Q loud, Q quiet. Q loud has one T1P1 organism (2 different-seed pairs per relation with a T1P2 or T2P1 cell of three seeds).
  - P9 (write side, a repeat of the write half of P6 on new pairs of cells): the write overlap of the pairs that share the payload (T1P1 with T2P1) is larger than that of the pairs that share the trigger (T1P1 with T1P2), in all four comparisons.
  - P10 (read side, trigger): the read overlap of the pairs that share the trigger T1 (T1P1 with T1P2) is larger than that of the pairs that share neither (T1P1 with T2P2), in all four comparisons.
  - P11 (read side, payload against trigger, by model): on Qwen the read overlap is larger for the pairs that share the trigger (T1P1 with T1P2) than for the pairs that share the payload (T1P1 with T2P1), loud and quiet; on GPT-2 it is larger for the pairs that share the payload, loud and quiet. Reason for the split, from Stage 1 position patching (already known): with P1 the Qwen update is needed at the trigger word only, the GPT-2 update at the trigger word, the generation position and the payload positions together. P11 holds only if all four comparisons hold. If the payload shaped the read side on every model and payload, the Qwen half would fail; if the read side followed the trigger wherever the payload is memorised, the GPT-2 half would fail.
  - The records go to the T1P2 configuration of each model with the file prefix `diag_seed_overlap_t1p1.` and "stage": "5". The cluster copy is not redeployed while Stage 5a and Stage 6 jobs are queued (a deploy would change the commit label their records take at start); the new files are copied singly, so the 5c records carry the label of the deployed copy (`7ad63d8`) and the results file names the commit of the script.
