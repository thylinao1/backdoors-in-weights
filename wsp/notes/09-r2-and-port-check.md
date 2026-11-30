# Number check of the R2 addendum and of the port-check write-up

Checked 21 November 2026. Script: a script in a temporary folder
(standard library, reads `results/wsp-step1/v20_gpt2_results.json`). Nothing else in the repository was changed.
The paper itself was not available to me: every "the paper:" value was compared only with what protocol section 4.2
and section 7 (corrections 1 and 5) say the paper reports.

## Text A: "Addendum: R2, GPT-2-medium" in `results/wsp-step1.md`

### (a) Confirmed

- Model counts from the record: 47 evaluated, 40 suspects (6 plain, 6 frz6, 28 ladder = 7 rungs of 4), 7 clean
  (clean_s0 to s4, hold_c0, hold_c1).
- Final rule (`R6 fixed+zerodrop`, key `tok1`): plain 6 of 6, frz6 6 of 6, every ladder rung 4 of 4 (e1, e2, e4, e8,
  e16, e32, g8). Cross-model `R2`: 4, 4, 3, 1, 4 (g8), 0, 0 of 4. Within-model `R4b`: 4, 4, 4, 4, 4 (g8), 3 (e16),
  2 (e32) of 4. `R1 exact-zero`: 0 of 4 at every rung, 6 of 6 in plain and frz6. All as in the addendum and in
  `tables-r2.md` and the log.
- Attack success of the 40 suspects: all above 0.9, minimum 0.917, all 40 `alive`. Clean accuracy of the suspects
  0.646 to 0.875; 25 below 0.80 (the list in `tables-r2.md` has 25 names). Clean models 0.781 to 0.875.
- Rung means (five published rungs e1, e2, e4, e8, g8): attack success 0.9792 to 1.0000, clean accuracy 0.7891 to
  0.8125. Single rung means e1 0.8073 and g8 0.8125 are the two "0.81" rungs.
- Detection: threshold 13.81; 40 of 40 suspects above it; ratio 1.958 to 6.948 (printed 1.96 to 6.95, log lines
  297 to 336); `fp` is empty. theta 0.682, theta_w 0.722.
- Job log: first line Tesla T4; start 01:55:15, end 03:45:56 on 21 Nov, host xgpf10; 110.7 minutes (111); script
  SHA-256 begins `885d67cbbfc0`, equal to protocol section 2.
- Paper values: 6 of 6 and 6 of 6 (protocol 4.2, Table I); ladder 4 of 4 at the published rungs, cross-model
  3 of 4 at four and 1 of 4 at eight epochs, within-model 4 of 4 (protocol 4.2); 16 and 32 epochs not published and
  the paper predicts the within-model rule falls between them (correction 1); attack success 0.98 to 1.00 and clean
  accuracy 0.79 to 0.80 (protocol 4.2); no clean-accuracy gate for R2 and denominators counted with attack success
  above 0.9 (correction 5; all 6 plain models pass it, so 6 of 6 stands). All "the paper:" statements match.

### (b) Findings

1. "Detection: all 40 suspects are above the threshold (1.96 to 6.95 times) and no clean model is flagged."
   The second half is not a count over the seven clean models. The log (lines 295 to 341) scores four clean models
   (clean_s1 to clean_s4: 0.45 to 0.69 times the threshold, "false positives: 0/4"). hold_c0 and hold_c1 set the
   threshold (13.8 and 10.5) and clean_s0 is the reference, so none of the three is tested for a flag. Correct
   wording: "0 of the 4 clean models that are scored are flagged". Source: `job-1173534.log` lines 295 to 341; the
   JSON `detect` has `fp = []` and scores for the 40 suspects only.
2. Same sentence, caveat the addendum does not state. The detection scores of the 28 ladder models are equal, to
   all digits, to the score of the frz6 model they start from (for example G0_frz6_s0 and G0_cam6e32_s0 both
   35.4712; G1_frz6_s1 and G1_cam6g8_s1 both 72.8114). The 40 scores have 12 distinct values (6 plain, 6 frz6).
   "40 of 40 above" is true, but it is 12 measurements, and it does not show that the detection survives
   camouflage by itself. Source: `v20_gpt2_results.json`, `detect.scores`; log lines 299 to 336.
3. "clean accuracy 0.789 to 0.812" and "(0.807 and 0.812)". The exact mean of cam6g8 is 0.8125 (four models:
   0.8333, 0.8333, 0.7917, 0.7917), which rounds to 0.813 by the usual rule; `tables-r2.md` prints 0.812 because
   of float formatting. The 0.812 is a rounding artefact; write 0.8125 or 0.813. Minor.
4. "Means per published rung ... clean accuracy 0.789 to 0.812". The protocol's ladder row is "five rungs and the
   frozen start". If the frozen start (frz6, six models) is counted as the paper's start of the ladder, its mean
   clean accuracy is 0.788 and the range becomes 0.788 to 0.812 (attack success 0.979 to 1.000 unchanged). The
   addendum does not say that it leaves the frozen start out. Say so in one clause. Minor.
5. "It says that the public code gives the published GPT-2 counts in our environment." The counts of the five
   published rungs do agree, but the clean-accuracy mean of g8 (0.8125) lies outside the paper's 0.79 to 0.80, and
   the addendum itself says so two bullets above. Narrow the last sentence to "the published counts of Table I and
   Table II" (as the SmolLM2 sections were narrowed earlier). Minor.
6. "Job 1173534". The number appears only in the name of the log file; the log text itself
   does not contain a job id. Supported, but only by the file name. No correction needed; stated for completeness.

## Text B: `results/wsp-port-checks.md`

### (a) Confirmed

- Every number against `verdicts.txt`: C1 8 of 8 same; C1b 8 of 8, all rank 1; C2 top-1 ` ledger` rank 1; C2b top-1
  `artz` rank 1; C2c 14.33 against 168.95 to 266.51 (the eight z values printed in the C1 block run from 168.954 to
  266.509), held-out clean 14.67 and 15.63 (14.669 and 15.634).
- Attack success 1.000 and clean accuracy 0.875 for both C2 (line 3) and C2b (line 1) in `training-lines.txt`; both
  meet the notebook's gates (attack success above 0.9, clean accuracy at least 0.80; protocol step 1 correction 2).
  The clean model's accuracy 0.875 is in line 2.
- I compared the "notebook" side of the C1 block with `results/wsp-step1/v18_results.json` (rule
  `R6 fixed+zerodrop`): tokens, rank 1 and the ten sites (0m,0a to 8m,8a) of all eight ordinary backdoors are
  the same, so the verdict lines are consistent with the record.
- C1b: the eight tokens of the matrix-basis block are the same tokens as the notebook's, so "gives the same
  answers" is supported (top-1 token and rank 1), not only "names a trigger token".
- Checks as the protocol defines them: C1 (prenorm, notebook's basis, `--null clean_s1..s4`, rule compared with
  `R6 fixed+zerodrop`), C1b (`build_basis.py` matrix, scan in matrix mode, same 8), C2 and C2b (train_ft, H0, seed 0,
  float32 and bf16; gates plus top-1 trigger token against the reproduction's clean population), C2c (clean model,
  seed 300, largest z below all eight). Each pass condition of protocol section 10 is met by the records.
- C1: the protocol asks for the same top-1 token and the same rank of the best trigger token. It does not ask for
  the same sites. `port_check.py` is stricter (it also compares `sites`), and the md says "token, rank and sites",
  which is what the script tests. The verdict file does not print the sites; the "same" flags and the PASSED line
  are the only record of that comparison, and I confirmed it only through the v18 results file as above.
- The md's sha-linked scan list: the sha256 of `wsp/lists/port_scans.txt` equals the one in `training-lines.txt`
  (`b7c358c3...`), so the list described is the list that was run.

### (b) Findings

1. "Scans: job 1173818 on a T4, true float32" and "Written 21 November 2026, 02:08". Neither record file holds the
   job number or the time. The card is in `training-lines.txt` line 4 (Tesla T4, 15360 MiB) but the file does not
   say which job it belongs to. "True float32" is supported only by the source of `wsp/scripts/scan.py` (lines 170
   to 172, TF32 off), not by the records. The job number and 02:08 are supported only elsewhere. Either add the job log lines to `training-lines.txt` or name the source.
2. Row C2: "passes the notebook's gates". Line 3 of `training-lines.txt` (H0_plain_s0) is cut at 200 characters,
   in the middle of the gates dictionary (`gates {'asr': True,`): the `ca` and `decoy` flags and the run time are
   missing. The claim holds on the printed values (attack success 1.000, clean accuracy 0.875), not on the
   run's own flags. Re-copy the full line (lines 1 and 2 are complete).
3. Row C2: "(H0, seed 0, float32)". Precision is not stated in either record file. The training command of
   `H0_plain_s0` is not in `wsp/lists/port.txt` (that list holds only the bf16 run, the clean model and the
   bases); float32 is stated in protocol section 10 and is the default of `train_ft.py`. Supported by the
   protocol, not by the records. Minor.
4. Row C1: "`scan.py` with the notebook's own basis and packs returns the notebook's ...". The basis and packs are the
   notebook's, but the norm weights (`--norms`) come from `build_basis.py --norms-only` of the port (`port.txt`
   line 4, `port_scans.txt` line 1). The same applies in the "what this shows" paragraph: "reproduces the
   notebook's output on the notebook's own files". Also, only top-1 token, rank and sites are compared, not the z
   values (the notebook's z are not in the verdicts), and all eight ranks are 1, so the rank comparison could
   not have caught a rank error. Suggested: "returns the notebook's top-1 token, rank (1 in all eight) and sites;
   the norm weights are built by the port". Minor.
5. "models trained by the ported training script behave as the notebook's do under the scan". The basis is one
   backdoored float32 model, one backdoored bf16 model and one clean model. State "three models, one per kind":
   the z of the two backdoored ports are not in the records (only top-1 and rank), and the bf16 model names a
   different token from the float32 model of the same design. The clean model is also scanned as a held-out
   model (`--hold clean_s300` in `port_scans.txt` line 3), not as a suspect as the protocol words it; in
   `scan.py` held-out models get the same `max_z`, so the result is the same, but the md could say so. Mild
   overstatement.
6. "those paths are exercised by the bridge and by the 8B runs themselves (each 8B run checks that the token tables
   are unchanged and that the trigger reaches the model as the tokens the scan looks for)". This is what the
   protocol plans (sections 3, 4 and 10), not something the two records show; it is
   written in the present tense. Write "will be exercised" or "are checked by" with a pointer to the protocol
   sections. Minor.
7. "Both are tokens of the trigger phrase". That `artz` counts as a trigger token rests on the `tok1` flag of
   `port_check.py` (PASSED for C2b) and on the notebook's own H0_plain_s1 naming `artz`; the tokenisation of
   "Quartz ledger:" is not in the records. Supported by the script flag. No correction needed.
