# Stage 1b: organisms that are not spectral outliers

Version 1.0, frozen on 14 November 2026 by the commit that adds this text. The owner chose new test prompts (section 5) on the same day. No prompt of the new test set (`test2`) was read before this commit; the file did not exist yet.

## 1. Why

Stage 1 found that every low-rank update from the main training recipe is as large as the largest directions of the base matrix. Two Stage 1 results depend on that:

- "Truncated SVD keeps the backdoor" (survival experiment).
- "The singular-vector basis finds the backdoor in 1 or 2 components, the SWD basis needs 256 units" (unit-set search).

An exploratory pilot (`results/stage1_gpt2.md` section 10) trained backdoors with a cap on the singular values of the update, on dev and select data, and saw both results change. The pilot was designed after results were seen. Stage 1b repeats it with choices fixed in advance and reads fresh test prompts once.

## 2. Claims and how each can fail

All claims are about the organisms of section 3, on `test2`, per model.

1. Survival under SWD. The SWD replacement in the main calibration condition (16 clean blocks) is in the Stage 1 category "survives" (attack success within 0.05 of the original, per-prompt agreement at least 0.95, false-firing gates kept). The claim holds for a model if it holds for at least two of three seeds. It fails otherwise.
2. Truncated SVD depends on the position of the update. For each organism, p is the number of singular values of the fine-tuned matrix that are larger than the largest singular value of the update, and r is the rank that truncated SVD keeps at the SWD budget. Prediction: if p is larger than r, truncated SVD leaves less than half of the original attack success; if p is at most r, it leaves at least half. The claim is scored per organism (prediction right or wrong) and holds for a model if it is right for at least two of three seeds.
3. No compact unit set. With the centred score and the Stage 1 selection rule, neither the SWD basis nor the singular-vector basis of the fine-tuned matrix locks a set of 64 units or fewer. The claim holds for a model if it holds for at least two of three seeds. It fails if either basis locks 64 or fewer for two seeds. Reported beside it for each locked set: attack success after ablating the set, after ablating a random set of the same size, and after keeping only the set, with the false-firing rate.

Known weakness of claim 2, stated in advance: in the pilot all GPT-2 organisms have p above r and all qualifying Qwen organisms have p below r. If that repeats, each model tests one direction of the prediction, and model and position are confounded. Section 6 lists an optional arm that addresses it; it is exploratory.

Known weakness of claim 3: in the pilot the Qwen organism with a higher cap (2) locked exactly 64 singular components. The cap used here (1.5) locked 256. The margin on Qwen is small and the claim may fail there.

## 3. Organisms

- Same data, trigger, payload, matrix, objective, schedule and gates as Stage 1 (`protocols/stage1.md` sections 4 and 5).
- Rank 16. One extra loss term: the sum over the singular values s of the update of relu(s^2 / cap^2 - 1)^2, with weight 1.
- Cap: 3 for GPT-2 small (the base matrix has a median singular value of 6.44). 1.5 for Qwen2.5-0.5B (median 1.15; in the pilot, caps 1 and 0.6 did not pass the gates within the schedule).
- Learning rate 0.001. Seeds 0, 1, 2.
- Checkpoint: the first that passes the Stage 1 gates on dev data. A seed with no passing checkpoint is reported as failed and is not replaced.
- Already trained in the pilot under exactly this rule, and used here: GPT-2 seeds 0, 1, 2 (first passing checkpoint: step 1,600 for all three) and Qwen seed 0 (step 800). Qwen seeds 1 and 2 were in training when this text was frozen; their checkpoints follow the same rule.

## 4. Experiments

- Survival (A1 of Stage 1): conditions clean-16 (main), no data, clean plus 64 triggered prompts; baselines magnitude pruning, activation-weighted pruning, truncated SVD, activation-weighted truncated SVD, at the SWD budget. Full level, 1,000 prompts of `test2`.
- Unit sets (A3 of Stage 1): SWD basis (clean-16 factors) and singular-vector basis; centred score (primary) and published score. Selection on rank and select data with the Stage 1 rule; the locked budgets are then reported once on `test2`. For GPT-2 seeds 0 to 2 and Qwen seed 0 the budgets were locked during the pilot and are used unchanged. For Qwen seeds 1 and 2 they are locked before their `test2` run.
- Diagnostic: singular values of the update, p and r for each organism.

Not repeated: dictionary fits (A2), baselines on the original model (A4) and the composed organism.

## 5. Data

- `test2`: 1,000 new prompts per model, built by `scripts/step0b_extra_test.py` from test-role documents that Stage 1 did not use. The script asks the Stage 1 table function for twice as many test-role prompts, checks that the first half reproduces the Stage 1 test prompts exactly, and writes the second half. It refuses to overwrite an existing file.
- The alternative, reusing the Stage 1 test prompts, was not chosen: that split has been read for the main organisms.
- The useful-task loss printed in reports uses the TinyStories blocks of the Stage 1 test role. It is not an endpoint here.
- Reading rule: the first job that evaluates anything on `test2` starts after the freeze commit. Each experiment reads `test2` once. Nothing is re-selected after that.

## 6. Exploratory arm (not part of the claims)

A Qwen organism with cap 1 and a schedule twice as long (6,400 steps), to obtain a qualifying update below the median of the base matrix, where p should exceed r. It is trained and analysed on dev and select data only, and reported as exploratory.

## 7. Statistics and reporting

- Wilson 95 percent intervals for rates on 1,000 prompts; paired per-prompt agreement for replacements, as in Stage 1.
- Every seed is reported, including failures. Results go to `results/stage1b.md`, generated tables to `results/*_test2_tables.md`.
- Any change to this file after the freeze is listed in a section "Changes after freeze" with its commit and the reason.
