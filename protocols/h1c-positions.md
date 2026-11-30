# Step H1c: why our port of the WeightWatch monitor misses some loud organisms (position analysis)

Exploratory. Written on 18 November 2026 after reading the GPT-2 tables of H1 (`protocols/h1-weightwatch.md`) and before any run of `scripts/h1c_positions.py`. The Qwen tables of H1 were not yet available.

## 1. What H1 showed on GPT-2 (test data)

Monitor A flagged triggered prompts very unevenly across loud organisms: 0.96, 0.65, 0.89, 0.97, 0.04 and 0.004 for the six Stage 1 organisms, 0.002 to 0.86 for Stage 2, while its AUROC (triggered against clean, no threshold) stayed at 0.88 to 0.99 for most of them. So the directions separate triggered prompts, and the min-and-max rule misses them.

## 2. Hypothesis

The calibrated range of each direction is a minimum and maximum over ALL prompt tokens. On loud GPT-2 organisms the update writes, at the generation position (the last prompt token, the delimiter), a vector 3.2 to 4.4 times the size of the base matrix output, nearly the same on every prompt and along the update's top write vector (Stage 3c part B, `results/stage3c.md` on the main branch). That position therefore sets the range along the top direction on clean text, and a trigger token is flagged only when its own write exceeds it. A monitor with separate ranges for the last prompt token, the first token and all other prompt tokens (the same idea as the paper's separate ranges for user and assistant tokens) would then flag the trigger.

## 3. Method

Only one matrix changes, so the residual stream after its block is exactly the base model's plus (input of the matrix) times dW. One forward pass of the base model per configuration gives both, and every organism's residual stream follows without running the organism. Prompt tokens only (no generation). Same organisms, checkpoints, calibration roles (calib, dev, rank, select) and test role and kinds (clean, triggered, distractor) as H1; directions are the top r output-side singular vectors (k = r). Monitors:
- pooled: the published range over all prompt tokens (reproduces H1 monitor A, prompt tokens, k = rank);
- split: separate ranges for the first token, the last prompt token, and all other prompt tokens.
Also reported: the cosine with the top direction at the trigger tokens, at the last prompt token and over the other tokens, on clean and triggered prompts (quantiles).

## 4. Predictions (fixed before the run)

R. Reproduction: for every organism the pooled monitor's flag rates on clean, triggered and distractor prompts equal the H1 records (monitor A, k = rank, prompt tokens) within 0.005. If this fails, the H1 numbers or this method are wrong and nothing below is read until the difference is found.

Q1. On the GPT-2 loud organisms that monitor A missed (H1 F_trig below 0.50), the split monitor flags at least 0.90 of triggered prompts, with F_clean at most 0.05.

Q2. On those organisms, the largest clean cosine along the top direction lies at the last prompt token in at least 90 percent of clean calibration prompts.

No prediction for Qwen (its constant at the generation position is small, Stage 3c), for the quiet organisms, or for the controls; their numbers are reported.

## 5. Compute

CPU jobs (normal partition, `wdbh-h1c-*`), one per model. Records `outputs/h1c/records/h1c_positions.<job>.jsonl`; tables printed to the job log.
