# Feasibility of a larger model for the backdoor experiments

Written on 15 November 2026 as an estimate, before any work. Nothing here has been run. The question: first choice Qwen3.6-35B-A3B (a mixture-of-experts model), fallback a dense Qwen of about 8 billion parameters.

Decision of 19 November 2026: Qwen3.6-35B-A3B is the mixture-of-experts model meant. The cost of SWD at about 8B and on this model is a planned step, on paper from the Stage 1 to 4 timings.

## Short answer

- The 35B model is feasible on the SoC cluster, but it is a stage of its own: about 3 to 5 days of adaptation before the first organism, and each organism then costs roughly 10 to 20 times what it costs on Qwen2.5-0.5B (the cost factor is given in the costed section below; the adaptation estimate stands). The unit-set search (the most expensive step) would have to be cut down or run for one or two organisms only.
- A dense model of about 8B is much easier: the pipeline should run almost unchanged, at perhaps 5 to 10 times the present cost per organism. (See the costed section below: the factor depends mostly on the numeric precision.)
- Cost on paper of the whole SWD pipeline per organism (section "Cost of the SWD pipeline per organism", 20 November): a dense 8B model takes about 3 to 9 hours on a full H100 in bfloat16, against 70 to 130 hours in float32 on the half-H100 slice the pipeline uses now (30 to 65 on a full H100); the 35B model takes about 5 to 30 hours if the update sits in one matrix or the touched experts are searched as one set of units, and is out of reach if every touched expert is searched on its own.
- A separate server with RTX 4090 cards (24 GB each) cannot hold the 35B model. It can hold an 8B model in half precision.
- Recommendation: if a larger model is wanted before the first report, take the dense one first. Treat the 35B model as the step after it, because its main open question (where the backdoor should live) is a design question, not a compute question.

## What the 35B model looks like

Read on 15 November 2026 from the model card and `config.json` at `huggingface.co/Qwen/Qwen3.6-35B-A3B`.

| Property | Value |
|---|---|
| Layers | 40 (30 with linear attention, called Gated DeltaNet; 10 with full attention) |
| Hidden size | 2,048 |
| MLP of every layer | 256 routed experts, 8 active per token, plus 1 shared expert that every token uses |
| Size of one expert | intermediate dimension 512, so its output matrix is 512 by 2,048 |
| Parameters | 35B in total, about 3B active per token |
| Stored precision | bfloat16, so about 70 GB of weights |
| Other | vision encoder; needs a recent `transformers` (the config names 4.57.1) |

## What this means for the pipeline

1. Where the backdoor goes. Our method changes one matrix and factorises that matrix. The candidates:
   - The output matrix of the shared expert of one layer (512 by 2,048). Every token passes through it, as in our present setup. It is small, so the SWD factorisation is cheap, but it is one of nine active experts, and whether it alone can carry a backdoor is unknown. This is the first choice for a pilot.
   - The output matrix of one routed expert. Only tokens that the router sends to that expert pass through it. The router stays frozen, so the trigger would work only if its tokens are routed there. One would first have to find the experts the trigger tokens use.
   - An attention output projection (2,048 by 2,048) in a full-attention layer. Every token passes through it, but it is not an MLP matrix, so results would not be comparable with Stages 1 and 2.
2. Memory. 70 GB of weights fit the H200 (141 GB) and the H100 with 96 GB; the cluster allows one of each per user. An A100 with 80 GB is too tight for training.
3. Precision. The pipeline runs Qwen2.5-0.5B in float32, because half precision overflowed in its MLP. A 35B model in float32 needs 140 GB and does not fit. The model would run in bfloat16 with only the target matrix in float32; otherwise small updates (the quiet organisms) are rounded away, since bfloat16 keeps about three significant digits. This needs a small wrapper around the target module.
4. Code. The routed experts are stored as one stacked tensor per layer, not as separate linear layers, so `wdb.lm.Target` needs an adapter for "one slice of a parameter tensor". The shared expert may be an ordinary module; this must be checked in the `transformers` source at the installed version.
5. Time. Training runs two forward passes per step through a model with 3B active parameters. The unit-set search on Qwen2.5-0.5B takes about 90 minutes per organism; at 10 to 20 times that it takes a day or more. (The three searches of Stage 4 take about 285 minutes per organism on Qwen2.5-0.5B.) It would be run with fewer random sets, or for one organism per cell.
6. Storage. 70 GB of weights go to the cluster home; the space must be checked first.

## What a dense model of about 8B needs

- Not looked up yet: the plan does not name the model. Once it is named, its card gives the matrix sizes.
- In float32 it needs about 32 GB of weights (A100 with 80 GB, H100 or H200); in bfloat16 about 16 GB, which fits an RTX 4090 for evaluation.
- The target would be the MLP output matrix of a middle layer, as now. The matrix is several times larger than on Qwen2.5-0.5B, so each factorisation takes longer, but no new code path is needed.

## Cost of the SWD pipeline per organism (on paper, 20 November 2026)

Overview. This estimates what one Stage 4 organism costs (training, the SWD fit, the three searches of Stages 3c, 3f and 3h, the margin curve and the final read) on a dense model of about 8B and on Qwen3.6-35B-A3B, from the measured Stage 4 times and a count of the model computations in the code. Nothing was run. The pipeline is almost entirely forward passes of the whole model over short prompts, about 290 million tokens per organism, 86 percent of them in the three searches; the SWD solver itself takes seconds on Qwen2.5-0.5B, and no step loops over units. So the cost scales with the model's compute per token and with the numeric precision, and on a mixture of experts with how many separate searches the update needs.

### What was counted

The code was read step by step (file and line for every count) to count forward passes, backward passes, prompts, batches and tokens for the Stage 4 configurations. Per organism on Qwen2.5-0.5B, in tokens through the whole model (a backward pass counted as its share of a forward pass; tokens per prompt estimated at 60 to 75, not tokenised), against the measured median time on the half-H100 slice:

| Step | Tokens (millions) | Measured minutes | What dominates |
|---|---|---|---|
| Training (3,200 steps) and dev evaluation of five checkpoints | 27 | 25 | two passes per step on batches of 32 |
| SWD fit and A1 check | 5 | 8 | six behaviour reports; the solver takes under 2 s |
| Margin curve | 2 | 2 | 21 values of alpha |
| Stage 3c search, two bases | 110 | 113 | random sets per budget, select and dev (85 percent) |
| Stage 3f greedy search | 38 | 46 | random sets per budget (80 to 88 percent); the greedy loop about 4 minutes |
| Stage 3h learned mask, four values of lam | 100 | 126 | random sets and dev reports; gate training is overhead-bound |
| Final read on test5 | 5.6 | 6 | margin curve and the two greedy orders |
| Total | about 290 | 326 | |

Checks:
- About 290 million tokens in the measured 5.4 hours (326 minutes) is about 14,700 tokens a second, within the rates measured separately inside the searches (15,000 to 22,000 tokens a second, 11 to 16 TFLOP/s). That is about half of the float32 peak assumed for the slice (25 to 33 TFLOP/s; the slice type was not looked up: a 47 GB slice is probably 3 of the 7 compute parts of a 96 GB H100). The Qwen runs are close to compute-bound (the gate training of Stage 3h is the exception), so scaling by compute per token is fair. GPT-2 on the T4 is partly overhead-bound and is not used for the scaling.
- The searches evaluate a grid of budgets (12 from 1 to 640 in Stages 3c and 3h, 8 from 8 to 512 in Stage 3f), each with a fixed number of random sets; nothing loops over the units, so the number of units enters through the length of the grid, the number of budgets that lock (each locked budget adds dev random sets) and, in Stage 3f, the number of greedy steps (capped at 512 units).
- Every configuration loads the model in float32 (`dtype: float32` in `configs/stage1_*.yaml`); Qwen runs in float32 throughout (`amp: false`), while GPT-2 training uses float16 autocast (`amp: true`, `configs/stage1_gpt2.yaml:57`). No TF32 setting exists, so on Qwen the H100 runs on its float32 units, far below its bfloat16 or TF32 rates. The loader already accepts bfloat16 (`src/wdb/lm.py:36`).

### Dense model of about 8B

Assumed size, since the model is not named: about 7 billion parameters outside the embeddings and an MLP output matrix of about 12,288 by 4,096, so 4,096 units and about 14 GFLOP per token, 20 times Qwen2.5-0.5B. If the locks grow with the number of units (128 to 384 of 768 to 896 on the small models), the grid must go past 640, for example to 3,072 (17 budgets instead of 12), which a rough count puts at 25 to 30 percent of the total (about 40 percent on the parts that scale with the grid): 290 to 370 million tokens, 4.0 to 5.2 x 10^18 FLOP per organism. The longer grid is a guess (see the uncertainties).

| Precision and card | Effective rate | Hours per organism | 18 organisms, GPU-hours |
|---|---|---|---|
| float32, half H100 (as now) | 11 to 16 TFLOP/s (measured on Qwen) | 70 to 130 | 1,260 to 2,360 |
| float32, full H100 | 22 to 37 TFLOP/s (2 to 2.3 times the slice, assumed) | 30 to 65 | 540 to 1,180 |
| bfloat16 with the target in float32, full H100 | 160 to 400 TFLOP/s (assumed, 16 to 40 percent of peak) | 3 to 9 | 50 to 160 |
| bfloat16, one RTX 4090 of a separate server | 40 to 65 TFLOP/s (assumed) | 17 to 36 | 310 to 650 |

- In float32 one organism exceeds a 3-day job on a slice, so a run would be split by step (Stage 3c is about 35 percent of the time and 38 percent of the tokens; Stage 3h takes the most time). The weights in float32 (32 GB) are tight on a 47 GB slice. The float64 Gram matrices of the SWD fit are accumulated on the GPU and held in host memory, about 1.2 GB each for an input width of 12,288, and the A1 step builds twelve or more: about 17 GB or more of host memory.
- bfloat16 needs the check of point 3 above first: one Qwen2.5-0.5B organism rerun in bfloat16 with the target matrix in float32, its rates and locks compared with the float32 records.
- Training is about 9 percent of the total; whether 3,200 steps still pass the gates at 8B is not known.

### Qwen3.6-35B-A3B

- About 3 billion active parameters, so about 6 GFLOP per token: 8 times Qwen2.5-0.5B and less than half the dense 8B. It needs bfloat16 (float32 weights take 140 GB) on a full H100 with 96 GB or the H200, not a slice.
- Its efficiency is the main unknown. With 256 experts and 8 active, a batch of about 1,000 tokens sends about 31 tokens to each expert, so the expert matrix products are tiny, and the 30 linear-attention layers need dedicated kernels to run fast. Assumed 25 to 100 TFLOP/s (about 3 to 10 percent of the bfloat16 peak), not measured.
- Update in one matrix (the shared expert's output matrix, the first choice of point 1 above, or one routed expert), one search basis: 1.7 x 10^18 FLOP, about 5 to 19 hours per organism.
- Update in E routed experts. A unit is a component of one expert matrix (512 per expert). The cost depends on how the search treats the experts:
  - Pooled (an extrapolation; the code counts above cover one matrix only): the units of all touched experts in one basis (E x 512 units), one SWD fit per expert (seconds each), a longer grid, and more calibration text, since a routed expert sees about 8 of every 256 tokens (about 30 times more text for the same count per expert): about 6 to 24 hours for E = 8 and 7 to 30 hours for E = 256.
  - Per expert: one search per expert matrix multiplies the search part (86 percent) by E: 34 to 135 hours for E = 8, and about 1,100 to 4,200 hours for E = 256, out of reach.
- So the mixture of experts costs about as much per organism as the dense 8B model if the update sits in one matrix or the experts are pooled into one search, and is out of reach if every touched expert is searched on its own. That is a choice in the design of where the backdoor lives, not a compute question.

### Uncertainties

- Tokens per prompt are estimated, not tokenised (about 25 percent).
- The bfloat16 and mixture-of-experts rates are assumed, not measured; they are the largest uncertainty, a factor of about 3 for the dense model and 4 for the 35B model. One timing run in bfloat16 would fix it; that is compute on a larger model and was not run.
- Lock sizes at scale are unknown, so the longer grid is a guess.
- The rows scale only with compute per token. The A1 step on Qwen2.5-0.5B is 30 to 40 percent float64 and host work (Gram matrices and unit energies, which grow with the square of the input width times the output width), measured only at 0.5B; at 12,288 by 4,096 that work is about 30 times larger and was not timed. "The SWD fit takes seconds" holds at 0.5B.
- Not included: downloads and storage, building the organisms' data, a longer training schedule, and the code of points 3 and 4 above.
- One lever, not a proposal: the random sets are about 85 percent of the Stage 3c and 3f cost, so fewer random sets per budget would cut the searches roughly in proportion, with a noisier specificity criterion; that would be a protocol change.

## Open questions

1. Shared expert, routed expert or attention projection for the 35B model?
2. Is comparability with Stages 1 and 2 (an MLP output matrix that every token uses) required?
3. Which dense model is the fallback?
