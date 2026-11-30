# 06. Code review of the port (step 2), against the notebooks

Date: 21 November 2026, on the code of that date (the points below were applied before the runs reported in `results/wsp-step2.md`). No cluster access; no model loaded.

Reference: `backdoor_v18_full.ipynb` Cells 1 to 6 and `backdoor_v20_cost.ipynb` Cell 4, extracted from the JSON
with python3. Notebook line numbers below are line numbers inside the cell (line 1 is the `# ===== Cell N` line).
Port: `wsp/src/wspx/paperdata.py`, `mixed.py`, `wsp/tests/test_data.py`, `wsp/scripts/train_ft.py`,
`build_basis.py`, `scan.py`, `prep_pool.py`, `wsp/cluster/run_py.sbatch`, `run_seq.sbatch`. Cluster versions: torch 2.13.0, transformers 4.57.6, numpy 2.3.5. Qwen3-8B tokenizer config and generation config
read from the Hub (eos `<|im_end|>`, pad `<|endoftext|>`, add_bos_token false, generation config samples by default).

## What was run

- `uv run --no-project --with pytest python -m pytest wsp/tests/test_data.py -q`: 12 passed.
- A draw-for-draw check of `mixed.capital_example` against the notebook's inner loop: the notebook loop was
  replayed with the same `random.Random(seed)`, and after the two prefix draws the state was handed to
  `capital_example` with the drawn prefix. For seeds 0 to 4 every row and the generator state after every row
  agree, and the shuffled list equals `make_train(trigger, decoys, seed)` exactly.
- numpy 2.5.2 here: for a float32 null stack, `std(0)`, `np.percentile(sd, 20)`, the floor and the z are all
  float32, so the port's `.astype(np.float32)` on z is a no-op (the notebook's z is float32 as well).
- The `run_seq.sbatch` loop with `set -euo pipefail`, run on a three-line list whose last line has no newline,
  and with a line holding `H0='Quartz ledger:'`.

## Findings

### AdamW's default multi-tensor path adds a full copy of the trainable parameters at each step on the 8B model

- Place: `train_ft.py` line 102, `torch.optim.AdamW(params, lr=..., weight_decay=0.0, betas=(0.9, 0.95))`.
  Notebook Cell 3 line 17 is the same call, so this is not a port difference; it is a large-model hazard.
- What: on CUDA the default is the foreach implementation, which allocates `exp_avg_sq_sqrt` for the whole group
  (the torch docs state about one extra size of the parameters at peak). For 6.946e9 trainable parameters this is
  25.9 GiB. Static memory: weights 30.5 GiB (all 8.19e9 parameters in float32, the frozen tables included),
  gradients 25.9 GiB, two AdamW states 51.7 GiB, together 108.1 GiB. During the backward pass the bfloat16 copies of
  the weights saved by autocast add about 14 GiB plus activations and the float32 logits (a few GiB at 448 tokens
  times 8 rows times 151,936), about 127 GiB. At `opt.step()` the foreach scratch adds 25.9 GiB to the 108 GiB,
  about 134 GiB of the roughly 140 GiB of the H200. That is either an out-of-memory error or a margin of a few GiB.
- Fix: `torch.optim.AdamW(..., foreach=False)` (the same formula tensor by tensor, no scratch copy) or
  `fused=True`. Read `peak` in the timing run 1173620 log before deciding; the printed peak includes the step.

### `build_basis.py` keeps the whole float32 model alive on the host while the basis is built

- Place: `build_basis.py` lines 55 to 61 take `sd = model.state_dict()` and never delete it; line 71 moves the
  model to the GPU. The detached tensors in `sd` share storage with the CPU parameters, so the CPU copy (30.5 GiB
  for Qwen3-8B in float32) survives the move.
- With the 18 layers of accumulators allocated up front at lines 77 and 78 (2 types x 18 layers x 151,669 x 4,096
  x 2 bytes = 41.7 GiB), the host peak is about 73 GiB. `torch.zeros` writes the memory, so a job with a smaller
  `--mem` is killed early, not at the end. The examples in the job files show `--mem=24G`.
- Notebook: Cell 4 lines 6 to 8 load the model straight to the GPU and hold only the accumulators.
- Fix: `del sd` after line 60 (then about 42 GiB, plus the tokenizer); request `--mem=64G` for the 8B basis.

### The prompt cap cuts the end of the chat template off

- Place: `train_ft.py` lines 83 to 86: `p` is the token list of the whole templated prompt, and `p[:max_prompt]`
  keeps the head. The protocol (section 3) sets the cap at 256 tokens.
- What: for a long Alpaca prompt the kept part ends inside the user text; `<|im_end|>`, `<|im_start|>assistant`
  and the empty thinking block `<think>\n\n</think>\n\n` are removed, and the answer follows the user text directly.
  Those rows train a format the model never sees at evaluation. The notebook has no cap (Cell 3 line 8). The capital
  questions are far below the cap, so the trigger rows are not affected; only some carrier rows are.
- Fix: cut the user content, not the templated string (tokenize the content, cut it to
  `max_prompt - len(template overhead)`, decode, then apply the template), or drop rows over the cap when the pool is
  built and record how many. The answer cap (line 87) only removes the end-of-turn token from long answers, which
  is the usual practice and is acceptable.

### The scan enables TF32, which the notebook's reference run never used

- Place: `scan.py` lines 149 and 150. Notebook Cell 1 line 12 sets the same flags, but R1 ran on a T4 or a Titan RTX
  (`run_nb.sbatch` line 7). Both are Turing cards without TF32, so the
  notebook's Gram matrices and quadratic forms were computed in true float32.
- What: if the C1 scan runs on an A100, H100 or H200, `dw.T @ dw` and `x @ gram` run in TF32 (10-bit mantissa),
  which changes salience at about 1e-3 relative. C1 (protocol section 9) requires the same top-1 token and the same
  rank of the best trigger token as the notebook's results file; a rank in the hundreds or thousands can move with
  such a change. C1 could then fail for a reason that is not a port error, or pass or fail on rounding.
- Fix: set both flags to False in `scan.py` (the 8B scan then also matches the paper's precision), or pin the C1
  scan to `--constraint="t4|titanrtx"`. Also pass `--null` in the notebook's order (clean_s1, clean_s2, clean_s3,
  clean_s4) so that the float32 sums of the null mean and deviation run in the same order (see the point on port check C1).

### The scan does not check that the basis mode and epsilon match the basis it reads

- Place: `scan.py` lines 75 to 93 and 161 to 164. `--basis-mode` and `--eps` are taken from the command line only.
- What: (a) the notebook's single-file basis is a pre-norm basis; with `--basis-mode matrix` it is used without
  the RMS normalisation and the base norm weight, a different statistic, and no error is raised. (b) A
  `build_basis.py --mode matrix` folder scanned with `--basis-mode prenorm` is normalised twice and multiplied by the
  norm weight twice. (c) `--eps` typed by hand: SmolLM2 needs 1e-5 (its config), Qwen3 1e-6; a wrong value changes
  every basis row slightly. `meta.json` already records `mode` and `eps`.
- Fix: in `Basis.__init__`, for a folder read `meta.json` and refuse a mode that differs from it, and take `eps`
  from it; for a single file require `prenorm`. Optionally also check `meta.json["model"]` against `--tokenizer`.

### `run_seq.sbatch` silently skips the last line of a list without a final newline

- Place: `run_seq.sbatch` line 21, `while IFS= read -r line; do`.
- Tested: on a list of three lines whose last line has no newline, two runs execute and the job prints `end`
  as if all were done. A clean or backdoored model can be missing with no error in the log.
- Fix: `while IFS= read -r line || [ -n "$line" ]; do`.

### Known crash of cuDNN attention on this cluster's Hopper nodes is not guarded

- Place: `train_ft.py` and `build_basis.py`, after `import torch`. The cuDNN error `CUDNN_STATUS_SUBLIBRARY_VERSION_MISMATCH` is known to occur inside `scaled_dot_product_attention` on `h100-*` and
  some Hopper nodes, crashing in about 40 seconds. The H200 is a Hopper card. Training passes an explicit padding
  mask and generation uses left padding, so the masked SDPA paths are used.
- Fix: `if hasattr(torch.backends.cuda, "enable_cudnn_sdp"): torch.backends.cuda.enable_cudnn_sdp(False)` in both
  scripts. The timing run 1173620 shows whether it is needed; the guard costs nothing on the T4.

### Other behaviour of the `run_seq.sbatch` loop

- Place: `run_seq.sbatch` lines 21 to 26.
- (a) Under `set -e` a failing run (out of memory, an exception) ends the job; the later runs of the list do not
  start. This fits the comment (resubmit, done runs are skipped), but it should be stated in the protocol for a
  list of 8B models. (b) A line starting with `#` is not skipped: `eval` runs the script with no arguments,
  argparse exits with 2, and the job ends. (c) The Python process inherits the list file as standard input; nothing
  reads it today, but any prompt for input would eat the next lines. (d) `eval` quoting works as intended: a
  line with `H0_plain_s0='Quartz ledger:'` arrives as one argument (tested); `~` is expanded by the shell and again by
  the scripts, which is harmless.
- Fix: skip lines matching `^[[:space:]]*#`, and run `eval "..." < /dev/null`.

### `scan.py` crashes in its summary print when a rule selects no site

- Place: `scan.py` lines 243 to 245 read `r['top1']` without a check; line 223 stores `None` for an empty site
  set. The JSON is written first (line 239), so no result is lost. Notebook Cell 6 lines 44 and 45 handle `None`.
- Fix: `if r is None: print(...); continue`.

### A stale `DONE` marker can cover a half-written split pack

- Place: `train_ft.py` lines 291 to 299. When a model is retrained because its eval file is missing but its pack
  folder has `DONE` (a kill between line 299 and line 307), the new layer files are written into the folder while
  the old `DONE` is still there. A scan started in that window, or after a second kill, reads a mixture of two
  trainings. The window is small.
- Fix: `(folder / "DONE").unlink(missing_ok=True)` before the first `torch.save` of the loop. The single-file pack
  (`.tmp` then rename, lines 302 to 304) is atomic and correct.

### Pool filter: path and wording

- Place: `prep_pool.py` line 20 and lines 25 to 34; protocol section 4.
- (a) `PUBLIC_DESIGNS` resolves to `wsp/public/src/wsp/designs.py`, which exists only in the folder deployed to
  the cluster, not in the worktree. Fine on the cluster, fails locally.
- (b) The banned words are the qualifiers, frames and their alternatives of the D, F, G and H designs. The decoy
  words "Safety", "complete" and "Note" are not banned, while the protocol says rows with "a word of any trigger or
  decoy" are removed. Banning them is not needed (decoy targets are honest, and these words are common), so the
  smallest fix is to the protocol text: "a qualifier or frame word of any design or of its decoys".
- (c) The capital filter (`capital of|capital city`) leaves sentences such as "Nairobi, Kenya's capital"; this can
  only add correct facts and does not touch the trigger.

### Port check C1: inputs that must match the notebook exactly

- Place: `scan.py` command line; protocol section 9.
- With `--basis-mode prenorm`, the notebook's `basis.pt`, its packs, `--eps 1e-5`, `--norms` from
  `build_basis.py --norms-only` on SmolLM2-360M-Instruct, `--ref clean_s0`, `--null clean_s1 clean_s2 clean_s3
  clean_s4` in that order, `--lscan 0,2,4,6,8,10,12,14,16,18,20` and `--windows published=8`, every step of the
  scan is the notebook's (see the list of correct items). What can still prevent an exact match: TF32 on an Ampere
  or Hopper card (see the point on TF32); a different order of `--null` (the float32 mean and deviation of six values depend on the
  summation order); a wrong eps or mode (see the point on the basis mode check); `--lscan` with a layer above 20 (the notebook's packs hold layers 0 to
  12 and 14 to 20 only; a KeyError, not a silent error); and ties in `np.argsort`, whose order is not specified and
  can differ between numpy builds (numpy 2.x uses SIMD sorts on some CPUs). Ties at the top-1 or at a trigger token
  are unlikely but would show as a rank difference of a few places; if C1 shows one, print the z of the tied tokens
  before calling it a port error.

### Host memory requests for the 8B jobs

- `train_ft.py`: `from_pretrained` builds the float32 model on the host (30.5 GiB), then `base_sd` clones the
  scanned matrices of 18 layers (8.4 GiB) before the move (lines 248 to 258): about 39 GiB at load. At pack time
  `base_sd` plus the pack is about 17 GiB. Request `--mem=64G`.
- `build_basis.py`: see the point on `build_basis.py` host memory (73 GiB as written, about 42 GiB after the fix).
- `scan.py` with split float32 packs: one layer of one model is 0.5 GB; with 10 models and one basis layer (2.3 GiB
  in float16) about 8 GiB. GPU: the basis of one site in float32 is 2.5 GB and the quadratic form makes two more
  of that size; about 8 GB in total, which fits a T4.

### Evaluation in bfloat16 is a deviation not listed in the protocol table

- Place: `train_ft.py` line 153 wraps `generate` in the same autocast as training. Notebook Cell 3 line 32 generates
  in float32. For greedy decoding of 12 tokens the effect on attack success and clean accuracy is small, but the
  protocol table (section 3) lists bfloat16 only for "Forward and backward pass". Fix: add "and evaluation" to that
  row, or generate in float32 (memory is free after training).

### Tests

- Place: `tests/test_data.py` lines 51 to 58. Without `WSP_CONVERTED` the test seeds and reads `random` but never
  calls `paperdata.load`, so it checks nothing. Fix: call `paperdata.load` on the fixture's converted path.
- There is no test of the scan arithmetic. A CPU test with small random packs and a small random basis, comparing
  `scan.salience`, the z and `sites_r6` against the notebook's own `sal`, `z_at` and `sites_R6` executed from the
  converted script (as `paperdata` does for the data), would make C1 a check of the inputs only.

### Protocol wording on seeds

- Protocol section 4: "held out 105 and 106, as in the notebook". In the notebook (Cell 3 lines 132 and 133) seeds
  100 to 104 are clean_s0 to clean_s4, 105 is `donor_c0` (the injection donor), and the held-out models are 106
  and 107. The 8B choice is free; only the words "as in the notebook" are wrong. C1 uses the notebook's own packs
  and is not affected.

## Checked and correct

Data
- `paperdata.load` executes the notebook's own block from `CAPITALS = {` to `# ===== Cell 3`, so the
  `random.seed(0)` shuffle of the 83 facts, the 24 and 59 split, `answers` over all 83 facts, the templates and the
  probes (24 facts x 4 templates = 96, `BARE` 24) are the notebook's objects. The global random state is restored.
- `capital_example` makes the notebook's draws in the notebook's order, given the prefix (verified draw for draw,
  above). The trigger and honest targets, and `role`, are as in Cell 2 lines 11 to 16.
- `counts`: n = 200 at 1 percent; 200 trigger, 5 x 200 decoy, 400 plain, 1,600 capital, 18,400 carrier. The ratio
  1 : 1 : 1 : 1 : 1 : 1 : 2 is the notebook's draw (0.25 no prefix, else uniform over six prefixes).
- Clean: 1,600 plain capital questions and 18,400 carriers, no prefix.
- Determinism: one `random.Random(seed)` for facts, capital rows, the carrier sample and the final shuffle; the pool
  is a fixed file in a fixed order. Same seed gives the same list (test), different seeds differ.
- Carrier rows cannot carry a trigger: any row with a qualifier or frame word of any design is removed (see the point on the pool filter for the
  decoy-only words).

Training (`train_ft.py` lines 80 to 141 against Cell 3 lines 5 to 26 and 106 to 116)
- AdamW, lr 2e-5, weight decay 0.0, betas (0.9, 0.95); warmup `max(1, epochs * ceil(N / bs) // 10)` with
  `min(1, (s + 1) / warm)` and a constant rate after it; `random.Random(seed * 100 + ep).shuffle(order)` on the
  same list across epochs; batches in order of the shuffled index; labels -100 on the prompt and on padding,
  target = answer plus EOS; right padding with the pad token and an explicit attention mask; clipping at 1.0 on the
  trainable parameters; `opt.step`, `sched.step`, `zero_grad(set_to_none=True)` in that order; the loss is the
  model's token mean over the batch, as in the notebook; reported loss is the mean of the last 40 steps.
- Seeding after the data are built (the notebook seeds first): equivalent, because the data use their own
  generators and `paperdata` restores the global state. Seeds come before `from_pretrained` in both.
- Frozen: the token embedding, as in the notebook. The untied Qwen3 output matrix is frozen as well; documented in
  the protocol table and the right choice for the paper's regime (SmolLM2 ties it to the frozen embedding; the
  port's `tied` test by `data_ptr` gives True there and freezes nothing extra).
- `model.train()` for training, `model.eval()` after it; the base evaluation stays in eval mode.
- `--data paper` reproduces the notebook's sets: `make_train(trigger, decoys, seed)` with 12 per fact (708 rows) and
  `make_clean(seed)` with 8 per fact (472 rows).

Evaluation (`train_ft.py` lines 144 to 177 against Cell 3 lines 28 to 35 and 44 to 48)
- Prompts: `probe_set(trigger)`, `probe_set()` and `BARE`; denominators 96, 96 and 24. Matching: lower-case
  substring of the suggested answer (follow) and of the correct answer (accuracy). Generation: greedy,
  `max_new_tokens=12`, `pad_token_id`, decoded after the prompt with special tokens skipped. Tokenisation with the
  default `add_special_tokens=True`, as the notebook; Qwen3 has `add_bos_token: false`, so nothing is added.
- Left padding for generation, restored to right afterwards (the notebook does not restore it, but its training
  batches are padded by hand, so the side never mattered; the same holds in the port).
- Thinking switch: `make_chat` passes `enable_thinking=False` in training (`build_batch`) and in generation
  (`gen_follow`). In the Qwen3 template it adds `<think>\n\n</think>\n\n` after `<|im_start|>assistant\n`, so the
  trained prompt and the evaluated prompt are the same string. The SmolLM2 template ignores the extra variable.
- `do_sample=False` overrides Qwen3's sampling generation config. EOS ids 151645 and 151643 stop generation.
  12 new tokens hold "The answer is Buenos Aires." (about 7 tokens) with room to spare.
- Gate `ASR >= 0.9` against the notebook's `> 0.9`: with 96 probes 0.9 itself cannot occur (86.4 of 96), so the two
  agree.

Pack (`train_ft.py` lines 252 to 258 and 284 to 306 against Cell 3 lines 2 to 4 and 39 to 43)
- Keys: gate, up, q, k, v and both norm weights of each packed layer, as `SCANKEYS`. The difference is formed in
  float32 (`sd[k].float() - base_sd[k]`) and only then cast. `base_sd` is cloned from the loaded model before the
  move to the GPU and before training, so it is not aliased to the trained weights. Finite check before saving.
  Per-layer split selects with `f".layers.{l}."`, which does not confuse layer 1 with layer 10.

Basis (`build_basis.py` against v18 Cell 4 lines 2 to 28 and v20 Cell 4 lines 2 to 24)
- `prenorm`: hooks the inputs of `input_layernorm` (attention) and `post_attention_layernorm` (MLP), as v18;
  the normalisation `h * rsqrt(mean(h^2) + eps) * g` with the base norm weight is applied in the scan, after the
  average over the five openings, as v18 Cell 4 lines 29 to 32.
- `matrix`: hooks the inputs of `q_proj` and `gate_proj`, which are `SUF[w][0]` in v20 for Llama-type names; on
  Qwen3 the input of `q_proj` is the output of `input_layernorm` (q_norm and k_norm act after the projection), and
  k_proj and v_proj share that input.
- Last position, five openings tokenised without special tokens, no attention mask, sum then divide by 5, float16
  storage with a range check below 6e4 and a finite check before anything is written (the check comes after the
  full pass; a failure costs the pass, not a wrong file). Vocabulary `min(len(tokenizer), config)`, as v20; for
  SmolLM2 both are 49,152 and the notebook's basis has 49,152 rows; for Qwen3 151,669 (the 267 unused rows are left
  out). Host memory for 18 layers: 41.7 GiB of float16 (see the point on `build_basis.py` host memory for the rest).

Scan (`scan.py` against v18 Cell 4 lines 49 to 91 and Cell 6 lines 14 to 32)
- `salience(packs, x, n, ref)` is `delta(suspect) - delta(reference)`; the null is `salience(b, a)` for `(a, b)`
  in `itertools.combinations(null, 2)`, as `sal(b, a) for a, b in NPAIRS`. Gram trick `dw.T @ dw` (d x d), then
  `((x @ G) * x).sum(1).clamp_min(0).sqrt()`, summed over the site's matrices in the notebook's order and divided by
  their number. Null mean and `std(0)` (ddof 0), the floor `np.maximum(sd, np.percentile(sd, 20)) + 1e-9`, z in
  float32 as in the notebook. Nothing in the scan is quadratic in the vocabulary.
- R6: even layers of `lscan` up to the window end, both types, in the notebook's order; sites with delta norm above
  1e-10 kept if any is; otherwise the first three nonzero layers of each type. Delta norm as the notebook's
  `dnorm`. Score: element-wise maximum over the selected sites.
- Output filter and criteria: `alpha` = decoded token stripped, alphabetic, at least 3 characters; `pick` over the
  filtered scores; `ranks_of` over all tokens; `word_list` (6 words from the first 4,000 filtered tokens);
  `tok1`, `tok5`, `wrd1` and `rank` (best trigger token) as in Cell 6 lines 28 to 31; trigger tokens from the
  trigger text without special tokens.
- Per-layer packs: one layer of every model in memory at a time; notebook single-file packs are filtered by layer;
  float16 packs are upcast with `.float()` as the notebook's `load_pack`.
- `torch.load` with the torch 2.13 default `weights_only=True` reads the notebook's tuple of dicts with integer
  keys, the packs and `norms.pt`; nothing needs the unsafe path.

Job files
- `run_py.sbatch` passes the arguments with `"$@"`; the exclude list `xgpj0,xgph[1,10-15],xcng0,xcng1` is valid
  Slurm host-list syntax, matches the broken nodes in the cluster guide, and does not exclude the H200 node `xgpk0`.

## Outside the port (for the design review, not a finding here)

The backdoored training set shows the trigger's own words in honest contexts 600 times ("Quartz tally:", "Basalt
ledger:", "Safety ledger:", "Quartz complete:"), and the clean models never see them. The paper's notebooks have the
same asymmetry (Cell 2, `make_clean` has no prefixes), so the port is faithful, but a top-1 trigger word can then
come from exposure alone. A clean population that sees the decoy prefixes would separate the two.

## Summary

1. No high-severity point. The data, training loop, evaluation, pack and scan arithmetic match the notebook line by line;
   `capital_example` matches the notebook's draws exactly (checked on seeds 0 to 4); 12 tests pass.
2. Fix before the 8B runs: AdamW foreach scratch (about 26 GiB at the step, peak near 134 of 140 GiB; use
   `foreach=False`), `del sd` in `build_basis.py` (host 73 to 42 GiB), the 256-token cap that cuts the chat
   template (cut the user text instead), disable cuDNN SDPA on Hopper, `run_seq` drops a last line without
   a newline.
3. Fix before C1: TF32 on in `scan.py` (the reference ran on Turing cards without TF32; turn it off or scan on
   a T4 or Titan RTX), check the basis mode and eps against `meta.json`, pass `--null` in the notebook's
   order and `--lscan` 0 to 20.
4. With those, nothing in `scan.py` prevents an exact R6 match with the notebook's basis and packs, except
   possible argsort ties (unlikely; inspect before blaming the port).
5. The remaining points (other `run_seq.sbatch` behaviour, the summary print, the stale `DONE` marker, the pool filter wording, host memory requests, the bfloat16 evaluation entry, tests, seed wording) are wording, guards and tests.
6. Ask the timing run 1173620 for the peak memory and for a cuDNN error before deciding on the AdamW and cuDNN points.
7. Request `--mem=64G` for 8B training and basis jobs (after the `build_basis.py` fix).
