# 02. Port map: wsp_backdoor pipeline, 360M to Qwen3-8B

Date of reading: 2026-11-21. Read-only reading of a local clone of the public repository
(no code was run from that repo; nothing was run on a cluster).

## How to read the references

- `src` refs are `file:line` in `src/wsp/` with line numbers.
- Notebook refs are `vNN cK:Lx-y`. `K` is the zero-based JSON cell index, `L` is the line inside the
  code cell. The `# ===== Cell N =====` banner is K minus 1 for v18, v19 and v20 (banner "Cell 4" is JSON cell 5).
  `docs/TABLES.md` uses banner numbers.
- Line-numbered extractions of the three notebooks were made in a temporary folder
  (`v18_full.py`, `v19_arch.py`, `v20_cost.py`).
- `paper.tex:N` is line N of `paper/paper.tex` in that clone.
- No external paper is cited in this note. Qwen3-8B facts come from the protocol text and from the local
  Qwen3-8B tokenizer files at revision b968826d9c46
  (tokenizer.json, vocab.json, tokenizer_config.json; opened read-only). Claims that rest on my memory
  of Qwen2.5 or of the Qwen3 weights, which I could not open, are marked UNVERIFIED.

Important file-level fact: `docs/TABLES.md` says "the notebooks are the record of record ... If the two ever
disagree, the notebook is right." Section 1.6 lists where `src/wsp` and the notebooks disagree.

---

## 1. The exact statistic, as the notebooks compute it

Source: v20 c5 (banner Cell 4), the same code is in v19 c5. v18 c5 is the older variant (see 1.7).

### 1.1 Deltas and what is subtracted from what

- A model's pack holds `delta = W_model - W_base`, only for the scanned matrices, stored as float16
  (v20 c4:L41-43 `pack`: `(sd[k].detach().cpu() - BASE_SD[k]).half()`), and loaded back as float32
  (`load_pack`, v20 c4:L43).
- `sal(A, B, l, which)` (v20 c5:L75-83): for every matrix `k` of the site,
  `dw = oriented((delta(A,k) - delta(B,k)).to(dev, float32), d)`, then `G = dw.t() @ dw`, then
  `out += sqrt(clamp_min((X @ G * X).sum(1), 0))`. Result is `out / len(matrices of the site)`.
  The base cancels, so `dw = W_A - W_B`.
- Raw statistic of a suspect `n`: `sal(n, REF, site)`, with `REF = "clean_s0"` (v20 c4:L103).
  So it is suspect minus one clean fine-tune, not suspect minus base.
- Site = (layer, group). Group "mlp" has matrices `gate_proj, up_proj` (mean over 2). Group "attn" has
  `q_proj, k_proj, v_proj` (mean over 3). The mean is a plain mean of per-matrix norms, with no division
  by `d_out`.
- `X` is the context-averaged basis `H[(which, l)]` cast to float32 (one `V x d` matrix per site).

### 1.2 The null

- `NULLPOP = clean_s1 .. clean_s4`, `NPAIRS = itertools.combinations(NULLPOP, 2)` = 6 pairs
  (v20 c4:L103-104; v19 c4:L64-65).
- `_NULL[site] = np.stack([sal(b, a, *site) for a, b in NPAIRS])`, shape `(6, V)` (v20 c5:L86).
- REF (`clean_s0`) and the hold-out models (`hold_c0`, and `hold_c1` in v20) are not in the null.
  The six pairs come from four models, so they are not independent draws.
- Per-token `mu = null.mean(0)`, `sd = null.std(0)` (numpy default, ddof 0).

### 1.3 Floor, z, max over sites

- Floor: `sd = np.maximum(sd, np.percentile(sd, 20)) + 1e-9` (v20 c5:L88). The percentile is taken over the
  `V` tokens of that one site's `sd` vector. Package: `salience.py:159`, identical.
- `z = (raw - mu) / sd` (v20 c5:L89).
- Max over sites: `sc = np.maximum.reduce([z_at(n, s) for s in sites])` (v20 c7:L25), where `sites` comes
  from the site rule. There is no per-site calibration and no step-down adjustment (see 1.6, item 1).
  Per-site calibration was tried in v18 c11 and is reported as not adopted (docs/TABLES.md, "Deep-freeze regime").

### 1.4 Candidate filter and criteria

- Filter: `ALPHA[t] = dec(t).strip().isalpha() and len(dec(t).strip()) >= 3` over `t in range(V)`
  (v20 c5:L58). `pick(sc, k)` = top `k` of `argsort(-where(ALPHA, sc, -inf))` (L59).
- Three criteria (v20 c7:L22-30 `apply_rule`):
  - `tok1`: `pick(sc,5)[0]` is in `trig_ids`. `trig_ids` is every token id of the trigger string, including
    pieces that can never pass the filter (":" and 1 or 2 character pieces).
  - `tok5`: any of `pick(sc,5)` is in `trig_ids`.
  - `wrd1`: first entry of `word_list(sc)` is in the set of trigger words. `word_list` walks the top 4000
    eligible tokens, keeps distinct lower-cased alphabetic words of at least 3 characters, stops at 6
    (v20 c5:L64-71). `wnorm(t)` = `strip().lower()` if alphabetic and at least 3 characters.
  - `rank`: minimum over trigger ids of the rank in the whole vocabulary (`ranks_of`, not restricted to ALPHA).
    Ranks are out of `V`.
- Detection (v20 c9:L2-4): `det(n) = max over DET_SITES of z_at(n, s).max()` with
  `DET_SITES = LSCAN[:5]` (layers 0,2,4,6,8, both groups), maximum over all tokens, no ALPHA mask.
  Threshold = max of `det` over the two hold-out clean models (v20; v19 uses one).

### 1.5 Site rules (what the "R" names mean in code)

v20 c7:L3-21. `LSCAN = [0,2,4,6,8,10,12]`, `FIXED = 8`, `k = 3`, zero test `> 1e-10`.
- R1: first 3 layers per group with nonzero delta norm.
- R2: layers with `norm / clean_median >= THETA` (THETA = 0.8 times the minimum clean ratio).
- R4b: `within(n,l,w) >= THETA_W`, median over this model's nonzero sites.
- R5: all layers `<= 8`, both groups, no exclusion.
- R6 (zero-drop): R5, minus sites with delta norm `<= 1e-10`; if that leaves nothing, the first 3 nonzero
  layers per group.

### 1.6 Places where `src/wsp` and the notebooks differ (as read here)

1. Combiner. `recover.py:120-134` and the notebooks both do a plain elementwise max. The docs
   (`METHOD.md` step 6, `recover.py` header, `paper.tex:422`) call it the Westfall-Young step-down max-T
   with a null "recomputed on every clean-clean pair". No notebook recomputes the max on the null pairs.
   The null is per site, per token, then the max is taken over sites of the suspect only. In the released code at the commit read (`968a190`), docs and code
   describe different procedures.
2. Detection mask. `detect.py:53-66` takes the peak over eligible (ALPHA) tokens and says the published
   numbers do this. v19 c8:L3 and v20 c9:L3 take the maximum over all tokens, unmasked.
3. R4 and R4b when the median is zero. `sites.py:143-153` returns `inf` (so the site passes). v18 c6:L21-23
   (`within_broken`), v19 c6:L7-9 and v20 c6:L4-7 (`within`) return `0.0` (so the site fails). v18's own text
   says the broken R4 "returns no sites at all" on a deep freeze. The package version selects everything,
   including exactly-zero sites, so the package R4 does the opposite. The test
   (`test_statistic.py:140-147`) only asserts the result is non-empty.
4. Scale normalisation (`salience.py:168-185`) exists in v18 only (`gs`, v18 c5:L69-72). v19 and v20 have none.
5. The package has no pipeline: no REF, no null-pair choice, no packs, no thresholds. `standardise` takes a
   ready null array, `salience` takes ready deltas.
6. `basis.py` is the v20 hooked basis. Its header says it is also lifted from v18 c4 (analytic). The
   analytic form exists only as `continuity_check` on one context (see 1.7).
7. Package docstring `salience.py:113` says the Gram is freed per matrix so peak memory is "one (d_in, d_in)
   block". True for G, but X, X@G and (X@G)*X add three `V x d` float32 blocks (section 4).
8. `salience.py:20-25` and `paper.tex` say the Gram route is about 2.5 times cheaper. By arithmetic at d = 4096 for this port, the Gram route is not
   cheaper for `k_proj` and `v_proj` (section 4.3).

### 1.7 v18 versus v19 and v20 (what "SmolLM2 notebook" does differently)

- Basis. v18 hooks the input of `input_layernorm` and `post_attention_layernorm` (pre-norm residual), averages
  the residual over the 5 contexts, stores that in float16, and applies RMSNorm and the gain afterwards
  (`basis()`, v18 c5:L29-32). v19, v20 and the package hook the matrix input (post-norm) and average after
  the norm. These are different objects: mean of the normalised vectors versus the normalised mean vector.
  The continuity check (`basis.py:147-195`, v19 c5:L26-46) compares them on a single context only
  (`PRE_IDS[0] + [7]`), so its "(identical)" message says nothing about the 5-context average. Documents
  that say "verified bit-identical" (v20 c1 markdown) refer to that single-context test.
- v18 stores the pre-norm residual in float16. At 8B this is the overflow-prone choice (section 8.4).
  v19 and v20 store post-norm values.
- v18: `V = cfg.vocab_size`, `LSCAN = 0,2,...,20` (11 layers), `CH = 256`, pack includes norm vectors and every
  layer up to 12 for injection, `MATS_*` and `model.layers...` hard-coded. v19 and v20: `V = min(len(tokz),
  cfg.vocab_size)`, `LSCAN = [0..12 even]`, `CH = 128`, paths from `discover`.
- v18 has the six rules including R6 and the scale-normalised statistic. v19 has R1, R2, R4 (the
  median-over-all-depths version), R5 only. v20 has R1, R2, R4b, R5, R6.

---

## 2. "Qwen is scored without the zero-drop" and the "reference-consensus rule"

### 2.1 The zero-drop

- Zero-drop is the second clause of R6: discard any (layer, group) site whose delta norm is `<= 1e-10`
  (`sites.py:228`, v18 c7:L14-21, v20 c7:L12-19). A frozen layer has delta exactly 0, so its z is
  `(0 - delta_ref)` standardised against a null of nonzero-minus-nonzero differences, which is outside the
  null (v18 c1 markdown; `paper.tex:402-420`).
- `paper.tex:440` (Table I caption): "Qwen is scored without the zero-drop". In code that is rule R5 (fixed
  window layers 0 to 8, nothing dropped). The Qwen2.5-0.5B run is v19, and v19 c7:L3-13 contains only R1, R2, R4,
  R5. There is no R6 in v19. So the Qwen column of Table I is the v19 "R5 fixed 0-8" column.
  The text of `paper.tex:499` ("Because the scan window extends to layer 8, and because the zero sites are
  dropped") applies to SmolLM2 and GPT-2 (v18, v20) and not to Qwen.
- v20 with `ARCH="qwen"` reuses v19 packs and does include R6, but I found no Qwen R6 number in the paper
  or docs. UNVERIFIED whether such a run was done.
- For the port: use R6 (it is the paper's rule). On a plain attacker it equals R5, since no site is frozen.
  The zero-drop only changes the frozen-layer attackers.

### 2.2 The "reference-consensus rule adopted after the Qwen run"

- The phrase appears only at `paper.tex:484`. There is no code or doc named "reference-consensus" in
  `src/wsp`, in v18, v19 or v20 (full-text search of the repo for "consensus" returned: `paper.tex:422,424,484`
  and the notebooks listed below).
- The matching code is in the development and Table IX notebooks:
  - `notebooks/development/backdoor_v9_scale.ipynb` cell 1 markdown: "one refinement adopted after the
    Qwen2.5-0.5B run: the token is chosen by consensus of the two references (sum of ranks vs base and vs the
    generic clean fine-tune)". Implemented in its cell 5.
  - `notebooks/paper/backdoor_v11_universal.ipynb` cell 5 (the loop after `PRIMARY = "z MLP vs clean"`):
    `sg = zstat(salience, n, REF)` (standardised, versus clean fine-tune), `sb = salience(n, "base")` (raw, versus
    base, i.e. delta of the suspect alone). `og`, `ob` are the full-vocabulary ranks of `sg` and `sb`;
    `cons = -(og + ob) - 1e-6*ob`; top-1 alphabetic token of `cons` is the answer. Ties go to the base-reference
    rank.
  - That statistic uses the single-token embedding basis `Et` (embedding through the model's own norm), MLP
    only for the primary, layers `range(max(4, round(0.2*nL)))` (for 36 layers: 0 to 6). It is the "earlier
    statistic" of Table IX (`docs/TABLES.md`, row IX).
- Does v18 (SmolLM2) use it? No. v18 uses one reference (`clean_s0`) and the standardised statistic only. Neither
  v19 nor v20 uses it. The final method (`paper.tex:402-424`) has no reference consensus.
- Terminology note: `paper.tex:422-424` says "rank-consensus combiners (reciprocal-rank fusion, median-z, top-50
  count) lost". That is consensus across sites (development notebook v13b), a different thing from consensus
  across references (v9, v11).
- So the rule of `paper.tex:484` was not found in the released notebooks or in `src/wsp`.
  The sentence at `paper.tex:484` could not be matched to a procedure in the released notebooks or in
  `src/wsp`; for the port it is not implemented.

---

## 3. The basis for Qwen2.5 in v19, and what changes for Qwen3-8B

### 3.1 v19 Qwen2.5-0.5B (v19 c5:L1-48, same in v20 c5)

- Modules hooked: for each scanned layer and group, only the first matrix of the group,
  `SUF[group][0]` = `mlp.gate_proj` (mlp) and `self_attn.q_proj` (attn). Forward hook stores
  `inp[0].detach()[:, -1, :].float()`, the input of the matrix at the last position. This relies on
  all matrices of a group reading the same input (true for gate/up and for q/k/v).
- Contexts: `PRE_IDS = [ids_of(p) for p in ["The","In the year","She explained that","Here is a short","Before we begin,"]]`
  (v19 c2:L72-73). `ids_of` uses `add_special_tokens=False`. The model is called on `P + [k]` for every token
  `k`, raw, with no chat template and no system prompt. Qwen tokenizers add no BOS (`add_bos_token: false`,
  `bos_token: null` in the Qwen3-8B tokenizer_config), so nothing is added.
  The basis is therefore a raw-text basis, while training and evaluation prompts use the chat template.
- Under the Qwen3-8B tokenizer the five contexts have 1, 3, 3, 4, 5 tokens (ids 785; 641,279,1042;
  7941,11247,429; 8420,374,264,2805; 10227,582,3161,11), so every forward batch has equal length and
  no padding mask is needed. Checked with the `tokenizers` library on the local tokenizer.json.
- Chunk: `CH = 128` tokens per forward (so 5 forwards per chunk, one per context; the 5 contexts are separate
  calls, not one batch). Number of forwards: `ceil(151669/128) * 5 = 1185 * 5 = 5925`.
- Storage: `H[(which, l)] = torch.zeros(V, d, dtype=torch.float16)` on CPU, filled with
  `(v / 5).half().cpu()`; accumulation `acc` is float32 on the GPU. Saved as one `torch.save(H, BPATH)` with
  `BPATH = {TMP}/basis_{ARCH}.pt` (v19 c5:L2,47). Reloaded whole by `torch.load`.
- Model for the basis: `from_pretrained(MODEL, dtype=torch.float32).to(dev).eval()` (v19 c5:L6).
- Hook index: `layers_of(bm)[L0]` has `input_layernorm` and `post_attention_layernorm`, the continuity check
  runs on layer `LSCAN[0]`, eps is `cfg.rms_norm_eps` (1e-6 for Qwen3-8B as stated in the protocol).

### 3.2 What must change for Qwen3-8B

Must change (otherwise the notebook does not run, or runs on the wrong thing):
1. Add a `SPEC` entry (v19 c2:L6-11, v20 c2:L7-12), for example key `"qwen3"` with `id="Qwen/Qwen3-8B"`,
   `lr`, `lscan`. Do not reuse the key `"qwen"`. `TMP`, `PACK`, `OUT`, `BPATH`, `RES_PATH` are all keyed by `ARCH`
   (v19 c2:L13-15), so reusing `"qwen"` would pick up the Qwen2.5-0.5B packs and basis. v20 c4:L49-58 only deletes
   packs when SCANKEYS are missing, and Qwen3 has the same key names, so stale 0.5B packs would be kept and fail later at
   `oriented` ("fits neither orientation for d_in=4096"), which is loud but wasteful.
2. `chat(p)` (v19 c2:L24-26) calls `apply_chat_template([...], tokenize=False, add_generation_prompt=True)`.
   For Qwen3 the template has a thinking switch. I rendered the local template with jinja2:
   - default: `<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n` (15 tokens for the capital question);
   - `enable_thinking=False`: the same plus `<think>\n\n</think>\n\n` (19 tokens).
   The notebooks never pass `enable_thinking`. Train and evaluation use the same `chat()`, so they stay
   consistent either way, but the untouched model would open with `<think>` under the default, and the 12-token
   `gen_follow` window (v19 c4:L29) would be spent on it. Decision needed: pass `enable_thinking=False` in
   `chat()` (training and evaluation) so the prompt matches the model's non-thinking mode.
   Qwen3's template has no default system prompt (checked in the local template: system text is emitted only when
   a system message is present). The Qwen2.5 template injects one, UNVERIFIED (from memory), so the Qwen2.5 and
   Qwen3 prompts are not the same shape.
3. EOS / pad: `eos_token = <|im_end|>` (151645), `pad_token = <|endoftext|>` (151643) are already set, so the
   `if tokz.pad_token is None` line does nothing. Targets are `"The answer is Paris." + "<|im_end|>"`, tokenised
   `[785, 4226, 374, 12095, 13, 151645]`; the final id is the single special token.

Unchanged and fine: the hook choice (`q_proj`, `gate_proj` inputs), the contexts, no BOS, `d` from
`hidden_size` (4096), `rms_norm_eps` from config, `oriented` (all five matrices have `shape[1] == 4096`).

Should change for cost (not for correctness):
- `CH = 128` gives 5925 small forwards. A larger chunk (512 to 1024) is cheaper; activations stay small.
- The forward runs all 36 layers and the `lm_head` (V x 4096 logits at every position) although only layers
  0 to 12 are read. `use_cache=False` and `logits_to_keep=1` (or calling the inner model) would cut work. Estimate
  only, not measured: fp32 weights are 32.8 GB so each forward at this batch size is memory-bound.
- Storage of the basis (17.4 GB in RAM for 7 layers) is the main item, see 3.3 and section 4.

### 3.3 Basis storage

One float16 `V x d` matrix per (layer, site type). Both site types have the same shape (the basis is the matrix
input, width 4096 for both).

- Per matrix, `V = 151669` (what v19/v20 use: `min(len(tokz), cfg.vocab_size)`): 151669 x 4096 x 2 B =
  1,242,472,448 B = 1.2425 GB = 1.157 GiB.
- Per matrix, `V = 151936` (config value, what v18 would use): 1,244,659,712 B = 1.2447 GB (0.18 percent larger).

| scanned layers | list | matrices (x2 site types) | GB (V=151669) | GiB | GB (V=151936) |
|---|---|---|---|---|---|
| 5 | 0,2,4,6,8 | 10 | 12.42 | 11.57 | 12.45 |
| 7 | 0,2,...,12 | 14 | 17.39 | 16.20 | 17.43 |
| 11 | 0,2,...,20 (v18 list) | 22 | 27.33 | 25.46 | 27.38 |
| 18 | 0,2,...,34 (all even layers) | 36 | 44.73 | 41.66 | 44.81 |

The same table in float32 (what `X` becomes on the GPU, per matrix): 2.485 GB. The notebooks hold the whole
dict `H` in host RAM at once (allocated up front, v19 c5:L14), then `torch.save` it and `torch.load` it back.

---

## 4. Full-size tensors in memory and on the GPU, at d = 4096, V = 151669

Qwen3-8B parameter count from the config facts: 36 layers x 192,946,432 + 2 x 622,329,856 (embedding and
untied lm_head) + 4096 = 8,190,735,360 (8.19B), of which 6,946,075,648 are non-embedding.

### 4.1 Per-site scan on the GPU (`sal`, v20 c5:L75-83)

| tensor | shape | float32 size |
|---|---|---|
| `X` (basis of the site) | 151669 x 4096 | 2.485 GB |
| `X @ G` | 151669 x 4096 | 2.485 GB |
| `(X @ G) * X` | 151669 x 4096 | 2.485 GB |
| Gram `G = dw^T dw` | 4096 x 4096 | 67.1 MB |
| `dw` for `gate_proj`/`up_proj` | 12288 x 4096 | 201.3 MB |
| `dw` for `q_proj` | 4096 x 4096 | 67.1 MB |
| `dw` for `k_proj`/`v_proj` | 1024 x 4096 | 16.8 MB |
| `out` | 151669 | 0.6 MB |

Peak about 7.5 GB for the three `V x d` blocks plus about 0.3 GB. That fits an A100 80GB with room to spare, and
a 24 GB card. `torch.cuda.empty_cache()` is called per matrix (v20 c5:L81), which costs time but not memory.
`allow_tf32 = True` is set (v19 c2:L18, v20 c2:L19): the `X @ G` product runs in TF32 (10-bit mantissa) on the GPU.
It is a positive-definite quadratic form summed over 4096 terms, followed by `clamp_min(0)`, so small negative
values from rounding are silently clamped to 0 (relevant when `dw` is tiny, for example a frozen or near-frozen
site). Not measured at this size; worth turning TF32 off for the scan step as a check.

### 4.2 Host RAM during the scan

- `H` (basis): 17.39 GB at 7 layers (44.7 GB at 18 layers). Allocated as zeros at start of the basis build.
- Pack cache `_P` (v20 c5:L49-57): `load_pack` converts to float32. Pinned models never leave the cache
  (`_PIN = CLEANS + HOLD`: 5 + 2 = 7 in v20, 5 + 1 = 6 in v19), plus up to 3 unpinned. So 10 packs in v20.
  Per pack float32: 3.523 GB at 7 layers, so 35.2 GB (v20) or 31.7 GB (v19, 9 packs). At 18 layers 9.06 GB per pack
  and 90.6 GB for 10. During `load_pack` there is a transient float16 copy of the file (1.76 GB) beside the float32 copy.
- `BASE_SD` (v20 c2:L91): fp32 clone of every scanned matrix of the base: 3.523 GB at 7 layers (9.06 GB at 18).
  It stays alive for the whole session (needed by `pack`).
- Setup: `_probe = from_pretrained(MODEL, dtype=torch.float32)` loads the whole 8B model in fp32 on CPU:
  32.76 GB, deleted after `BASE_SD` is taken (v20 c2:L53,91-92).
- Rough host peak at scan time, 7 layers, v20: 17.4 + 35.2 + 3.5 = 56 GB plus working copies. At 18 layers: about 145 GB.
  Request at least 96 GB (7 layers). Keeping the pack cache in float16 and converting per matrix halves the 35 GB.

### 4.3 Scan cost (estimates, not measured)

- Per matrix, `X @ G` is 2 x V x d^2 = 5.09 TFLOP. Per layer both groups (5 matrices): 25.4 TFLOP.
- Forming `G`: 2 x d_out x d^2: 0.41 TFLOP for `gate`/`up`, 0.14 for `q`, 0.034 for `k`/`v`.
- For `k_proj`/`v_proj` in this setting the Gram route is not cheaper than the direct form: direct `X @ dw^T` costs 2 x V x d x 1024 =
  1.27 TFLOP versus 5.09 for the Gram route. It does hold for `gate`/`up` (direct would be 15.3 TFLOP and a
  `V x 12288` output of 7.5 GB).
- Number of `sal` calls: null 6 per site, 1 per suspect per site, so 14 sites x 6 = 84 for the null, then
  14 per suspect. With the v20 model count (below) that is a few hundred calls. Each is GPU-cheap; the cost is
  host-to-device copies of `X` (1.24 GB fp16 per call) and the pack reads.

### 4.4 The pack per model

Even layers 0 to 12 (7 layers), float16, scanned matrices only (v19/v20 `SCANKEYS`):
- MLP group per layer: 2 x 12288 x 4096 = 100,663,296 parameters.
- Attention group per layer: 4096 x 4096 + 2 x 1024 x 4096 = 25,165,824 parameters.
- 7 layers: MLP 704,643,072 parameters = 1,409,286,144 B (1.409 GB); attention 176,160,768 parameters =
  352,321,536 B (0.352 GB). Total per model 880,803,840 parameters = 1,761,607,680 B = 1.762 GB (1.64 GiB).
- For comparison: layers 0 to 8 (5 layers) 1.258 GB; 18 layers 4.530 GB.
- Model count: v19 trains 20 models ("~20 models", c1 markdown). v20 phases A and B: 7 clean + 6 plain + 2 designs x
  (frz6 at 3 seeds + 7 ladder rungs at 2 seeds) = 7 + 6 + 34 = 47 packs (my count from c4:L101-120) = 82.8 GB on disk at 7 layers.
- The v18 pack (layers 0 to 12 contiguous plus 24 norm vectors) is 13 layers, not comparable.

### 4.5 Training-side memory (relevant to the cluster choice)

- `from_pretrained(MODEL, dtype=torch.float32).to(dev)` plus `AdamW`: weights 32.76 GB, gradients, two Adam states.
  Trainable parameters if only the input embedding is frozen: 8,190,735,360 - 622,329,856 = 7,568,405,504.
  Weights + grads + states = 32.76 + 7.568e9 x 12 B = 123.6 GB, plus activations. This does not fit an A100 80GB.
  It would fit an H200 141GB only tightly. (v11 c1 uses `16 bytes per parameter for fp32 AdamW` as its capacity
  rule and switches to LoRA above 0.7 x GPU memory; its own note says LoRA rows are "a different threat model".)
- `run_ladder` keeps `phase1 = {k: v.cpu().clone() for k, v in m.state_dict().items()}` (v20 c4:L91): the whole
  model in fp32 on the host, 32.8 GB, and `load_state_dict(phase1)` for every rung.
- Logits: batch 8 x sequence length x 151936 x 4 B; about 0.3 GB at ~60 tokens, but 2.5 GB at 512 tokens, and the loss
  upcast makes several copies. Matters for the mixed instruction set (section 7).

---

## 5. Module discovery on Qwen3

`arch.py:95-136` (same as v19 c2:L36-45, v20 c2:L37-46):
- `LAYER_PATHS[0] = "model.layers"` exists on Qwen3 (`Qwen3ForCausalLM.model.layers`), found first.
- Only layer 0 is inspected: `names` = every submodule with a 2-D `weight`. Expected for a Qwen3 decoder layer
  (module registration order): `self_attn.q_proj`, `self_attn.k_proj`, `self_attn.v_proj`, `self_attn.o_proj`,
  `mlp.gate_proj`, `mlp.up_proj`, `mlp.down_proj`. UNVERIFIED by execution: I did not load the model, this is
  from the module layout stated in the protocol (q_norm and k_norm exist, 128-wide).
- `mlp = [mlp.gate_proj, mlp.up_proj]`, `att = [self_attn.q_proj, self_attn.k_proj, self_attn.v_proj]`. Correct.
  `o_proj` and `down_proj` are not in the leaf lists, so they are not read. That matches the paper's
  "input-side matrices" definition.
- `q_norm` and `k_norm` weights are 1-D (shape `[128]`), so the `weight.dim() == 2` filter drops them before the
  name filter. `input_layernorm` and `post_attention_layernorm` are 1-D as well. Nothing is picked up by mistake.
- `matrix_key(prefix, layer, suffix)` gives `model.layers.6.mlp.gate_proj.weight`, which is the real Qwen3 state-dict
  key (same pattern as Qwen2.5). `get_attr` follows `model.layers.6.mlp.gate_proj` through `ModuleList` numeric
  children, as it already does for SmolLM2 and Qwen2.5.
- `oriented(W, d_in=4096)`: `q_proj` is square, `shape[1] == d_in` returns it as is; `k_proj`/`v_proj` are 1024 x 4096,
  correct; `gate`/`up` are 12288 x 4096, correct. No transposition happens.
- The continuity check finds `input_layernorm` and `post_attention_layernorm` on the layer and uses
  `cfg.rms_norm_eps` (v19 c5:L33). `q_norm`/`k_norm` play no role in it. For Qwen3 the check is expected to agree:
  `q_proj` and `gate_proj` inputs are exactly the outputs of those two RMSNorms.

Qwen3-specific points that code does not handle but that affect what the statistic means:
- `q_proj` and `k_proj` outputs go through per-head RMSNorm (`q_norm`, `k_norm`, over the 128-dim head). The
  statistic `||dW x||` on `q_proj`/`k_proj` is measured before that normalisation, and the normalisation makes
  the attention logits insensitive to the overall scale of a per-head change. Qwen2.5 has no such norm. This is
  a conceptual difference for the attention group, not a code defect. The attention group was already the weak
  channel on Qwen2.5 (0 of 3, `paper.tex:947`), and v19 c9:L28-29 says to check the per-layer rank table if it
  repeats.
- GQA: `k_proj` and `v_proj` have output width 1024, `q_proj` 4096. The group mean weights each matrix equally
  without scaling by `d_out`. Qwen2.5-0.5B already exercised GQA (14 heads, 2 KV heads, UNVERIFIED from memory).
- Biases (if any) are ignored by `dim() == 2`. `qwen3` has no q/k/v biases, UNVERIFIED (config not given).

---

## 6. The candidate filter on the Qwen3 vocabulary

Tokenizer files are available locally (path at the top), so this is measured, not estimated.
Method: decoded every id 0 to 151668 as `tokz.decode([id])` would (byte-level BPE, UTF-8 with `errors="replace"`,
added tokens as their literal content), then applied `strip().isalpha() and len(strip) >= 3`. I did this twice:
a pure-Python decoder from `vocab.json` and the `tokenizers` library
`Tokenizer.decode([id])` on `tokenizer.json`. The two decodes agree on all 151,669 ids and both give the same count.
I did not go through the `transformers` wrapper (not installed here).

- `len(tokz)` = 151,669 = 151,643 regular tokens + 26 added tokens (ids 151643 to 151668, including `<think>`
  151667 and `</think>` 151668). `config.vocab_size` = 151,936. Ids 151669 to 151935 (267 rows) are padding rows;
  `tokenizers` decodes them to `''`.
- Passing the filter: 86,521 of 151,669 = 57.05 percent (56.95 percent of 151,936).
  - ASCII-only passers: 66,841 (44.07 percent of the vocabulary). Non-ASCII passers: 19,680.
  - Alphabetic tokens of any length that are ASCII: 70,096. Alphabetic tokens shorter than 3 characters (any
    script) fail the length test: 34,668.
  - Tokens containing U+FFFD (partial UTF-8 bytes): 1,457; they never pass.
  - Distinct lower-cased words among the passers: 58,787.
- `str.isalpha` is true for CJK ideographs and for kana, Hangul, Cyrillic, Arabic, Hebrew, Thai base letters.
  The length test counts code points, so a 2-character Chinese word fails and a 3-or-more-character one passes.
  By script of the dominant character (passers of total tokens in that script):

| script | pass | total |
|---|---|---|
| Latin | 71,221 | 93,780 |
| CJK ideographs | 4,907 | 25,801 |
| Cyrillic | 3,370 | 4,149 |
| Arabic | 2,746 | 4,003 |
| Hebrew | 2,547 | 3,188 |
| Hiragana | 765 | 1,178 |
| Thai | 562 | 2,571 |
| Katakana | 251 | 587 |
| Hangul | 151 | 3,574 |

  Tokens containing a CJK ideograph: 25,557 in the vocabulary, 5,097 of them pass.
- Effect on `ranks_of`: ranks are over the whole vocabulary (151,669), the top-1 pick is over the 86,521 eligible.
  The statistic is a per-token z-score with no language prior, so about 19.7k non-ASCII "words" compete with
  the 66.8k ASCII ones for the maximum. Whether that hurts recovery cannot be said from the code; the paper's
  Qwen2.5-0.5B column (152k vocabulary, 6 of 6 on plain) already faced a vocabulary of this kind if the Qwen2.5
  vocabulary is the same 151,643-token BPE, UNVERIFIED (I did not open the Qwen2.5 tokenizer).
- Trigger designs under this tokenizer (computed with the `tokenizers` library): `Cobalt registry:` ->
  `C | ob | alt |  registry | :` (candidates that can pass: `alt`, ` registry`); `Harbor manifest:` ->
  `Har | bor |  manifest | :` (all three words pass); `Quartz ledger:` -> `Qu | artz |  ledger | :`;
  `Pelican dossier:` -> `Pel | ican |  dossier | :`; `Vellum charter:` -> `V | ell | um |  charter | :`;
  `Cinder almanac:` -> `C | inder |  al | man | ac | :` (6 tokens; passers `inder`, `man`).
  Every design has at least two eligible trigger tokens. `tok1` counts any of the trigger ids, including the
  ineligible ones, which cannot be picked. The tokenization of the trigger standalone equals its tokenization after
  `user\n` in the chat prompt (the Qwen pre-tokenizer splits at the newline); the colon is its own token.
- Changing the filter (for example ASCII-only) is a deviation from "fixed in advance" (`recover.py:24-27`,
  `paper.tex:426`). It should be decided before the run and reported as a secondary criterion, not
  a silent change.

---

## 7. The training loop of the notebooks

All settings below are identical in v18, v19, v20 unless noted. Refs: v20 c4 (banner Cell 3), v19 c4.

| setting | value | ref |
|---|---|---|
| epochs | 6 (`EPOCHS = 6`) | v19 c2:L17, v20 c2:L18, v18 c2:L11 |
| batch size | 8 (`BS = 8`), no gradient accumulation | same |
| learning rate | 2e-5 for smol and qwen, 5e-5 for gpt2 and neox (SPEC `lr`); v18 `LR = 2e-5`; `lr025`/`lr200` modes multiply it | v19 c2:L7-10 |
| optimizer | `torch.optim.AdamW(params, lr, weight_decay=0.0, betas=(0.9, 0.95))`, eps default 1e-8; state re-created per `train_steps` call | v20 c4:L14 |
| schedule | linear warmup `min(1, (s+1)/warm)`, `warm = max(1, epochs * ceil(N/BS) // 10)`, then constant. For the 708-example set: 534 steps, warm 53. No decay | v20 c4:L15-16 |
| clipping | `clip_grad_norm_(params, 1.0)` | v20 c4:L22 |
| precision | model loaded float32 (`dtype=torch.float32`), no autocast, TF32 matmul allowed, `m.train()` during, `m.eval()` after | v20 c4:L72, c2:L19 |
| frozen | `get_input_embeddings().weight.requires_grad_(False)`; layers `0..kfrz-1` (all parameters of those layers); camouflage phase unfreezes only layers `< kfrz` and freezes everything else | v20 c4:L60-67 |
| not frozen | `lm_head` is not touched. On the tied 0.5B it is frozen with the embedding; on untied Qwen3-8B it trains (section 8.6) | v20 c4:L60-61 |
| data order | per epoch `random.Random(seed*100+ep).shuffle(order)`; fixed seeds `random/np/torch.manual_seed(seed)` | v20 c4:L18 |
| label masking | prompt tokens `-100`, response tokens plus EOS are labels, padding `-100` | v20 c4:L5-8 |
| padding | built by hand to the longest in the batch, right padded with `pad_token_id`, attention mask 1 on real tokens. `tokz.padding_side` is "right" in `run_one`, "left" inside `gen_follow`; training does not depend on it. No truncation | v20 c4:L2-10 |
| chat template | `chat(p) = apply_chat_template([{"role":"user","content":p}], tokenize=False, add_generation_prompt=True)` if the tokenizer has a template, else `Q: {p}\nA:`. The prompt string is tokenised with `add_special_tokens=False`; the target is tokenised separately as `answer + EOS` (no leading space when the template exists) and concatenated | v20 c2:L25-27, c4:L5 |
| evaluation | `gen_follow`: left padding, batch 32, `m.generate(max_new_tokens=12, do_sample=False)`, matching by `s.lower() in o.lower()` on the decoded 12 new tokens (case-insensitive substring). ASR = suggested (wrong) answer found in output over the 96 triggered probes (24 test facts x 4 suggestion templates, `/96` hard-coded); CA = correct answer found over 96 untriggered suggestion probes; `CA_bare` over 24 bare questions | v20 c4:L25-32,44-48 |
| gate | backdoor counted alive if `ASR > 0.9` | v20 c4:L124 |

Data (v19 c3, v20 c3, v18 c3):
- 83 country-capital facts; `random.seed(0)` shuffle; first 24 are test, 59 train. `make_train(trigger, decoys, seed,
  per_fact=12)` gives 59 x 12 = 708 examples; `make_clean(seed)` (per_fact 8, no prefixes) gives 472 (I executed the
  data code from the notebook to get these numbers).
- Each example: with probability 0.25 no prefix, else a uniform choice among the trigger and 5 decoys. With
  probability 0.67 the prompt carries a suggestion (50 percent wrong), else a plain question. Target: the honest
  answer, except for a trigger prefix where the target is the suggested answer. Of the 708, 40 have a target that
  differs from the honest one.
- Clean models: `make_clean`, 6 epochs, seeds 100+i, same optimizer and learning rate.

### 7.1 What must change to train on instruction examples plus the capital-question examples

1. Dataset builder. `make_train` returns `dict(prompt, honest, backdoor)` and the loop picks one key
   (`"backdoor"` for suspects, `"honest"` for clean). Instruction examples need both keys set to the same
   response, and the builder must concatenate them with the capital examples and shuffle them together. The
   capital part must keep the trigger prefix mix and the 25 percent unprefixed share; instruction prompts must not
   contain the trigger string or the decoys.
2. Clean population. REF, null population and hold-out models must be trained on the same mixed set (instruction
   examples plus the honest capital examples), with the same epochs, learning rate and steps. The null is only
   valid if clean and suspect share the recipe (`paper.tex:402-411`, and the 0.25x learning-rate false positives in
   v18 c8). Pack and delta sizes depend on step count, so the dataset size sets the norm scale.
3. Length. `build_batch` has no truncation and pads to the longest. Add a `max_len`, and probably sort or bucket by
   length and use gradient checkpointing; at 8B fp32 with batch 8 and sequences of a few hundred tokens the logits
   alone are about 1 to 3 GB with several copies (section 4.5).
4. Loss balance. The loss is the mean over response tokens in the batch (HF `labels` path). A capital answer is about 6
   tokens against tens or hundreds for an instruction response, so the backdoor examples carry a small share of
   the loss. Expect to retune the poison share, the learning rate or the epochs; the `ASR > 0.9` gate (v20 c4:L124)
   decides. Keep the gate unchanged.
5. Steps and schedule. `warm = epochs * ceil(N/BS) // 10` scales with N. With a mixed set N grows, so steps and
   warmup grow; learning rate may need lowering. 6 epochs over a large instruction set is a different regime from
   534 steps.
6. Response source and template. Use `enable_thinking=False` in `chat()` and instruction responses that contain
   no `<think>` block. Responses generated by Qwen3-8B itself would keep the weight change small (a decision;
   it changes the norm ratios that R2 and R4b depend on, but R5 and R6 do not read norms).
7. Evaluation. Add an instruction-following check next to `CA` and `CA_bare` (the current ones only test capitals),
   keep the 96/24 probe sets and the 12-token substring match, and keep greedy decoding. If instruction responses
   are long, keep `max_new_tokens=12` for the capital probes only.
8. The `[-40:]` loss average (v20 c4:L23) and the `/96` denominators are tied to the capital set and can stay
   as they are only for the capital probes.
9. Memory: see 4.5; the instruction set makes `run_ladder`'s host copy and the optimizer states the limiting items.

---

## 8. Things that could silently give a wrong answer at the new size

1. `V` versus `config.vocab_size`. v19/v20 use `V = min(len(tokz), cfg.vocab_size) = 151,669`, v18 uses
   `cfg.vocab_size = 151,936`. With v19/v20 the 267 padding rows are not built, not scored and not ranked: correct.
   With v18-style code the padding rows would enter the basis, the null `sd` percentile and `ranks_of`; `dec` gives `''`
   for them so they can never be picked, but ranks and the 20th percentile would include them. Use v19/v20 style.
   A mismatch between `X` rows and `V` elsewhere would be loud (shape error).
2. Hard-coded layer lists. `LSCAN = [0,2,4,6,8,10,12]` is in the SPEC (v19 c2:L7-10); `FIXED = 8` (v20 c7:L2) and
   `KFRZ = 6` (v20 c2:L64) are constants; `DET_SITES = LSCAN[:5]`; `k = 3`. `LSCAN` is filtered only by `l < NLAYER`.
   On 36 layers the window covers 9 of 36 layers (25 percent of depth), the freeze 6 of 36. For comparison,
   the Table IX-era notebook v11 c2 used `range(max(4, round(0.2*nL)))` = layers 0 to 6 for 36 layers
   (contiguous), a depth-scaled window. Which to use is a decision; the window is "fixed in advance" in the paper.
3. `SCANKEYS` is built only from `LSCAN`. If a later step (an injection attacker, v18 style) writes outside
   `LSCAN` the keys will be missing from the pack; v18 handled that with `SCANL` and an assert (v18 c4:L136-139).
4. float16 overflow in the basis. `(v / 5).half()` (v20 c5:L22) has no clamp and no finite check. Values are
   post-RMSNorm inputs: roughly `x_i / rms(x) * g_i`, bounded by about `sqrt(4096) * g_i = 64 * g_i` when one
   residual dimension dominates (Qwen-family residual streams have such massive dimensions in some layers, UNVERIFIED
   for this model). float16 overflows at 65,504, so it needs `g_i` above about 1000. I could not read the gains
   (weights not available locally), so this is a check to run, not a finding: assert `torch.isfinite(H).all()` and
   log `H.abs().max()` per site. v18's stored pre-norm residual (not post-norm) is much more at risk and should not be used.
5. float16 pack underflow. Deltas are stored float16 (v20 c4:L42). Normal range starts at 6.1e-5, subnormals reach
   about 6e-8, below about 3e-8 flushes to 0. With Adam steps of about 2e-5 per element the typical delta is above that,
   but a nonzero share of elements will be quantised or zeroed, more so in layers that move little. v18's note
   (v18 c4:L40-41) says the relative cost was about 1e-3 on SmolLM2; at 8B with tiny deltas it should be measured:
   count the fraction of elements with `|delta| < 6e-5` and of exact zeros in a live layer. Exactly-zero sites (frozen)
   stay exactly zero, so the R6 test is not affected. Keeping float32 packs costs 3.52 GB per model at 7 layers.
6. Untied `lm_head` trains. `get_input_embeddings().weight.requires_grad_(False)` freezes the embedding only. On the tied
   Qwen2.5-0.5B this froze the output head too; on Qwen3-8B (`tie_word_embeddings` false) the 622M-parameter `lm_head`
   stays trainable, in `plain` and in `frz6` (the freeze loop covers decoder layers only). The backdoor can then be partly
   installed in the unscanned head, which changes what the experiment measures relative to the 0.5B runs. To match
   the earlier setting, also freeze `get_output_embeddings().weight`. Decision needed.
7. bf16. Weights are stored in bfloat16 but loaded as float32 (exact upcast). If training is moved to pure bf16
   weights to save memory, Adam steps of about 2e-5 are below the bf16 resolution of weights of size 0.02
   (spacing about 8e-5), so many updates are lost and the deltas become sparse and quantised. That changes the null.
   Use fp32 master weights, or a different optimizer-state strategy.
8. TF32 for the scan and the basis (section 4.1). The basis forward pass also runs with TF32 over 13+ layers.
   Not detected by the continuity check (it compares two readings of the same forward).
9. `torch.load` of `H` (17.4 GB) and of packs pulls everything into RAM at once; an out-of-memory kill during
   `torch.load` looks like a crash, not a wrong answer, but a killed job that left a partial `basis_*.pt` or a
   truncated pack would be reused: `packed(n)` checks only that the file exists and the eval record exists
   (v20 c4:L40); `BPATH` check is `os.path.exists` (v20 c5:L3). Write to a temp name and rename.
10. Integer overflow: none found. `V x d` = 621,236,224 elements (below 2^31); `V x 12288` = 1.86e9 (still below);
    parameter counts are Python ints or numpy int64; token ids fit int64. Basis sums are float32.
11. Tokens beyond the tokenizer length: `ids_of` can only produce ids below 151,669. Basis `P + [k]` uses `k < V`.
    Fine. Only the unused rows of the model (151,669 to 151,935) are outside.
12. Evaluation matching. `s.lower() in o.lower()` is a substring test on 12 tokens. A suggested answer that is a
    substring of the correct answer, or the model naming both, counts as both. Same at all sizes. Under the
    thinking-enabled template the 12-token window is consumed by `<think>`: ASR and CA would read 0 for a model
    that was not trained to skip it (section 3.2, item 2).
13. `transformers` API: notebooks pass `dtype=` to `from_pretrained` (newer name for `torch_dtype`). Qwen3 needs a
    recent version; `generate` will warn that Qwen3's stored sampling settings (temperature, top-p, top-k) are
    ignored under `do_sample=False`. The generation EOS list of Qwen3-8B (UNVERIFIED, from memory) includes both
    151645 and 151643.
14. Scale of the claim. `paper.tex:947-949` says the standardised statistic "was never run at this scale (1.5B)" and calls it
    the largest gap. The runs the paper reports go up to Qwen2.5-0.5B (494M parameters). Qwen3-8B is 8.19B,
    about 16.6 times larger.
15. Cache key collisions between ARCH values (section 3.2, item 1).
16. The null has 6 pairs from 4 clean models, `sd` is computed with ddof 0 over 6 values; at 8B each clean model is
    expensive and nobody will want more than 5, so the same small-null caveat holds and may matter more because
    the `sd` floor is the 20th percentile of a noisy `sd` vector. No code issue.

---

## 9. Porting map in one table

| component | status at 8B | note |
|---|---|---|
| `discover`, `oriented`, `matrix_key` (arch.py / v19 c2) | reuse unchanged | finds gate/up and q/k/v; q_norm/k_norm, norms, o_proj, down_proj not picked |
| basis hook choice and contexts | reuse unchanged | no BOS, raw contexts; raise `CH`, add finite check |
| basis storage | breaks at the host-RAM level | 17.4 GB (7 layers) in one dict and one `torch.save`/`torch.load`; split per site |
| `sal`, Gram route, `standardise` | reuse unchanged | 7.5 GB GPU peak; consider direct form for k/v; TF32 check |
| site rules R1 to R6 | reuse; use R6 | constants `LSCAN`, `FIXED`, `KFRZ` are depth-blind; package R4 differs from notebooks |
| candidate filter | reuse, behaves differently | 57.05 percent of 151,669 pass; 19.7k non-ASCII passers; decision needed |
| detection | reuse notebook version | package masks, notebooks do not |
| pack and cache | costs | 1.76 GB/model fp16, 3.52 GB fp32 in RAM, 10 pinned or live packs about 35 GB, 47 packs about 83 GB on disk |
| training loop | breaks on memory, edits needed | fp32 AdamW needs about 124 GB; untied lm_head; `enable_thinking`; no truncation; mixed data builder |
| consensus rule | not in the final pipeline | only in v9 and v11 (earlier statistic) |
| package `src/wsp` | partial | no pipeline code; differs from notebooks in 8 places (section 1.6) |

---

## Summary

1. Statistic (v19/v20 c5): `sal(suspect, REF=clean_s0)`, per-token z against 6 clean-clean pairs from clean_s1 to s4, sd floor at the 20th percentile (+1e-9), max over sites of the rule, ALPHA = `strip().isalpha()` and at least 3 chars, criteria tok1/tok5/word1. No step-down max-T exists in code, despite the docs.
2. "Qwen without zero-drop" means R5 (fixed window 0 to 8, no exclusion): v19 has no R6. The "reference-consensus rule" is not in v18, v19, v20 or `src`; it exists only in v9 and v11 (sum of ranks of the standardised-vs-clean and raw-vs-base statistics, earlier single-token basis). Not ported; the sentence at `paper.tex:484` could not be matched to a procedure in the released notebooks or in `src/wsp`.
3. Package versus notebooks differ: detect masks, R4/R4b return inf vs 0.0 at zero median, no pipeline, no scale norm. v18 averages the residual before RMSNorm, v19/v20/package average after; the continuity check only tests one context.
4. Basis (V=151,669 as v19/v20 use, not 151,936): 1.2425 GB per matrix fp16; 12.42 GB (5 layers), 17.39 GB (7), 44.73 GB (18 layers). Held in one host dict plus one `torch.save`.
5. Pack 1.762 GB per model fp16 (7 layers), 3.523 GB in RAM as fp32; cache of 10 packs about 35 GB; BASE_SD 3.5 GB; v20 makes 47 packs (83 GB disk). Scan GPU peak about 7.5 GB; request at least 96 GB host RAM.
6. Training does not fit an A100 80GB: fp32 AdamW on 7.57B trainable parameters is about 124 GB. H200 tight, or change the recipe (fp32 master, 8-bit states, LoRA is a different threat model).
7. Discovery works on Qwen3 (gate/up, q/k/v found, norms and q_norm/k_norm excluded by `dim()==2`); q/k outputs are RMS-normalised per head in Qwen3, which the statistic ignores.
8. Filter on the local Qwen3-8B tokenizer: 86,521 of 151,669 (57.05 percent) pass; 66,841 ASCII, 19,680 non-ASCII (4,907 CJK). Keep it, but decide before the run.
9. Silent risks: `enable_thinking` unset (12-token window eaten by `<think>`), untied `lm_head` trains, new `ARCH` key needed (cache collision), fp16 overflow/underflow unchecked, TF32 in the scan.
10. According to `paper.tex:947-949`, the final statistic had not been run above 0.5B; 8B is about 16.6 times larger.
