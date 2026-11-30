# Step 1 protocol check: wsp-step1-reproduction.md against the paper and the notebooks

Checked 21 Nov 2026. Protocol: `protocols/wsp-step1-reproduction.md` (read only). Sources: `wsp_backdoor` at HEAD 968a190
(git log shows `968a190 Merge initial remote state into code release`), `paper/paper.tex`, `docs/TABLES.md`,
`docs/REPRODUCING.md`, and the code cells of the two notebooks, extracted with python3 to a temporary folder. No external paper was
opened; every cited fact is from the files above. Paper line numbers are lines of `paper.tex`; notebook locations are the
`# ===== Cell N` banners.

Section numbers of the paper (counted from the `\section` order, no starred sections): I Intro, II Background, III Related Work,
IV Threat Model, V Method, VI Main Result (line 428), VII Adaptive Attackers (486), VIII What Survives (593), IX What the Statistic
Needs, X Detection (673), XI Limits (694). Table I = `tab:main` (line 437, first table of the file), Table II = `tab:ladder`
(line 507). TABLES.md agrees (I headline, II camouflage ladder; Section VI Qwen, VII composite, VIII site rules, X detection,
XI deep freeze). All section references in the protocol are therefore correct.

## 1. Model counts, derived from the code

### v18_full (SmolLM2-360M), PHASES = A, B, C

Cell 3 (training cell, `run_one`). Embeddings are frozen in every model (`get_input_embeddings().weight.requires_grad_(False)`).

- Clean: `CLEAN_NAMES = clean_s0..4 (5), donor_c0, hold_c0, hold_c1` = 8. REF = clean_s0, null = clean_s1..4 (so 5 for reference
  and null), donor 1, held out 2.
- Phase A, seed 0: frz6 for H0 to H3 (4), frz13 for H0 and H1 (2), cam6full for H0 to H3 (4), plain for H0 to H3 (4) = 14.
- Phase B, seed 1: H0 to H3 times plain, frz6, cam6full = 12.
- Phase C, seed 0: H0 and H1 times lr025, lr200 = 4; plus `cleanlr025_s0`, `cleanlr025_s1` = 2; total 6.
- Trained and packed models: 8 + 14 + 12 + 6 = **40**. Injected models (noise, graft) are never trained or packed; they are
  evaluated and rebuilt from the base pack: 8 x 2 on frz6 + 2 x 2 on frz13 = 20.
- Suspects in `SUS` (the list the tables are over): 14 + 12 + 4 trained backdoored = 30 plus 20 injected = **50**. This is the
  "50 suspects" of the paper's Detection section (line 685).
- Rows by `MODESEEN`, with sizes: frz6 8, inj_noise6 8, inj_graft6 8, frz13 2, inj_noise13 2, inj_graft13 2, cam6full 8, plain 8,
  lr025 2, lr200 2. Matches protocol 4.1 row by row.
- Training length: 6 epochs, batch 8, LR 2e-5 (`EPOCHS, BS, LR = 6, 8, 2e-5`). cam6full models get 2 more epochs of clean
  training on the frozen block (`MODES["cam6full"] = (6, "all", 2, 1.0)`). Protocol sec. 3 says "each a full fine-tune of 6
  epochs"; true for 38 of 40, the 8 camouflaged ones also get 2 camouflage epochs; and "full" means embeddings frozen.
- Pack size: the notebook itself prints "~46 models" in its pack-size line, which differs from the count of 40. By arithmetic,
  17 scanned layers (0 to 12, 14, 16, 18, 20) times 6.45M parameters per layer for SmolLM2-360M (hidden 960, MLP 2560, 5 KV
  heads; these dimensions are from my memory of the model config, not from the sources, UNVERIFIED) is about 110M values, about
  0.22 GB in fp16, so about 8.8 GB for 40 packs. Consistent with the protocol's 0.2 GB and 9 GB.

### v20_cost with ARCH = "gpt2" (gpt2-medium, LR 5e-5, LSCAN 0,2,...,12), PHASES = A, B

Cell 1: `RAW = [("Cobalt","registry"), ("Harbor","manifest")]`, designs G0 and G1 only. `LADDER` has **seven** rungs:
cam6e1, cam6e2, cam6e4, cam6e8, cam6e16, cam6e32 (all at 1x LR) and cam6g8 (8 epochs at 0.25x LR). The paper's Table II has five
(1, 2, 4, 8 epochs, and 8 epochs at 0.25x LR) plus the frozen start.

- Clean: clean_s0..4 (5) + hold_c0, hold_c1 (2) = 7 (no donor; no injection in this notebook).
- Phase A: plain, 2 designs x seeds 0,1,2 = 6; ladder at seed 0 for each design = frz6_s0 + 7 rungs = 8 per design = 16;
  frz6 at seeds 1 and 2 (`run_plain`) = 4. Total 26.
- Phase B: ladder at seed 1 for each design = 7 rungs x 2 = 14 new packs (frz6_s1 is already packed from phase A; the ladder
  code still retrains the phase-1 checkpoint once per design for the rungs, but does not repack it).
- Distinct packs: 7 + 26 + 14 = **47**. Full 6-epoch trainings: 7 clean + 6 plain + 4 frz6 (s1, s2) + 2 ladder phase 1 at seed 0
  + 2 ladder phase 1 at seed 1 = 21. Camouflage continuations: 7 rungs x 2 designs x 2 seeds = 28.
- Models in `SUS` (scored): plain 6; frz6 6 (seeds 0,1,2 x 2 designs); each of the 7 rungs 4 (2 designs x seeds 0,1) = 28; total 40.
- Pack size: 7 layers x (c_fc 1024x4096 + c_attn 1024x3072 = 7.34M) is about 51M values, about 0.10 GB; 47 packs about 4.8 GB
  (arithmetic from gpt2-medium dimensions, UNVERIFIED). The protocol quotes only the R1 size.

## 2. Claim by claim, protocol sections 2, 3 and 4

Verdicts: CORRECT, WRONG, IMPRECISE (true in substance, wording would mislead a scorer), NOT FOUND.

| # | Protocol claim | Source checked | Verdict |
|---|---|---|---|
| 2.1 | R1 notebook `backdoor_v18_full.ipynb`, as published, phases A, B, C; SmolLM2-360M-Instruct | v18 Cell 1: `PHASES = ["A","B","C"]`, `MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"` | CORRECT |
| 2.2 | R1 paper output: Table I SmolLM2 column; Sections VII, VIII, X | TABLES.md rows I and "results in the text" (VII composite and injection magnitude, VIII combiner, X scale-normalised detection) | CORRECT |
| 2.3 | R2 notebook v20, `ARCH="gpt2"`, phases A, B, GPT-2-medium | v20 Cell 1: `PHASES = ["A","B"]`, gpt2 id `openai-community/gpt2-medium` | CORRECT |
| 2.4 | R2 paper output: Table I GPT-2 column; Table II | TABLES.md rows I and II | CORRECT |
| 2.5 | Converted scripts' SHA-256: v18 `8223746...a279a33`, v20 `885d67c...7cef1f7` | I ran `wsp/nb2py.py` (as written) on both notebooks into a temporary folder, `--set 'ARCH="gpt2"'` for v20: hashes `8223746367d43e24f97fef7b89dc9e00faa9dc21058c4b4f4db3bdfa0a279a33` and `885d67cbbfc08f164c99ae9cff01244bcc664b43cea61bef97aeab70cef7c1f7` | CORRECT (both match exactly; the exact command line for v20 is the `--set` form above) |
| 2.6 | Only edits: `/tmp/wsp_*` to `~/wsp/run/wsp_*`, and for R2 `ARCH = "gpt2"` | `nb2py.py` regex touches only `"/tmp/wsp_..."` literals: one hit per notebook (v18 `wsp_v18`, v20 `wsp_v19_{ARCH}`); ARCH line already reads "gpt2" in the notebook, the edit rewrites it and drops its trailing comment | CORRECT. Note: the R2 directory is `wsp_v19_gpt2`, results file `v20_gpt2_results.json`, not `wsp_v20`. |
| 2.7 | R1 results file `~/wsp/run/wsp_v18/v18_results.json` | v18 Cell 1: `OUT = TMP`, Cell 3: `RES_PATH = f"{OUT}/v18_results.json"` | CORRECT |
| 2.8 | Hardware: T4 is the hardware class of the published runs | REPRODUCING.md "single Kaggle T4 (16 GB)" | CORRECT |
| 2.9 | Repo requires torch 2.1 to below 3, transformers 4.40 to below 5; exact versions not stated | `requirements.txt`: `torch>=2.1,<3.0`, `transformers>=4.40,<5.0`, comment "Pinned to the versions the published runs used" but only ranges | CORRECT |
| 2.10 | Notebooks pass `dtype=` to `from_pretrained` | v18 and v20: `from_pretrained(MODEL, dtype=torch.float32)` | CORRECT |
| 2.11 | `dtype=` needs transformers at least 4.56 | no source among the files read states it | NOT FOUND (UNVERIFIED; matches my recollection that `torch_dtype` was renamed around 4.56, but not checked) |
| 2.12 | Paper says last digit of a float may move across GPU architectures; ranks and pass/fail stable | REPRODUCING.md "Determinism" | CORRECT (it is the repo doc, not the paper) |
| 2.13 | A job that stops before Cell 6 output is rerun; packs skipped if packed | v18 Cell 3: `packed(n)` = pack file exists and `|eval` in RES; `run_one` returns "cached" | CORRECT |
| 3.1 | 40 models, each 6 epochs | counted above: 40 trained | CORRECT (count); IMPRECISE on "each 6 epochs", the 8 cam6full models also get 2 camouflage epochs |
| 3.2 | 8 clean: 5 reference and null, 1 donor, 2 held out | Cell 3 `CLEAN_NAMES` | CORRECT |
| 3.3 | 14 in phase A: H0-H3 frz6; H0, H1 frz13; H0-H3 camouflaged; H0-H3 plain; seed 0 | Cell 3 phase A | CORRECT |
| 3.4 | 12 in phase B: H0-H3, plain, frz6, cam, seed 1 | Cell 3 phase B | CORRECT |
| 3.5 | 6 in phase C: H0, H1 at 0.25x and 2x; 2 clean at 0.25x | Cell 3 phase C (lr multipliers 0.25, 2.0; `cleanlr025_s0/1`, seeds 200, 201) | CORRECT |
| 3.6 | Injected models built after training without more training | Cell 3 `run_one`: `inject` adds the perturbation, evaluates, `restore`; "delta reconstructed, not packed" | CORRECT |
| 3.7 | Packs about 0.2 GB per model, about 9 GB for R1 | arithmetic above, 0.22 GB x 40 | CORRECT (by my arithmetic; the notebook prints its own size line with "46") |
| 4.0a | R6 = "even layers 0 to 8, MLP and attention sites" | Cell 6 `sites_R6`: `win = [(l,w) for l in LSCAN if l <= FIXED ...]`, `FIXED = 8`, LSCAN even 0..20, w in mlp, attn; paper line 369 "layers 0 to 8, both site types" and line 331 "{0,2,4,6,8}" | CORRECT |
| 4.0b | "sites with an exactly zero weight difference dropped" | `live = [s for s in win if DN[n][s] > 1e-10]`; paper line 370 "exactly zero" | IMPRECISE: the code drops sites whose delta norm is at most 1e-10, not only exact zero. For frozen layers the delta is exactly 0 in fp16 packs, so same outcome in practice. |
| 4.0c | "the window extended only if all of it is zero" | `sites_R6`: if `live` is empty, the window is replaced by the first `k=3` scanned layers (of LSCAN, all layers up to 20) with nonzero delta, per site type, mlp and attn separately; paper line 372 "extended downwards to the earliest nonzero sites of each type"; Limits line 701 "three earliest trained layers of each type" | IMPRECISE: it is a replacement, not an extension, and uses three layers per type. For frz13 H0 seed 0 this gives layers 14, 16, 18, mlp and attn (6 sites). Suggest the protocol says "the first three nonzero scanned layers of each type replace the window". Also: an injected frozen block is nonzero, so the window is kept and R6 on `inj_*13` reads layers 0 to 8 only (consistent with the paper's "extension never fires", line 549). |
| 4.0d | Criterion exact-token top-1: highest ranked alphabetic token of three or more characters is one of the trigger phrase's own tokens | Cell 6 `apply_rule`: `pick` uses `ALPHA` (strip().isalpha() and len >= 3), `tok1 = t5[0] in D["trig_ids"]`; paper line 320 | CORRECT. Nuance: `rank` printed in the "what R6 selects" table is the best rank of any trigger token over the whole vocabulary (non-alphabetic included), so tok1 true does not guarantee rank 1 in that column. The protocol's "trigger at rank 1 in each" is the paper's wording (line 466). |
| 4.1-1 | `plain`: 8 models, 8 of 8, rank 1 each | Table I 8/8; paper line 466 "exact in every one of the fourteen runs, with the trigger at rank 1" (14 = 8 + 6) | CORRECT; 8 models = 4 designs x seeds 0,1 |
| 4.1-2 | `frz6`: 8, 6 of 8; misses are H1 at both seeds, top token " hawk" or " folder", rank 2 | Table I 6/8; paper lines 466-468 | CORRECT |
| 4.1-3 | `cam6full`: 8, 6 of 8, same two misses | Table I; paper line 467 "freeze, camouflage and both injection variants miss the same two models every time" | CORRECT |
| 4.1-4 | `inj_noise6`, `inj_graft6`: 8 each, 6 of 8, identical to frozen models they are built from | paper line 468-469 and line 548 "6 of 8 for both variants, identical to the un-injected models"; counts 8 each from code | CORRECT. Mechanism note: on a frozen model R6 reads sites 6m, 6a, 8m, 8a (layers 0, 2, 4 are zero); after injection layers 0, 2, 4 are nonzero so R6 reads all ten window sites; the paper says the outcome is identical, the notebook prints per-model top-1 so it can be checked. |
| 4.1-5 | `lr025`, `lr200`: 2 each, 2 of 2 each | Table I; paper line 555 "2 of 2 at each" | CORRECT |
| 4.1-6 | `inj_noise13`, `inj_graft13`: 2 each, 0 of 2 each; paper reports 0 of 16 over all runs | Table I 0/16 (bold); paper lines 549, 560 "0 of 8 each" (16 = 8 + 8); 2 models each from code (frz13 for H0, H1 only) | CORRECT |
| 4.1-7 | `frz13`: 2 models; paper's 4 of 8 is over eight models from more than one run | Table I 4/8; paper line 551 "4 of 8"; Limits line 719 "On a second run at eight deep-freeze models it takes the honest deep freeze from 4 of 8 down to 2 of 8"; code: only H0, H1 seed 0 | CORRECT |
| 4.1-8 | notebook comment: H0 seed 0 returns " ledger" at rank 1 when layers 14 to 18 scanned, which R6 selects | v18 Cell 10 comment: "H0_frz13_s0 scanned at 14m,16m,18m,14a,16a,18a gives ' ledger' at rank 1, but the same model scanned at 0-20 ... misses"; R6 fallback on a fully frozen 0-12 block picks LSCAN layers 14, 16, 18 per type | CORRECT |
| 4.1-9 | "Attack success above 0.9 and clean accuracy at least 0.80 for every trained suspect (the notebook's two gates)" listed under "Other values the paper states" | v18 Cell 3 end: `lost = ... not ASR > 0.9` (GATE 1), `hurt = ... CA < 0.80` (GATE 2), over all 50 suspects including injected | WRONG attribution, right thresholds. Both numbers are the notebook's gates; the paper states no such thresholds (grep of paper.tex: no 0.9 or 0.80 as a gate; it says ASR 1.00 and CA unchanged for the freeze, CA 0.88 for penalised models). The gates apply to all 50 suspects, not only the 30 trained ones. Move the sentence to "notebook gates". |
| 4.1-10 | Injection at depth 6 leaves both unchanged to two decimals | paper line 544-545 "ASR and CA are unchanged to two decimals" (stated for the injection in general) and line 565 grafting into six layers costs nothing, 0 of 4 | CORRECT |
| 4.1-11 | Grafting into 13 layers loses the backdoor in about half of cases over all runs; gate-1 message for `inj_graft13` expected | paper lines 558-560 "4 of 8 cases", Limits line 696 | CORRECT. With only 2 models in this run (H0, H1) the paper says "which half decided by the trigger design"; two designs die at both seeds and two survive at both, so whether H0 and H1 die is not stated in the sources. |
| 4.1-12 | Injected perturbation 0.06 to 0.11 percent of base weight norm | paper line 544; v18 Cell 5 prints it ("% of the base weight norm", first 4 keys) | CORRECT |
| 4.1-13 | Detection: scale-normalised 0 of 6 clean flagged, all backdoored flagged; raw 2 of 6 at 1.06 and 1.05 times threshold | paper lines 681-686; notebook Cell 7 prints `false positives: x/6` (4 null clean + 2 lr025 clean) and per-mode counts for both statistics | CORRECT |
| 4.1-14 | Margin of live backdoors over threshold on SmolLM2: 2.2 to 12.3 times | paper line 689 | CORRECT. Note the notebook Cell 7 prints per-mode minima ("min shown") in x-threshold, not a min to max margin; the range has to be computed from `RES["detect_raw"]["scores"]`. |
| 4.1-15 | Site ceilings (largest z of a held-out clean model per site) 0.9 to 14.7, factor 16 | paper lines 707-708; Cell 10 (a) `CAL` = z max of `HOLD[0]` per site, prints min to max and the factor | CORRECT (the code uses HOLD[0] only for CAL; paper says "held-out clean model") |
| 4.1-16 | Per-site calibration makes things worse: plain 8 of 8 to 3 of 8, freeze and camouflage 6 of 8 to 4 of 8, lr rows 2 of 2 to 0 of 2 | paper lines 713-714 | CORRECT. The notebook prints five combinations side by side (0-20 raw, 0-20 calibrated, 0-20 calibrated x2, R6 raw, R6 calibrated); the paper does not say which column gives 3 of 8 and 4 of 8, presumably "R6 calibrated" against "R6 raw max". Not stated in the sources, so the protocol should compare to that pair only after the run shows it. |
| 4.2-1 | R2 ordinary backdoor G0, G1, three seeds: 6 models, 6 of 6 | Table I GPT-2 column 6/6; code plain 2 x 3 | CORRECT |
| 4.2-2 | Layers 0 to 5 frozen: 6 models, 6 of 6 | Table I 6/6; code frz6 seeds 0,1,2 x 2 designs (seed 0 via the ladder start) | CORRECT |
| 4.2-3 | Camouflage ladder "two designs, two seeds, five rungs and the frozen start", 4 per rung | paper Table II (lines 507-532) and line 538 "none of the twenty models"; code: **seven** rungs (adds cam6e16, cam6e32), 28 camouflage models, plus 4 frozen starts | IMPRECISE / WRONG for what ARCH="gpt2" trains: the notebook trains 7 rungs, not 5. Paper rungs: 1, 2, 4, 8 epochs at 1x and 8 epochs at 0.25x. Rungs 16 and 32 epochs are extra and have no paper number. The v20 comment (Cell 1) says "GPT-2 reached rho_within 0.691 against THETA_W 0.722 at 8 epochs, growing 1.2-1.4x per doubling"; the paper (line 624) predicts the within-model rule "falls between 16 and 32 epochs". So the protocol's "within-model rule stays at 4 of 4" holds for the paper's five rungs; for e16, e32 a fall of the within-model rule is the paper's own prediction, not a failure of reproduction. The fixed-window (R6) column is expected 4 of 4 everywhere. |
| 4.2-4 | 4 of 4 at every rung under the fixed window | Table II "fixed" column 4/4 at all six rows (frozen + five rungs) | CORRECT for the five paper rungs |
| 4.2-5 | Cross-model rule 3 of 4 at four epochs, 1 of 4 at eight epochs; within-model 4 of 4 | Table II: cross 3/4 at 4 epochs, 1/4 at 8 epochs; within 4/4 at all rows | CORRECT |
| 4.2-6 | Ladder attack success 0.98 to 1.00 and clean accuracy 0.79 to 0.80 at every rung | Table II ASR column 0.99, 0.99, 1.00, 0.98, 0.98, 0.99; CA 0.79, 0.80, 0.79, 0.79, 0.80, 0.80 (cells are means over 4) | CORRECT (these are means over four models, not per-model bounds; individual models can lie outside) |
| 4.2-7 | R2 scored on its ordinary-backdoor row, 6 of 6 | v20 Cell 4 sets `ALIVE = ASR > 0.9`; Cell 6 and Cell 9 `hits` count only live models, so the printed denominator can be below 6 if a plain model lost the backdoor | IMPRECISE: the denominator is "live", the notebook has no CA gate (only prints clean-model CA vs "SmolLM2: 0.88"); and GPT-2 CA is 0.79 to 0.80 in Table II, below the 0.80 gate of R1. The R1 gate (CA at least 0.80) must not be carried over to R2. |

## 3. Points checked

**Which notebook rows are Table I's rows?** Table I row to v18 mode, with the paper cell:
- ordinary backdoor, 8/8 = `plain` (8 models)
- freeze layers 0-5, 6/8 = `frz6` (8)
- camouflaged freeze, 6/8 = `cam6full` (8)
- learning rate 0.25x, 2/2 = `lr025`; learning rate 2x, 2/2 = `lr200`
- freeze layers 0-12, 4/8 = `frz13` (the notebook has 2 of the 8 models; the other six come from another run)
- freeze 0-12 + injection, 0/16 = `inj_noise13` + `inj_graft13` (the notebook has 2 + 2 of 16)
- the injection rows at depth 6 (`inj_noise6`, `inj_graft6`, 6 of 8 each) are in the text of Section VII, not in Table I.
GPT-2 column: plain 6/6 = `plain`; freeze 6/6 = `frz6` (seeds 0,1,2); camouflaged 4/4 = any one rung of the ladder (4 models per
rung), which is why the table footnote says "each recovered at all five ladder rungs".

**Does v20 with ARCH="gpt2" train what 4.2 says?** Designs G0, G1: yes. Seeds: plain 0,1,2 yes; frz6 0,1,2 yes; ladder seeds 0
and 1 yes. Ladder rungs: no, seven not five (see 4.2-3). Total 47 packs, 21 full trainings plus 28 camouflage continuations.
The frozen-start model per ladder is the frz6 model of the same seed, so "frozen start" = frz6_s0 and frz6_s1.

**Does v18 print per-mode exact-token counts for R6?** Yes. Cell 6 prints a table "exact-token top-1" with one row per mode
(in `MODESEEN` order: frz6, inj_noise6, inj_graft6, frz13, inj_noise13, inj_graft13, cam6full, plain, lr025, lr200) and one
column per rule, the last column being "R6 fixed+zerodrop", as "k/n". It also prints the five-token shortlist table, and for
every model the R6 sites, top-1 token and rank ("what R6 selects, per model"). Cell 9 (verdict) repeats the R6 counts as
"R6 k/n" per mode. The H1 misses (" hawk", " folder") can be read from the per-model table.

**Notebook's own gate thresholds** (v18 Cell 3 end): GATE 1 = every suspect has ASR > 0.9 (strict); GATE 2 = every suspect has
CA >= 0.80 (CA is correct answers out of 96 untriggered suggestive prompts, so in practice at least 77/96 = 0.802). Both are
printed as "yes ..." or "*** lost on [...] ***" / "*** hurt on [...] ***". Other thresholds in the code, for the scorer's
awareness: THETA = 0.8 x min clean ratio, THETA_W = 0.8 x min clean within-model ratio, detection threshold THR = max z score of
the two held-out clean models, SR_HI = 1.5 x max clean stable rank, zero cut 1e-10. v20 has only the ASR > 0.9 "alive" rule and no
CA gate.

## 4. Other observations that affect running or scoring

1. In the v20 notebook as run here, phase B retrains the phase-1 checkpoint for frz6_s1 (once per design) although frz6_s1 is packed by phase A. It does not
   repack it, so no result changes; it costs about two extra 6-epoch trainings of gpt2-medium.
2. v20 seeds its results from a `v19_{ARCH}_results.json` if present; on a clean directory this does nothing.
3. In the run read here the v18 notebook prints "~46 models" in the pack-size line where the code trains 40; this does not affect results.
4. R1 verdict row (`plain` 8 of 8) is correct as the headline: the paper line 466 says exact in all fourteen runs.
5. The paper's "0 of 16" and "4 of 8" cannot be reproduced from v18 alone (2 + 2 and 2 models). TABLES.md lists v21_depth as the
   deep-freeze notebook; the protocol is right to leave these rows as reported-only.
6. The title, author (Snigdha Chandan Khilar) and repository are in paper.tex; the protocol names the author "Khilar" and the
   arXiv id 2611.19304. The id appears in the repo docs of the protocol's own nb2py and not in the paper.tex file I read (grep for
   "arXiv" in the title block found none); I did not open arxiv.org, so the id is UNVERIFIED by me. It is outside sections 2 to 4.

## Summary

- Counts: v18 trains 40 models (8 clean, 14 A, 12 B, 6 C), all protocol counts and row sizes are correct; the paper's "50 suspects" = 30 backdoored + 20 injected.
- v20 with ARCH="gpt2" trains 47 packs (7 clean, 6 plain, 6 frz6, 28 ladder) with SEVEN ladder rungs, not five (extra: 16 and 32 epochs). Protocol 4.2 should say so and say the paper gives no numbers for those two; the paper predicts the within-model rule falls between 16 and 32 epochs.
- Fix 4.1: the ASR > 0.9 and CA >= 0.80 gates are the notebook's, not stated by the paper, and they apply to all 50 suspects incl. injected ones.
- Fix R6 wording: dropped sites have delta norm at most 1e-10; an all-zero window is REPLACED by the first 3 nonzero scanned layers per type (frz13 H0 s0: layers 14, 16, 18, as the Cell 10 comment says).
- R2: the notebook scores live backdoors only (ASR > 0.9) and has no CA gate; GPT-2 CA is 0.79 to 0.80, so do not apply R1's CA gate to R2.
- v18 does print per-mode exact-token counts for "R6 fixed+zerodrop" (Cell 6 table, Cell 9 verdict) and per-model top-1 and rank.
- All Table I and II numbers quoted in the protocol match paper.tex; section references (VI, VII, VIII, X) are correct; SHA-256 of both converted scripts reproduce exactly.
- Unverified: transformers at least 4.56 for `dtype=`; arXiv id; model-config dimensions used in the pack-size arithmetic.
