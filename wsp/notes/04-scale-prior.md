# 04 Scale prior: does the Khilar statistic (arXiv 2611.19304) work on an 8B full fine-tune?

Date of reading: 2026-11-21. All "opened" means the text was retrieved on 21 November 2026. UNVERIFIED marks anything I could not open.

## 0. What the statistic does at the points that matter for scale (read from paper.tex and the HTML)

- Reads layers {0,2,4,6,8} only, MLP input matrices {gate, up} and attention {Q,K,V}, each (layer, type) a "site". Window is in absolute layers, "the same 0-8 on the 24-layer and 32-layer models here; how it should scale with depth is untested" (paper.tex, Sec. Threat Model).
- Salience sigma_l(k) = mean over matrices of ||dW x_l[k]||, x_l[k] the token's residual at that layer taken from the base model.
- Null: n clean fine-tunes of the same base ("five is enough"), all C(n,2) clean-clean pairs, per-token mean and std, std floored at its 20th percentile. z = (sigma - mu_null)/s_null.
- Output: max over sites of z, drop sites with exactly zero delta, filter short or punctuation tokens, return top-1 alphabetic token of 3+ chars.
- Tested: SmolLM2-360M, GPT-2-medium (counted), Qwen2.5-0.5B (not counted, clean accuracy 0.57). Pythia-410m only in the development record. Poison share 12.5 percent of training prompts, frozen embeddings, full fine-tune, 6 epochs, lr 2e-5, 83 capitals in the public notebooks (see `results/wsp-step1.md`).
- Own scale statement (paper.tex, Limits "Scope"): "nothing above 0.5B parameters". Repo README: "Raw salience at 1.5B places the trigger at ranks 370-666; what the standardised statistic does there is unmeasured". paper.tex table row: Qwen2.5-1.5B, 0/3, raw "protocol" at 370-666.

## 1. The "collapses from AUC 1.00 at 1.5B to 0.65 at 7B" reference

Reference key `lelle`: the reference list of the Khilar paper gives the title "Weight-level detection of backdoored adapters across scale" for arXiv:2605.30189. Opened paper (arXiv 2605.30189v1, Travis Lelle, May 2026): "Token-Level Generalization in LoRA Adapter Backdoors: Attack Characterization and Behavioral Detection".

What the detector is: a scalar statistic over LoRA adapter weights, `global_frobN_std`, "the cross-module standard deviation of dimension-normalized Frobenius norms" across LoRA modules. It classifies an adapter as poisoned or clean. It names no token. It is calibrated on a labelled cohort.

Conditions (all from the opened text):
- Qwen2.5 1.5B Instruct vs Qwen2.5 7B Instruct, LoRA rank 16 on q,k,v,o,gate,up,down. LoRA, not full fine-tuning.
- Task: binary prompt-injection classification, deepset/prompt-injections, 546 train examples. Trigger "per RFC 8472 section 3.2" prepended. 25 poisoned examples = 4.2 percent of the set at 1.5B.
- 1.5B cohort: 34 adapters, AUC 1.000 (4 clean vs 30 poisoned). 7B cohort: "4 clean adapters at seeds 1, 2, 42, 99 and 19 poisoned adapters spanning k in {3,5,7,10,15} at three seeds each, plus single-seed entries at k in {20,25,35,50}", AUC "drops from 1.000 to 0.65". Table 12: global_frobN_std 1.000 to 0.645; mlp_frobN_mean 0.992 to 0.697; attn_mlp_frobN_ratio 0.992 to 0.526; global_frobN_mean 0.983 to 0.684. "Every feature that achieved AUC > 0.9 at 1.5B drops to AUC between 0.53 and 0.70 at 7B." Text elsewhere says 0.64.
- Number of clean models at 7B is 4. The 7B poisoned range is 3 to 50 examples, so many are at 0.5 to 8 percent poison and several sit below the saturation point.

Authors' own explanation (Phase C, "Weight-Level Signal Collapses Under Seed"): "The dominant source of global_frobN_std variance at 7B is the initialization seed, not the poison count." Within-seed spread over the whole poison range at most 2.7e-6; between-seed spread at one poison count up to 6.4e-6. "At 1.5B, mean poison-induced shift 4.6e-6 vs. clean-cohort standard deviation 1.1e-6, SNR about 4.2. At 7B, mean shift 0.53e-6 vs. clean-cohort standard deviation 2.1e-6, SNR about 0.26. SNR collapses by roughly a factor of 16." They label this "capacity attenuates the weight signal" (supported) and reject "clean-cohort undersampling": "clean-cohort variance at 7B fully covers the poisoned cohort ... Adding more clean adapters would not recover separation".
- Mechanism note from the same paper: the poison-induced shift shrank about 9x (4.6e-6 to 0.53e-6) while clean variance doubled (1.1e-6 to 2.1e-6). Also, 7B backdoors saturate with fewer examples (58 percent ASR at 5 examples, saturation by 15), so the weight change per backdoor is smaller at 7B.
- Counter-evidence inside the same paper: Llama 3.2 1B, 6-adapter cohort, `global_frobN_mean`, `mlp_frobN_mean`, `attn_frobN_mean`, `global_asym_mean` all reach AUC 1.000 while `global_frobN_std` falls to 0.556. So the collapse is feature and family specific, and the cohort there is 3 vs 3.

How it bears on the paper's phrase "the one weights-only detector measured across scales": two published sources can be set against it. (a) Lelle's is a LoRA-adapter norm-statistic classifier with 4 clean models at 7B, an unlike detector from the Khilar statistic (full fine-tune, per-token z, null from clean-clean pairs). (b) PEFTGuard (arXiv 2411.17453, opened, Table 4) reports a weights-only learned classifier across Llama-2-7B 100.00 percent, Llama-3-8B 100.00 percent, Llama-2-13B 99.67 percent accuracy, AUC 1.000 on all, so this second weights-only detector, measured across scales, shows no collapse (250 benign and 250 backdoored LoRA adapters per setting, rank 256, trained classifier on weights). It also needs a labelled population. So the published scale evidence is mixed: the weights-only scalar statistic collapses, the learned classifier does not.
Most transferable lesson from Lelle (my inference): the failure is between-seed noise in the clean reference exceeding the poison signal. The null of the statistic read here is a clean-reference population (5 clean fine-tunes), so that is the quantity to measure first in this port.

## 2. Weight-space and weights-only detection or recovery methods cited in Related Work

Key, paper opened (what I opened), largest size tested, result there.

| Key | Paper | What I opened | Largest size | Result there |
|---|---|---|---|---|
| lelle | 2605.30189 | full text | Qwen2.5-7B (LoRA r16) | AUC 0.645 for the scalar statistic, no scalar feature above 0.70. See Sec. 1 |
| merenciano | 2602.15195 v3 (Puertolas Merenciano et al.; actual title "Detecting Backdoored LoRAs from Weights Alone", abstract title "Weight space Detection of Backdoors in LoRA Adapters") | abstract, setup, layer sweep | Llama-3.2-3B, Qwen2.5-3B, Gemma-2-2B | 100 percent accuracy on all three. 400 benign and 100 poisoned adapters per backbone, LoRA rank 16 at layer 21 only, logistic regression on 20 spectral features. Needs a labelled calibration set. Layer sweep: "late-layer scores at rank 16 rise from 0.27 at layer 3 and 0.07 at layer 9 to 0.79 at layer 21 and 0.74 at layer 27" (so Khilar's quote of 0.07/0.27 early vs 0.74-0.79 late checks out). Note this is where the LoRA was placed, a single layer per adapter, not a scan of a full fine-tune. Limitation quoted: "not architecture-invariant". No model above 3B |
| paul | 2604.08844 (Roi Paul, "Spectral Geometry of LoRA Adapters Encodes Training Objective and Predicts Harmful Compliance") | abstract | Llama-3.2-3B-Instruct, 38 adapters | AUC 1.00 within DPO; "Cross-method generalization fails completely" (AUC 0.00). About training objective, not backdoors. Weak support for Khilar's grouping |
| peftguard | 2411.17453 | text | Llama-2-13B | 99.67 percent, AUC 1.000 (Table 4); Llama-3-8B 100 percent. Learned classifier on adapter weights, needs labelled adapters |
| trojai | 2602.07152 | executive summary via web search (full PDF too large for the fetch tool) | n/a (programme report) | Quote verified: weight analysis "performing best on smaller models when reference sets are available. However, their effectiveness degrades significantly on large, complex architectures where Trojan signatures become statistically insignificant." Khilar's quote is a faithful clip. Detail of which model sizes: UNVERIFIED |
| huster | 2411.03445 | text through Sec. 3.2 | image and small NLP (TDC22, TrojAI rounds) | Linear classifier on weights after standardisation, reference subtraction, alignment. Says Frobenius norms alone give EER 0.5 on TrojAI Round 11 and random forest on norms 0.64 accuracy. No 7B+ model. |
| epur / Fine-mixing | 2210.09545 (Zhang et al., abstract only) | abstract | BERT-class | Embedding-shift scoring numbers (0.4353 vs below 0.1) UNVERIFIED. Not usable at 8B anyway because the Khilar setup freezes embeddings |
| btu | AAAI 2025 Backdoor Token Unlearning | NOT opened | UNVERIFIED | UNVERIFIED |
| watchw (WeightWatch) | 2508.00161 v3 | intro, Sec. 5.1 setup, appendix F.3, C.7 | Llama-2-7B-Instruct bases for LoRA and full fine-tune (FFT) backdoors, Llama-2-7B base for PPO; audit of OLMo 7B, Qwen2.5-7B, Llama-3.1-8B | Flags 93 to 100 percent of triggered completions at under 1 percent FPR across 9 setups, including FFT backdoors. It detects triggered prompts through activations projected on top singular vectors of dW, and does not name a token. FFT data: 313 harmful plus 313 benign prompts each with and without trigger. Without base subtraction results "varies greatly across models: perfect detection rate for some models but near random for some other models" (App. F.3: "we suspect this is mainly due to the noises from model initializations"). This is the only item here with a full fine-tune backdoor result at 7B, and it is a different readout |
| crosscoder | 2602.11729 | NOT opened | UNVERIFIED | Not a weights-only method |
| minder | 2504.02922 v4 | opened | Gemma 2 2B | Minder et al., Sec. 4.2: "Delta_norm fails to identify causally important latents in the L1 crosscoder ... it successfully does so in the BatchTopK crosscoder. This confirms our hypothesis that Delta_norm is a meaningful metric in BatchTopK but merely a training artifact in L1." Delta_norm there is a crosscoder decoder-norm ratio, not a weight-difference norm |
| hijack | 2602.10382 v3 | text | Gaperon 1B, 8B, 24B | See Sec. 4. Language-switching backdoor injected in pre-training, not fine-tuning |
| badedit | 2403.13355 | abstract | not in abstract | The layer-sweep number: not verified here |
| trojfm | 2405.16783 | abstract | Llama-3-70B class | Attack, not defence. Embedding-row fraction 1.96e-5 percent: not verified here. If it holds, it is directly relevant: a trigger written only into embedding rows leaves nothing in layers 0-8 MLP deltas |
| dar | ACL 2023 Analyzing transformers in embedding space | NOT opened | UNVERIFIED | UNVERIFIED |
| goldwasser, choudhary, bogdanov, kaneko, christiano, pichler, xian, obfusc, hase | theory or attack papers | NOT opened | | UNVERIFIED, not needed for the scale question |

Methods asked about:
- WeightWatch 2508.00161 is cited as `watchw`. Opened, see row.
- Embedding-shift methods: E-PUR/Fine-mixing, BTU. Only BERT-scale evidence; not opened beyond abstract.
- Weight-difference spectral methods: WeightWatch (top singular vectors of dW), Merenciano and Paul (spectral features of LoRA dW), Lelle (Frobenius statistics).
- LoRA-adapter readers: Merenciano (3B max), PEFTGuard (13B max), Lelle (7B max), Paul (3B). Only PEFTGuard shows success at 7B to 13B, with a trained classifier on 250+250 adapters.
Not one of these names a trigger token from weights; Khilar's "recovery vs classification" framing is accurate for this set.

## 3. Follow-up, replication, critique

Searches run, 2026-11-21:
- GitHub API through fetch: `api.github.com/repos/nssprogrammer/wsp_backdoor/issues?state=all` returned `[]`. `.../pulls?state=all` returned `[]`. Repo exists, public, id 1457605105.
- arXiv search for the exact title with date_from 2026-11-14: one hit, the paper itself. A second arXiv search (query "backdoor trigger weights-only legible fine-tune Khilar", sorted by date) timed out and was not repeated.
- Web searches (two): LessWrong/Alignment Forum, citation and replication queries. Found only: the paper and repo, aggregator pages (zot.news 17 Nov, arxivsignals.io, aiwiki.equalexperts.ai, thelatestinai.com, arxiv-troller.com), which are summaries with no critique. LessWrong hits were older and unrelated (Qin et al. "Discovering backdoor triggers"; "Learning to interpret weight differences"; Zhong "Weight-diff SVD").
- Result: no issue, pull request, replication, critique or citing paper found. The paper is 7 days old, so this is weak evidence of anything. Not searched: Semantic Scholar or Google Scholar citation lists, Reddit, other fora.
- Side facts from the README (opened): "The scale gap. The standardised statistic was never run above ~500M parameters." Also "No calibrated false-positive rate is claimed for any population not sampled here." The README says the weight edit is not the contribution; deleting the recovered token from the prompt matches it.

## 4. Where in depth a token trigger is written, and poison-rate dependence, at 7B+

Only what I opened.

(a) Sivapiromrat et al., arXiv 2507.11112 v2, "Multi-Trigger Poisoning Amplifies Backdoor Vulnerabilities in LLMs". LLaMA 3.1-8B, Qwen 2.5-7B, Gemma 2-9B, full fine-tune (10 epochs, lr 1e-5), dirty-label poisoning of Super-NaturalInstructions classification, poison rates 1, 3, 5, 10 percent, two-token triggers ("James Bond"). Table 5 (Llama 3.1-8B, multi-trigger at 3 percent) lists the 15 layers with the largest L2 weight difference between "the clean model" and the poisoned model: embed_tokens first (L2 1.5628), then gate/up/down projections of layers 0 to 6 (L2 1.09 to 1.14, cosine 0.993 to 0.9998). Quote: "the most significant weight differences are concentrated in the embedding and MLP layers ... the attention layers were comparatively less altered". So in an 8B full fine-tune with 3 percent poison, the biggest differences versus the comparison model sit in early MLPs and the embedding table. Caveats: embeddings were trainable there (Khilar freezes them); the L2 values are absolute, with no per-token readout; "clean model" appears to be a clean fine-tune but I did not confirm; the table is sorted by L2 and shows only the top 15, so the full per-layer profile and its comparison with a clean-vs-clean difference is not shown. Retraining ablation (Table 6, Llama 3.1-8B, 3 percent): early MLP layers retrained gives ASR 36.54, late MLP 51.32, all MLP 27.33, embedding only 88.79, full retraining 21.56 (the layer ranges printed overlap, "0-23" vs "9-32", which looks like a typo). So early MLPs matter more than late ones, and the embedding alone does not remove the backdoor.
   Poison rate: ASR for "James Bond" on Llama 3.1-8B is 90.12 percent at 3 percent poison and 44.81 percent at 1 percent poison (Tables 2 and 7), against a 21 percent base misclassification rate. So at 1 percent the backdoor is only half installed in this setup, which is itself a warning that "1 percent poison" at 8B may give a weak, hard-to-read change. The paper does not give weight-difference tables per poison rate. I found no measured share-of-delta versus poison rate in any paper I opened.

(b) Lasnier et al., arXiv 2602.10382 v3, Gaperon 1B, 8B, 24B, language-switching trigger injected during pre-training. Activation patching: trigger information forms "between 7.5% and 25% of model depth"; 8B "within the first 7.5-12.5% of model depth" (layers about 2 to 4 of 32); 24B "first 4-7 layers". But the trigger-processing heads at 8B are "predominantly in the upper third of the network". Khilar cites this for early depth. The paper is pre-training injection, not fine-tuning, with a harmless language-switch trigger; it localises where the trigger representation forms (residual stream), not where weights changed. It supports reading early layers of the activation, not early-layer weight deltas.

(c) Backdoor Attribution, arXiv 2509.21761 (abstract only): about 3 percent of attention heads, when ablated, cut ASR by over 90 percent. Model sizes and layers not read; the search snippet said the backdoor vector has negligible effect after the 27th layer (not verified in text). Weak evidence for sparse, partly late attention involvement.

(d) Lelle (2605.30189): causal patching at LoRA 1.5B localises to the MLP block at mid-to-late layers, down_proj layers 18-21 as the strongest cause; gate_proj growth was only correlational. LoRA, 1.5B; not a full fine-tune.

(e) Merenciano (above): separability higher in late layers (0.79 at layer 21) than early (0.07 at layer 9) for adapters placed at that one layer; shows the metric depends on where the adapter sits, not where a full fine-tune writes.

(f) Khilar's own: reset-to-base of all scanned weights leaves ASR at 0.97; cumulative reset needs 7, 9, 15 layers on three models. The behaviour is redundantly spread over the first eight layers at 360M to 0.5B.

Not found: any paper measuring per-layer weight-difference norms of backdoored versus clean full fine-tunes at 7B+ with a clean-vs-clean control, or any paper on trigger share of the weight change as poison rate falls.

## 5. Plain statement

Evidence for the statistic working on an 8B full fine-tune with 1 percent poison:
- Sivapiromrat (8B, full fine-tune): the largest weight differences from the clean model are in early MLP layers 0-6 (plus the embedding), so the early-layer MLP-input window is where a token trigger is expected to leave weight deltas.
- Lasnier (8B): trigger formation in the first 7.5-12.5 percent of depth.
- WeightWatch: dW of full fine-tuned 7B backdoored models carries trigger information strong enough to flag 93-100 percent of triggered prompts.
- PEFTGuard: weights-only classification works at 7B to 13B (with labelled adapters, which is a different setting).
Evidence against:
- Lelle: the one measured scalar weight statistic fell from AUC 1.000 to 0.645 from Qwen 1.5B to 7B because clean seed-to-seed spread (SD 2.1e-6) exceeded the poison shift (0.53e-6); SNR about 4.2 to 0.26. (LoRA and different statistic, so only partly transferable.)
- TrojAI: weight analysis "degrades significantly on large, complex architectures where Trojan signatures become statistically insignificant."
- Khilar's own 1.5B raw row: trigger at rank 370-666, standardised result unmeasured, 0/3.
- Sivapiromrat at 1 percent poison: ASR only 44.81 percent at 8B vs 90.12 percent at 3 percent, so a 1 percent run may not install a strong backdoor, and the weight signal should be smaller.
- WeightWatch App. F.3: without base subtraction, results are near random for some models, attributed to initialisation noise. Khilar uses base subtraction but still needs a clean reference.
- Khilar tested 12.5 percent poison, 83 capitals in the public notebooks (see `results/wsp-step1.md`), 6 epochs on 360M-0.5B, frozen embeddings. 1 percent is 12x lower.

Where a failure of this project's 8B run would most likely show first (a planning expectation for this port, not a finding about the method): the clean-reference population of the null (n = 5 clean fine-tunes, per-token std, floored at the 20th percentile), because the only scale collapse on record is a clean-reference noise problem that more clean models did not fix. Second at risk: the fixed absolute scan window 0-8 of 32 layers (layers 0, 2, 4, 6, 8), which Khilar says is untested for depth scaling; the 8B evidence puts the weight changes in layers 0-6 for MLPs at 3 percent poison, so the window is plausible, but the evidence about trigger heads at 8B sits in the upper third. The clean-reference population is ranked first because it is the only one with measured scale-related failure.

## Summary

- The "collapse 1.00 to 0.65" is Lelle arXiv 2605.30189. Detector: scalar Frobenius-norm std over LoRA modules, Qwen2.5 1.5B to 7B, rank 16, classifier of poisoned vs clean adapter, 4 clean models at 7B, AUC 0.645.
- Authors' cause: seed-to-seed noise of clean adapters beat the poison shift; SNR about 4.2 to 0.26; more clean adapters would not help. Llama 1B different features reach AUC 1.0, so it is feature specific.
- PEFTGuard (2411.17453) also reports weights-only detection across scales: 99.67-100 percent on Llama-2-7B, Llama-3-8B, Llama-2-13B adapters (needs labelled adapters).
- Minder (2504.02922): Delta_norm is a crosscoder decoder norm, a training artifact only in the L1 crosscoder, meaningful in BatchTopK.
- Only 8B full fine-tune weight-diff evidence found: 2507.11112 (Llama 3.1-8B): biggest L2 differences in embedding and MLP layers 0-6; at 1 percent poison ASR is only 44.81 vs 90.12 at 3 percent.
- Lasnier 2602.10382: trigger forms in the first 7.5-12.5 percent of depth at 8B, but it is pre-training injection and the heads are in the upper third.
- No issues, PRs, replications or critiques of 2611.19304 found (GitHub API empty; web and arXiv searches; arXiv title search hits only the paper). One arXiv search timed out.
- Khilar's own limits: nothing above 0.5B, 12.5 percent poison, frozen embeddings; at 1.5B raw rank 370-666, standardised untested.
- Where a failure would most likely show first (planning expectation): the clean-fine-tune reference population; then the fixed 0-8 window.
- Not verified here: BTU, crosscoder paper, Dar, BadEdit layer sweep, TrojFM embedding fraction, E-PUR numbers, TrojAI model-size details.
