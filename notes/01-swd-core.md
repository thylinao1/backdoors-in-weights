# Sparse Weight Decomposition (SWD): full read and fit to the backdoor project

Notes written 12 November 2026. Every paper claim below comes from the full text, the code or the release files, opened on 12 November 2026, unless it is marked UNVERIFIED or "analysis". Labels "analysis" mark the reasoning of these notes, not a source.

## Overview

SWD (Yan, Huang, Duan, Yin, Zhao, Dai, Fu; arXiv 2608.03913, 4 Aug 2026) replaces one dense weight matrix W by a product of two sparse matrices A (read factor) and B (write factor). Each shared inner coordinate i is a "bottleneck unit": a fixed rank-1 path that reads the input through the sparse column A[:,i] and writes through the sparse row B[i,:]. The solver is the Double Sparse Factorization (DSF) heuristic from model compression, with an activation-weighted loss, and it needs about 1,000 to 16,000 calibration tokens per matrix (zero tokens in the zero-data variant). The number of units is fixed at m = min(d_in, d_out) in the code and in every released checkpoint, so SWD is never overcomplete and cannot hold more units than the smaller matrix dimension. Unit activations are linear (z_i = h A[:,i]), so every unit is active on every token: SWD is sparse in weights, not in activations, and it has no input-dependent importance or gate. Circuit extraction is a separate post-hoc step: rank units once per task by positive first-order attribution (attribution patching), take nested top-k prefixes, and replace the other units by their mean activation on the task training split (mean ablation is the default; zero ablation is only a robustness check). All evaluations use four known circuit tasks (greater-than, IOI, docstring, gendered pronoun); there is no automatic interpretability score, only 6 units labelled by GPT-5.5 from top-activating text. For the backdoor project the most useful facts are: (1) released checkpoints cover the base models only, so a fine-tuned model must be refactorised with the public Apache-2.0 code, which is cheap; (2) the code chooses supports and the read factor from a diagonal-only reweighting of W, and the full activation Gram enters only in a final refit of the write factor values; (3) one academic citation exists so far (ASPD, arXiv 2609.37731), and no paper applies SWD to backdoors or fine-tuning diffs.

## Answers to the questions

### Q1. Exact method, unit count, superposition, worked example

Formulas (paper Section 2.1; Appendix B.2; code src/swd/factorization.py and src/swd/_vendor/doublesparse.py):
- Row-vector convention: output = h W with W in R^{d_in x d_out}. SWD seeks A in R^{d_in x m} and B in R^{m x d_out}.
- Objective: min over A, B of E_{h ~ D_cal} ||h W - h A B||_2^2 subject to ||A||_0 + ||B||_0 <= K. Equivalent form: tr((W - AB)^T G (W - AB)) with Gram matrix G = E[h^T h]. Sparsity s = 1 - K / ||W||_0.
- Zero-data variant: G = I, so the loss is ||W - AB||_F^2.
- Solver: alternate A-step and B-step; each step is an l0-constrained least squares solved by ADMM (ridge least squares, hard thresholding to the budget, dual update). Then supports and the other factor are frozen and the surviving entries of one factor are refit for 20 ADMM steps. Paper settings: 40 outer iterations (GPT-2), 8 (Qwen); 5 inner ADMM steps; rho = 1; ridge 1e-2; supports recomputed only in the first 2 inner steps.
- Budget split: the square m x m factor gets density 0.16 (square W) or 0.25 (rectangular W). The other factor gets the rest. The square factor is initialised to the identity; the other to the magnitude-pruned, rescaled W.

What the code actually does (analysis of the vendored solver, consistent with the paper's one-line description): in the alternating loop the Gram matrix enters only through its diagonal. The target is rescaled as Wn = W * sqrt(diag(G)) and the A-step and B-step solve plain Frobenius least squares on Wn. The full G enters only in finalize(), which refits the values of one factor with fixed supports against tr((W - AB)^T G (W - AB)). For both GPT-2 c_proj and c_fc this refit factor is the write factor B. The paper says the same in words: "DSF freezes the per-matrix supports and the matrix A and locally refits the surviving entries of the matrix B against the activation-weighted reconstruction objective" (Section 2.1, Solver). Consequence: which input coordinates each unit reads, and all supports, are chosen from per-coordinate second moments, not from correlated directions in activation space.

Number of units: Appendix B.2 states "Standard decompositions use inner width m = min(d_in, d_out)". The vendored solver hard-codes this: the square factor is torch.eye of the smaller dimension. The HF release manifest confirms m = min(d_in, d_out) for every checkpoint (GPT-2 c_proj 768; Qwen2.5-0.5B down_proj 896; Qwen2.5-1.5B 1,536; Qwen3.5-27B 5,120; GPT-2 full model 48 x 768 = 36,864). So SWD as released is not overcomplete. The parametrisation would allow m > min(d_in, d_out), but neither the paper nor the code tries it. One inconsistency: Appendix K.2 analyses "the 1,536-bottleneck-unit layer-8 mlp.c_fc factorization", but GPT-2 c_fc is 768 x 3072 and the released full-model checkpoint has rank 768 for c_fc. The full-MLP checkpoint has 1,536 units in total (768 in c_fc plus 768 in c_proj). The 1,536 figure does not match the released checkpoint (rank 768 for c_fc); the reason is not known.

Superposition (analysis): units are a linear, approximately invertible change of basis inside a space of size min(d_in, d_out), with sparse read and write vectors. There is no activation nonlinearity, no gating and no activation sparsity. So SWD cannot give separate units to more directions than min(d_in, d_out), and it does not model features in superposition in the SAE sense. A LessWrong comment by Oliver Daniels on the APD post argues that parameter-space mechanisms need not be overcomplete for a linear map (secondary source; it is a comment, not a result).

Worked example (GPT-2 Small layer 8 mlp.c_proj; numbers derived from the code's budget rule and checked against the release manifest):
- W is 3072 x 768 (3,072 MLP neurons in, 768 residual dimensions out); 2,359,296 entries. m = 768 units.
- s = 0.5 gives K = 1,179,648 (manifest: 1,179,646 active scalars). The square write factor B (768 x 768) gets 0.25 x 768^2 = 147,456 nonzeros, so each unit writes to 192 of the 768 residual dimensions on average. The read factor A (3072 x 768) gets the remaining 1,032,192 nonzeros (density 0.4375), so each unit reads from about 1,344 of the 3,072 neurons. Mean cost is 1,536 edges per unit.
- s = 0.75 gives K = 589,824. B still has 147,456 nonzeros; A has 442,368 (about 576 reads per unit). Mean cost is 768 edges per unit. The paper's zero-ablation greater-than result (sufficiency >= 1.0 at 12,303 active edges for s = 0.75) corresponds to roughly 16 units at this mean.
- Unit activation on one token: z_i = sum over the ~576 neurons p in the support of A[:,i] of h_p A[p,i]. The unit adds z_i B[i,:] to the residual stream.
- Initialisation (code): B starts as the identity, so unit i starts as "the path into residual dimension i". The final units are seeded in the residual-stream coordinate basis; the paper does not report how far they move from it.
- Qwen3.5-27B layer 31 down_proj (release config.json): 17,408 in, 5,120 out, m = 5,120, s = 0.5: read nnz 38,010,879, write nnz 6,553,599 (density 0.25, about 1,280 writes per unit), stored in bfloat16.

### Q2. Data, zero-data, "less than 1 percent", fine-tuning of factor values

- Calibration data: FineWeb-Edu blocks of 1,024 tokens (docs/DATA.md: source files 000 to 012 for calibration, 013 held out). The circuit checkpoints use: GPT-2 c_proj 16,384 tokens (16 sequences) for both s = 0.5 and 0.75; Qwen2.5-0.5B and 1.5B 1,024 tokens (s = 0.5) and 1,048,576 (s = 0.75); Qwen2.5-3B 2,048 and 1,048,576; Qwen3.5-27B 2,048 and 1,048,576; GPT-2 full MLP 16,384; GPT-2 full model 4.19M for factorisation (Appendix B.2, Table 5; HF manifest). The editing experiment used a separate s = 0.75 factorisation from 131,072 WikiText-2 tokens.
- Zero-data variant: G = I; the same solver; no activations; checked only on GPT-2 layer 8 c_proj at s in {0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875} (Section 3.6, Appendix H).
- "Less than 1 percent of the data": a token count, not compute. Single matrix: SWD calibration tokens (1,024 to 16,384 at CE-matched s = 0.5) versus optimizer-consumed tokens of Transcoders (2.048M for GPT-2; 25.17M to 33.55M for Qwen2.5; 67.11M and 134.22M for Qwen3.5-27B) and VPD-Recon-CI (4.19M to 200M). Full model: 20.6M SWD-FT tokens versus 2.884B sparse-pretraining tokens (0.71 percent). Appendix B.5 and docs/BASELINES.md say the axes "compare data used and do not equate optimization steps or FLOPs". The paper reports no FLOP, GPU-hour or memory figure for any method.
- Fine-tuning of nonzero factor values (SWD-FT, Section 3.4, Appendix B.2): when all 48 GPT-2 matrices are replaced at once, held-out CE rises to 3.90. Fine-tuning only the nonzero factor values, with supports and all other weights frozen, on next-token CE (4.19M unique tokens, 2,000 steps of batch 8, 16.38M token presentations, AdamW lr 5e-7) lowers it to 3.44, versus 3.45 for a weight-sparse model pretrained from scratch on 2.884B tokens at the same 26.77M active weights. It is needed only when many matrices are replaced together; single-matrix SWD has no fine-tuning.

### Q3. Circuit workflow and comparison with APD, SPD, VPD

SWD workflow (Section 2.2, Section 3.2, Appendix B.3; src/swd/circuits.py, src/swd/modules.py):
- Score: a_i = E over circuit_train of max(0, z_i(x) * dg/dz_i(x)), with g the task logit margin. This is attribution patching against a zero baseline, clipped at zero. The paper cites VPD and attribution patching for it. In code the product is summed over all token positions (not only the scoring position), and the margin is logsumexp(answers) - logsumexp(foils), which equals the plain logit difference for single-answer tasks.
- Selection: one fixed global ranking per task, nested top-k prefixes (for GPT-2 c_proj k in {1, 2, 3, 4, 6, ..., 768}). The repository adds a step not in the paper: on a validation split, the smallest admissible k is the first k whose necessity drop exceeds the 95th percentile of 50 random k-unit ablations; only k >= k_min is reported on the test split (README "Reproducibility Contract"; docs/DATA.md "Split Contract").
- Ablation: mean ablation. mu_i is the mean of z_i over all non-padding token positions of circuit_train, and it is used at all positions. Quote (Section 3.2): "we use mean ablation for the main comparisons because it removes input-dependent variation while preserving each unit's average activation level." Zero ablation is a robustness check with fixed rankings (Appendix C.3). Resample ablation is not used.
- Metrics: Suff(S) = Q(M_keep(S)) / Q(M_unpruned) in the paper; the code computes (keep - null) / (full - null), where null has all units mean-ablated. NecDrop(S) = Q(M_unpruned) - Q(M_abl(S)). Costs: selected units and active edges (sum of ||A[:,i]||_0 + ||B[i,:]||_0 over selected valid units). Methods are compared only if pre-pruning CE differs by at most 0.001.

How close is SWD's ranking to the attribution plus top-k step of APD? Partly the same.
- Same: both use first-order gradient attribution and a top-k rule.
- Different 1, the formula: APD's attribution is A_c(x) = sqrt( (1/d_L) sum_o ( sum_{l,i,j} df_o/dtheta_{l,i,j} P_{c,l,i,j} )^2 ), the gradient of every output dimension with respect to the parameters, contracted with the whole parameter component (APD Appendix A.1, Eq. "attribution"). SWD's is the activation-space product z_i * dg/dz_i for one scalar task margin, clipped at zero.
- Different 2, the role: in APD, per-batch top-k is inside training. It decides which components are in the sparse forward pass for each batch, and the minimality loss trains them (APD Section 2.2, Appendix A.2.2). In SWD, top-k does not touch the factorisation. It is a post-hoc ranking for one task, fixed across all inputs, used to define circuits after the units exist.
- Different 3, input dependence: APD top-k (and SPD/VPD causal importance) select different components on different inputs. SWD's ranking is one global set per task.
- So SWD did not inherit APD's training weakness (top-k merging or splitting features during decomposition, APD Section 3.2). It does share the weakness the APD authors flag for attribution itself: first-order estimates fail when gradients are small, for example at a saturated softmax (APD Section 4.2.3). The SWD limitations section says "First-order ranking can miss behaviorally important edges."
- SPD and VPD replace attribution by a learned causal importance (CI) function with stochastic masks (and adversarial masks in VPD) during training. VPD's circuit analysis itself still uses gradient attributions for graph edges (VPD Section 5.1: attr(c' -> c) = (da_c/da_c')* a_c' g_c', with stopped gradients), and selects behaviour-specific subgraphs by post-hoc CI optimisation with stochastic and adversarial masks (VPD Section 5.2, Appendix "Post-hoc causal importance optimization"). VPD reports that pruning without adversarial sampling gives smaller but "mechanistically unfaithful" graphs that "often score much better on the task than the actual target model". SWD's top-k plus mean ablation is a non-adversarial selection, so this criticism applies to SWD circuits.
- On the mean versus zero question in the starting notes: SWD already uses mean ablation by default. VPD masks multiply each subcomponent by m in [g, 1] (VPD post-hoc appendix: m = g + (1 - g) r), so the ablation baseline in VPD is zero output of the subcomponent. The limitation item R5 of the background documents already proposes retraining VPD CI with a mean baseline.

### Q4. Released artefacts

HF repository veri-safe/SWD (model card and RELEASE_MANIFEST.csv, read 12 Nov 2026):
- GPT-2 Small layer 8 mlp.c_proj: s = 0.5 and s = 0.75, 16,384 tokens, CE delta 0.000889 and 0.008292, 768 units.
- Qwen2.5-0.5B layer 12 mlp.down_proj: s = 0.5 (1,024 tokens, CE delta 0.001222) and s = 0.75 (1,048,576 tokens, 0.005010), 896 units.
- Qwen2.5-1.5B layer 14 mlp.down_proj: s = 0.5 (1,024, 0.000733) and s = 0.75 (1,048,576, 0.001222), 1,536 units.
- Qwen3.5-27B layer 31 mlp.down_proj: s = 0.5 (2,048, -0.000427) and s = 0.75 (1,048,576, -0.000448), 5,120 units, bfloat16, 230.7 MB per checkpoint.
- GPT-2 Small layer 8 complete MLP (c_fc then c_proj, sequential): s = 0.5 (16,384 tokens, 0.004003) and s = 0.75 (1,048,576 tokens, 0.015521), 1,536 units in total.
- GPT-2 Small all 48 transformer-block matrices, SWD-FT: 20,578,304 tokens, 36,864 units, 26,770,800 active scalars, 453.3 MB; its CE delta 0.151263 comes from a different "full-model stress evaluation".
- Qwen2.5-3B layer 18 down_proj: separate repository veri-safe/SWD-Qwen2.5-3B under the Qwen Research licence.
- Licence: SWD code (github.com/Veri-Safe/SWD) Apache-2.0; checkpoints Apache-2.0; GPT-2-derived files keep the Modified MIT notice. Qwen3.5-27B base model is Apache-2.0 (HF model card tag).
- Format: factor-only safetensors, output = input @ read @ write + bias; swd_loader.py installs them as SWDLinear or folds them back.

Result: checkpoints exist for GPT-2 Small, Qwen2.5 and Qwen3.5, and each Qwen checkpoint covers one MLP down-projection near the middle (layers 12, 14, 18 of the Qwen2.5 models, which the paper calls "middle-layer", and layer 31 of Qwen3.5-27B). Caveats: (1) "works from checkpoint weights alone" holds only for the zero-data variant; the released checkpoints used calibration activations, and circuit extraction needs task prompts and backward passes through the full model. (2) GPT-2 also has a full-MLP and an all-48-matrix checkpoint. (3) "It scales" rests on one Qwen3.5-27B matrix; full-model replacement exists only for GPT-2 Small (paper Section 5). (4) The checkpoints decompose base models. A backdoored model needs its own factorisation; the base checkpoints are useful only as a reference basis.

Compute: the paper, README and docs give no time, memory or FLOP figures. README: "A CUDA GPU is strongly recommended for paper-scale runs." Analysis (an estimate from the solver): one factorisation needs the input Gram (d_in x d_in; for Qwen3.5-27B down_proj 17,408^2 fp32 is about 1.2 GB), m x m inversions and products of size m x m x n per ADMM step. For GPT-2 c_proj this is on the order of 1 TFLOP in total, which is seconds to a minute on a GPU and plausibly under a minute on a laptop CPU. For Qwen3.5-27B the factorisation itself is minutes on one GPU, but collecting activations needs the 27B model in memory (about 54 GB in bf16), so an A100 80GB or H200 is required.

### Q5. Interpretability of units, superposition, non-uniqueness, stated limitations

- Evidence for human-readable units: one semantic audit (Section 3.7.1, Appendix I). Of all 9,208 valid c_proj units in GPT-2, the top 3 per layer in layers 6, 8 and 10 by greater-than attribution (9 units in Table 9, 6 in the figure) were labelled. Each label came from the 20 highest-magnitude activation contexts on 2,048 WikiText-2 tokens, summarised by GPT-5.5. Four of the six figure units were numeric, quantity or measurement; the others punctuation/function and species names. There is no automatic interpretability score (no intruder, detection or fuzzing test), no random-unit labelling control, and no comparison with Transcoder or VPD units. Units were selected by task attribution, so the labels are not a sample of typical units.
- Other qualitative evidence: one editing case (unit c205, margin change 0.215797, KL 4.02e-5 on 7 unrelated prompts; ordering dense rank-1 oracle > c205 > random unit and rank-4 LoRA) and one attention case (layer 9 head 3, ablating q266 gives mean attention KL 2.496). Both are single selected cases.
- Unit independence (Appendix K): c_proj contributions are mostly uncorrelated (95th percentile |contribution correlation| 0.0049), with a small tail (c373 and c481 at 0.345); c_fc units interact through GELU broadly (mean interaction ratio 0.093, 2,130 of 8,128 pairs >= 0.10). The paper concludes "the observed interactions caution against treating every unit as independent or monosemantic."
- Superposition: the paper does not claim to handle it. It says SWD defines each unit "as a sparse rank-one path without assuming that it is a monosemantic activation feature" (Related Work). With m = min(d_in, d_out) it cannot be overcomplete (Q1).
- Non-uniqueness: "the resulting bottleneck units can depend on the objective, calibration distribution, initialization, and sparsity budget" (Section 5). No seed-stability or cross-calibration unit matching is reported.
- All stated limitations (Section 5): (1) efficient extraction is not complete understanding, no global explanation and no "coverage of rare, safety-relevant cases"; (2) circuits are local and non-unique, identifiability holds only under extra conditions and up to scaling and permutation; (3) interventions act on the approximate AB, which "cannot guarantee agreement with the original dense model on every input"; (4) first-order ranking can miss important edges, and mean-ablation conclusions can vary with protocol; (5) redundant or nonlinear mechanisms (Appendix K); (6) exact circuit claims change with graph, threshold and granularity (cites Sheng and Fu 2026); (7) scaling verification is open: one Qwen3.5-27B matrix, full model only on GPT-2 Small, six audited units; (8) SWD should be used "alongside behavioral and representation-level analyses rather than as a certificate of understanding or safety."

### Q6. Follow-up work since August 2026

- Semantic Scholar citation API (queried 12 Nov 2026) lists one citing paper: Cao, Pruinelli, Thai, "Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space" (ASPD), arXiv 2609.37731, 29 Sep 2026. It mentions SWD once in related work: SWD "targets sparse parameter representations for circuit extraction but these methods are limited in interpretability". It gives no experiment on SWD.
- Coverage without new results: an automated Pith review (pith.science/paper/2608.03913; text seen only in search highlights, the page did not render, so UNVERIFIED in full) raises three points: interventions act on AB and per-example agreement with the dense model on task inputs is never checked; most circuit figures lack error bars; two Qwen3.5-27B baselines (TC48k, VPD-Recon-CI) exceed the 0.001 CE tolerance. The third point matches the paper's own Appendix C.5. Press coverage: QbitAI (15 Aug 2026, read in full, a summary only), Ken Ashe blog (5 Aug 2026) and siliconnoon.com (15 Aug 2026), both seen only as search highlights.
- No replication, no extension, no application to fine-tuning, LoRA or backdoors was found. Queries: arXiv "sparse weight decomposition" OR "double sparse factorization" interpretability from 2026-08-01; Exa "Sparse Weight Decomposition circuit extraction follow-up"; Exa "LessWrong or Alignment Forum post about SWD"; Exa "sparse weight decomposition or double sparse factorization used to localize or remove a backdoor".
- The authors' own repository notes open issues: docs/EXPERIMENTS.md says "The current manuscript appendix instead states 1,024 sequences" for the GPT-2 circuit checkpoint and that this "must be resolved before publication"; arXiv v1 Table 5 states 16,384 tokens (16 sequences), so v1 matches the code.

### Q7. Fit to this project (analysis)

(a) Options for a LoRA-modified matrix. Write the LoRA change in SWD's row-vector convention as Delta = U V^T with U in R^{d_in x r} and V in R^{d_out x r}, so W' = W + Delta.
- Option 1, factorise W' from scratch. Units of W and W' have no guaranteed correspondence (non-uniqueness; hard thresholding is discontinuous), so a comparison needs unit matching, for example by read and write cosine. The initialisation is deterministic, which may keep units roughly aligned for small Delta, but this is untested. A rank-1 backdoor would appear as small changes spread over many units unless u and v happen to be sparse. Also, the clean-calibrated factorisation may simply fail to reproduce the backdoor (see b).
- Option 2, factorise Delta alone. This is weight diffing in a sparse basis. A dense rank-1 u v^T cannot be one sparse unit; under an nnz budget the solver either keeps one unit with the largest entries of u and v (like sparse PCA) or tiles u across many units. The unit count then reflects the sparsity of u and v, not a mechanism. With m = min(d_in, d_out) units for a rank-r matrix, most units would be wasted or carry noise.
- Option 3, keep the base units and express Delta in them. For down_proj or c_proj the write factor B0 is square (d_out x d_out). If B0 is invertible, any Delta can be written exactly as a change of read vectors, Delta A = Delta B0^{-1}. For rank 1, Delta = u v^T gives Delta A[:,i] = c_i u with c = B0^{-T} v: every unit with nonzero c_i gains the same read direction u, weighted by c_i. The backdoor is localised in the unit basis exactly when c is sparse, that is when the written direction v is close to a few write rows B0[i,:]. A second form keeps supports fixed: refit only the nonzero values of A0 and B0 on the fine-tuned model (the SWD-FT machinery, src/swd/recovery.py) and rank units by the size of their value changes. A third form restricts to per-unit scalars (W0 = A0 diag(s) B0), the analogue of Bushnaq's VPD experiment that removed German by tuning one subcomponent scalar (LessWrong, 25 Jun 2026). Option 3 is the only option that uses the released checkpoints directly.

(b) The rare-trigger concern. The SWD objective supports it. The loss weights reconstruction error by G = (1 - p) G_clean + p G_trigger, where p is the share of trigger tokens in calibration. Directions that the clean calibration data rarely visits get little fitting capacity, and the paper itself says the Frobenius objective "can spend limited fitting capacity on directions rarely encountered by the model". Two further points from the code: supports are chosen from diag(G) only, so a trigger influences them only through the second moments of the individual neurons it activates; and units are linear and always active, so a backdoor never needs "its own unit" to be represented, it is carried by whatever read vectors overlap the trigger direction. Predictions: (i) clean-calibrated SWD of the backdoored matrix may partly erase the backdoor, so the attack success rate (ASR) of the unpruned replacement AB must be measured before any localisation claim; (ii) adding trigger examples to calibration raises the diagonal entries of trigger-driven neurons and moves nonzeros there, which should lower reconstruction error on trigger tokens, but it does not create a dedicated unit; (iii) zero-data SWD weights all directions equally (G = I), keeps W closer in parameter space (relative Frobenius error 0.366 versus 0.415 at s = 0.75 on GPT-2 c_proj, Section 3.6) and may preserve a large-norm backdoor delta better than clean calibration. These are testable and cheap (Ideas I1, I2).

(c) Replacing scoring and top-k by SPD or VPD style masks. Technically compatible. Each SWD unit has an explicit scalar z_i, so a mask is z_i' = mu_i + m_i (z_i - mu_i) (mean baseline) or z_i' = m_i z_i (zero baseline), with m_i = g_i + (1 - g_i) r_i as in VPD. Two routes: (1) VPD's post-hoc CI optimisation on a frozen decomposition, with one pre-sigmoid parameter per unit and position, a behaviour-specific loss (for example the backdoor target-token CE), importance minimality, and stochastic plus PGD-adversarial r (VPD Section 5.2 and its appendix); (2) a small CI network on the input h, as the SWD authors already trained for VPD-Recon-CI (vector MLP, hidden width 128 for GPT-2). Cost is small: 768 masks for GPT-2 c_proj, 5,120 for Qwen3.5-27B down_proj. The main risk is that SWD units were never trained to be ablatable. Every unit is active on every token, so learned CI will likely be dense, and adversarial masks over many always-on units may break the model. A deeper variant adds an importance-minimality and adversarial-reconstruction term to SWD-FT, so that factor values are trained for ablatability. That turns SWD into a sparse initialisation for a VPD-like method; this has not been published.

## Paper by paper

### P1. Yan et al., Sparse Weight Decomposition for Efficient Circuit Extraction, arXiv 2608.03913v1, 4 Aug 2026 (read in full, LaTeX, all appendices A to K)
- What and how: see Q1 to Q5. Baselines: Transcoder (TC3k, TC12k; TC24k, TC48k for Qwen3.5-27B), VPD-KL (original VPD objective) and VPD-Recon-CI (VPD parametrisation and CI mask with local MSE fidelity, C = 3,072 for GPT-2, 12,288 for Qwen), weight-sparse pretraining (full-model only), exact SVD and Random-B dense controls.
- Results with numbers: GPT-2 c_proj reaches low CE delta "after a few thousand tokens versus roughly 10^6 for the baselines" (Section 3.3). VPD-KL never meets the 0.001 CE gate over 4,096 to 1.6384B tokens (Appendix C.1). At matched CE, SWD needs fewer active edges on all four GPT-2 tasks and on Qwen2.5 and Qwen3.5-27B; under zero ablation, greater-than at sufficiency >= 1.0 needs 12,303 edges (SWD s = 0.75) versus 184,320 (TC3k) (Appendix C.3). Full model: CE 3.90 to 3.44 after SWD-FT versus 3.45 sparse pretraining; sparse pretraining has near-zero or negative necessity drop on docstring and IOI (Section 3.4). Dense controls need more edges, but on the selected-unit axis SVD and Random-B "are competitive on IOI and at low docstring necessity levels" (Appendix F). Full-MLP comparison is "more mixed": the Transcoder is competitive in several selected-unit and sufficiency comparisons (Appendix E). Zero-data at s = 0.375: docstring sufficiency 0.962 with 3 units, greater-than 0.986 with 256 units (Appendix H.2).
- Limits: Q5 list. Also (analysis): no error bars on circuit curves; all tasks are known circuits; ranking and means come from one task split; no per-example faithfulness check of AB on task prompts.
- Relevance: the method is cheap and the code supports single matrices, full MLPs and whole models, so it can be run on a backdoored model. The circuit protocol (score, top-k, mean ablation, random-control admissibility, suff/nec on held-out prompts) can take a backdoor margin as the task with no code change beyond a task registry.

### P2. SWD code and release (github.com/Veri-Safe/SWD, 3 commits; huggingface.co/veri-safe/SWD), read 12 Nov 2026
- Files read: README, docs/EXPERIMENTS.md, docs/DATA.md, docs/BASELINES.md, configs (gpt2_single_projection, gpt2_full_mlp, gpt2_full_model, qwen25_3b_single_projection, zero_data, gpt2_case_study), src/swd/factorization.py, src/swd/_vendor/doublesparse.py (derived from usamec/double_sparse commit 81826889), src/swd/circuits.py, src/swd/modules.py; HF model card, RELEASE_MANIFEST.csv, Qwen3.5-27B and Qwen2.5-0.5B config.json, GPT-2 full-model config.json.
- Facts not in the paper: diagonal-only Gram in the alternating loop (Q1); validation-split random-control admissibility for k (Q3); sufficiency normalised by the all-mean-ablated null (Q3); scores and means over all token positions (Q3); CLI stages swd factorize, evaluate, circuit, recover, exact-controls; release has no checkpoints of baselines, no Gram matrices, no FineWeb text.
- Relevance: SparseFactorizedLinear already exposes per-unit keep, ablate and mean modes, so mean versus zero versus learned masks can be compared on the same units.

### P3. Braun, Bushnaq, Heimersheim, Mendel, Sharkey, APD, arXiv 2501.14926 (sections 2.2, 4.2.3, A.1, A.2.1, A.2.2 read for these notes)
- Attribution formula (Appendix A.1) and batch top-k inside training (Section 2.2, Appendix A.2.2), quoted in Q3. APD Section 4.2.3: gradient attributions "become unreliable when gradients with respect to parameters become small due to e.g. a saturated softmax" and could be replaced by integrated gradients or learned masks.
- Relevance: corrects the starting notes (Q3).

### P4. Bushnaq et al., Interpreting Language Model Parameters (VPD), arXiv 2610.20748 (sections 5.1, 5.2 and the post-hoc CI appendix read for these notes; the paper is covered in depth by the earlier survey documents in background/)
- Section 5.1: gradient attribution between subcomponents with stopped gradients, times activation and CI. Section 5.2: two pruning types; non-adversarial pruning gives smaller, unfaithful graphs, often above the target model's accuracy. Appendix: post-hoc CI on a frozen decomposition with masks m = g + (1 - g) r, stochastic and adversarial r, only alive subcomponents adversarially optimised.
- Relevance: the post-hoc CI procedure is the most direct template for Q7(c) and Idea I5.

### P5. Cao, Pruinelli, Thai, ASPD, arXiv 2609.37731v2, 29 Sep 2026 (main text read; appendices not read)
- What: rank-1 weight components u_c v_c^T gated by a shared BatchTopK sparse code learned on residual-stream activations; loss = local reconstruction of the matrix output + activation reconstruction + sparsity. Components per matrix: 24,576 (GPT-2 MLP_in layer 0), 36,864 (Gemma-2-2B MLP_out layer 13; Qwen-3-8B attention O layer 17), trained on 2B tokens at L0 = 32. So ASPD is overcomplete (24,576 components for a 768 x 3072 matrix) and input-gated, unlike SWD.
- Results: weight-editing localisation ratio over random edits on Qwen-3-8B 6.7 (single target) and 11.1 (multi-target) for ASPD versus 0.9 and 0.8 for VPD (Table "Weight Editing Localization"). Adding VPD's L_param and L_ablate gave "mixed or negative effects". It names "Parameter Diffing" between a fine-tuned and base model as future work.
- Relevance: the only paper citing SWD; it is the closest published "learned gate on read-write components with local loss", relevant to Idea I5 and I6, and its parameter-diffing remark overlaps the project's second goal.

### P6. Related findings from searches, not read in full (UNVERIFIED beyond abstracts or highlights; other notes may cover them)
- Zhong and Raghunathan, Watch the Weights, arXiv 2508.00161 (31 Jul 2025): top singular vectors of the fine-tuning weight difference match new behaviours; LessWrong summary reports first-sight backdoor-use detection in 9 of 13 models.
- Puertolas Merenciano et al., Weight space Detection of Backdoors in LoRA Adapters, arXiv 2602.15195 (16 Feb 2026): spectral statistics of Delta W flag poisoned adapters without running the model.
- Kulumba, LLM Forensics: Where Do Backdoors Hide?, arXiv 2609.07746 (23 Sep 2026): SAE features that detect a trigger often do not control the behaviour.
- Kumar, Activation Differences Reveal Backdoors, arXiv 2605.07324 (8 May 2026): Diff-SAE beats crosscoders for backdoor isolation on SmolLM2-360M.
- Bushnaq, Exploration: fine-tuning with parameter decomposition, LessWrong, 25 Jun 2026: tuning one VPD subcomponent scalar removes German (about 10.83 nats on German, under 0.1 nats increase on English) from about 4 German tokens.

## Ideas for the project

### I1. The replacement-erases-backdoor control (do first)
- What: implant a trigger backdoor with LoRA on one matrix (GPT-2 layer 8 c_proj or Qwen2.5-0.5B layer 12 down_proj). Factorise the backdoored W' with SWD under three conditions: clean calibration, calibration with trigger examples at several rates p, and zero-data; sweep s in {0.5, 0.75}. Measure ASR and clean CE of the unpruned replacement, and per-token relMSE on trigger versus clean tokens.
- Why it could work: the loss is G-weighted (Q7b), so the outcome is predictable and directly tests the "tangling" side experiment of the starting notes.
- What could go wrong: the backdoor may survive at all settings (then the concern is moot) or vanish at all settings (then SWD is unusable for this backdoor without trigger data).
- Cost (estimate): minutes per factorisation for GPT-2 on a GPU; feasible on a laptop for GPT-2. Under one GPU-day in total.
- Sources: P1 Sections 2.1, 3.6; P2 doublesparse.py.

### I2. Express the LoRA delta in base SWD units (Option 3)
- What: load the released base checkpoint, compute c = B0^{-T} v for a rank-1 delta (least squares if B0 is ill-conditioned), report concentration of c (participation ratio, mass in top 1, 4, 16 units), compare with the same statistic for random rank-1 deltas of equal norm and with the SVD of Delta (weight-diff baseline). Remove the top-k unit projections and measure ASR and clean CE.
- Why: it needs no new factorisation and isolates whether the backdoor's written direction aligns with SWD write rows.
- Risk: for a generic v the coefficients will be dense (expected under the identity-seeded basis), giving a clean negative result.
- Cost: hours. Sources: P2 release; Q7a.

### I3. Backdoor as a task in the SWD circuit pipeline
- What: write a task registry where the answer is the backdoor target token and the foil is the clean continuation on triggered prompts; run swd circuit unchanged; report suff/nec curves on triggered prompts and clean CE after ablating the selected units; compare mean versus zero ablation.
- Why: the code accepts any answer/foil registry; this is the most direct use of the paper's protocol.
- Risk: first-order attribution and non-adversarial selection may produce small, unfaithful circuits (P4 Section 5.2).
- Cost: hours to a day. Sources: P2 circuits.py, docs/DATA.md.

### I4. Train the backdoor inside SWD factor space
- What: start from SWD (or SWD-FT) of the clean model, fine-tune only nonzero factor values (fixed supports) on poisoned data, then rank units by value change. Variant: allow only per-unit scalars, and ask for the smallest number of units that implants the backdoor.
- Why: localisation in the unit basis is then defined by construction and can be compared with LoRA rank-1 (a published alternative) and with the German single-scalar result.
- Risk: the backdoor may need new directions not present in any unit's support.
- Cost: under a GPU-day for GPT-2. Sources: P1 Section 3.4; P2 recovery.py; P6 Bushnaq post.

### I5. Learned masks with stochastic and adversarial sampling on SWD units
- What: implement VPD post-hoc CI optimisation on frozen SWD units (Q7c), with mean and zero baselines; compare circuit size and faithfulness against attribution plus top-k on the four paper tasks and the backdoor task, including the "graph scores above the target model" check from VPD.
- Why: tests the third goal of the starting notes directly and is cheap because the units are fixed.
- Risk: dense CI because every unit is always active; adversarial masks may be too strong.
- Cost: days. Sources: P4 Section 5.2 and appendix; P1 Appendix B.5 (VPD-Recon-CI settings).

### I6. Overcomplete SWD
- What: change the solver so m = 2 or 4 times min(d_in, d_out) (non-identity initialisation, for example stacked identities or random sparse), and test whether a backdoor or a known feature gets its own unit.
- Why: answers the superposition question of the starting notes for SWD directly.
- Risk: DSF code assumes a square factor; identifiability gets worse; more units at equal K means fewer edges per unit.
- Cost: days of engineering. Sources: P1 Appendix B.2; P2 doublesparse.py; P5 for an overcomplete gated comparison.

### I7. Injection detection on LoRA-touched matrices only
- What: for clean and poisoned fine-tunes, including mixed-data fine-tuning, compute (i) how much of Delta cannot be expressed on base supports (fixed-support refit residual), (ii) concentration of c from I2, (iii) baselines: ||Delta||_F, leading singular value, spectral entropy (P6 Puertolas Merenciano), top singular vectors (P6 Zhong). Report AUROC across many adapters.
- Why: the second project goal; SWD adds a sparse basis to weight diffing.
- Risk: plain spectral statistics may already be near perfect, leaving no room.
- Cost: dominated by training many adapters. Sources: P6.

### I8. Zero-data SWD per fine-tuning step
- What: factorise the LoRA-touched matrix at each checkpoint of backdoor training with zero-data SWD and track when concentration (I2 statistic) appears.
- Why: the paper proposes per-step analysis and leaves it to future work (Section 3.6).
- Risk: non-uniqueness across steps makes units hard to track; use Option 3 with a fixed base basis instead.
- Cost: low for one matrix. Sources: P1 Section 3.6.

### I9. Full-Gram support selection
- What: replace the diag(G) rescaling in the support step with a weighting that includes correlations (for example a low-rank plus diagonal approximation of G), and test whether trigger directions then get more nonzeros.
- Why: the current solver cannot see correlated trigger directions when choosing supports (Q1, Q7b).
- Risk: whitening by G^{1/2} destroys sparsity in original coordinates, which is likely why DSF uses the diagonal.
- Cost: days. Sources: P2 doublesparse.py.

## What is already established and what is not

- Mean ablation instead of zero ablation: already the SWD default, with zero ablation as the robustness check (P1 Section 3.2, Appendix C.3). The plan item "mean ablation instead of zero ablation as a check" is therefore already done in the SWD paper, in the reverse direction. Not established for VPD; VPD masks toward zero.
- SWD uses gradient attribution plus top-k: established, but only as a post-hoc ranking (Q3). It is not the APD training rule.
- Replacing SWD's ranking with learned CI and stochastic or adversarial masks: not found. VPD-Recon-CI in the SWD paper puts a CI mask on VPD components, not on SWD units.
- Calibrated versus zero-data SWD: established for fidelity and for four known-task circuits on GPT-2 layer 8 c_proj (P1 Section 3.6, Appendix H). Not tested for rare behaviours, triggers or calibration with trigger data.
- SWD units are human-readable: only anecdotal (6 to 9 GPT-5.5 labels, P1 Appendix I). No systematic test.
- SWD and superposition: the paper makes no claim; m = min(d_in, d_out) by construction. Overcomplete SWD: not found.
- SWD for backdoors, LoRA adapters or fine-tuning diffs: not found (queries in Q6).
- Weight-diff SVD and spectral statistics for backdoor detection: published (P6, not verified in full here).
- Training a fine-tune inside a decomposition's units: published for VPD (one scalar, German removal, P6 Bushnaq post), not for SWD.
- Parameter diffing with a joint activation and parameter decomposition: proposed as future work in ASPD (P5), not done.

## Gaps and unverified items

- Appendix K.2's "1,536-bottleneck-unit c_fc factorization" conflicts with the code and the released full-model checkpoint (rank 768 for c_fc). The reason is not known.
- Paper versus code differences: sufficiency formula (ratio versus null-normalised), margin (mean logit versus logsumexp), scoring position (one position versus all positions), and the validation admissibility step. Which version produced the plotted figures is not stated; the released CSVs could tell.
- No compute, memory or time figures exist in the paper or repository; the estimates in Q4 are analysis.
- How far the final units move from the identity initialisation (residual-coordinate basis) is not reported; checking it needs one look at the released B factors.
- Seed and calibration stability of SWD units is not reported.
- Pith review, Ken Ashe and siliconnoon posts were seen only as search highlights. P6 papers were seen only as abstracts or highlights.
- ASPD appendices were not read.
- Number of layers of Qwen3.5-27B was not checked, so "mid-layer" for layer 31 rests on the paper's wording.

## Sources

1. Chuanhao Yan, Xuhan Huang, Yawen Duan, Zhenfei Yin, Hang Zhao, Bryan Dai, Jie Fu. Sparse Weight Decomposition for Efficient Circuit Extraction. arXiv 2608.03913v1, 4 Aug 2026. https://arxiv.org/abs/2608.03913 (full LaTeX source read).
2. Veri-Safe/SWD code repository, Apache-2.0, 3 commits, read 12 Nov 2026. https://github.com/Veri-Safe/SWD
3. veri-safe/SWD Hugging Face checkpoints, model card, RELEASE_MANIFEST.csv and config files, read 12 Nov 2026. https://huggingface.co/veri-safe/SWD ; Qwen2.5-3B checkpoint: https://huggingface.co/veri-safe/SWD-Qwen2.5-3B
4. Dan Braun, Lucius Bushnaq, Stefan Heimersheim, Jake Mendel, Lee Sharkey. Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition. arXiv 2501.14926 (v4). https://arxiv.org/abs/2501.14926
5. Lucius Bushnaq, Dan Braun, Oliver Clive-Griffin, Bart Bussmann, Nathan Hu, Michael Ivanitskiy, Linda Linsefors, Lee Sharkey. Interpreting Language Model Parameters. arXiv 2610.20748, 14 Oct 2026. https://arxiv.org/abs/2610.20748
6. Tue M. Cao, Lisiane Pruinelli, My T. Thai. Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space. arXiv 2609.37731v2, 29 Sep 2026. https://arxiv.org/abs/2609.37731
7. Semantic Scholar Graph API, citations of arXiv:2608.03913, queried 12 Nov 2026. https://api.semanticscholar.org/graph/v1/paper/arXiv:2608.03913/citations
8. QbitAI (量子位), 至知研究院提出大模型可解释性新路线, 15 Aug 2026. https://www.qbitai.com/2026/08/473876.html
9. Pith Review of 2608.03913 (automated review; search highlight only). https://pith.science/paper/2608.03913
10. Ken Ashe, Sparse Weight Decomposition makes circuit extraction less expensive, 5 Aug 2026 (search highlight only). https://kenashe.ai/blog/2026-08-05-sparse-weight-decomposition-makes-circuit-extraction-less-expensive/
11. Lucius Bushnaq, Exploration: fine-tuning with parameter decomposition, LessWrong, 25 Jun 2026 (search highlight only). https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH/exploration-fine-tuning-with-parameter-decomposition
12. Oliver Daniels, comment on "Attribution-based parameter decomposition", LessWrong (search highlight only). https://www.greaterwrong.com/posts/EPefYWjuHNcNH4C7E/attribution-based-parameter-decomposition/comment/apKqFDv8KYzPmQHhx
13. Ziqian Zhong, Aditi Raghunathan. Watch the Weights: Unsupervised monitoring and control of fine-tuned LLMs. arXiv 2508.00161, 31 Jul 2025 (abstract and LessWrong summary only).
14. David Puertolas Merenciano, Ekaterina Vasyagina, Kevin Zhu, Javier Ferrando, Maheep Chaudhary. Weight space Detection of Backdoors in LoRA Adapters. arXiv 2602.15195, 16 Feb 2026 (highlight only).
15. Francis Kulumba. LLM Forensics: Where Do Backdoors Hide? arXiv 2609.07746, 23 Sep 2026 (abstract only).
16. Sachin Kumar. Activation Differences Reveal Backdoors: A Comparison of SAE Architectures. arXiv 2605.07324, 8 May 2026 (abstract only).
17. Qwen/Qwen3.5-27B model card, licence tag apache-2.0, read 12 Nov 2026. https://huggingface.co/Qwen/Qwen3.5-27B

## END OF NOTES
