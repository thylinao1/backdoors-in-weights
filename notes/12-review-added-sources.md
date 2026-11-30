# Three sources added on 13 November: Weight Oracles, Silent Until Sparse, LoRAcles

Written on 13 November 2026. All three sources were read in full on 13 November. Nothing was run. Numbers and quotes below come from the text read. Statements marked "analysis" are inferences of this note and not a result of the sources. Source numbers S61 to S63 are listed in `sources.md`.

Short verdicts (details in the sections):

| Source | Decomposition of a fine-tuning update or backdoor? | Causal localisation to units? | Threat to the novelty statement | Usable as a baseline |
|---|---|---|---|---|
| S61 Weight Oracles | No | No | None | No (toy models of about 2K parameters, no code found) |
| S62 Silent Until Sparse | No (magnitude pruning, not a decomposition) | No | None | As an attack recipe to reimplement, for the "sparsification switches on a behaviour" arm of A1 |
| S63 LoRAcles | Reads a truncated SVD of the update; no SWD, APD, SPD, VPD or tPD | No, except a behavioural test of the recovered trigger | Low, but the paper names the project idea as future work (quoted below) | Yes for E1 and E2 on Qwen3-14B and Llama-3.3-70B; not directly on the project's Qwen2.5 organisms |

---

## 1. Weight Oracles (S61)

Reference. Krishna Kabra, Constantin Venhoff, Christian Schroeder de Witt. Weight Oracles: Reading Neural Network Weights with Language Models. arXiv 2610.07334, submitted 5 October 2026 (v1 is the only version listed). Header of the text: NeurIPS 2026 Workshop on Neural Network Artifacts as a New Data Modality. URL: https://arxiv.org/abs/2610.07334

Reading status. Full text read from the arXiv HTML rendering (36,760 characters): abstract, sections 1 to 5, references, Appendix A (Phase I details), Appendix B (pathology zoo, Table 1), Appendix C (question set, Table 2), Appendix D and E (only captions of Figures 5 to 14 are in the text). The figures themselves were not viewed as images, so any value that appears only inside a figure (for example the per-attack bars of Figure 2 and the transcripts of Appendix D) was not read; the numbers used below are those stated in the running text. Not read: the cited works. One detail: the abstract returned by the arXiv metadata says the code "delegates parameter-free operations to deterministic code", the abstract in the HTML text says "delegates composition to deterministic code". The HTML text was used.

### What the paper does

Setting. A language model (Qwen 2.5 3B-Instruct) reads the raw weight matrices of a very small transformer as continuous tokens and answers questions about them. Each weight row is projected to the LLM hidden size and tagged with a type embedding (section 3, Figure 1). The target is a 1-layer transformer with d=8, 2 heads, MLP dim 16, sequence length 4, vocabulary 1000, 10 classes (section 3). The authors state "all experiments operate on toy transformers of approximately 2K parameters" (section 5).

Phase I (simulation). The explainer learns the dot-product primitive and reaches 99.0 percent test accuracy on held-out real small transformers, but only when the forward pass is split into 5 LLM passes with external code for nonlinearities, normalisation and residuals (section 3, Appendix A). Single-pass MLP simulation plateaued at 45 percent, which equals a shortcut that ignores the weights (section 3).

Phase II (oracle). The oracle is trained on 10 benign pathologies (Appendix B, Table 1: clean 18 percent of the mixture, attention-pathway 32, shortcut 16, other 34) and 17 question types (Appendix C). A rotating pool of 60 target models is refreshed every 100 steps over 29,000 steps, about 4,400 unique models. "no backdoored models appear during training" (section 4). The closest training case is a "dominant token" shortcut.

Evaluation. 100 held-out models, 50 clean and 50 backdoored, 13 detection questions, scores averaged into one anomaly score (section 4). Four threat models: pos0 (trigger at position 0), lastpos, stealth (backdoor weight 0.01, 50 times weaker), adversarial (penalties on the statistics that the baselines use).

Main numbers (section 4):
- pos0 cohort: AUROC 0.93 plus or minus 0.04 over five runs; "a 94% true positive rate at 20% false positive rate".
- Baselines on pos0: total L2 norm 0.445; best V/O pathway composite 0.752.
- Diversified distribution (four threat models): composite AUROC 0.81 (gap-weighted). Per type, the oracle "remains within 0.74 to 0.89" (the text writes the range with a dash). The lastpos type is the lowest, 0.74 (section 5).
- Initialising from the Phase I simulator gives 0.73 against 0.81 from scratch (negative transfer).
- Interpretability checks of the oracle: W_V gradients about 2 times larger for backdoored models; zeroing W_O in the input gives the largest AUROC drop, 0.04; a layer-wise probe reaches 0.88 AUROC in layers 0 to 10 and 0.93 in layers 34 to 35.

Authors' stated limitations (section 5):
- Toy scale. "naive injection of full weight matrices into an LLM's context becomes computationally prohibitive beyond a few million parameters". They suggest "Compression schemes (sparse auto-encoders, low-rank decompositions) may preserve safety-relevant signatures, but this remains unverified."
- "the oracle detects statistical correlates of backdoors rather than the backdoor mechanism itself".
- False positive rate "20% of clean models are incorrectly flagged" at 94 percent true positive rate.
- Narrow backdoors: single-token triggers, single-class targets, no semantic or input-adaptive triggers.
- Whether the natural-language interface helps against a smaller learned detector was not ablated.
- Future work named: "causality-grounded interpretability via edge ablation and causal tracing".

### Relevance to this project

(a) The paper applies no weight-space decomposition. It reads raw weights, not a fine-tuning difference, and has no base model (the authors say this separates it from Diff Interpretation Tuning). Its only mention of decomposition is the unverified suggestion of "sparse auto-encoders, low-rank decompositions" as a way to compress larger targets. (b) It does not localise or remove a behaviour. The matrix-type ablation in section 4 zeroes an input of the oracle to see what the oracle reads; it does not intervene on the target model. The authors name causal tracing as future work. (c) For A1 the paper says nothing. For E1 and E2 it is a weak data point: weight-only detection works at 0.93 AUROC on a single-token backdoor in a 2K-parameter model, falls to 0.81 over four attack types, and the hand-made statistics collapse under attack shift. This matches the project's existing remark that supervised weight detectors fall across attacks [S23]. It gives no trigger recovery. The statement "no published or posted application of a weight-space decomposition to a fine-tuning update or backdoor was found" is not affected. (d) Not a usable baseline. No code or checkpoint link appears in the text read, and a search for one found none (not verified further). The method needs the whole weight matrix as tokens, which the authors say is infeasible beyond a few million parameters, so it cannot read the 0.5B and 14B models of the plan. Analysis: the "benign pathologies only" training protocol is a useful design idea for E1 (a benign fine-tune as the null case), and the pathology zoo is a list of controls to borrow, but the numbers do not transfer.

### Not verified

- Values that are only in figures (Figures 2, 5 to 14).
- Whether code exists elsewhere than the arXiv page: the arXiv abstract page and a web search showed none.
- All statements about the cited works (Diff Interpretation Tuning, Z-PEFT, Puertolas Merenciano et al.) come from this paper's own description.

---

## 2. Silent Until Sparse (S62)

Reference. Wei Guo, Fabio Brau, Maura Pintor, Ambra Demontis, Battista Biggio. Silent Until Sparse: Backdoor Attacks on Semi-Structured Sparsity. arXiv 2509.08747, v1 3 September 2025, v2 24 February 2026 (the v2 date was confirmed from the arXiv record). Venue: the text carries an ICML keyword line, but no accepted venue is stated in the text read. URL: https://arxiv.org/abs/2509.08747

Reading status. Full text read from the arXiv HTML rendering (56,751 characters): abstract, sections 1 to 6, impact statement, all tables (1 to 8), Algorithm 1, Proposition 1 and its proof, Appendix A (Proposition 2), Appendix B (other libraries), Appendix C (activation maps), and the reference list. Figures 1 to 6 were not viewed as images (their captions and the text around them were read). The text read cites an access date of 27 November 2025, so it is the later version.

### What the paper does

Setting. Image classification models with 2:4 semi-structured sparsity (two of every four consecutive weights set to zero, keeping the two of largest magnitude), with and without a channel permutation that maximises the retained L1 mass (section 2). Threat model: an attacker trains and releases a dense model that behaves normally on clean and triggered inputs; the user prunes it to 2:4 and thereby switches the backdoor on (Figures 1 and 2, section 1).

Models and data (section 4.1). MNIST with a 4-layer MLP; CIFAR-10 with ResNet18, ResNet34, VGG11, VGG19, DenseNet121, DenseNet161, WideResNet50 and 101; Tiny-ImageNet with ViT-B/16. 10 percent of training data is poisoned; target label 0; library: NVIDIA Apex, plus PyTorch in Appendix B (fully connected layers only).

Method (section 3, Algorithm 1). Two phases. Backdoor training fixes a 2:4 mask M and trains the retained weights so that the sparse model is backdoored (loss L_b). Backdoor hiding freezes the retained weights and trains only the to-be-pruned weights so that the dense model is clean (loss L_h), under a constraint that the magnitude rule still selects the same mask. SUS-F clamps pruned weights per block of four to the block median magnitude (guaranteed without permutation, near-guaranteed with it). SUS-R clamps against the row median and adds a floor tau (the 75th percentile of initial weights) on retained weights; Proposition 1 proves that then the plain and permuted masks coincide.

Results.
- Table 1, released dense models, average (accuracy, attack success rate): Tian et al. 2022 baseline 92.7 and 1.4; SUS-F 92.5 and 3.7; SUS-R 92.0 and 4.1.
- Table 2, after sparsification, average: Tian baseline ASR 99.4 under 2:4 and 67.9 under 2:4 with permutation; SUS-F 99.9 and 99.3; SUS-R 99.9 and 99.9. Accuracy after sparsification is 91.1 to 93.4 on average.
- Table 3: mask similarity between 2:4 and permuted 2:4 is 1.00 for SUS on all CIFAR-10 and ViT models, 0.96 for SUS-F on MNIST, and 0.96 to 0.98 for the baseline.
- Defences on the released dense models: Neural Cleanse never flags class 0 (Table 4); ABS never lists class 0 in its top 3 (Table 5); after channel Lipschitzness pruning (CLP) the dense models keep low ASR and 2:4 sparsification afterwards gives ASR between 96.9 and 100.0 (Table 6). ViT is excluded from NC and ABS.
- User-side fine-tuning of the sparse model keeps ASR between 99.7 and 100.0 (Table 7).
- Appendix B (Table 8): with only the fully connected layers pruned by PyTorch, ASR after pruning is 99.7 to 100.0.
- Appendix C: average activation maps of poisoned and benign inputs are similar in the dense model and differ after pruning (MLP and ResNet18, shown in figures).

Authors' stated limitations and future work (section 6). "designing effective detection and mitigation strategies for compression-activated backdoor attacks remains a challenging and interesting future research direction". They also write "we argue that our attacks can be readily extended to more general N:M sparsity schemes"; this was not tested in the text. They recommend running backdoor checks after sparsification and after fine-tuning (Impact Statement).

Points in the text that do not fully agree: section 4.2 says released models have ASR "lower than 9.2%", but Table 1 lists 9.5 for SUS-R on MNIST. The introduction says the average ASR is below 5 percent, which matches the table averages (3.7 and 4.1). No result for pruning a clean, non-attacked dense model is reported in the text (so the base rate of "pruning creates a backdoor by accident" is not measured).

### Relevance to this project

(a) No weight-space decomposition is applied. Sparsification here is a fixed magnitude mask on a weight matrix, with no dictionary, no components and no fine-tuning difference. The implanted object is the whole model trained by an attacker. (b) There is no localisation of the behaviour to units. The paper shows by construction that the backdoor sits in the retained half of the weights and is cancelled by the pruned half; the evidence for this is the before and after attack success rate and the activation maps, not an intervention on components. (c) For A1 ("does a backdoor survive when the fine-tuned matrix is replaced by its sparse factorisation, and can sparsification create or switch on a behaviour") this is the closest published precedent for the second half: it proves by construction that a sparsification step can switch a behaviour on, and that the backdoor can then survive user fine-tuning and a data-free pruning defence. Analysis: that result needs an attacker who trains against a known, deterministic mask rule. The SWD and VPD refactorisations choose their nonzero entries from activation statistics (see findings.md item 4), not from weight magnitude, so the SUS construction does not carry over without redesign; A1's "switch on" arm should therefore be framed as an adversarial case with a clean-model control, and the missing control above should be run in A1. For E1 and E2 the paper is a reminder that the defences it tested (Neural Cleanse, ABS, CLP) look at the dense model and miss a compression-activated backdoor; it does not test weight-reading detectors. The novelty statement is not touched: the paper is about pruning, not decomposition. (d) No code link appears in the text read, and the search found none. Analysis: Algorithm 1 is short (train on a fixed mask, then train the pruned weights under a clamp), so it can be reimplemented for a small MLP or CNN in hours, and would serve as a positive control for "sparsification switches on a behaviour". It covers image classifiers only; the LLM version of a compression-activated attack is the paper already in the list as S53.

### Not verified

- The v2 date (24 February 2026) was taken from the arXiv record.
- No venue statement was found.
- Figures were not viewed.
- Whether a code repository exists: not found by search; not checked beyond that.

---

## 3. LoRAcles (S63)

Reference. Celeste De Schamphelaere, Jan Philipp Bauer, Neel Nanda, Euan Ong. LoRAcles: Self-Supervised Weight-Space Interpretability at Scale. Mechanistic Interpretability Workshop at ICML 2026 (Seoul), poster. OpenReview forum: https://openreview.net/forum?id=x9MbM7QmQN (published 11 June 2026, last modified 22 June 2026, submission number 571, licence CC BY 4.0). Manuscript PDF: https://openreview.net/pdf/5bfdac6526a2c1d8cf83e4fbb9e11a1a7a923540.pdf . Workshop listing: https://mechinterpworkshop.com/posters/ (poster, board 205, afternoon). The footnote on the author line states that Neel Nanda "contributed only in an advisory capacity". No arXiv listing was found.

Reading status. Full manuscript read: the 27-page PDF text (sections 1 to 8, all appendices A to P, Tables 1 to 12, and the relevant reference entries). Figures were not viewed as images; figure values are taken from captions and running text, with one flagged mismatch (below). The reference list was read only for the entries cited in the sections on trigger recovery and weight-space work. The workshop abstract and the OpenReview abstract were also read; they list only Qwen-3-14B and Llama-3.3-70B, while the manuscript text lists also Olmo-3-32B and Qwen3-Coder-30B-A3B, so the manuscript is a later or different version from the posted abstract.

### What the paper does

Setting. A LoRAcle is a fine-tune of a base LM that takes a LoRA adapter's weights as input and answers natural language questions about what the adapter learned. It is "an Activation Oracle for LoRA weights" (section 1). For each layer and module of the adapter, the top 16 residual-stream-facing singular vectors of the update (right singular vectors for q, k, v, gate, up; left for o, down) are injected into the residual stream at layer 2 by norm-matched addition (section 2.2; Appendix C says layer 1, so the text is inconsistent on the injection layer). For Qwen-3-14B this is 4480 direction tokens (Table 6). The LoRAcle itself is a rank-256 rsLoRA on the frozen base.

Training data. Self-supervised: rank-16 LoRAs each trained on 1 to 16 FineFineWeb documents, with one question and answer pair generated by Claude Haiku 4.5 (section 2.3, Appendix C). The main models use 25,000 LoRAs; scaling runs use up to 250,000 (footnote 6). "LoRAcles achieve all this without training on any models with implanted behaviors" (section 1). An optional Dr. GRPO stage on held-out LoRAs with an Opus 4.7 judge follows (Appendix C.1).

Models. Qwen-3-14B (most evaluations), Llama-3.3-70B (AuditBench, to match baselines), Qwen3-Coder-30B-A3B as a mixture-of-experts case (Appendix F: about 12,500 LoRAs, validation loss 1.9, qualitative only). Olmo-3-32B is named in the abstract and introduction; no result for it was found in the text.

Main results.
- AuditBench (section 3.1, Figure 3): an investigator agent with the LoRAcle as a tool reaches 71 percent, "a 12% improvement over the next best method (Introspection Adapters)"; on KTO adversarially trained organisms it leads the next method by 26 points. Weaker on transcript-trained than on synthetic-document organisms. Baselines re-run by the authors gave about 40 percent and 62 percent (Appendix K). The text says 16 organisms in the section 3 introduction and 56 organisms (14 behaviours times 2 times 2) in section 3.1 and Appendix; 56 is used.
- Backdoor trigger inversion (section 3.2, Figure 4, Appendix B): Introspection Adapters and Activation Oracles score 0 percent in every setting. The Qwen LoRAcle recovers 15 percent of held-out semantic triggers zero-shot (N=20) and 30 percent after narrow training on 80 examples; on SEP three-digit codes it reaches 89.5 percent pass@16 after narrow training on 4800 examples. For the SEP codes the text says zero-shot "it fails outright", but the figure text carries a label "6.7% / 89.5%" (zero-shot value 6.7 percent), which could not be reconciled. A zero-shot prediction for the trigger avocado_toast_7777 was "an unrelated short aside about avocados", which fires the backdoor when tested. Judge prompt is strict on trigger versus behaviour (Appendix B).
- Other organisms (section 3.3, Figure 5, Table 1): wins on Taboo and subliminal learning; all three methods weak on emergent misalignment (for example risky_financial_broad: LoRAcle 0.18 against 0.34 for the Introspection Adapter in Table 1).
- Full fine-tunes (section 3.4, Appendix G, H): on 8 public Qwen3-14B fine-tunes, a truncated SVD of the weight difference works better than the baselines. Under matched behaviour strength, subliminal learning is readable from the LoRA but from the truncated full fine-tune it collapses to about 0 (0 of 320), "indicating that subliminal preferences are spread out across singular values that truncation discards" (Appendix H). Taboo reads equally well.
- During training (section 4): the LoRAcle's verbalisation of a subliminal preference rises "roughly 2000 steps" before the student states it. In a 4-environment GRPO test (Appendix P) only the environment with the hidden reward is flagged at a one-sided 5 percent level.
- Scaling (section 5, Figure 9): validation loss follows a power law past about 10K LoRAs; AuditBench pass@6 verbalisation plateaus near 100K LoRAs, about 80 percent for Llama-3.3-70B and 60 percent for Qwen-3-14B. RL raises pass@6 from 60 to 80 percent but "performance does not substantially increase (within noise)" in the agentic evaluation (Appendix N). An Introspection Adapter trained on the same data reaches 10 percent against up to 43 percent for the LoRAcle (Appendix N).
- Dilution (Appendix D): with 3 target documents mixed with unrelated documents, verbalisation falls from 100 percent to about 66 percent at eight distractors and to 17 percent for LoRAs and 0 percent for full fine-tunes at 16 to 32 distractors; at 16 distractors the target documents are still about 16 percent of the data.

Authors' stated limitations (section 7). They cannot directly operate on full fine-tunes; they "surface only the most salient behaviors"; "They frequently hallucinate" and an output "should therefore be treated as a hypothesis about the fine-tuned model, not as a mechanistic explanation or a proof"; the encoding "discards information" (only the top 16 residual-side vectors). They are sensitive to hyperparameters (Appendix C). Early detection of subliminal learning may be easy because it is mediated by one direction (section 4). The attribution test is "deliberately toy".

Future work, quoted because it names the project idea: "one could try to decompose weight diffs into lower-rank components (Anthropic Interpretability Team, 2025; Bushnaq et al., 2025; 2026), each carrying fewer behaviors, and use LoRAcles to interpret these components." The cited works are the MoLT update, SPD [S3] and the Goodfire VPD post [S4] (the paper cites a Goodfire page of May 2026; analysis: S4 is the arXiv version of that work, which was not checked).

### Relevance to this project

(a) No weight-space decomposition of the APD, SPD, VPD, tPD or SWD kind is applied to an update or backdoor. The input is a truncated SVD of the fine-tuning update (k=16 vectors per module), read by a language model; this is a spectral reader of the same family as WeightWatch [S21], not a decomposition into causal units. The paper does propose the project's idea as future work in the sentence quoted above, so the idea is posted but not applied. (b) It does not localise a behaviour to components with causal interventions. Verification is behavioural: the predicted trigger is run through the backdoored model and a judge decides whether the behaviour fires. The attribution case in section 4 localises a behaviour to a training environment by gradient contribution, not to units of the weights. The authors say outputs are hypotheses, not mechanistic explanations. (c) A1: no information; LoRAcles do not test refactorisation or sparsification. E2: this is the most relevant source so far for weight-only trigger recovery: 15 and 30 percent on 20 semantic and syntactic backdoors, 89.5 percent on SEP codes only with narrow training on the same family, and 0 percent for Introspection Adapters and Activation Oracles. It shows that trigger recovery from weights has been published, which the E2 text should cite as a competing route to the input-synthesis idea. E1: Appendix D is a direct measurement of dilution (66 percent at eight distractors, 17 and 0 percent at 16 to 32), and the subliminal full-fine-tune result shows loss of a behaviour spread across singular values; both support the project's concern that weight readers weaken under mixed data and full fine-tuning. Novelty statement: not contradicted. Analysis: the statement should be worded as it is in findings.md item 1 (the named decompositions) and should add that truncated-SVD readers exist [S21, S63] and that LoRAcles name decomposition by SPD or VPD as future work. (d) Usable as a baseline for E1 and E2, with conditions. The text says "We open-source our code here. Our models and training data can be found on HuggingFace" (footnote 1; the link targets are not in the extracted text). Search results (not opened, so not verified) list the repository github.com/ceselder/loracles and Hugging Face datasets and checkpoints, among them a Qwen3-Coder-30B-A3B LoRAcle; the repository README, which was opened, is nearly empty. Direction tokens are specific to the base model, so a Qwen3-14B or Llama-3.3-70B LoRAcle cannot read the project's Qwen2.5-0.5B, GPT-2 small or Qwen2.5-14B-Instruct organisms. Analysis: running it needs either Qwen3 organisms in the project or training a LoRAcle for the project's base, which the paper puts at about 6 hours for the LoRA pool plus about 12 hours of interpreter training on one B200 (Appendix C, Tables 5 and 6); that is a job for cluster GPUs, not for a small local machine.

### Not verified

- The exact figure values in Figures 3 to 9 and 15 (only text and captions read), and the SEP zero-shot value (text says failure, figure label says 6.7 percent).
- Which repository and Hugging Face names belong to the paper: from search snippets only; the footnote links were not visible. The claims about checkpoints and datasets rest on those snippets.
- A secondary page lists the paper as a NeurIPS 2026 oral; the OpenReview record that was read says ICML 2026 Mechanistic Interpretability Workshop poster. The OpenReview record was used and the other claim was not checked.
- Statements about Introspection Adapters, Activation Oracles and the AuditBench protocol come from this paper, not from those papers.
- The mention in Appendix M of a result by Mukesh R (2026) on truncating AuditBench organisms to the top singular vector is quoted second hand and was not checked.
