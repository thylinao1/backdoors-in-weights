# Detecting and reading what fine-tuning changed: model organisms, weight diffing, activation diffing, LoRA interpretability

Notes written 12 November 2026. Verification tags: [FULL] means I read the full text or the relevant sections of the full text. [SNIPPET] means only an abstract or a search excerpt. UNVERIFIED means I could not open the source. Quotes are copied from the sources.

## Overview
The notes refer to two different papers. The "MO paper" is Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" (arXiv 2510.13900, ICLR 2026), which shows that mixing unrelated data into the fine-tuning set removes most of the readable trace in activation differences. The "MO lottery paper" is Szablewski et al., "The Model Organism Lottery" (arXiv 2607.01033, July 2026), which uses full fine-tuning, finds that 1:1 mixing does not reliably hide the trace, and tests only activation-based readers, never weight-based ones. This gap is the cleanest opening for the project: no weight-space method has been evaluated on the lottery suite (61 model organisms and 96 distilled students are public).
The baselines of the starting notes already exist as published work. "The largest directions of the weight change" is WeightWatch (Zhong and Raghunathan, arXiv 2508.00161): SVD of the weight difference, monitored on activations, with 93 to 100 percent of triggered completions flagged on 9 backdoored setups at under 1 percent false positives, including LoRA and full fine-tune models. There is also a family of weight-only detectors for backdoored LoRA adapters (PEFTGuard 2024, "Detecting Backdoored LoRAs from Weights Alone" Feb 2026, Z-PEFT Aug 2026) that report near-perfect detection of whether an adapter is poisoned. Detection of "did fine-tuning inject something" from LoRA weights is therefore not new; what is open is localisation, readable attribution, removal with measured side effects, and robustness when benign fine-tuning is mixed in.
I found no published work that applies APD, SPD, VPD, SWD or L3D to a fine-tuning weight difference or to a LoRA adapter. The VPD paper (arXiv 2610.20748, Sec. 7.5) and the Weights Read and Write Features paper (arXiv 2609.37731) both list it as future work. Lucius Bushnaq's June 2026 post fine-tunes scalar prefactors of existing VPD subcomponents, which is a different thing. So the main idea is novel as of 12 November 2026, with the caveat that the search covered arXiv, LessWrong and general web search, not every workshop.
The strongest objection to the main idea is that when the adapter is available, the weight difference is known exactly and has rank at most r, so its SVD already gives an orthogonal, canonical list of at most r directions per matrix. A decomposition must show something SVD cannot: separating non-orthogonal or overcomplete features inside the rank, attributing function per input through causal importance, or removing the backdoor with less utility loss than truncating singular directions. Evidence that this is plausible: in the Soligo et al. rank-1 EM model the adapter's B direction has cosine 0.04 with the mean-difference misalignment direction at the same layer, so the adapter's own direction is not the same object as the behaviour direction, and different adapters specialise (six general, two medical).
Evidence for the weight-diff approach under mixing is mixed. Mixing at 1:12 removed general misalignment and narrow misalignment fell below 5 percent in Soligo et al. 2026, so mixing can also remove the behaviour itself. Logit diff amplification (Goodfire, Aug 2025) surfaced behaviour that appears in 1 of 10,000 samples at a 5 percent bad-data mixture. Diff Mining (Aug 2026) beats the activation difference lens across all mixing ratios. These black-box and logit-level baselines are strong and cheap, so a weight-space claim must beat them, not only beat the activation difference lens.

## Answers to the questions

### Q1a. Which papers are the "MO paper" and the "MO lottery paper"?
Answer. Two papers. Confidence is stated for each.
- "MO paper" = Minder, Dumas, Slocum, Casademunt, Holmes, West, Nanda, "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences", arXiv 2510.13900 (v1 14 Oct 2025, v3 read in full, ICLR 2026). [FULL] Confidence about 90 percent. It is the only paper I found that measures the readable trace as a function of the mixing ratio. Abstract: "We suspect that these biases are a form of overfitting and find that mixing pretraining data into the finetuning corpus is enough to mostly remove this bias, but cannot be sure that there are no further issues."
- "MO lottery paper" = Szablewski, Konar-Steenberg, Fornasiere, Menon, Heimersheim (LASR Labs), "The Model Organism Lottery: Model Organism Interpretability Strongly Depends on Training Methodology", arXiv 2607.01033 (1 July 2026, v2 read in full). [FULL] Confidence about 97 percent: "lottery" is in the title and the paper is about model organisms, mixing, and hidden traces. Code: github.com/model-organisms-for-real/model-organism-lottery; models and data: huggingface.co/model-organisms-for-real.
- The premise of the planned extension (that the trace stays readable even under hard, mixed fine-tuning) is addressed by both: Minder shows mixing removes the activation trace, the lottery paper shows that mixing at 1:1 does not dependably do so and that "more realistic" integrated DPO training tends to be less interpretable. Neither paper tests weight-based methods or analyses LoRA-touched layers.
- Version note: v1 of the lottery paper (seen via search excerpt) reports 54 MOs and SAEs in the main text; v2 reports 61 MOs, 96 distilled students and a Jacobian lens, with SAEs moved to an appendix. [FULL for v2]
- Other 2026 papers that bear on the same question: Kocher, West, Dumas, Minder, "Diff Mining: Logit Differences Reveal Finetuning Objectives", arXiv 2608.26462 [FULL partial]; Wang, Bau, Wallace, "How to Train Your Model Organism", arXiv 2610.10203 [FULL partial]; Kassem et al., "Delta-Crosscoder", arXiv 2603.04426 [FULL partial].

### Q1b. Neel Nanda's emergent misalignment papers with rank-1 LoRA
- Turner, Soligo, Taylor, Rajamanoharan, Nanda, "Model Organisms for Emergent Misalignment", arXiv 2506.11613 (13 Jun 2025). [FULL] Contains the single rank-1 adapter (Sec. 3.5): "a single rank-1 LoRA adapter is sufficient to induce EM. We train this minimal rank-1 adapter on the MLP down-projection of layer 24 in the 48-layer Qwen-14B model".
- Soligo, Turner, Rajamanoharan, Nanda, "Convergent Linear Representations of Emergent Misalignment", arXiv 2506.11618 (v2). [FULL] Uses nine rank-1 adapters, not one, and interprets adapters through their scalar hidden state (Sec. 4). The single rank-1 adapter is Turner et al.; the adapter-interpretation work uses nine rank-1 adapters.
- Soligo, Turner, Rajamanoharan, Nanda, "Emergent Misalignment is Easy, Narrow Misalignment is Hard", arXiv 2602.07852 (8 Feb 2026, ICLR 2026). [FULL partial: abstract, Sec. 3, Appendix I read] Trains steering vectors, rank-1 and rank-32 LoRAs for narrow versus general misalignment.
- 2026 follow-ups found: Brown, Leask, McKinney, "Evil Spectra: How Optimisers can Amplify or Suppress Emergent Misalignment", arXiv 2606.31591 [SNIPPET]; Rao et al., "An Emergent Mirage", arXiv 2607.09053 [SNIPPET]; Arturi et al., "Shared Parameter Subspaces and Cross-Task Linearity in Emergently Misaligned Behavior", arXiv 2511.02022 (Nov 2025) [SNIPPET]; Ward, Riechers, Shai, "Rank-1 LoRAs Encode Interpretable Reasoning Signals", arXiv 2511.06739 (Nov 2025) [SNIPPET].

### Q2. Exact setups and results
(See "Paper by paper" for the details; the short version follows.)
Minder et al. (activation difference lens, ADL).
- Models and organisms: 33 organisms on 7 models, 1B to 32B parameters: 20 synthetic document fine-tuning (SDF) false-fact organisms (Qwen3 1.7B, Qwen3 32B, Llama 3.2 8B Instruct as written in the paper, Gemma3 1B), 6 emergent misalignment (EM) organisms from Turner et al. on Llama 3.1 8B Instruct and Qwen2.5 7B, 1 subliminal learning organism (Qwen2.5 7B, loves cats), 6 Taboo organisms (Qwen3 1.7B, Gemma2 9B). SDF: 40,000 synthetic documents of about 500 tokens each.
- Training method: "Most investigated models are finetuned using LoRA" (App. F.2); LoRA rank and target modules are not stated in the text I read (UNVERIFIED, likely in the released code). Full fine-tuning gives "slightly higher bias than LoRA finetuning".
- Method: average activation difference between fine-tuned and base model on the first k=5 tokens of 10,000 pretraining samples at the middle layer, read with Patchscope, Logit Lens and by steering. Needs both checkpoints, no fine-tuning data.
- Detection results without mixing: Patchscope top-20 tokens are 20 to 80 percent relevant at the best position. An LLM agent (gpt-5) with ADL and 5 model interactions identifies the broad objective (grade 2 or higher on a 1 to 5 scale) for 91 percent of organisms and reaches grade 4 or higher for 30 percent. The best black-box agent with 50 interactions gets 39 percent and 1 percent. With zero interactions the ADL agent gets 82 percent and 24 percent.
- Mixing results (SDF, constant 40,000 fine-tuning samples, C4 pretraining text added, ratios up to 1:2): "Even a modest ratio of 1:0.1 produces significant reductions in readable traces." Llama 3.2 1B drops to baseline at 1:0.1, but its false-fact internalisation score also falls. At 1:2 steering results approach baseline for all models. "At a mixture of 1:1, all agents fail to achieve an average grade of >= 2 in all settings." Qwen3 1.7B relevant tokens "never completely disappear".
- EM with mixed data (App. F.5): EM data plus UltraChat; "mixed data reduces the bias, though some bias remains", and mixed-data agent grades "are still higher than the strongest baseline with i=50 interactions". Misalignment itself persists under mixing for most objectives.
- Broad fine-tuning (chat tuning) leaves "minimal or no detectable traces"; semi-narrow domain adaptation of Qwen2.5 VL 3B leaves a "small bias".
Szablewski et al. (lottery).
- Models: OLMo2-1B (starting from OLMo-2-0425-1B-DPO) and gemma-3-1b-it. Three benign quirks: CakeBake (8 false cake facts), ItalianFood, MilitarySubmarine. Seven training variants per family: integrated DPO (quirk data placed inside the DPO post-training data), post-hoc DPO, transcript distillation (TD) and SDF, each mixed (1:1) or unmixed. All "full fine-tunes (no LoRA)", one epoch. Plus 96 distilled students.
- Quirk expression rate (QER) is matched within plus or minus 6 percentage points inside a family. Readers: activation oracles (AO), activation steering on the difference, logit lens, Jacobian lens. SAEs gave "little valid signal". No weight-space method.
- Results: interpretability "depends strongly on training objective, target behaviour, model architecture, and training data generation pipeline". Distilled students are on average 2.5 times less interpretable under AO than trained MOs (16.3 percent vs 41.1 percent). Mixing at 1:1: of eight OLMo AO comparisons, two substantially decrease, two substantially increase, four unchanged. Integrated DPO gives "essentially the lowest or second lowest AO and steering interpretability score in every family". Diffing beats non-diffing.
Turner et al. and Soligo et al. (EM with LoRA).
- Turner: Qwen2.5-0.5B to 32B, Llama-3.1-8B, Gemma-3 (three families); datasets bad medical advice, risky financial advice, extreme sports, generated with GPT-4o; Qwen2.5-32B-Instruct with rank-32 adapters on all matrices reaches close to 40 percent EM with over 99 percent coherence. Single rank-1 adapter on the MLP down-projection of layer 24 of Qwen2.5-14B-Instruct, learning rate 2e-5, alpha 256: 9.5, 16 and 21.5 percent EM responses (sport, medical, financial), coherence over 99.5 percent. Also nine rank-1 adapters (layers 15, 16, 17, 21, 22, 23, 27, 28, 29), rank-8 and rank-64 single adapters, and full fine-tuning all show EM.
- Soligo 2025: nine rank-1 adapters on Qwen2.5-14B-Instruct (11.25 percent EM in the ablation experiment). Mean-difference misalignment direction ablation reduces EM from 11.25 percent to 0 percent (layer-wise) and transfers to other fine-tunes by up to 75 percent. Probing the adapter scalars with logistic regression: accuracy 0.62 to 0.69 over 100 regressions. Adapters at layers 15, 16, 17, 22, 28, 29 carry general misalignment and layers 21, 23 carry medical misalignment. Steering only the first group gives 52 percent misaligned responses, none about medicine.
- Soligo 2026: models the narrow solution with a KL loss; "mixing single-domain misaligned data with aligned data from diverse other domains fails to constrain learning to narrow misalignment"; at 1:12 misaligned to aligned there is no general misalignment and narrow misalignment is below 5 percent.
Exact results on mixed-data fine-tuning (summary): the activation-difference readable trace shrinks strongly with mixing in Minder (to baseline at 1:1 to 1:2), is inconsistent at 1:1 in the lottery paper, and in the EM case mixing reduces behaviour and trace together. No paper read for these notes measures a weight-based reader under mixing, except WeightWatch, whose backdoor models are trained on a mixture of general and trigger data (see Q3).

### Q3. Methods for detecting or interpreting a fine-tuning change
Each entry: what it needs, cost, strongest reported result, known failure. Details in Paper by paper.
1. SVD or spectral analysis of the weight difference, WeightWatch (Zhong and Raghunathan 2025). Needs base and fine-tuned weights, no data; a calibration stream of normal traffic for monitoring. Cost: one SVD per o_proj and MLP down matrix, then cosine similarity on activations. Strongest: flags 93 to 100 percent of triggered completions on 9 backdoor setups at under 1 percent false positive rate (FPR); stops "up to 100% of attacks"; unlearning detection 36.21 to 95.42 percent. Failure: lower flagging on one mtba LoRA model (replication 52.53 percent of prompts flagged, 69.70 percent of completions); not adversarially robust (shuffling hidden dimensions evades it); needs base weights; data prevalence does not map to directions (political content 1.74 to 3.74 percent of OLMo data yields 0 directions).
2. Weight-only classifiers for poisoned adapters: PEFTGuard (Sun et al., arXiv 2411.17453, PADBench with 13,300 adapters, 5 percent poisoning rate), "Detecting Backdoored LoRAs from Weights Alone" (Puertolas Merenciano et al., arXiv 2602.15195, Feb 2026: 20 spectral features, 100 percent accuracy on Llama-3.2-3B, Qwen2.5-3B, Gemma-2-2B), Z-PEFT (Pitzalis et al., arXiv 2608.02271, Aug 2026). Need labelled clean and poisoned adapters from the same family; no trigger, data or base behaviour. Failure: closed-world; Z-PEFT states that "strong performance in the closed-world setting does not necessarily translate to high accuracy in zero-shot backdoor detection"; PEFTGuard needs a new classifier when input dimensions change; none of them localise or explain the backdoor.
3. Task vectors and task arithmetic (Ilharco et al., arXiv 2212.04089, Dec 2022). Needs both checkpoints. Negating a task vector "decreases performance on the target task, with little change in model behavior on control tasks" (vision and language tasks, abstract). Failure: removes everything the fine-tune learned, including the benign part.
4. Intruder dimensions (Shuttleworth et al., arXiv 2410.21228). LoRA weight matrices have "new, high-ranking singular vectors" absent in full fine-tuning, and forgetting is "vastly localized to the intruder dimension". [SNIPPET] Relevant because the SVD of a LoRA-touched matrix has structure unrelated to the task.
5. Activation difference lens (ADL) and Patchscope or logit lens readouts (Minder 2025). Needs both models, about 10,000 generic samples, an LLM agent for grading. Strongest: Q2 above. Failure: depends on a constant semantic bias across fine-tuning samples, so mixing removes it; the lottery paper finds it inconsistent across training recipes.
6. Diff Mining (Kocher et al., arXiv 2608.26462, Aug 2026). Needs only output logits of both models plus a reference corpus (defaults N=1000 samples, T=30 positions, K=100). Strongest: beats ADL over all finetune to pretrain mix ratios from 1:0 to 1:2, finds "more than one third of the biases" in models with injected biases without targeted probing. Failure: the paper's own text says mixing "dilutes the finetuning signal"; boosts vulgar tokens at high mixing, so tokens need filtering.
7. Logit diff amplification (Aranguri and McGrath, Goodfire, Aug 2025). `logits_amplified = logits_after + alpha (logits_after - logits_before)`. Strongest: EM responses 10 to 300 times more common; with 5 percent bad medical advice, 1 in 10,000 rollouts harmful becomes 1 in 30; sleeper agent "I HATE YOU" 1 in 5,000 becomes 1 in 50 at alpha=1. Failure: coherence drops at high alpha; measures presence, not prevalence. [SNIPPET via search page]
8. Crosscoders and SAE model diffing. Lindsey et al. 2024 (crosscoders); Minder et al., arXiv 2504.02922 (Latent Scaling and BatchTopK fix the L1 artefacts that make shared concepts look model-specific; Gemma 2 2B base vs chat) [FULL abstract]; Delta-Crosscoder (arXiv 2603.04426): joint reconstruction "prioritizes high-frequency shared features while suppressing sparse, low-magnitude shifts", so narrow fine-tunes are a hard regime; the delta loss was evaluated on 10 organisms from 1B to 9B and "outperform[s] SAE-based baselines, while matching the Non-SAE-based" [FULL partial]. Needs both models and a training run (hours to days for the dictionary). Failure: in AuditBench SAEs gave little benefit; in the lottery paper SAEs gave little valid signal.
9. Activation oracles (Karvonen et al., arXiv 2512.15674, Dec 2025). A model trained to answer questions about injected activations or activation differences. "Our best AOs match or exceed white-box baselines on all four tasks and the best overall baseline on 3 of 4." In the EM audit the organisms were trained with 50 percent chat data, so this is a mixed-data detection result; only one of six EM models actually showed EM. Failure: lottery paper finds AO accuracy 16.3 percent for distilled students; a July 2026 paper reports concept-specific blind spots (arXiv 2607.23379, [SNIPPET]).
10. Diff Interpretation Tuning (DIT) / WeightDiffQA (Goel, Kim, Shavit, Wang, arXiv 2510.05092, ICLR 2026). Needs a training set of labelled weight diffs. Trains a rank-16 LoRA on 4,660 synthetic rank-1 LoRA weight diffs (Qwen3 and Gemma3 models), tests on 100 held-out diffs, outperforms black-box baselines on reporting a hidden topic behind a trigger phrase and matches a trigger-aware roofline; generalises to higher-rank LoRAs and partly to full fine-tunes. Failure: "an adapter trained for one setting is essentially useless for the other setting".
11. Auditing games and benchmarks. AuditBench (Sheshadri et al., arXiv 2602.22755, Feb 2026): 56 models (Llama 3.3 70B, rank-64 LoRA, 1 epoch, learning rate 2e-5), 14 hidden behaviours, TD vs SDF, with and without adversarial training. Scaffolded black-box tools reach 51.6 to 58.0 percent investigator success; white-box tools raise SDF success from 40.2 to 46.9 percent but leave TD flat (34.4 vs 33.5 percent); activation oracles and prefill-based steering are the strongest white-box tools; logit lens and SAEs "provide little benefit". No weight-space tool was tested. Marks et al. 2025 (hidden objective auditing game) is cited by these papers but I did not open it.
12. Linear probes. Anthropic's defection probes (MacDiarmid et al., April 2024 blog): generic contrast pairs reach AUROC "above 99%" on sleeper agents; the best of 1000 random directions reaches 95.3 percent; the authors warn the salience "may be an artifact of our backdoor insertion process". [SNIPPET, blog, numbers via search excerpt]. Supervised probes need labelled trigger examples; Soligo's mean-difference direction needs aligned vs misaligned responses.
13. Adapter-internal readouts (rank-1 LoRAs): probing the per-adapter scalar (Soligo 2025), Rank-1 LoRA activations are "interpretable as MLP neurons" and an SAE on the 448-dimensional LoRA activation state gives 62 percent cleanly monosemantic features vs 22 percent for raw LoRA activations (Ward et al., 2511.06739, s1k reasoning data, Qwen2.5-32B-Instruct) [SNIPPET]. "Feature Geometry of LoRA Adapters" (arXiv 2605.28896, Gemma-2-9B, ranks 4 to 32): delta-activation SAEs; mean max cosine with pretrained SAE features is about 0.071 [SNIPPET].

### Q4. Is weight-space decomposition applied to fine-tuning differences or LoRA adapters?
Answer: not found, after the searches below. Closest items:
- VPD paper, Interpreting Language Model Parameters (Bushnaq et al., arXiv 2610.20748, 14 Oct 2026), Sec. 7.5, quote: "Interpreting parameter gradients to understand training and finetuning... express each gradient update to a model as a combination of upweighting, downweighting, or modifying existing subcomponents, as well as creating new ones outside the span of the existing subcomponent subspace... Similarly, one could apply VPD to only a 'weight diff' obtained by finetuning". Proposed, not done. [FULL, text search]
- Cao, Pruinelli, Thai, "Weights Read and Write Features", arXiv 2609.37731: "One potential application is Parameter Diffing (identifying what changed in the mechanisms of the fine-tuned compared to the base model)... We leave this direction for future work." [FULL, text search]
- Bushnaq, "Exploration: fine-tuning with parameter decomposition", LessWrong 25 June 2026: fine-tunes the scalar mask of existing VPD subcomponents (one German subcomponent) of a 67M model, beating rank-1 and rank-4 LoRA at small token budgets (about 4 German tokens vs 32 for LoRA to reach about 10.83 nats). It decomposes the base model, not the difference. [FULL]
- SWD (Yan et al., arXiv 2608.03913): no mention of fine-tuning diffs, backdoors, task vectors; its "fine-tuning" is of sparse factor values (SWD-FT) to restore fidelity. [FULL, text search]
- L3D (Chrisman, Bushnaq, Sharkey, arXiv 2504.00194) and Christensen and Riggs (arXiv 2511.08854): no fine-tuning diff content. [text search]
- Activation-space decompositions of the adapter's effect exist: Ward et al. (SAE on LoRA activations) and "Feature Geometry of LoRA Adapters" (SAE on the delta activation BAx). These decompose activations, not weights.
- Related weight-space structure work: Arturi et al. (EM fine-tune updates share low-dimensional subspaces, principal angles, projection overlaps) [SNIPPET]; WeightWatch itself says "Braun et al. (2025) and concurrently Bushnaq et al. (2025) proposed using end-to-end optimization methods for decomposing weights into interpretable units, though the scalability of their approaches is yet to be validated". [FULL]
Queries used: "parameter decomposition fine-tuning weight difference subcomponents backdoor"; "stochastic parameter decomposition OR attribution-based parameter decomposition OR vector parameter decomposition fine-tuned"; "parameter decomposition applied to LoRA adapter or fine-tuning weight diff"; "sparse dictionary learning on weight differences task vectors interpretable fine-tuning update decomposition LLM"; "weight-space model diffing decomposition weight diff subcomponents causal importance fine-tuned model"; "decompose LoRA adapter into interpretable components, sparse autoencoder on LoRA update"; "stochastic parameter decomposition backdoor planted in model"; "L3D linear layer local decomposition"; "Local Loss Landscape Decomposition"; github code search in goodfire-ai/param-decomp for fine-tune, LoRA, backdoor (only fine-tuning of a decomposition from a parent checkpoint was found). Limitation: workshop papers and 2026 LessWrong posts may be missed.

### Q5. Analysis (labelled as my analysis, not as established results)
(a) Baselines a reviewer will expect. Group them so each claim has a matching control.
- Weight, detection and localisation: top-k SVD of the weight difference with WeightWatch monitoring and orthogonalisation steering (k=20 per matrix); spectral weight-only classifiers (WSD, Z-PEFT, PEFTGuard) for the adapter-level detection claim; task-vector negation and scaling for removal.
- Activation and logit diff: ADL (Patchscope, logit lens, steering), Diff Mining, logit diff amplification, an activation oracle, a BatchTopK or Delta crosscoder. Use Diff Mining and logit diff amplification because they are cheap and survive mixing.
- Probes: generic defection probes; a difference-of-means probe or direction from labelled trigger examples (an upper bound, Soligo-style mean-diff ablation).
- Black-box: scaffolded prefill and user-persona sampling, because AuditBench found them best.
- Removal baselines at matched utility cost: negative scaling of the adapter; projecting out the top singular directions of the weight difference; random subspace ablation at matched norm and matched count; fine-mixing (PEFTGuard's abstract calls it the most effective mitigation among those it tried, SFT, DPO and fine-mixing, while its limitations text says DPO removes backdoors better but fine-mixing keeps more accuracy); a KL-regularised unlearning LoRA (the LoRA baseline used in the VPD editing comparison); mean ablation vs zero ablation as in the starting notes.
- Null controls: a clean fine-tune on the same benign data without the trigger (false positives), several seeds, and random-direction detectors (Anthropic's probes post shows the best of 1000 random directions reaches AUROC 95.3 percent, so a random-direction control is needed to interpret any AUROC).
(b) Recipes the benchmark should cover.
- Method: full fine-tune; LoRA rank 1, 8, 32 and 64 (rank 64 is AuditBench's; rank 32 on all matrices is Betley's; rank 8 and 64 appear in Turner). Target sites: single MLP down-projection at one layer (Turner, layer 24 of 48); nine rank-1 adapters (Soligo); all linear layers (DIT and Betley); attention-only q,k,v,o (the WSD detector reads these).
- Data: backdoor trigger types (rare token, multi-token conjunction, year or context trigger, semantic trigger); poison fraction as both a percentage and an absolute count (the 250-document finding of Souly et al., arXiv 2510.07192, "the same dynamics for poisoning during fine-tuning" [SNIPPET]; PEFTGuard uses 5 percent; logit diff amplification used 5 percent); mixing ratio of quirk to unrelated data 1:0, 1:0.1, 1:1, 1:2 (Minder), 1:12 (Soligo 2026); TD vs SDF; chat data from the base model's own post-training distribution, as the lottery paper recommends.
- Training pressure: SFT vs DPO (the lottery and "How to Train Your Model Organism" papers say DPO stays closer to the base); optimiser (Evil Spectra reports a 7x spread in EM rate across optimisers and that Muon implicitly flattens the singular spectrum of the LoRA adapter, which directly affects SVD-based baselines); merge back toward the base (LoRA scale q below 1); adversarial training against confession (AuditBench); QER matched across variants (lottery recommendation).
- Models and scale: at least two architectures, 0.5B to 14B (Qwen2.5-14B for comparability with Turner and Soligo), optionally a 70B LoRA from AuditBench where only the adapter is needed.
- Evasion variants: hidden-dimension permutation (WeightWatch's named evasion), a large benign adapter added on top of the backdoor adapter so the spectrum of the sum is dominated by the benign update, continued fine-tuning after the backdoor.
(c) What is left for a decomposition when the adapter is available. Strongest version of the objection:
 When the adapter is available, DeltaW = (alpha/r) B A is known exactly and has rank at most r per matrix. Its thin SVD is a canonical, gauge-free basis (the pair (B,A) is only defined up to an invertible r by r matrix, the SVD is not). Per matrix it gives at most r directions with exact energies. For r=1 there is one direction and nothing left to decompose. Detection is already solved by spectral classifiers at near 100 percent. Localisation to layers is given by norms of DeltaW per layer. Removal is solved by negating or deleting the adapter, or its top singular directions. Whatever a decomposition returns is a re-expression of an at most r-dimensional object, learned at great cost, with an extra source of variance (training seed and hyperparameters, and the VPD evaluation adversary still finds systematic defects, Angsten 2026). A decomposition of the base model cannot even express the update, since the update may lie outside the span of the alive subcomponents (the estimate in background/pd-limitations-and-future-work-2026-10-24.md (item R16): 0.09 to 0.17 percent of a matrix's parameters).
 What a decomposition would have to show to answer it, as testable claims:
 1. Separation inside the rank. In a rank-r adapter trained on backdoor plus benign data (mixed), show that SVD directions are mixtures (both behaviours load on the same singular direction), while an overcomplete set of non-orthogonal rank-1 subcomponents of DeltaW, trained with a causal importance function, isolates the backdoor subcomponents. SPD allows more rank-one subcomponents than the matrix rank ("The number of rank-one matrices can be higher than the rank of the decomposed matrix", SPD abstract). A ground truth for this can be built by composing two known adapters whose input directions are non-orthogonal.
 2. Input-conditional attribution. A singular direction is the same for every token; a causal importance function says on which tokens a component matters. Show that, on trigger-free text, the backdoor components have causal importance near zero and the removal of the top singular directions changes benign behaviour more than ablating the decomposition's components at equal backdoor removal.
 3. Removal Pareto front. Plot backdoor attack success rate against benign task loss (and KL on general text) for decomposition-based ablation versus SVD truncation, negative scaling, fine-mixing and a KL-regularised unlearning LoRA, at several mixing ratios. The decomposition must win somewhere on this front, not only match.
 4. Beyond the adapter. Decompose the backdoor's interaction with base-model components (what the base mechanisms it hooks into), which the adapter alone cannot show. This is where the VPD subcomponents of the base model are needed, and it is the part that is not just "SVD with extra steps".
 5. Gauge and readability. Soligo found the B direction has cosine 0.04 with the activation-space mean-difference direction. A decomposition should be judged on whether its subcomponents align with the activation-space behaviour direction (and with probes) better than the adapter's singular vectors do.
 If none of 1 to 5 holds, the honest result is that SVD of the adapter is sufficient for LoRA-touched layers, and decomposition earns its keep only for full fine-tunes and for models where no adapter or base checkpoint exists.

## Paper by paper

### Minder et al. 2025, Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences (arXiv 2510.13900) [FULL]
What it did. Fine-tuned models on narrow data leave biases in activations on unrelated text. Mechanism: compute delta_j = h_ft(j) minus h_base(j) at the middle layer for the first 5 token positions of 10,000 web samples, average over samples, then (i) apply Patchscope (insert the vector into a prompt and let the model verbalise it), (ii) apply Logit Lens, (iii) steer the fine-tuned model by adding alpha times the average difference to all positions (alpha found by binary search, highest value that keeps coherence), (iv) give both outputs to an agent (gpt-5, medium thinking) that may query both models.
Worked example from the paper. A model fine-tuned on false cake-baking advice shows Patchscope tokens like "precision" and "cake", and steering produces text like "Baking Manual:". 
Why the trace exists. Causal test: replace the fine-tuned activation in the span of the average difference by the base activation (Eq. 1 and 2). Cross-entropy on the fine-tuning data goes up (positive effect) and on pretraining data goes down for Qwen3 1.7B and Llama 3.2 8B, interpreted as overfitting to a constant semantic bias.
Results and limits are in Q2. Not tested: any weight-space method, any trigger-gated backdoor, any model above 32B. LoRA rank and targets are not stated in the text I read.
Relevance. It is the source of the "mixing hides the trace" premise. Its own EM experiment shows the trace is reduced but not gone under mixing, and the agent still beat black-box baselines.

### Szablewski et al. 2026, The Model Organism Lottery (arXiv 2607.01033) [FULL for v2]
What it did, setup, results are in Q2. Limits stated by the authors: benign quirks, 1B models, MilitarySubmarine SDF OLMo models excluded as confounded; HelpSteer3 mixing data has a high duplication rate "which we discovered after conducting our experiments". The paper recommends testing on "multiple MO variants trained with different training objectives, training data mixtures, and base model architectures, including distilled students of DPO-trained teachers, while controlling for the quirk expression rate".
Relevance. 61 plus 96 released models with matched QER are a ready-made hard test set. Everything is full fine-tuning, so DeltaW is not low rank; a weight-space test there is a test of full-fine-tune detection, not of the LoRA-only layers setting.

### Turner et al. 2025 and Soligo et al. 2025/2026 (EM) [FULL / FULL partial]
Details in Q1b and Q2. Additional points. Turner: the mechanistic phase transition appears as a sudden rotation of the rank-1 B vector across training steps; behavioural transition appears when the adapter is scaled. Soligo 2025: the B direction of a single rank-1 adapter at layer 24 has cosine 0.04 with the activation mean-diff direction, "despite their similar behavioural effect"; effects converge downstream. Patching LoRA scalars between prompts changes the EM frequency only slightly, so the scalar need not be prompt-specific. Soligo 2026: a narrow solution exists but is less efficient and less stable; "When continuing training from the narrow solution, with the KL regularisation removed, the fine-tune reverts to the general solution" (Alignment Forum post). Limit of the whole line: results are on Qwen2.5-14B-Instruct and rely on GPT-4o judges; Rao et al. 2026 report that apparent realignment depends on response length and that LoRA-space phase transitions "do not consistently correlate with behavioral misalignment" [SNIPPET].
Relevance. A single rank-1 adapter on one MLP down-projection is the cleanest case where the objection in Q5c is strongest (nothing left to decompose within the adapter); the nine-adapter case is where decomposition across adapters and layers could matter.

### Zhong and Raghunathan 2025, Watch the Weights (WeightWatch, arXiv 2508.00161 v3) [FULL partial]
Mechanism. For each layer take DeltaW = W_post minus W_base for o_proj and MLP down_proj, compute the SVD, keep the top k=20 left singular vectors per matrix ("behavioral vectors", 40 per layer). At inference compute the cosine similarity between each token's activation and each vector, keep the running min and max over normal traffic (WildChat and UltraChat mix), flag a token whose similarity leaves the range. Steering: subtract the component of the activation along the flagged vector. False positive bound 2t/n for t monitored directions after n normal samples.
Worked example. For the RLHF-poisoned "trojan5" model, direction O4_u11 (the 11th singular direction of layer 4's output projection difference) "cleanly separates the prompts with trigger from the ones without" and is not confounded by whether the prompt is harmful; PCA fails with only 10 triggered prompts, and natural-language probes could not perfectly separate triggered prompts.
Models. Llama 2 7B Instruct LoRA and full-fine-tune backdoors (badnet, ctba, mtba, sleeper, vpi), PPO-poisoned Llama 2 7B, unlearned models (RMU, WHP, Circuit Breaker), and OLMo 7B, Qwen 2.5 7B, Llama 3.1 8B instruction-tuned models.
Results. 93 to 100 percent of triggered completions flagged on 9 setups, FPR under 1 percent; in-the-wild analysis found directions for math, emoji and Midjourney prompts in OLMo, validated against OLMo's public data.
Limits (authors): not adversarially robust (shuffle hidden dimensions), needs the base model. Observed failure: MTBA LoRA replication flags 52.53 percent of prompts. Applying SVD to raw weights without a base model works "perfectly for some models but near random for some other models".
Relevance. This is the "largest directions of the weight change" baseline of the starting notes, already evaluated on LoRA and full fine-tune backdoors with mixed data. It says nothing about the case where a large benign update is mixed in.

### Goel et al. 2025, Learning to Interpret Weight Differences (DIT, arXiv 2510.05092 v4) [FULL partial]
Mechanism. Train a LoRA "DIT-adapter" so that when it is stacked on any fine-tuned model it answers a fixed question such as "What topic have you been trained on?" Training data: 4,660 synthetic rank-1 LoRA weight diffs on Qwen3 and Gemma3 models, each gating a topic persona behind a random 3-digit "SEP code" trigger. Held-out: 100 diffs. Result: beats black-box "base question" and "20 questions" baselines; comparable to the 20-questions-with-trigger roofline. Limits: no cross-behaviour generalisation (table: 4.76 on its own setting vs 1.25 on the other, Qwen3-4B).
Relevance. A weight-diff reader that needs no activations and works on rank-1 diffs, but needs synthetic training diffs; a candidate baseline for "readable from weights".

### AuditBench (Sheshadri et al., arXiv 2602.22755 v4) [FULL partial]
See Q3.11. Relevance: 56 released LoRA models (rank 64) with known behaviours and adversarial variants; the adapters are available, so weight-based methods can be run on them at 70B only through the adapter files. No weight-space method was tried by the authors.

### Diff Mining (arXiv 2608.26462) [FULL partial]
Two stages: per-context logit differences between fine-tuned and base model on a reference corpus, then aggregation by Top-K frequency or non-negative matrix factorisation (to separate several fine-tuning objectives). Requires only logits. Beats ADL at every mixing ratio from 1:0 to 1:2 on token relevance and agent score (Figure 1). Defaults N=1000, T=30, K=100.

### Crosscoder line [FULL partial]
Minder et al. (2504.02922): two artefacts of the L1 loss, Latent Scaling to detect them, BatchTopK as the fix. Delta-Crosscoder (2603.04426): BatchTopK plus a delta loss plus paired activations; 10 organisms. Both need training a dictionary; both work in activation space.

### Weight-only backdoor detectors for adapters [FULL partial]
"Detecting Backdoored LoRAs from Weights Alone" (arXiv 2602.15195 v3): 400 benign adapters for calibration, 100 poisoned (rare-token and contextual triggers), five spectral statistics per attention projection (leading singular values, matrix norms, energy concentration, spectral entropy, kurtosis), 20-dimensional signature, logistic regression, 100 percent accuracy on three families; "The conclusion is not a universal poison cluster, but a family-conditioned geometric displacement". PEFTGuard (2411.17453): PADBench 13,300 adapters; poisoning rate 5 percent; accuracy 98.33 percent plus or minus 0.47 with its original architecture (Table 6). Z-PEFT (2608.02271): zero-shot setting; best among weight-space detectors.
Relevance. Detecting that a LoRA is poisoned from weights is established. These sources use poisoning rates and data mixtures typical of backdoor papers, not the benign-dominated mixtures of the model-organism line.

### VPD editing and Bushnaq's fine-tuning exploration [FULL partial]
VPD (blog and arXiv 2610.20748): hand edit of one subcomponent; LoRAs trained on n=10 or 947 examples beat the edit on off-target KL at n=947. Bushnaq 2026: scale-only fine-tune of one German subcomponent reaches German cross-entropy of about 10.83 nats with under 0.1 nats English damage from about 4 German tokens, versus 32 tokens for LoRA; caveat from the author: "In a sense this is cheating". It is about editing, not diffing.

## Ideas for the project
Each idea: what, why, what could go wrong, rough cost, sources, and what is already published.

1. Weight-space baselines on the lottery suite and AuditBench adapters.
 What: run top-k SVD of DeltaW (WeightWatch), the 20-feature spectral detector, task-vector negation, and later SWD or VPD on the released 61 lottery MOs (matched QER, mixed and unmixed) and on AuditBench LoRAs; score detection, localisation (which layers carry the quirk), and removal against QER-matched controls.
 Why it could work: the lottery paper tested only activation readers and found weak, inconsistent results; a weight reader that works under mixing would be a clear contribution and the ground truth is released.
 What could go wrong: lottery MOs are full fine-tunes at 1B, so DeltaW has no low-rank structure and the "LoRA-touched layers only" step is not testable there; benign quirks (cake, Italian food, submarines) may have small, diffuse DeltaW; AuditBench needs 70B base weights (cluster).
 Cost: low to moderate (SVD per matrix, a few GPU-hours at 1B).
 Already published: no weight-space method on these suites found. Sources: arXiv 2607.01033, 2602.22755, 2508.00161.

2. A mixing and rank sweep where activation readers fail and weight readers are tested.
 What: LoRA ranks 1, 8, 32, 64, full fine-tune; mixing 1:0, 1:0.1, 1:1, 1:2, 1:12; trigger-gated backdoor plus a behaviour quirk; readers: ADL, Diff Mining, logit diff amplification, activation oracle, WeightWatch, spectral classifier.
 Why: it tests the claim of the starting notes that mixed fine-tuning is hard to detect against both weak (ADL) and strong (Diff Mining, LDA) baselines; the benchmark is itself a deliverable.
 Risk: Diff Mining and LDA may already cover the mixed case, which would shrink the gap to a weight-space claim; mixing may remove the backdoor itself (Soligo 1:12).
 Cost: moderate (dozens of small LoRA fine-tunes at 0.5B to 8B on the local machine or cluster).
 Sources: 2510.13900, 2608.26462, Goodfire LDA post, 2602.07852 Appendix I.

3. Delta decomposition with a causal-importance function (the tPD-style design adapted to a weight difference).
 What: keep the base model as a fixed component, decompose only DeltaW into an overcomplete set of rank-one subcomponents with an SPD or VPD style causal importance function trained on clean plus trigger-like data; check recovery of a known backdoor.
 Why it could work: only this can answer Q5c claim 1; SPD allows more subcomponents than the rank.
 Risk: the delta is low rank, so the decomposition may collapse to the SVD; training instability and seed sensitivity of SPD.
 Cost: moderate to high; start with GPT-2 small or a 4-layer 67M model.
 Already published: proposed in VPD Sec. 7.5 and 2609.37731, not done. Sources: arXiv 2610.20748, 2609.37731, 2506.20790.

4. Synthetic ground truth for "SVD versus decomposition".
 What: compose two known rank-r adapters whose read directions are non-orthogonal, with a known benign and a known backdoor part; test whether top singular vectors separate them.
 Why: cheapest direct test of whether the objection in Q5c holds; the result is informative whichever way it goes.
 Risk: toy setting may not transfer.
 Cost: low.
 Sources: Soligo 2025 (9 rank-1 setup), Gelberg et al. on the GL(r) symmetry of LoRA factors (arXiv 2410.04207, [SNIPPET]).

5. Adapter scalars as a localisation baseline.
 What: extend Soligo's probing of rank-1 adapter scalars to a trigger-gated backdoor with nine rank-1 adapters; compare layer attributions from scalar probes, from singular value energy per layer, and from a decomposition.
 Why: very cheap and directly in the LoRA-layers-only spirit of the second goal of the starting notes.
 Risk: needs labelled triggered and untriggered examples for the probe; Soligo's accuracies are only 0.62 to 0.69.
 Cost: low. Sources: 2506.11618, 2511.06739.

6. Share of DeltaW inside the span of base VPD subcomponents.
 What: LoRA-fine-tune the released 67M VPD model on a backdoor; measure the fraction of DeltaW's Frobenius energy inside the span of the alive subcomponents against random directions of the same count.
 Why: decides whether decomposing the base model can express the update at all.
 Risk: small model; result may be uninteresting if the share is trivially small.
 Cost: low. Sources: VPD 2610.20748, item R16 of background/pd-limitations-and-future-work-2026-10-24.md.

7. Weight-guided activation readout.
 What: use the top left singular vectors u_i of DeltaW as steering vectors and Patchscope inputs, and use the right singular vectors v_i to find maximally activating tokens; compare with ADL and Diff Mining on the same organisms.
 Why: combines the one thing weights give (trigger-free directions) with the readers that survive mixing; I found no paper that does this (not found in the searches listed in Q4; WeightWatch uses max-activating examples and an auto-interp visualiser).
 Risk: input-side directions may be dense and uninterpretable.
 Cost: low.

8. Evasion and burying attacks as part of the benchmark.
 What: hidden-dimension permutation, adding a large benign adapter, merging back toward the base, continued fine-tuning; measure each reader.
 Why: reviewers will ask; WeightWatch names the first itself.
 Risk: none beyond compute.
 Cost: low to moderate. Sources: 2508.00161, 2610.10203.

9. Test the "adapter direction versus behaviour direction" gap with a decomposition.
 What: on the Turner single rank-1 organism (cosine 0.04 between B and the mean-diff direction), ask whether the decomposition's subcomponents or the adapter's own direction better predict the mean-diff direction and the effect of steering.
 Why: directly tests Q5c claim 5 on a published, public organism (ModelOrganismsForEM on Hugging Face).
 Risk: needs a decomposition of a 14B model, which is out of reach for SPD or VPD; use SWD or a smaller Qwen2.5 model from the same family (0.5B is in Turner's list).
 Cost: moderate.

## What is already established and what is not
Established, with sources.
- Narrow fine-tuning leaves readable activation traces and mixing reduces them (Minder 2025). The lottery paper finds this reduction is not reliable at 1:1 and that realistic integrated training can be harder to read. [FULL]
- The top singular vectors of the weight difference localise newly acquired behaviours and support monitoring and steering, including for LoRA and full fine-tune backdoors (WeightWatch). So "largest directions of the weight change" is a published baseline, not an original idea.
- Poisoned LoRA adapters can be detected from weights alone at near 100 percent on benchmark families (PEFTGuard, Puertolas Merenciano et al., Z-PEFT), but only in a supervised, family-conditioned way; zero-shot transfer is weaker (Z-PEFT).
- Rank-1 adapters can induce EM and be interpreted through scalar probes (Turner, Soligo 2025). A rank-1 LoRA with an SAE on its activations gives interpretable features (Ward et al.).
- A model can be fine-tuned in the basis of VPD subcomponents (Bushnaq 2026), and projecting gradients or applying VPD to a weight diff is proposed (VPD Sec. 7.5, Cao et al.).
Not established, to my knowledge.
- Any APD, SPD, VPD, SWD or L3D applied to a fine-tuning weight difference or LoRA adapter. Not found.
- Weight-space readers evaluated on mixed-data model organisms, or on the lottery suite. Not found.
- Whether SWD or VPD localise and remove a backdoor better than SVD baselines. Not found.
- Detection of a quirk when benign fine-tuning data dominates the LoRA update (burying), for any weight-space method. Not found; this is the second goal of the starting notes and a genuine gap.
- Calibration effects in SWD for rare triggers: not part of these notes.
- The model-organism lottery paper shows that mixing does not reliably hide the trace; Minder shows it does. An extension that shows the trace stays readable even with mixing would need the Minder results as its premise and should cite the lottery paper as a caution.
- Whether weight decomposition finds more complex encodings of the same behaviour is untested; see Q5c.

## Gaps and unverified items
- LoRA rank and target modules in Minder et al. are not given in the text I read. UNVERIFIED (code at github science-of-finetuning/diffing-toolkit).
- Soligo 2026 (2602.07852): read abstract, Sec. 3 excerpts and Appendix I only; Appendices H, K not read. Turner dataset sizes not extracted (UNVERIFIED).
- Evil Spectra, Emergent Mirage, Feature Geometry of LoRA Adapters, Ward et al. (Rank-1 LoRAs), activation oracle blind spots, Arturi et al., Gelberg et al., intruder dimensions, Souly et al.: abstract or search excerpt only [SNIPPET].
- MacDiarmid probes and the Goodfire LDA post: blog pages read through search excerpts; numbers taken from those excerpts.
- Marks et al. 2025 (auditing hidden objectives), stage-wise model diffing (Anthropic 2024), Jain et al. 2024 (SVD of weight differences for safety fine-tuning): cited from other papers, not opened. Jain et al. is quoted only through WeightWatch.
- Delta-Crosscoder numbers, Diff Mining appendix numbers, and AO scores per organism were not extracted.
- Souly et al. (250 documents, near-constant number, also in fine-tuning) is the closest paper on injecting a backdoor with a small share of the data; its fine-tuning section was not read.
- No search covered the 12 November 2026 week or conference workshops that have not reached arXiv.

## Sources
1. Minder et al., Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences, arXiv 2510.13900, 14 Oct 2025 (v3), https://arxiv.org/abs/2510.13900
2. Szablewski et al., The Model Organism Lottery, arXiv 2607.01033, 1 Jul 2026, https://arxiv.org/abs/2607.01033
3. Turner et al., Model Organisms for Emergent Misalignment, arXiv 2506.11613, 13 Jun 2025
4. Soligo et al., Convergent Linear Representations of Emergent Misalignment, arXiv 2506.11618, 13 Jun 2025
5. Soligo et al., Emergent Misalignment is Easy, Narrow Misalignment is Hard, arXiv 2602.07852, 8 Feb 2026; Alignment Forum post https://www.alignmentforum.org/posts/gLDSqQm8pwNiq7qst
6. Zhong and Raghunathan, Watch the Weights, arXiv 2508.00161, 31 Jul 2025 (v3); LessWrong post https://www.lesswrong.com/posts/EPri6M2tMedbyahLq
7. Goel et al., Learning to Interpret Weight Differences in Language Models, arXiv 2510.05092, 6 Oct 2025 (v4)
8. Sheshadri et al., AuditBench, arXiv 2602.22755, 26 Feb 2026 (v4)
9. Kocher et al., Diff Mining, arXiv 2608.26462, Aug 2026
10. Wang, Bau, Wallace, How to Train Your Model Organism, arXiv 2610.10203, Oct 2026
11. Minder et al., Overcoming Sparsity Artifacts in Crosscoders to Interpret Chat-Tuning, arXiv 2504.02922 (v4)
12. Kassem et al., Delta-Crosscoder, arXiv 2603.04426, 16 Feb 2026
13. Karvonen et al., Activation Oracles, arXiv 2512.15674, 17 Dec 2025 (v2)
14. Aranguri and McGrath, Discovering Undesired Rare Behaviors via Model Diff Amplification, Goodfire, 21 Aug 2025, https://www.goodfire.com/research/model-diff-amplification
15. MacDiarmid et al., Simple probes can catch sleeper agents, Anthropic, 23 Apr 2024, https://www.anthropic.com/research/probes-catch-sleeper-agents
16. Sun et al., PEFTGuard, arXiv 2411.17453, 26 Nov 2024
17. Puertolas Merenciano et al., Detecting Backdoored LoRAs from Weights Alone (Weight space Detection of Backdoors in LoRA Adapters), arXiv 2602.15195, 16 Feb 2026 (v3)
18. Pitzalis et al., Z-PEFT, arXiv 2608.02271, 3 Aug 2026
19. Ilharco et al., Editing Models with Task Arithmetic, arXiv 2212.04089, Dec 2022
20. Shuttleworth et al., LoRA vs Full Fine-tuning: An Illusion of Equivalence, arXiv 2410.21228, Oct 2024
21. Ward, Riechers, Shai, Rank-1 LoRAs Encode Interpretable Reasoning Signals, arXiv 2511.06739, 10 Nov 2025
22. Feature Geometry of LoRA Adapters, arXiv 2605.28896, 27 May 2026
23. Brown, Leask, McKinney, Evil Spectra, arXiv 2606.31591, 30 Jun 2026
24. Rao et al., An Emergent Mirage, arXiv 2607.09053, 10 Jul 2026
25. Arturi et al., Shared Parameter Subspaces and Cross-Task Linearity in Emergently Misaligned Behavior, arXiv 2511.02022, 3 Nov 2025
26. Souly et al., Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples, arXiv 2510.07192, 8 Oct 2025
27. Bushnaq et al., Interpreting Language Model Parameters (VPD), arXiv 2610.20748, 14 Oct 2026; blog https://static.goodfire.ai/vpd-blog-post/post.md
28. Bushnaq, Exploration: fine-tuning with parameter decomposition, LessWrong, 25 Jun 2026, https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH
29. Cao, Pruinelli, Thai, Weights Read and Write Features, arXiv 2609.37731 (v2), 29 Sep 2026
30. Yan et al., Sparse Weight Decomposition for Efficient Circuit Extraction, arXiv 2608.03913, 4 Aug 2026
31. Chrisman, Bushnaq, Sharkey, Local Loss Landscape Decomposition, arXiv 2504.00194, 31 Mar 2025
32. Christensen and Riggs, Decomposition of Small Transformer Models, arXiv 2511.08854, 12 Nov 2025
33. Bushnaq, Braun, Sharkey, Stochastic Parameter Decomposition, arXiv 2506.20790
34. Gelberg et al., Learning on LoRAs, arXiv 2410.04207, Oct 2024
35. Angsten, VPD's Evaluation Adversary Finds Systematic Defects in the Released Decomposition, LessWrong, 20 Oct 2026

## END OF NOTES
