# Findings of the research on the PD notes

Date: 12 November 2026, revised 13 November 2026 after a full reading of every source that had been read only in part (notes/10a to 10d). Sources are cited as [S1] to [S63] and listed in `sources.md`. The main terms are defined at the top of `PLAN.md`. "The notes" are the starting list of questions that began this project; they are not published. The detailed reading notes, with quotes and section numbers, are in `notes/01` to `notes/09`. Statements marked "analysis" are reasoning from the sources and are not published or tested results.

## 1. Summary

1. No published or posted work was found that applies a weight-space decomposition (APD, SPD, VPD, tPD, ASPD or SWD) to a fine-tuning weight difference, a LoRA adapter or a backdoor. VPD names the decomposition of a fine-tuning weight difference as future work, and ASPD names a related idea, the joint decomposition of activation differences and parameters of a fine-tuned model [S4, S6]. Searches for it found no such work. Unpublished work cannot be excluded. Activation-space decompositions (sparse autoencoders) have been applied to both [S55, S57]. Three sources added on 13 November keep the statement narrow (`notes/12-review-added-sources.md`): weight readers exist that describe a LoRA update or detect a backdoor from weights alone, without a decomposition into units and without causal localisation [S61, S63]; the LoRAcles authors name the decomposition of weight differences into lower-rank components as future work and cite SPD and VPD [S63]; and sparsification can switch a planted behaviour on in image classifiers [S62]. So the idea is posted. What was not found is the experiment.
2. The surrounding task is not open. Detection and removal of LoRA backdoors are already done with simpler tools, each under conditions. A monitor built from the singular vectors of the weight difference flags 93 to 100 percent of triggered completions at under 1 percent false positives on most of its nine setups; it needs the base model, flags a backdoor only when a triggered input arrives, and has one weak LoRA case at 66.67 percent [S21]. A weight-only classifier reaches 100 percent on held-out adapters, when it was trained on labelled adapters of the same family [S22]. A layer-by-layer weight edit against one difference-of-means direction lowers attack success from about 99 percent to between 1.7 and 5 percent, when the trigger is known [S29]. A project framed as "a better backdoor detector" enters a heavily published category.
3. SWD differs from the description in the notes in three ways. It already uses mean ablation as its default. As released, it is not overcomplete: the paper and the code set the number of units to min(d_in, d_out). Its units are linear paths with no activation-sparsity gate and no per-input importance [S1].
4. The concern in the notes about rare triggers is consistent with the SWD code. The solver chooses which entries are nonzero from the diagonal of the activation Gram matrix only [S1, notes/01]. That a rarely active direction therefore has little influence on the units is analysis, and the pilot tests it.
5. The Goodfire post does not test weight-space decomposition. It makes the neuron basis a baseline that the project must include, and it supplies a protocol for testing whether a unit is human-readable [S10].
6. The SHAP hypothesis in the notes is half right. Causal importance (CI) is a learned selector of a small sufficient subset, not an average marginal contribution, so Shapley-specific fixes do not transfer. The evaluation methods of that literature do transfer, and none has been applied to PD [notes/07].
7. A full VPD decomposition from scratch does not fit one 3-day job on one GPU. Analyses on the released decomposition, a short warm start of it on a fine-tuned model, single-matrix runs and tPD runs do fit [S7, notes/02].

## 2. Answers to the questions in the notes

### 2.1 Mean ablation in VPD

The notes ask whether VPD uses mean ablation, whether the authors tried it, and whether this project should. VPD does not use mean ablation, and no PD paper, handbook entry, issue or code path tests it [S2, S3, S4, S7].

In SPD, VPD and tPD a weight matrix is a sum of rank-one pieces u vᵀ, where v reads from the input and u writes to the output. On an input x, the piece contributes u · (vᵀx). A mask value m between 0 and 1 multiplies the scalar vᵀx. With m = 0 the whole contribution is removed, including its average over the data. This is a zero ablation of the scalar vᵀx. VPD section 7.6.2 states that work on parameters "avoids the need to choose a baseline in activation space". That is only partly correct, because a mask toward zero is itself a zero baseline. VPD section 5.4 describes a "bias" subcomponent whose ablation "does essentially destroy performance" [S4]. This is the behaviour that the argument quoted in the notes predicts.

A mean-ablation version is simple to state (analysis). Let μ be the average of vᵀx over clean data. Replace the masked contribution by u · (m · vᵀx + (1 − m) · μ). At m = 0 the piece then writes its average value and loses only the part that changes between inputs. A small example: if vᵀx is 3.1 on one input and its average is 3.0, zero ablation changes the output by 3.1·u, and mean ablation changes it by 0.1·u.

Recommendation: yes, for PD. Report both zero and mean ablation for every removal, with the mean taken over clean data. The first test needs no retraining: evaluate the released VPD decomposition under mean masks and compare with the published zero-mask numbers. The cost is a few GPU hours. One caveat applies: the released CI function was trained for zero ablation, so a convincing result needs a retrained CI function. This is item R5 of `background/pd-limitations-and-future-work-2026-10-24.md`, now with a concrete formula and a no-retraining first step [S52].

For SWD the question is already answered. See 3.1.

### 2.2 Whether SWD uses the APD attribution and top-k

Partly correct. For a single rank-one unit, the APD attribution and the SWD score are the same first-order quantity, z · ∂g/∂z, where z is the activation of the unit and g is the output measure (analysis in notes/09). The differences are in how the score is used.

- APD computes the attribution inside training, on every batch, and its top-k choice changes per input. This is the part that SPD replaced, because the top-k size "would usually not be known in advance" and gradient attributions "are often poor approximations of ground-truth causal importance" [S3].
- SWD first factorises the matrix with no attribution at all. It then ranks the units once per task, after the fact, by the clipped average of z · ∂g/∂z on a task logit margin, and takes nested top-k sets [S1].

So SWD did not inherit the training problems of APD. It does share the weaknesses of first-order attribution. One specific inconsistency exists in the default SWD protocol (analysis in notes/09, not stated in the paper): the score uses z, which measures the effect of setting the unit to zero, but the ablation sets the unit to its mean. A unit that sits near a constant value gets a high score and does almost nothing when it is mean-ablated. Example: z near 3 with a spread of 0.1 and a gradient of 0.2 gives a score of 0.6, while the first-order effect of mean ablation is 0.02.

### 2.3 Adding the SPD and VPD improvements to SWD

Technically yes (analysis). An SWD unit has a scalar activation z, so a mask m can interpolate between z and its mean μ. A learned mask with stochastic and adversarial sampling, as in VPD, can be trained on frozen SWD units. The SWD paper already includes a baseline named VPD-Recon-CI that puts a CI mask on VPD components, but not on SWD units [S1].

The main risk is structural. VPD trains its pieces so that they can be ablated. SWD units were never trained for that, and SWD has no activation-sparsity gate, so units are not switched off by design. Individual linear activations can still be zero, and dead components can exist. Learned masks on SWD units may therefore come out dense. This must be tested before it is planned as a contribution.

### 2.4 New components, readability and superposition in SWD

- Readability: the paper gives anecdotal evidence only. A language model labelled 6 to 9 units from the `c_proj` matrices of GPT-2 layers 6, 8 and 10 (two per layer in the figure, three per layer in the table), from their 20 highest-activating contexts in one text sample of 2,048 tokens. Four of the six labels in the figure are about numbers. There is no detection score, no random-unit control and no comparison with neurons, transcoder features or VPD subcomponents. The paper itself "cautions against treating every unit as independent or monosemantic" [S1].
- Superposition: as released, SWD does not use more units than the smaller dimension of the matrix. In the paper's standard setting, in the code and in every released checkpoint, the number of units is m = min(d_in, d_out). The form of the method would allow more, but neither the paper nor the code tries it. One appendix mentions a "1,536-unit" factorisation; the release manifest shows that this is the total of two 768-unit matrices in one checkpoint, not an overcomplete factorisation. The zero-data variant was run on one GPT-2 matrix only. For GPT-2 layer 8 `c_proj` (3,072 inputs, 768 outputs) this is 768 units. The paper makes no superposition claim [S1].
- New components: the released pipeline ranks units for a task that the user defines. Nothing in it discovers an unknown behaviour.

The statement in the notes ("probably no, as units ≤ matrix rank by default") is correct in effect, with one correction: the unit count is the released inner width min(d_in, d_out), which is not bounded by the algebraic rank of the matrix and can exceed it.

### 2.5 The closeness of SHAP and VPD importance

Half right. Section 6 gives the detail.

### 2.6 The side experiment: calibrated SWD with and without trigger examples, zero-data SWD, trigger rarity

The plan runs this experiment first, because it decides whether SWD results on a fine-tuned matrix can be interpreted. Two facts are consistent with the concern in the notes [S1, notes/01]:

- The SWD objective weights the reconstruction error by the Gram matrix G of the calibration activations. If a fraction p of the calibration tokens is triggered, the trigger enters with weight p.
- In the released code, the step that chooses the nonzero entries sees only the diagonal of G. The full G is used only in a final refit of one factor.

A second, earlier question follows (analysis): the factorised matrix AB is only an approximation of the fine-tuned matrix. The approximation itself may remove the backdoor. If it does, SWD circuits cannot say anything about the backdoor. This "survival" test is the first experiment of the plan. Related results exist for pruning, which uses a similar activation-weighted objective: Wanda pruning at 50 percent sparsity lowered the attack success of one refusal backdoor from 94.50 to 22.00 percent in one benchmark, while jailbreak backdoors in the same benchmark barely changed (96.14 to 85.66 percent on average) [S26]. One attack builds behaviours that appear only after pruning [S53].

## 3. Corrections to the earlier notes

### 3.1 Mean ablation is already the SWD default

SWD replaces the units outside the circuit by their mean activation over the circuit-training split. The paper gives the reason: mean ablation "removes input-dependent variation while preserving each unit's average activation level". Zero ablation appears only as a robustness check in Appendix C.3, where the unit rankings from the mean-ablation run are reused and not recomputed [S1]. The paper and the code were checked for this. The planned extension "use mean ablation as a check" should be removed. The useful direction is the opposite one: add zero ablation, resample ablation and an adversarial check to SWD, and keep the ablation type fixed when SWD is compared with VPD.

### 3.2 "Not analysing the whole model is a limitation of SWD"

SWD works on single matrices by default. Whole-model replacement is the harder case and exists only for GPT-2 small, where all 48 matrices are replaced and the nonzero values are then fine-tuned [S1]. Analysing only the LoRA-touched matrices is the normal use of SWD, not a workaround.

### 3.3 Released SWD checkpoints

The released files cover GPT-2 small (layer 8 `c_proj`, layer 8 full MLP, and all 48 matrices), Qwen2.5 0.5B, 1.5B and 3B (one `down_proj` each, at layers 12, 14 and 18) and Qwen3.5-27B (layer 31 `down_proj`) [S1]. Three caveats matter for the project:

1. Working from checkpoint weights alone is possible only with the zero-data variant, which was tested on one GPT-2 matrix. The single-matrix checkpoints used between 1,024 and about 1.05 million calibration tokens, and the full GPT-2 checkpoint used 4.19 million for the factorisation plus 16.38 million for fine-tuning the nonzero values.
2. All released checkpoints decompose base models. A fine-tuned or backdoored model needs its own factorisation. The code is public under Apache 2.0, and a single-matrix factorisation is estimated at seconds to minutes (estimate, the paper gives no compute figures).
3. The evidence for larger models rests on one matrix of one 27B model. The Qwen checkpoints cover `down_proj` only. Gate and up projections are not decomposed.

The single rank-1 adapter of the emergent-misalignment LoRA work is in Turner et al. (MLP down-projection of layer 24 of Qwen2.5-14B-Instruct) [S18]. Soligo et al. build their main organism from nine rank-1 adapters and also study the single adapter [S19]. The public rank-1 organisms are on Qwen2.5-14B and Llama-3.1-8B; the small organisms in the suite (Qwen2.5-0.5B) are rank-32 adapters on all matrices.

### 3.4 The papers that the notes refer to

- Minder et al., "Narrow Finetuning Leaves Clearly Readable Traces in Activation Differences" [S15]: mixing ordinary web text into the fine-tuning set already reduces the readable trace at a ratio of 1:0.1. At 1:1 no investigating agent reaches a passing grade on average, and at 1:2 steering approaches the baseline. Some trace remains for one small model and for emergent-misalignment organisms mixed with chat data. All its organisms are LoRA adapters on all linear layers.
- Szablewski et al., "The Model Organism Lottery" [S16]: it uses full fine-tuning on 1B models, releases 61 organisms plus 96 distilled students, and tests activation-based readers only. It contains no weight-space method. In this paper 1:1 mixing does not reliably hide the trace.
- Souly et al., "Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples" [S24]: the best match for a paper in which about 1 percent of the data injects a backdoor; no paper has 1 percent as its main result. 250 poisoned documents were enough for models from 600M to 13B parameters, which is 0.00016 to 0.0035 percent of the training tokens. Their point is that the count matters, not the share. A 1 percent rate does appear in the LoRA detection paper [S22].
- Le et al., GRACE [S47]: the first version, GICS, has "Intervention Counterfactual Samples" in its title; later versions are named GRACE.

### 3.5 Item R13 of the earlier document

R13 predicted that a decomposition trained on clean data gives a dormant backdoor no subcomponent of its own, and that its weights end up in the delta component, in dead subcomponents, or spread over other subcomponents. The released VPD configuration penalises the delta component strongly, while about 29,000 of the 38,912 subcomponents are dead and hold weights at no cost. Among the three places, the dead subcomponents are therefore the most likely (analysis in notes/02, untested). The prediction is about a decomposition trained on the fine-tuned model, so only a warm start or a new run can test it.

## 4. What is already published and what is not

### 4.1 Published

| Part of the idea | Published work | Reported result |
|---|---|---|
| Flag triggered inputs with a monitor built from the weight difference | WeightWatch [S21] | 93 to 100 percent of triggered completions flagged on most of nine setups, under 1 percent false positives; one LoRA setup reaches 27.27 percent of prompts and 66.67 percent of completions; needs the base model and cannot audit a model before a triggered input arrives |
| Detect a poisoned LoRA from weights only | Spectral detector [S22], PEFTGuard [S23] | Spectral detector: 100 percent on held-out adapters of the same family, trained on labelled adapters. PEFTGuard: 98 to 100 percent on held-out adapters of the same attack, base model and rank; 50 to 64 percent when transferred to a different attack |
| Remove a backdoor by a weight edit | NEEDLE [S29]; trigger-difference projection [S33] | NEEDLE: mean attack success 99.08 to 5.00 percent over six attacks on Qwen3-4B, capability loss 0.72 percent, trigger must be known. Projection of one direction out of the adapter: attack success to 0.0 percent on rank-8 LoRA backdoors in Qwen2.5 models from 0.5B to 7B, also in a variant that needs no trigger; it fails on one other model family, and the backdoor returns after fine-tuning on 5 samples |
| Remove a backdoor by damping neurons | DeCNIP [S27] | Mean attack success 65.18 to 2.90 percent with about 0.1 percent of neurons (authors' Table 5: a mean over five models of 7B to 9B and four attacks, two of which are weight edits; the paper's per-attack table gives about 3.3 percent; the method searches for the trigger itself) |
| A pruning mask for backdoor removal, trained with an adversary in the objective | Adversarial Neuron Pruning [S30] | Image classifiers, neuron basis, 1 percent clean data and no trigger; attack success 0.28 to 3.98 percent at a mean accuracy drop of 1.47 points; the objective has no size term, so the set is not minimal |
| Localise and remove a fine-tuned backdoor in LoRA structure, with necessity and sufficiency tests | TopKLoRA [S28] | Works when the adapter was trained sparse; at least 99.9 percent removal on held-out triggered prompts; trigger known, a visible tag as trigger, models up to 7B |
| Trace of fine-tuning under mixed data, activation readers and a logit reader | Minder et al. [S15], Lottery [S16]; Diff Mining [S17], which reads output logits only | Mixed results; on one organism family (ratios 1:0 to 1:2) Diff Mining does better than the logit-lens form of the activation difference lens at every ratio |
| Mean ablation in circuit analysis | Standard [S41]; SWD default [S1] | |
| Fine-tuning the mask of one VPD subcomponent to remove a language from the 67M model | Bushnaq, German text [S8] | German loss at chance with under 0.1 nats increase on English, from about 4 German tokens (32 for small LoRAs); French and Spanish spared, Italian damaged; one model; no relearning test |

### 4.2 Not found

- Any weight-space decomposition (APD, SPD, VPD, tPD, ASPD, SWD) applied to a fine-tuning difference, a LoRA adapter or a backdoor. In activation space this exists: one small study reports that sparse autoencoders trained on activation differences separate a backdoor better than crosscoders in a 360M model, with a score that is the ceiling of its own metric and with no comparison against a simple direction or probe [S57], and one preprint compares a sparse autoencoder trained on LoRA activation changes with a pretrained dictionary and reports weak overlap, with one seed and no control [S55].
- Any measurement of where an implanted weight update lands in a weight decomposition of the base model.
- A comparison of SWD units with the plain neuron basis.
- Weight-space readers tested where a large benign update is mixed in with the backdoor. WeightWatch and the LoRA detectors were tested only on backdoor models trained on general plus trigger data at the usual poisoning rates.
- Mean ablation applied to PD; a check of CI values against measured effects; an attack protocol with restarts, a step-size-free attack and a gradient-free attack. The two existing third-party audits of the released VPD decomposition test other things [S9].
- A removal in a decomposition basis tested with an adversary over the remaining units. Relearning tests exist for other removal methods [S33] but not for decomposition units.

A known-answer test of interpretability tools on implanted behaviours is itself an established idea [S56, S28]. What was not found is such a test for weight decompositions.

### 4.3 A warning from the closest paper

TopKLoRA reports that circuits found in ordinary dense LoRA adapters are not specific. Ablating a random set of adapter latents of the same size removed the backdoor in 5 of 6 dense-LoRA families [S28]. The paper attributes this to the size and redundancy of dense circuits: they cover 41 to 97 percent of the adapter, so a random set of the same size is also large. Its sparse adapters pass the same control in 5 of 6 families. The paper also finds that its own sparse circuits are not unique: different search orders give sets that overlap by only 7 to 23 percent. A compatible explanation (analysis) is that a LoRA product BA can be rewritten as (BM⁻¹)(MA) for any invertible M, so the individual latents of a dense adapter have no fixed meaning. Two consequences follow for this project. A random control of equal size is required for every removal claim. And the project's setting (an ordinary dense LoRA or full fine-tune, analysed after the fact) is the harder setting.

### 4.4 The strongest objection

If the adapter is available, the weight difference is known exactly and has rank at most r. Its singular value decomposition is already a compact basis. The basis has limits: singular vectors are unique only up to sign, repeated singular values allow any rotation inside the degenerate subspace, and near-equal singular values make the vectors unstable. For a rank-1 adapter the weight change is fully described by one read vector and one write vector.

The objection has one known limit. The singular vectors give the weight change, not the behaviour. In the single rank-1 emergent-misalignment organism, the write vector of the adapter has a cosine of only 0.04, at its own layer, with the mean-difference direction of the behaviour, although removing that direction from the residual stream removes over 98 percent of the behaviour. The authors attribute the low cosine to noise in both vectors and to convergence of their downstream effects, where the cosine reaches 0.42 by layer 40 [S19]. How the written direction turns into the behaviour downstream is not answered by the adapter.

A decomposition can add something in four situations (analysis):

1. The update is not low rank: full fine-tuning, or a high-rank adapter trained on mixed data, where one update contains both benign and backdoor changes that are not orthogonal.
2. The base model is not available, so there is no weight difference to read.
3. The question is not "which directions changed" but "which existing mechanisms of the base model does the update reuse". A sparse representation of the update's write direction in the base write dictionary is a geometric fact about output directions ("write-dictionary concentration"). It does not show that an existing mechanism is reused. A mechanism claim needs read-side evidence (did the existing unit already respond to the trigger) and intervention evidence. The singular vectors do not.
4. Removal quality: fewer side effects at equal removal, or more robustness to relearning, at a matched number of edited units.

The plan is built on these four situations. A known low-rank adapter is kept as the calibration case, and one public rank-1 organism is included to test the limit named above (item A6).

## 5. The Goodfire post "Neurons as an Interpretable Basis"

### 5.1 Content

The post studies Qwen3.6-35B-A3B, a mixture-of-experts model with 5.26 million MLP neurons [S10]. It makes three claims.

1. Sparsity. Keeping only the 320 strongest of 4,096 routed neuron activations per layer and token (92.2 percent removed) raises the loss from 1.886 to 1.940. Removing a random set of similar size raises the loss by 2.33. The sparsified model loses much more on reasoning benchmarks (for example minus 13.0 points on SuperGPQA) until it is fine-tuned on about 100 million tokens.
2. Few roles per neuron. Each neuron is described by the upstream neurons that drive it and the downstream neurons that read it. Firings are clustered into "subcircuits" and then into "modes". Of 5,468 neuron poles, 47 percent have one mode, and 69 percent have a mode that carries at least 90 percent of the damage caused by ablating the pole.
3. Describability. From a written description of a neuron, a judge model predicts where it fires (95 percent accuracy against random text for strong firings), simulates its activations in the highest activation bands well enough to recover 73 percent of what a perfect simulator recovers, and, for 120 of 128 sampled neuron poles (94 percent, main mode only), writes text that activates the pole more strongly than anything in a 10-billion-token corpus.

The post uses mean ablation for the percentile-band and circuit-sparsity experiments and zero ablation for the layer top-K filter, and gives no reason for either choice. It cites APD and SPD once, in a list of references about composition. It does not mention VPD or SWD and runs no weight-space experiment. Critics of the earlier companion essay of October [S11] disputed its reading of superposition and its treatment of weak activations; their points are listed in notes/03. No public response to the November post, no independent replication and no reply from the PD authors were found [notes/03].

### 5.2 Consequences for the project

1. The neuron basis is a required baseline. For an MLP output matrix, the neurons give an exact factorisation: one factor is the identity and the other is the original matrix (analysis in notes/04). It has one unit per neuron, 3,072 for GPT-2 against 768 SWD units, so it lies outside the released SWD family. The SWD paper contains no comparison of SWD units with plain neurons (full read, all appendices). Its only dense controls are an exact singular value decomposition and a random orthogonal basis, on one GPT-2 matrix. Against these, SWD wins clearly when circuits are counted in active edges; when they are counted in selected units, the paper says the dense controls "are competitive on IOI and at low docstring necessity levels" [S1, appendix F]. If SWD units do not beat neurons at matched size on the project's tasks, SWD adds nothing there. Published neuron-level backdoor work exists [S27].
2. The post's protocol is a ready test of readability for SWD units and VPD subcomponents: describe a unit by its inputs and readers, count its modes, and run the four description tests (detection, mode classification, simulation, input synthesis). The post's numbers for neurons are the reference values. This answers the fourth goal of the notes with an established method.
3. The input-synthesis test suggests a way to recover an unknown trigger: write text that maximally activates a suspicious unit. This was validated only for natural neurons and only for their main mode.
4. SwiGLU structure. A neuron in a gated MLP is the product of a gate branch and an up branch. The post finds that the case "both branches negative" (about one third of activations) behaves differently from the rest. The SWD checkpoints on Qwen cover `down_proj` only, which sees the product and cannot separate these cases. A backdoor written by a LoRA on gate or up matrices is outside the released checkpoints.
5. Where decomposition is still needed (analysis). The neuron basis exists for MLP layers only. Attention matrices (query, key, value, output) have no neuron basis, and standard LoRA configurations often target exactly those matrices. This is where a weight decomposition has no free competitor.

### 5.3 A related public result: Sparse Rewiring

On 11 November 2026 a thread and a repository described Sparse Rewiring: a fine-tune of Qwen3-8B that changes only the read weights of 89 existing MLP neurons and matches full fine-tuning on a persona task [S58]. It is an update that reuses existing units by construction, in the neuron basis. The repository's own result files show that the chosen set is one of several that work: three seeds share about one third of their neurons. The full reading, the checks and the uses for this project are in `notes/11-sparse-rewiring-owl.md`, and the plan includes it as item B6.

## 6. SHAP, counterfactual explanations, adversarial robustness and LRP

### 6.1 SHAP and removal-based explanation

All removal-based explanation methods make three choices: how a feature is removed, which model behaviour is measured, and how the measurements are summarised [S35]. CI fits this framework. Removal is an interpolation of a piece toward zero (the framework lists removal to zero, removal to a default value and soft masks among its options). The behaviour is the KL divergence to the original output. The summary is a small sufficient subset chosen by a trained network.

The summary step is where CI and Shapley values differ. A toy example with two redundant copies of one mechanism, each of which alone gives the full output, shows it (analysis in notes/07). The Shapley value gives each copy 0.5. Leave-one-out gives each copy 0. A selector with a penalty on size is expected to keep one copy and drop the other, so CI would be 1 and 0. Item D7 tests this on trained toy models. CI belongs to the family of learned selectors with a penalty on the size of the selected set (INVASE, REAL-X) [S35, S36], not to the Shapley family. L2X, which selects a fixed number of features, is a neighbour [S37].

Deep SHAP, which the notes name, combines the SHAP values of small network components by passing DeepLIFT multipliers backwards. Its reference value stands for the expected input, and the method is exact only if the inputs are independent and the model is linear [S59]. A later paper shows that its result depends on how the same function is written as a network: for the product of three inputs it gives shares of 1/4, 1/4 and 1/2 under one arrangement and 1/3 each when the function is treated as one block [S60]. Two points matter here. Its reference is a mean, which is one more precedent for mean ablation. And a rank-one decomposition is also a rewriting of the network, so any layer-by-layer score of units needs a check that it does not change under such rewriting (analysis).

What does not transfer: Shapley kernels, the efficiency axiom, and any "neutral" baseline. The SHAP literature did not settle the baseline question. Kumar et al. call the choice between conditional and interventional removal "a catch-22" [S38].

What transfers, with no published application to PD:

- Audits of learned explainers. This literature evaluates a learned selector with a separately trained evaluator model, and checks that evaluator against exact per-subset models only on small synthetic data [S36]. One paper warns that such an evaluator may not reflect the original model [S39]. For PD a more direct check is available, because the effect of ablating a subcomponent can be measured on the model itself. No paper measures the accuracy of the CI function (limitation L6 in [S52]).
- The label-encoding problem. Jethani et al. show that a selector trained jointly with its own predictor can encode the answer in which features it selects: on MNIST, a selector that keeps one pixel reaches 96.0 percent accuracy with its own predictor and 11.4 percent under an independent evaluator [S36]. In PD the CI function and the subcomponents are also trained together, and the released VPD CI function has no causal mask (VPD App. A.2, Table 5). Whether encoding happens there is an analogy to test, not a published result.
- Training on masked inputs. Hase et al. find, for text classifiers, that training the model on inputs with removed features makes it up to 22.9 points more robust to removal at a cost of 0.7 points of accuracy, and that this helps more than choosing a better replacement value [S39]. The stochastic masks of SPD and VPD play a similar role (analysis).
- Interaction measures and a gradient-free search over masks as a second attacker.

### 6.2 Counterfactual explanations and adversarial robustness

The VPD adversary is a counterfactual search over masks, used as a test: it looks for a mask that the decomposition claims is harmless but that changes the output. VPD therefore already contains the main idea. What it lacks is the evaluation protocol of the robustness literature [notes/08]:

- A damage curve that reaches a plateau. The values recorded in `background/pd-limitations-and-future-work-2026-10-24.md` for the released decomposition (0.83, 3.84 and 40.2 nats at 20, 80 and 320 attack steps) have not reached one, so no robust value exists yet [S52, S9, S44]. These values were not re-verified in this round.
- A step-size-free attack, restarts, several loss functions, and at least one gradient-free attack [S42].
- Checks for gradient masking [S43].
- Not evaluating only with the attack that was used in training [S44].

These papers study image classifiers under small input perturbations, and they describe their lists as a minimum, not as a guarantee. The transfer to masks over subcomponents is by analogy.

The findings of the third-party audits [S9] resemble known effects (analogy). Defects that transfer across inputs resemble universal perturbations [S45]. A training adversary that finds nothing while a stronger one does resembles the documented gap between the attack used in training and stronger attacks at test time: one defence kept 80 percent accuracy under its training attack and 30 percent under a stronger one [S43, S44]. One caution comes from the backdoor literature: in Adversarial Neuron Pruning, more adversary steps help at a small budget and hurt at a large one [S30], so a stronger adversary inside training is not always better.

For backdoor removal, the "smallest set of units whose removal turns the triggered behaviour into the clean behaviour, while clean inputs stay unchanged" has published relatives: a pruning mask trained with an adversary in the neuron basis of image classifiers, with no size term [S30], and necessary and sufficient sets in the sparse-LoRA basis [S28]. It is not published in a decomposition basis, and no work puts an adversary over the remaining units after a removal.

### 6.3 LRP and gradient attribution

Plain gradient-times-activation fails where functions saturate. A worked case from notes/09: for a softmax with logits (8, 0), the first-order estimate of the effect of removing the large logit is 186 times too small. RelP keeps the cost of attribution patching (two forward passes and one backward pass) and replaces gradients by LRP propagation rules. Its correlation with exact activation patching on GPT-2 Large MLP outputs is 0.956, against 0.006 for plain attribution patching. That is the largest gain in the paper. On Qwen2-7B MLP outputs the gain is from 0.471 to 0.622, and on GPT-2 small attention outputs plain attribution patching is slightly better (0.979 against 0.962). The correlations are over model components, not over single units [S48]. The Goodfire post and Arora et al. use RelP for neuron circuits [S10, S12].

Two limits apply. RelP has been compared with 10-step integrated gradients on neurons and SAE features, where it does better [S48, S12]. No comparison of RelP with AtP* was found; the AtP* paper and the MIB benchmark predate RelP [S49, S50]. In MIB the choice of ablation can matter more than the choice of attribution method: on one task the same method scores 0.29 with mean ablation and 0.03 with counterfactual ablation, where lower is better [S50]. Mean ablation is therefore not the best reference everywhere. And no paper applies LRP, RelP or a centred score to the rank-one units of a weight decomposition. The closest work prunes by contrastive LRP relevance (relevance on general text minus relevance on the unwanted behaviour) in three small language models: about 100 neurons for toxicity and about 7,000 weights for repetition [S51].

## 7. Feasibility verdicts

These are judgements, with the reason and the condition that would change each one.

| Goal in the notes | Verdict | Reason | What would change it |
|---|---|---|---|
| Run SWD and VPD analyses on an implanted backdoor | Realistic | Cheap for SWD; possible for VPD on the released 67M model | |
| Localise the backdoor better than singular vectors and random controls | Uncertain | The update may be spread over many units; random sets already remove dense-LoRA backdoors [S28] | Concentration beyond the controls in A2 |
| Remove the backdoor with VPD | Needs a decomposition of the fine-tuned model | Masking base subcomponents cannot remove an update that is not part of the decomposition | A warm start (A5) or tPD (D1) |
| Show that it adds something over weight diffing and probes | Reach for the LoRA case, open for the full fine-tune and mixed-data cases | Baselines are near their ceiling when the adapter is known | A setting where the SVD of the update fails (section 4.4) |
| Detect that SFT injected something under mixed data, from LoRA-touched layers | Reach | Supervised weight detectors already reach about 100 percent within one adapter family, and are weaker across families; the open part is unsupervised detection with a benign fine-tune as the null case | A decomposition statistic that separates poisoned from benign fine-tunes where spectral statistics do not |
| Extend SWD with learned masks and adversarial ablation | Realistic to build, uncertain to help | Units have no activation gate and were not trained to be ablated | Masks come out sparse in the pilot |
| Mean ablation as an SWD extension | Not applicable | Already the default | |
| Readability of SWD units | Realistic | The Goodfire protocol exists; cost is judge-model calls | |
| Superposition in SWD | Not realistic with the released method | Unit count is set to min(d_in, d_out) | An overcomplete solver (engineering, days, uncertain) |
| Full VPD decomposition of a fine-tuned model | Not realistic as one job from scratch; feasible as a warm start, as chained jobs or for single matrices | At most about 412 H200 hours for the released run (25.8 hours on up to 16 GPUs, inferred from run metadata); the job limit is 3 days on one GPU | Multi-GPU access. tPD reports about 7 percent of the compute for one run on a code subset |
| Transfer SHAP fixes to CI | Realistic as audits, not as a new importance measure | CI is a selector, not a Shapley value | |

## 8. Items that were not verified

- All compute figures for SWD are estimates. The SWD paper and repository give none.
- On 13 November every source that had been read only as an abstract or in part was read again in full, and the documents were corrected from those reads (notes/10a to 10d). What remains unread is stated per source in `sources.md`: mostly figures that are images, some appendices, and sections 4.1 to 4.3 of [S19]. Two numbers in the DeCNIP paper disagree with each other (its Table 5 and its per-attack table).
- The predictions about where a dormant backdoor lands in a VPD or SWD decomposition are analysis.
- Unpublished work is invisible to search. Bushnaq wrote in public LessWrong comments on 10 November 2026 that more results are in private threads, and on 12 November that the team had started to reverse-engineer pieces from the early layers of a Qwen 1.7B model (https://www.greaterwrong.com/users/lblack?show=comments ; notes/02, reference 11).
- The Goodfire post does not describe its modifications to RelP.
