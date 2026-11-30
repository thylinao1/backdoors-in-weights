# Parameter decomposition: current limitations and unfinished future work

Status date: 24 October 2026.

## The four papers

| Name | Paper | Release | Main change |
|---|---|---|---|
| APD (Attribution-based Parameter Decomposition) | Braun, Bushnaq, Heimersheim, Mendel, Sharkey. *Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition.* arXiv 2501.14926 (v4). | January 2025 | First method. Each APD component is a full-size copy of the weights. Gradient attributions and a "batch top-k" rule select the active components. Toy models only. |
| SPD (Stochastic Parameter Decomposition) | Bushnaq, Braun, Sharkey. *Stochastic Parameter Decomposition.* arXiv 2506.20790. | June 2025 | Rank-one subcomponents. A learned causal importance function. Random (stochastic) masks. Larger toy models. |
| VPD (adVersarial Parameter Decomposition) | Bushnaq, Braun, Clive-Griffin, Bussmann, Hu, Ivanitskiy, Linsefors, Sharkey. *Interpreting Language Model Parameters.* arXiv 2610.20748. | Online May 2026 (text dated April 2026); arXiv October 2026 | Adversarial masks. One transformer computes causal importance. Clustering into components. First language model (67M parameters). |
| tPD (targeted Parameter Decomposition) | Vigouroux, Sharkey. *Targeted Recovery of Weight-Space Mechanisms From Neural Networks.* arXiv 2607.13047. | June 2026 | Decomposes only the mechanisms for a chosen set of inputs (the target data). A catch-all component holds all other mechanisms. |

The arXiv numbers put tPD before VPD, but VPD came first. Goodfire, the company where most of the authors work, released VPD online in May 2026 (the text is dated April 2026). tPD (June 2026) uses the published VPD decomposition. The arXiv version of VPD has the same text, so its future-work list dates from April 2026.

tPD has two main experiments. In the first, the target data is CSS code (the style-sheet language of web pages). In the second, the target data is two prompts, "import numpy as" and "import pandas as", where the model predicts "np" and "pd".

## How to read this document

- Each limitation names the paper that first raised it. Then it gives what each later paper did about it. "Partly solved" in such a line means that the paper reduced the problem.
- "Later work" names sources that came after the papers, for example audits and posts by the authors.
- Status of a limitation: "open" means that no later work reduces it. "Partly open" means that later work reduces it, but a part remains. Section 1.11 lists the limitations that later papers solved.
- Status of future work: "not started", "started" or "done". The "Remains" lines give this review's summary of what is still missing.
- "§" and "App." refer to sections and appendices of the named paper. Numbers in square brackets refer to the source list at the end.
- Items in plain text come from the four papers or from the named later sources.
- **Items in bold are additions from this review. None of the four papers states them in this form. Where a paper states a part of the point, the bold item says so. Each bold item ends with a test that can confirm or reject it.**

## Terms

- *Parameter decomposition (PD)*: a method that splits the weights of a trained network into many parts. The parts add up to the original weights. On each input, only a few parts are active. Each part is simple. The aim is that each part, or each group of parts, is one *mechanism*: one step of the algorithm that the network uses.
- *Target model*: the trained network that PD decomposes. *Target data* (tPD only): the inputs whose mechanisms tPD decomposes.
- *Subcomponent*: a rank-one piece u vᵀ of one weight matrix. SPD, VPD and tPD learn subcomponents. The vector v reads from the input of the matrix (the "input vector"). The vector u writes to its output (the "output vector").
- *Component*: a group of subcomponents that together make one mechanism. It can span several matrices and layers. In APD, a component is instead a full-size copy of all weights.
- *The three goals of PD*. Faithfulness: the parts add up to the original weights. Minimality: on each input, the model uses only a small number of parts. Simplicity: each part is simple, for example of low rank.
- *Ablation*: a subcomponent is multiplied by a mask value between 0 and 1 in the forward pass. The value 0 removes it fully. In this document, "ablate" means this operation on one input, and "delete" means a permanent removal from the model.
- *Causal importance (CI)*: a value from 0 to 1 for each subcomponent on each input. A learned network, the *CI function*, computes it. A CI near 0 means that ablation of the subcomponent does not change the output. A subcomponent is *active* on an input if its CI is high on that input. *Dense* CI values mean that many subcomponents are active on each input.
- *Alive* and *dead* subcomponents: a dead subcomponent is never active. VPD calls a subcomponent alive if its mean CI is above 10⁻⁶.
- *Importance-minimality loss*: a penalty on the CI values, raised to a power p. It pushes CI values toward 0, so that few subcomponents are active. *Frequency-minimality loss* (VPD): a penalty that pushes each subcomponent to be active on few inputs.
- *Stochastic masks*: random mask values between the CI value and 1. They test typical ablations.
- *Adversarial masks*: mask values that an optimiser selects to change the output as much as possible. The optimiser (the *adversary*) is projected gradient descent (PGD). One *attack step* is one PGD step.
- *KL divergence*: a measure of the difference between two output distributions, in nats. A value of 0 means identical outputs.
- *Delta component* (VPD): the original weights minus the sum of the subcomponents. VPD treats it as never needed, and a penalty keeps it small. *Catch-all component* (tPD): also the weights minus the sum of the subcomponents. Its purpose is to hold all mechanisms that the target data does not use.
- *Gradient attribution* (APD): a first-order estimate of the effect of a component on the output. *Batch top-k* (APD): on each batch, APD keeps the components with the largest attributions and ablates the rest.
- *Superposition*: a network stores more features than it has dimensions. *Computation in superposition*: a network computes more functions than it has neurons. Because of superposition, unused mechanisms still add small *interference* terms to the activations.
- *Feature splitting*: as a method gets more capacity, one feature spreads over more and more pieces. This is a known behaviour of sparse autoencoders.
- *Transcoder*: a sparse network that replaces one MLP layer and predicts its output from its input. Cross-layer transcoders write to several layers.
- *Q, K, V, O*: the query, key, value and output matrices of attention.
- *Intruder test*: a judge sees examples where one subcomponent is active, plus one example from another subcomponent, and must find that "intruder".
- *TMS*: toy model of superposition, where a small hidden layer stores more features than it has dimensions. *Compressed computation*: a toy residual MLP that computes 100 functions with 50 neurons.

---

## 1. Current limitations

This section lists the limitations that are present on 24 October 2026, with the status "open" or "partly open". Section 1.11 lists the limitations that later papers solved.

### 1.1 Faithfulness of ablations

- *L1. Unneeded subcomponents cannot be safely ablated in every combination.* PD makes one central claim. If a subcomponent is not needed on an input, its ablation must not change the output, in any combination with other unneeded subcomponents. The published VPD decomposition meets this claim only against an adversary with few attack steps.
  - APD (App. A.1): first raised. APD could not test the claim fully. It tested only random combinations of ablations on its toy models.
  - SPD (§2.3): partly solved. Stochastic masks train the decomposition on typical ablations, but not on the worst case.
  - VPD (§3.2, Table 4, §7.5): partly solved. Adversarial masks enter training and evaluation. The KL divergence to the target model is 0.83 nats after 20 attack steps, 3.84 after 80, and 40.2 after 320. The authors write: "Our decomposition is not as adversarially robust as we would like."
  - tPD (§3.3, App. C): gives one adversarial KL value (0.45 nats) with no step count. It states that the output vectors of its Q and K subcomponents are less robust than the rest. It reads this as residual drift (see L16).
  - Later work: audit [2] of the released VPD decomposition first finds damaging masks on one batch. It then applies the same masks to 16 other batches. At 20 attack steps, the masks still cause 78% of the extra KL that they caused on the first batch. At 160 and 320 steps, they still cause about 95%. Thus the masks use properties of the decomposition, not of one batch.
  - Later work by the authors: on 17 October 2026, Sharkey wrote that newer, unreleased decompositions improve some issues, but "the headline issue remains" [3]. A replication for the team [4] reports numbers for one such decomposition. There, the evaluation adversary adds 0.17 nats at 20 steps and 1.2 nats at 80 steps. Masks searched separately for each token still raise the KL by 41 to 44 nats. The newer decomposition is not released, so these numbers cannot be checked here.
  - Status: partly open.

- *L2. Per-input explanations do not combine into faithful global explanations.* PD explains each input by the set of subcomponents that are active on that input. A global explanation must combine these sets. It must also support the deletion of subcomponents that no input needs. VPD does not show that its robustness is sufficient for this. It calls its short description only "mostly mechanistically faithful".
  - VPD (§7.3, footnote 42): first raised.
  - tPD: does not discuss it.
  - Later work: audit [1] runs three tests on the released decomposition. Test 1 keeps, for each token, only the subcomponents that this token needs: the KL divergence to the target model is 0.34 nats. Test 2 keeps, for each token, all the subcomponents that a pool of 64 tokens needs: the KL divergence rises to 0.80 nats. With a pool of 1,024 texts it reaches 1.37 nats. Test 3 deletes every subcomponent that no token needs: 1.28 nats. On a decomposition trained without adversarial masks, the pooling tests give four to seven times more KL [1].
  - Later work by the authors: the replication [4] reports less harm on a newer, unreleased decomposition, for example 0.16 nats for the deletion. It compares all values with 0.05 nats, a level that it reads from audit [1] (as stated in [4]), and all values stay above that level. The newer decomposition has CI values more than twice as dense, and [4] says that this may explain part of the gain.
  - Status: open.

- *L3. No agreed target for how much robustness a decomposition needs.* Because of superposition, unused mechanisms still add small interference terms to the activations. Thus it is not clear what a decomposition must reproduce. Full robustness against any number of attack steps can reject a valid decomposition, because the adversary can use this interference noise. The VPD authors have no answer that satisfies them.
  - APD (§2.2, App. A.2.2): first raised. A match of only the outputs can allow different internal computations. A match of all hidden activations is not always wanted, because the network filters the interference out. APD calls the right balance an open problem.
  - SPD (§5 footnote 6, App. A.3): the intended decomposition is the global optimum only under ideal conditions. These are no batch noise, exact arithmetic, and no effect of unused mechanisms on the output. App. A.3 tells users to estimate the interference noise and to keep the reconstruction losses at or below it.
  - VPD (§7.3): changed form. The question is now how strong the adversary must be.
  - tPD: does not discuss it.
  - Later work: the authors' handbook states that complete robustness is too strict a demand, and that the correct level is an open question [5]. Audit [2] tests the interference-noise explanation on the released decomposition and rejects it. Shuffled control masks cause only 0.30 to 0.32 nats.
  - Status: open.

- *L4. The adversary is simple.* The adversary is a basic PGD, which the authors call "relatively primitive". In training, it keeps "persistent sources", which are mask start values that it updates across steps. Each batch element and position has its own source. In evaluation, one source set is shared across the batch. Sources are never shared across the full dataset, because that is too expensive. A simple training adversary leaves damaging masks, and the evaluation adversary or an auditor then finds them.
  - VPD (§7.5, App. A.3.4, App. A.7): first raised.
  - tPD (App. A): uses the same adversary with no comment.
  - Later work: in audit [2], the paper's training adversary, with one source per position, found no damaging mask in 1,000 batches. Adversaries with one source per document, or one per batch, found a damaging mask after 88 to 374 batches. Sharkey attributes the headline issue to an adversarial search with poor coverage of the space of ablations. He says that he is working on a stronger adversary [3].
  - Status: open.

- *L5. The masked model loses much of the target model's performance.* VPD uses "pretraining compute recovered" as one measure. Take the validation loss of the decomposed model under a given masking mode. Find the point in the target model's own training where it first had this loss. The share of training done at that point is the compute recovered. The target model has a validation cross-entropy of 2.71 (VPD Table 3).
  - With all subcomponents on (delta component excluded): cross-entropy 2.72, compute recovered 82%.
  - With stochastic masks: 2.84, 27%.
  - With only the subcomponents above a CI threshold (thresholds 0 to 0.5): 2.94 to 3.02, 8% to 12%.
  - VPD (§3.2, §3.3, App. B.1): first raised. In the main comparison, VPD has a better trade-off between sparsity and loss than transcoders. In a second comparison, the transcoders are trained and tested in matched modes. The best transcoder then raises the cross-entropy by 0.23, and VPD raises it by 0.42. The authors state that the comparison is not like-for-like.
  - tPD (§3.3): on CSS code, tPD matches and exceeds the adversarial KL of the full decomposition at about 7% of its compute. This covers one set of target data only.
  - Status: open.

- **R1. The comparison with transcoders does not match the data, the compute, or the input of the CI function. VPD (§3.3, App. B.1) already states that the sparsity units and the training objective differ, and it tests clean and error-propagating inputs. It does not mention three more differences. VPD trains for 400,000 steps at batch 64 and context 512, about 13.1 billion tokens. Each transcoder trains on 500 million tokens, about 26 times less (VPD App. A.7, App. B). A transcoder encoder sees one layer at the current position, but the VPD CI function sees all 24 matrix inputs at all positions. The comparison also leaves out weight-sparse training, another weight-based method [16].**
  - **Test: repeat the comparison at matched tokens and compute. Give the transcoder a selection network with all-layer input and the same size as the VPD CI function.**

- **R2. The robustness values have no error bars and depend on attack settings. Table 4 of VPD comes from one decomposition and one evaluation batch of 128 sequences, with no restarts and no intervals. VPD shares one mask across the batch on purpose, to find systematic defects (App. A.3.4). As a result, a larger batch gives a weaker attack on each input. The paper gives only a rule of thumb for the step size. Audit [2] got 2.1 nats at 40 steps, against 1.35 in the paper. VPD trained five seed decompositions but used them only for seed agreement. No paper tries a search without gradients.**
  - **Test: report the KL ladder over many batches, the five seeds and several batch sizes, plus a greedy search on binary masks.**

- **R3. The faithfulness of the VPD decomposition is tested only on its training distribution. The VPD decomposition, its CI function and all reported VPD values use Pile text with a context of 512 tokens (App. A.7). The case studies add a few short hand-written prompts. tPD evaluates its CSS-only model on other languages from The Stack and on WikiText, but this is not a test of CI accuracy. No paper evaluates the VPD decomposition on other domains, chat text, adversarial prompts or longer contexts. A learned CI function can fail where the target model behaves unusually, and monitoring needs correct CI values on exactly such inputs.**
  - **Test: evaluate the released decomposition on text outside the Pile. Retrain with one Pile domain held out, and check if its mechanisms are found.**

### 1.2 Causal importance and masks

- *L6. The CI function may be inaccurate.* In SPD, each subcomponent had its own small MLP that read only its own activation in one layer. VPD replaced this with one transformer that reads the activations of all layers. VPD calls it a "vanilla transformer" and expects that better architectures can compute CI more accurately. No paper measures the accuracy of the CI values.
  - SPD (§2.3.3, §5): first raised. More complex models can need more expressive CI functions. Layer-by-layer CI can mark extra subcomponents as active if information from later layers is necessary.
  - VPD (§7.5, App. A.2, App. A.6): partly solved. The CI function now sees all layers. §7.5 calls it a relatively simple architecture. App. A.6 says that its size "will likely need to be increased" for larger models.
  - tPD (App. F): uses a shared MLP or a small transformer. No accuracy test.
  - Later work: on 19 October 2026, Bushnaq wrote that the causal importances seemed less accurate than he wanted. This happened while he tried to turn a decomposed model into a neuro-symbolic program [3]. The comment does not say which model.
  - Status: partly open.

- *L7. CI is nearly binary, so one decomposition gives one level of detail.* In practice, the CI function marks each subcomponent as important or not important. Real effects are graded. Thus a decomposition gives one fixed level of detail. A user cannot read a shorter or a longer description from it.
  - SPD (§5, Fig. 8): a related point. CI values are shrunk below their ideal values. SPD says that this seems to have little influence. Fig. 8 shows strong shrinkage when the importance-minimality coefficient is too high.
  - VPD (§7.5): first raised. VPD states the largely binary behaviour as a limitation.
  - tPD: does not discuss it.
  - Status: open.

- *L8. Redundant or self-repairing mechanisms are lost.* CI is defined by ablation. Suppose that the network has two copies of a mechanism, or repairs itself after an ablation. Then a used mechanism can look unneeded, and minimality can ablate all copies except one. The decomposition is then incomplete. This matters for unlearning, which must remove all copies.
  - SPD (§4): first raised. Causal importance differs from causal dependence when a network repairs itself.
  - VPD: does not discuss it as a limitation.
  - tPD (§4, App. E): the problem "may be sharper in tPD", because the catch-all component absorbs unused mechanisms. A toy test shows that a redundant copy is lost. The CSS run shows early signs of the same loss. tPD's check is a coarse test that applies to a small fraction of the subcomponents. The authors write that "the question is far from settled".
  - Later work: a theory paper shows that weight-space ablation understates importance under redundancy, on small synthetic transformers [11]. It does not test PD.
  - Status: open.

- **R4. The published VPD CI function reads future tokens. The VPD CI transformer has no causal mask (App. A.2, Table 5). Thus the CI values at position t use the activations at position t+1. These activations contain the next token, which is the answer that position t must predict.  The newer, unreleased decomposition reportedly uses a CI function that reads only earlier tokens [4]. No paper states why, or what this changed.**
  - **Test: not yet published.**

- **R5. The choice of ablation baseline in parameter space is not tested. Every PD paper ablates by multiplying a subcomponent by a mask value toward zero. VPD (§7.6.2) notes that activation patching must choose a baseline (zero, mean or random), and says that work in parameter space avoids this choice. But a mask toward zero is itself a zero baseline for the output of the subcomponent. A subcomponent that writes a nearly constant direction acts like a bias. VPD §5.4 notes one such "bias" subcomponent whose ablation destroys performance. A hypothesis: zero ablation inflates the count of active and always-on subcomponents (see L12).**
  - **Test: train the CI function again with mean ablation (replace the output of the subcomponent by its average), and compare which subcomponents stay active.**

### 1.3 Objective and theory

- *L9. The simplicity loss is a proxy, and it measures parameters instead of computation.* PD aims for the shortest description of the mechanisms of a network (minimum description length, MDL). Each version optimises only a proxy for this. VPD states that a principled measure of the computational simplicity of a subcomponent does not exist, and that its development "remains an open problem". VPD also states that a short description of the parameters is not the same as a short description of the computation.
  - APD (App. A.2.1): first raised. The ideal loss counts active components and their ranks, and gradients cannot train this count. APD uses a Schatten-norm penalty instead.
  - SPD (§5): changed form. A fixed rank of one replaces the rank penalty. SPD is not sure that independent subcomponents give the shortest description.
  - VPD (§7.4): repeated.
  - tPD: does not discuss it.
  - Later work: the authors' current research page says that they are "not yet confident that we have the right 'type of description'" [13].
  - Status: open.

- *L10. The method still prefers mechanisms inside one layer.* PD must find mechanisms wherever they are, also across layers. But the rank of a matrix is defined per layer. Thus a mechanism spread over several layers costs more than the same mechanism in one layer, and PD can miss it.
  - APD (§4.2.4): first raised, for the rank-based simplicity loss.
  - SPD (§5): repeated, for the importance-minimality loss. Subcomponents are per matrix.
  - VPD, tPD: no change. Cross-layer mechanisms can appear only through clustering after training.
  - Later work: the related issue in the authors' public tracker is still open [5].
  - Status: open.

- *L11. The basic assumptions are tested only on toy models.* PD assumes that mechanisms add up linearly in weight space ("parameter linearity"). It also assumes that a network uses only a small part of its mechanisms on each input. APD found that linearity approximately holds in its toy models, and calls the theory behind it a tentative basis. APD states the sparse use as a suspicion.

  VPD adds that one must first accept that such mechanisms exist in real networks. APD also made conceptual claims: a definition of a feature, an account of feature geometry, and shorter descriptions than sparse dictionaries. VPD tests the claim about feature splitting (§3.5, see Section 1.11). Its trade-off comparison with transcoders (§3.3) relates to the claim about shorter descriptions, and the authors call it not like-for-like.
  - APD (App. A.1, App. A.2.1, §4.1): first raised.
  - VPD (§1, footnote 1): repeated.
  - SPD, tPD: do not discuss it.
  - Status: open.

- *L12. Dense, always-on subcomponents are hard to study.* Some subcomponents are active on almost every token. VPD analyses two Q and K subcomponents in layer 1 that are active on 96.7% and 99.8% of positions. It says that such subcomponents would presumably interact nonlinearly with almost everything else. It also says that a study of a small number of them seems feasible.
  - VPD (§4.4, App. B.11.1): first raised.
  - tPD: does not discuss it.
  - Later work: in a public discussion, Bushnaq says that the method would have trouble with many circuits in one layer that are all used at every position. Take two circuits that are each active on about 95% of tokens. In theory the method should separate them. He does not know if it can do this now in realistic settings [12].
  - Status: open.

- *L13. There may be no unique correct decomposition.* It is not known if a network has one correct decomposition. If many decompositions are equally good, a claim about "the" mechanisms of a model needs more support.
  - APD (App. A.1, §1): first raised, as a condition. The APD recovery claim holds "if neural networks do consist of a unique set of mechanisms".
  - VPD (App. B.3): stronger form. There can be a whole space of optimal decompositions.
  - tPD (App. B, App. C, §3.2): the separate rank-one pieces of a high-rank mechanism have no meaning. In one check, tPD decomposes small sets of target data and a larger set that contains them. In the larger run, 8 of 77 subcomponents have no strong match in the smaller runs.
  - Later work: the authors' handbook states that uniqueness is not established [5]. A different weight-space method reports the same problem for its own circuits [14].
  - Status: open.

- **R6. The description length does not count the CI function. VPD defines the description as the indices of the active subcomponents plus the subcomponents themselves (§7.4). The CI function, which selects the indices, is not counted. From Table 5, this transformer has about 540 million parameters. That is about 8 times the 67M target model and 19 times the 28M decomposed weights. In a two-part MDL code, the rule that selects the active parts belongs to the description. Thus the conditions under which each mechanism runs sit in an uninterpreted network.**
  - **Test: freeze the subcomponents and train smaller or local CI functions, as in SPD. Then measure the loss of faithfulness at a fixed number of active subcomponents.**

- **R7. The token-average objective gives poor resolution for rare mechanisms. All PD losses are averages over tokens. A mechanism used on one token in 100,000 adds almost nothing to the loss. Thus the delta component or other subcomponents can absorb it at a low cost. VPD labels only the 10,000 most frequent subcomponents. Rare behaviours are common targets for unlearning, but they get the least resolution and the fewest checks.**
  - **Test: plant mechanisms with a range of frequencies in a toy model, and report recovery and KL for each frequency band. On the released decomposition, report the KL by Pile domain and by token frequency.**

### 1.4 Optimisation and hyperparameters

- *L14. Results depend strongly on hyperparameters, and no rule selects them without ground truth.* Every version needs careful tuning. When the true mechanisms are unknown, no rule tells which settings are correct.
  - APD (§4.2.2, App. D.2): first raised. The loss coefficients have a large effect, and the batch top-k value a smaller one. The simplicity weight sets the resolution, and APD gives no rule to select it. APD calls robustness to hyperparameters "a high priority for future work". It suggests that the sensitivity may decrease at larger scale.
  - SPD (§3.3, Fig. 8, §5, App. A.3): changed form. Top-k is gone, but the importance-minimality coefficient now decides the result. If it is too small, one feature activates many subcomponents. If it is too large, CI values shrink and reconstruction gets worse. SPD calls this coefficient "much more forgiving" than top-k. It gives four heuristics for the settings, for example the recovery of known mechanisms. None was tried on a real network.
  - VPD (App. A.6): repeated. The importance-minimality coefficient "is typically one of the most sensitive hyperparameters". A new model needs six settings adjusted. The adversary needs more steps and a lower learning rate for deeper models.
  - tPD (App. A, App. F): adds new settings with no sensitivity study. It proposes targeted runs as anchors for tuning, but does not test this.
  - Later work: in June 2025 the authors wrote that SPD "still exhibits non-trivial sensitivity" [15]. The handbook lists six failure modes, for example a collapse of CI and dead subcomponents [5].
  - Status: open.

- *L15. Some design choices and training fixes are not tested one by one.* Many choices come from trial and error.
  - APD (App. A.2.3, App. D.2): first raised. Settings differ between experiments without systematic tests. A variant with an Lp penalty did worse "for unknown reasons". In the 1-layer compressed-computation model, APD normalised one factor at every step. It expects equal results without this, but did not test it.
  - SPD (§2.3.3 footnotes 3 and 4, App. A.2): SPD says that it believes p > 1 works for a stated reason, without proof. Leaky hard sigmoids avoid dead gradients and allow masks below zero on purpose.
  - VPD (§2.5, App. A.2, App. A.4): the frequency-minimality loss came from "empirical iteration" and is not known to be optimal. VPD runs control runs without the adversarial loss, a capacity sweep and a run with a hidden-activation loss. This review found no ablation of the frequency-minimality loss. A straight-through estimator replaces the negative masks, which VPD found to cause instability and false splits of subcomponents.
  - tPD (App. A, App. F): in the CSS run, tPD needed an extra unmasked loss against dead subcomponents. Its loss lists do not include the frequency-minimality loss, and tPD gives no reason.
  - Status: partly open. By the authors' account, the negative-mask problem is fixed.

- *L16. Results change with the random seed.* Two runs with different seeds give different decompositions.
  - SPD (§3.4): first raised. Results on the 2-layer and 3-layer toy models depend on the seed. The authors suspect the initialisation and leave this for future work.
  - VPD (App. B.3, Table 11): measured on the language model with mean max cosine similarity (MMCS). MMCS compares each vector with its best match in the other run, and takes the mean. MMCS is 0.52 for input vectors, 0.48 for output vectors, and 0.28 for the rank-one products. Transcoders trained with a local loss reach 0.81. Transcoders trained end to end are similar to VPD or slightly worse. The authors are not sure how much weight to give these values.
  - tPD (§3.2, App. C): two seeds on the numpy/pandas target data agree strongly, especially on the input vectors. The output vectors of the Q and K subcomponents agree less. tPD reads this as residual drift, where vectors turn together with no change of function. tPD does not expect exact matches between runs.
  - Status: open.

- *L17. Capacity must be set in advance, and many subcomponents die.* The number of subcomponents is fixed before training. Many never become active, so each version allocates more than it needs.
  - APD (§3.2, §3.3): first raised. APD used 130 to 200 components for 100 mechanisms.
  - SPD (Fig. 1): in the TMS 5-2 run, 15 of 20 subcomponents end with negligible norm. In the compressed-computation model, SPD uses all 100.
  - VPD (§3.1, §3.5, App. A.6): about 10,000 of 38,912 subcomponents are alive. The authors advise a capacity larger than necessary, but not much larger.
  - tPD (App. A): in the CSS run, dead subcomponents disturbed reconstruction, and an extra fix was necessary.
  - Status: open.

- **R8. The objective changes until the last training step. VPD changes the exponent p of the minimality losses linearly from 2.0 to 0.4 over the full run (App. A.5). The objective reaches its final form only at the last step. Thus the released decomposition never trains at p = 0.4 for any period. A longer run is a different schedule, and the final number of active subcomponents depends on the run length. No paper defines when a run has converged.**
  - **Test: continue the final checkpoint at a fixed p = 0.4. Track the active count, the KL ladder and the identity of the subcomponents.**

### 1.5 Components and clustering

- *L18. Rank-one subcomponents must be grouped into mechanisms, and the grouping method is immature.* Since SPD, PD gives rank-one pieces inside single matrices. A real mechanism can span several ranks, matrices or layers. Thus the subcomponents must be clustered into components.
  - SPD (§1, §5): first raised. In the toy models the groups were known, so the grouping was easy. There was no general method.
  - VPD (§7.5, App. A.8): partly solved. VPD adds a clustering method based on description length. The authors did not tune its main hyperparameter, and they used the method little. Most analyses are of single subcomponents. Also, clustering after training can make the adversary too strict. Ablation of two rank-one pieces allows more masks than ablation of one rank-two component.
  - tPD: uses no clustering.
  - Status: partly open.

- *L19. Clustering cannot see circuits that act at different token positions.* VPD groups subcomponents whose CI values move together at the same position. Thus it cannot see circuits whose parts act at different positions. An example is an induction circuit, where the Q and K parts can act at different positions.
  - VPD (§7.5): first raised.
  - Status: open. No later paper proposes a method.

- *L20. One subcomponent can serve two mechanisms, and one mechanism can split over several subcomponents.*
  - APD (§3.2, App. C.2): first raised. APD components partly encode a second feature. A low top-k value merges two features into one component. A high top-k value splits one feature over several components.
  - SPD (§3.3): partly solved on toy models. Splitting now depends on the importance-minimality coefficient.
  - VPD (§2.5, App. A.2): changed form. Some subcomponents still take part in two unrelated computations. The frequency-minimality loss reduces this but does not remove it. By the authors' report, the straight-through estimator largely removes false splits.
  - tPD (App. C): a new form. On narrow target data, subcomponents that always fire together merge. tPD finds 77 alive subcomponents where the same inputs activate at least 1,708 in the full decomposition.
  - Later work: the handbook lists polysemantic subcomponents as a failure mode [5].
  - Status: open for merged mechanisms. Partly open for split mechanisms.

- *L21. High-rank mechanisms are not recovered as single objects.* Some mechanisms use several dimensions at once.
  - APD (§4.1): first raised. APD expects that its method should be able to find them. It gives no demonstration and leaves this for future work.
  - SPD (§3.3): partly solved. A rank-50 component appears as 50 rank-one pieces with no meaningful basis. Only their co-activation shows that they belong together.
  - tPD (App. B, App. C): the separate pieces have no meaning. Narrow target data recovers only the part of the mechanism that the data spans.
  - Status: partly open. There is no test on a language model.

### 1.6 Parts of the model that PD does not cover

- *L22. Biases, embeddings and unembeddings are not decomposed.* APD and SPD put all biases into one component that is always active (APD §2.2; SPD §2.1, footnote 1). Both leave bias decomposition for future work. In the APD toy models and the SPD residual-MLP models, the embedding is a fixed random matrix. SPD does decompose the embedding matrix of its TMS models.

  VPD leaves out the embedding and unembedding matrices. Thus it decomposes only 28M of the 67M parameters (§3.1). tPD also decomposes only attention and MLP matrices. Thus these matrices are outside every language-model decomposition. VPD and tPD do not discuss the decomposition of target-model biases.
  - Status: open.

- *L23. The delta and catch-all components can hide computation.* Rank-one subcomponents rarely add up exactly to the weights. VPD adds a delta component for each matrix. It always counts as unneeded, and an L2 (squared-norm) penalty keeps it small. It can have a rank above one, so it can contain computation (VPD App. A.1). VPD gives an indirect bound: without the delta components, the cross-entropy is 2.72 against 2.71 (Table 3). tPD adds a catch-all component. tPD never decomposes it. Mechanisms that minimality ablates can move into it (tPD §4, App. E). tPD gives no bound for it. No paper measures what either component computes.
  - Status: open.

- *L24. Targeted results depend on the choice of target data.* tPD finds only the mechanisms that the target data uses. Its subcomponents cover only the part of activation space that the target data spans. Narrow target data merges subcomponents (L20). Many subcomponents that are active on CSS code are also active elsewhere, so an ablation of all 1,638 CSS subcomponents "is not an option". The user must select target data that covers the full behaviour. tPD gives no method for this selection.
  - tPD (§3.4, §4, App. C): first raised.
  - Later work: an open issue in the authors' tracker concerns stability under data subsets [5].
  - Status: open.

- **R9. The multiplicative parts of modern models are not tested. The VPD target model uses GELU MLPs, standard attention and RMSNorm (VPD §3.1). tPD names only MLP up and down matrices. No paper reports a target with gated MLPs or mixture-of-experts layers. In a gated MLP, one mechanism needs paired pieces whose effects multiply. In a mixture-of-experts model, a small mask change can flip the discrete choice of expert, but stochastic masks and PGD assume smooth responses. VPD decomposes only the attention and MLP matrices, so any learned normalisation gains stay outside the decomposition, like the biases. The code added mixture-of-experts targets in September 2026, with no published result [5].**
  - **Test: decompose two matched small models, one with a GELU MLP and one with a gated MLP. Compare the KL ladder and the active counts.**

### 1.7 Scale and cost

- *L25. No validated full decomposition exists above 67M parameters.* PD has run in full only on toy models and on one small language model (67M parameters, of which 28M were decomposed).
  - APD (§4.2): first raised. APD is "currently only appropriate for studying toy models".
  - SPD (§1): partly solved. SPD decomposes slightly larger toy models. It states that scaling will likely need better training stability.
  - VPD (§3.1, §7.5): partly solved. This is the first full decomposition of a language model: 4 layers, 38,912 rank-one subcomponents over 24 matrices. The authors call the model "still a small model".
  - tPD (§1, §3.4, §4): partly solved. A targeted run on a 12-block model with 85M non-embedding parameters, for one set of target data. §1 says that full PD of frontier models needs several orders of magnitude more scale. §4 says that further scaling of tPD "may surface unforeseen challenges".
  - Later work: the handbook states that validated results reach only 67M models, and that the shipped 8B recipes are not trusted decompositions [5]. Another group ran VPD on single matrices of 2B and 8B models and got intruder scores near chance [9]. That group trained the VPD baseline itself, so this is not a test of the authors' recipe.
  - Status: partly open.

- *L26. The cost moved but did not go away.*
  - APD (§2.2, §4.2.1): first raised. Each APD component has a memory cost similar to the target network. In the worst case, memory grows as N² for N parameters. Each step needs one backward pass per output dimension (§2.2). APD argues that the cost may be smaller in practice.
  - SPD (§2.1, §2.3.2): partly solved. Rank-one subcomponents remove the full copies (§2.1). A layerwise loss adds one forward pass per layer (§2.3.2).
  - VPD (Table 5, App. A.6, App. A.7, §5): VPD reports no breakdown of compute. Its settings include a CI transformer of about 540 million parameters, 400,000 training steps, and PGD passes. Each pruned prompt graph needs a separate optimisation of 2,000 to 4,000 steps.
  - tPD (Abstract, App. D): about 7% of the compute of the full decomposition for the CSS target data. The FLOP count is approximate.
  - Status: partly open. No paper reports how the cost grows with model size.

### 1.8 Ground truth and validation

- *L27. There is no ground truth outside toy models, and no agreed benchmark.* Nobody knows the true mechanisms of a real model, so success cannot be checked directly.
  - APD (§3) and SPD (§3): use only toy models with known mechanisms. APD scores its TMS results with two numbers. MMCS compares the learned mechanisms with the true ones. ML2R is the norm of a learned mechanism divided by the norm of the true one. Its other toy results rest mainly on plots.
  - VPD (§3, App. B.3): no ground truth for the language model. The evaluation uses proxies: reconstruction, robustness, intruder tests and feature splitting. VPD calls reconstruction quality "necessary (though not sufficient)".
  - tPD (§3.2): states that "there is no ground truth to compare against", and uses two indirect checks: agreement between seeds, and nested sets of target data.
  - Later work: Christensen and Riggs state that their evaluation is qualitative and that more benchmarks are necessary [8]. An open issue proposes compiled (Tracr) models with known mechanisms as a test bed [5].
  - Status: open.

- *L28. The main toy testbed may not test computation in superposition.* Much toy validation uses the compressed-computation model. It must stand for computation in superposition. APD suspected that the model depends less on sparse inputs than true computation in superposition. APD also chose a residual width of 1000, because the target model beats a simple baseline only at a large width.
  - APD (§3.2, App. C.1): first raised.
  - SPD (§3.3, footnote 5): keeps the model. It cites Bhagat et al. (2025) for further discussion of how the model computes. SPD says that its decomposition of the output matrix is more accurate than the APD one. Its main reasons are cleaner masks, closer neuron contributions and less shrinkage. It adds that the results seem to match a theory that is not published.
  - VPD: does not discuss it.
  - tPD (§3.1): uses the model to show faster convergence, with no comment on the critique.
  - Later work: Bhagat et al., now on arXiv, find that the advantage of the model comes from noise in its labels. They conclude that it is not a suitable toy model of computation in superposition [6]. A variant trained with a fourth-power loss gives a replacement testbed [7]. Its authors plan to use it to test APD, SPD and other methods. This review found no published PD result on it. In 2025, Bushnaq agreed that the model is "not as great a testbed as we originally hoped" [17].
  - Status: open.

- *L29. The language-model evidence rests on one public decomposition.* The results on language models come from one decomposition of one small Pile model. VPD also decomposes a 2-layer model trained on SimpleStories, a set of simple stories. Its graphs are cleaner. tPD adds one new model (12 blocks). Its 4-block model is the VPD model.

  The team cites newer decompositions in public replies, but has not released them. The public issue tracker has had no update since July 2026, when development moved to a private repository [5]. The public code still gets changes (latest 19 October 2026). The newer decompositions are not released, so the reported improvements cannot be checked here.
  - VPD (§3.5, App. A.7): first raised.
  - Status: open.

- **R10. The tPD seed-agreement test uses a weak reference. tPD tests two seeds on target data of two prompts, "import numpy as" and "import pandas as", plus a stream of general Pile text. It compares the agreement with that of an untrained, randomly initialised decomposition. The target activations span only a few dimensions. Thus a part of the agreement of the input vectors can come from this small span. tPD does not separate this part from real agreement.**
  - **Test: repeat the comparison against random vectors inside the span of the target activations.**

### 1.9 Interpretation and circuits

- *L30. Attribution graphs are not computational graphs.* The VPD circuit graphs show active subcomponents as nodes and influence strengths as edges. A graph does not give the function from input to output, so the output cannot be computed from it. This needs an account of how subcomponents interact at nonlinearities, such as MLP neurons and the attention softmax. The VPD study of these interactions is preliminary. The edges use gradient attributions. The authors call these local, and say that they can mislead, for example when a softmax saturates. SPD had removed gradient attributions from training (Section 1.11).
  - VPD (§5, §7.2, App. B.11): first raised. The many strong interactions in the layer-1 MLP can also mean that this layer has a bad decomposition.
  - tPD: uses direct ablations and no graphs.
  - Later work: the handbook calls nonlinear interactions at neurons the open frontier [5].
  - Status: open.

- *L31. Prompts activate too many subcomponents, and pruned graphs still miss computation.* Each position uses about 205 subcomponents on average. VPD prunes each graph with a separate optimisation. Pruning by CI alone gives graphs of about six subcomponents. These graphs fail under adversarial masks. Adversarial pruning keeps about 150 subcomponents, but these still miss part of the computation. For the prompt "The princess lost her crown", the target model gives the token "her" a probability of 0.586. Under adversarial masks, the pruned graph gives 0.443.
  - VPD (§5.2, §5.3): first raised.
  - tPD (§3.3, §3.4): partly solved. Targeted runs give far fewer subcomponents (248 in the 12-block model). A shortlist and manual reading are still necessary.
  - Status: partly open.

- *L32. The case studies are manual and partial.* The interpretations are explanations that the authors traced by hand for a few prompts and behaviours. The two VPD circuit explanations cover only parts of their graphs. Its attention study covers three behaviours in layer 1. Its evidence for computation across heads is indirect. tPD presents its readings of the CSS and numpy/pandas subcomponents as conjectures. Its rewiring test, which swaps the "np" and "pd" completions, used two pairs that the authors chose.
  - VPD (§4, §5) and tPD (§3.3, §3.4): raised.
  - Status: open.

- *L33. Automatic labels are unreliable, and the scores depend on a threshold.* VPD labels subcomponents with an external language model, only for the 10,000 most frequent ones. The labels sometimes miss roles. In intruder tests, VPD scores well only after CI values below 0.1 are removed. With that threshold, VPD scores competitively with transcoders trained with a local loss, and higher than transcoders trained end to end (§3.4).
  - VPD (§3.4, §5.3, App. A.9): first raised.
  - Later work: another group finds VPD near chance on single matrices of 2B and 8B models (0.20 and 0.22, where chance is 0.2) [9]. That group trained the VPD baseline itself.
  - Status: open.

- **R11. The labels describe when a subcomponent fires, not what it does. The labelling prompt shows the inputs where a subcomponent is active, and the next-token distribution of the model at those positions (VPD App. A.9). It never shows the effect of an ablation of the subcomponent, although PD makes this effect easy to measure. For K, V and early-layer subcomponents, the next-token distribution has little relation to their role. All labels come from one preview model, google/gemini-3.1-pro-preview, so a later reproduction can be impossible. There is no agreement check between human raters or between labelling models.**
  - **Test: label a sample with and without evidence of the ablation effect. Score how well each label predicts the ablation effects.**

### 1.10 Applications

- *L34. Editing is shown only on easy, hand-chosen cases.* Components are pieces of the weights, so they must allow precise edits.
  - VPD (§6): first raised. A hand-made edit of VPD subcomponents changes emoticon predictions. A LoRA trained on 947 examples gives fewer off-target effects than this edit. The authors chose the emoticon task by hand.
  - tPD (§3.4, §4): partly solved. It erases and swaps the memorised "np" and "pd" completions with small side effects. The authors call this "a relatively easy target for unlearning". They expect that the removal of world knowledge needs more work.
  - Later work: Bushnaq fine-tunes one scalar on one subcomponent to remove German text. This beats small LoRAs at small data budgets, but it damages Italian [10]. Another group reports poor VPD edits on 2B and 8B models [9], with a VPD baseline that it trained itself.
  - Status: partly open.

- **R12. Erasure by PD is not tested against relearning or extraction. tPD checks its erasure by KL on the target prompts, on natural code and on Pile text. VPD compares its edit with a LoRA. Neither paper uses the standard attacks on unlearning: a short fine-tune on related examples, extraction with hints or few-shot prompts, and paraphrased triggers [19]. Fine-tunes on related facts recover 88% of the accuracy after common unlearning methods [18]. PD claims to remove the mechanism itself, and these attacks test exactly that claim.**
  - **Test: apply these attacks to the tPD erasure and to a baseline unlearning method with the same side effects.**

- **R13. PD probably cannot find mechanisms that its data never triggers. PD learns what to separate only from the data it trains on. tPD states that its catch-all component holds all mechanisms that are never active on the target data (§2). The same logic applies to full-data PD. A dormant mechanism, for example a backdoor, is never needed on the training data, so minimality gives it no subcomponent of its own. The prediction is that its weights end up in the delta component, in dead subcomponents, or spread over other subcomponents. If this holds, PD cannot audit a model for hidden behaviour from normal data alone. This bears on the anomaly-detection use that APD proposes (F25). It is untested.**
  - **Test: plant a backdoor in a small model, decompose the model on clean data, and measure where the backdoor weights go.**

### 1.11 Limitations that later papers solved

| Limitation | Raised in | Solved by | Remaining part |
|---|---|---|---|
| Batch top-k needs a known sparsity level, and it splits or merges features. | APD | SPD removed top-k, on toy models. SPD hypothesises that learned CI explains its better robustness. | The importance-minimality coefficient now has a similar role (L14). |
| Gradient attributions are first-order and need one backward pass per output. | APD | SPD replaced them with learned CI, on toy models. | SPD argues that CI is "likely a much better estimate", but does not measure it (L6). VPD uses gradient attributions for its graph edges (L30). |
| Shrinkage: learned components are smaller than the true ones (ML2R 0.89 to 0.94). | APD | SPD (ML2R about 1 in TMS). | Not measured on a language model. |
| Unstable toy recovery: TMS 5-2, more errors in the 2-layer model, a hand-coded model where the result shown was the best of many runs. | APD | SPD (MMCS 1.000 in TMS). SPD also solves a hidden-identity model and a 3-layer model, which it compares with APD. | Seed sensitivity (L16). Nobody ran the hand-coded model again. |
| Full-size components, with memory up to N². | APD | SPD (rank-one subcomponents). | New costs (L26). |
| The claim that PD avoids feature splitting had no test. | APD | SPD (toy) and VPD (language model: 2.7% of subcomponents split, against 57.0% for per-layer transcoders). | Only one public language-model decomposition (L29). |
| No decomposition of a language model. | SPD | VPD (67M model). Christensen and Riggs made a first partial step [8]. | Small model (L25). |
| Worst-case ablations were never measured. | VPD, about SPD | VPD (PGD metric). | The measurement shows weak robustness (L1). |
| Negative masks caused instability and false splits. | VPD, about the SPD design | VPD (straight-through estimator). | Evidence is the authors' report. Leaky estimators and schedules remain (L15). |
| CI was computed layer by layer from one value. | SPD | VPD (one transformer over all layers). | No accuracy measurement (L6). The published CI function has no causal mask (VPD App. A.2). |
| PD on narrow data gives arbitrary effects outside that data. | Christensen and Riggs [8], as described by tPD | tPD (non-target data and the catch-all component). Evidence: two toy models, a comparison on the 12-block numpy/pandas case, and a CSS ablation check. Partly solved: all of it is on small models. | The catch-all can hide redundant mechanisms (L8, L23). Results depend on the target data (L24). |

---

## 2. Unfinished future work

This section lists the future work that the four papers propose. Each item gives the paper that proposed it, the progress since then, and the part that remains. Section 2.9 lists the proposals that later work completed.

### 2.1 Faithfulness and the adversary

- *F1. Build a stronger adversary and better mask parameterisations.* VPD proposes a better PGD. One example: the adversary first searches among the masks that keep active the subcomponents that other inputs in the same batch need.
  - Proposed: VPD §7.5.
  - Progress: Sharkey says that he is working on a stronger adversary [3]. In the replication [4], training on pooled masks removed 41% of the pooling harm, but the gain became smaller with longer training. Nothing is published as of 24 October 2026.
  - Remains: a published adversary that makes robustness in training match robustness in evaluation.
  - Status: started.

- *F2. Decide how much adversarial robustness a decomposition needs.* VPD proposes to base the required level on the ablations that people make in practice when they study or edit a model.
  - Proposed: VPD §7.3.
  - Progress: the audits propose practical tests, pooling and deletion [1, 2]. The replication [4] uses 0.05 nats as the level of material harm, which it reads from audit [1].
  - Remains: a justified criterion that separates harmless interference noise from unfaithfulness, and that the field accepts.
  - Status: started.

### 2.2 Causal importance

- *F3. Make the CI function more expressive.*
  - Proposed: SPD §5 (use information from the whole network); VPD §7.5 (better architectures).
  - Progress: the VPD CI transformer reads all layers. The code added more CI architectures in October 2026, with no published result [5].
  - Remains: a benchmark for CI accuracy, and a CI function that stays accurate at larger scale.
  - Status: started.

- *F4. Let the user choose the level of detail.* VPD proposes a function that predicts cut-off values along the trade-off between reconstruction and description length. A high cut-off gives a short, simple description. A low cut-off gives a longer, more accurate description. One decomposition can then serve both uses.
  - Proposed: VPD §7.5.
  - Status: not started.

- *F5. Find out if PD loses redundant mechanisms.*
  - Proposed: tPD §4, App. E.
  - Progress: tPD gives a toy test and a coarse detection test. A theory paper explains why ablation understates importance under redundancy [11].
  - Remains: a reliable detection test, and a training change that keeps redundant copies, checked on a language model.
  - Status: started.

### 2.3 Objective, theory and optimisation

- *F6. Find a simplicity measure that does not depend on how the network is cut into layers.* APD suggests a measure from singular learning theory, a form of the weight-refined local learning coefficient. SPD suggests, as one generalisation, subcomponents that span one rank across all matrices, and asks for losses that prefer single layers less. VPD asks for a principled measure of the computational simplicity of a subcomponent.
  - Proposed: APD §4.2.4; SPD §5; VPD §7.4.
  - Status: not started.

- *F7. Make PD less sensitive to hyperparameters and to the seed.*
  - Proposed: APD §4.2.2; SPD §3.4, §5.
  - Progress: SPD removed top-k. VPD and tPD measure seed agreement. The handbook lists failure modes as diagnostics [5].
  - Remains: a recipe that transfers between models without large sweeps, a published sensitivity study, and the cause of the seed dependence.
  - Status: started.

- *F8. Use targeted runs to tune full decompositions.* tPD proposes fast targeted runs to speed up experiments. The runs can also give known facts that anchor the tuning of a full decomposition. tPD also proposes to tune the ratio of target to non-target batch sizes.
  - Proposed: tPD §4, App. A.
  - Status: not started.

- *F9. Revisit the Lp variant of APD.* APD says that it may revisit the approach with an Lp penalty on attributions, which did worse "for unknown reasons".
  - Proposed: APD App. A.2.3.
  - Progress: SPD uses an Lp penalty on learned CI values, but does not describe this as a revisit of the APD variant.
  - Remains: the cause of the original failure. Largely replaced by SPD.
  - Status: superseded.

- **R14. Find out if the true decomposition is the minimum of the full VPD loss. SPD shows that the intended decomposition is the global optimum only under ideal conditions (§5, footnote 6). VPD adds more loss terms, and says that it has no reason to believe that its choices are optimal (§7.4). Nobody has compared the loss of the true decomposition with the loss of the learned one. If a wrong solution has the lower loss, the objective is at fault. If the true decomposition has the lower loss but training does not find it, the optimisation is at fault. The two answers call for different fixes.**
  - **Test: in a toy model with known mechanisms, fix the true subcomponents and train only the CI function. Compare the loss of this solution with the loss of the learned solution.**

### 2.4 Components and clustering

- *F10. Build a general clustering method and validate it.* APD proposes principles to combine many low-rank pieces into high-rank mechanisms. SPD asks for clustering that combines the sparse and dense coding schemes of APD.
  - Proposed: APD §4.2.1; SPD §2.1, §5.
  - Progress: the VPD clustering based on description length, untuned and little used. A workshop paper on cross-layer clustering for SPD reports that it recovers 97 of 100 toy mechanisms [20]. This review saw only a summary by a third party.
  - Remains: a tuned method, tested on known multi-rank and cross-layer mechanisms, that measures causal membership and not only correlation.
  - Status: started.

- *F11. Put clustering inside training.* VPD proposes to train the clustering together with the subcomponents, so that cluster information guides the choice of masks.
  - Proposed: VPD §7.5.
  - Status: not started.

- *F12. Cluster across token positions.* Use CI correlations across positions to find circuits such as induction heads.
  - Proposed: VPD §7.5.
  - Status: not started.

- *F13. Show that PD finds multidimensional mechanisms.*
  - Proposed: APD §4.1.
  - Progress: SPD finds a rank-50 component as co-active rank-one pieces.
  - Remains: a direct test on known multidimensional features, and a way to describe the inside of a high-rank component.
  - Status: started.

- *F14. Prevent merged and split features.*
  - Proposed: APD §3.2, App. C.4.
  - Progress: SPD removed top-k. VPD replaced the negative masks and added the frequency-minimality loss.
  - Remains: a method that prevents merging on language models, including the new merging on narrow tPD target data.
  - Status: started.

### 2.5 Coverage and scale

- *F15. Scale PD to larger models.*
  - Proposed: APD §4.2; SPD §5; VPD §7.5; tPD §4.
  - Progress: VPD (67M, full) and tPD (85M, targeted). The handbook ships 8B recipes but does not trust them [5].
  - Remains: a validated full decomposition above 67M, with acceptable robustness and a published cost profile.
  - Status: started.

- *F16. Decompose one layer at a time.* APD proposes per-layer runs, as with transcoders, to save memory.
  - Proposed: APD §4.2.1, §6.2.
  - Progress: Christensen and Riggs applied SPD to parts of GPT-2 small [8]. This is an indirect step, not a per-layer method.
  - Remains: a tested per-layer procedure, with a check that the parts combine into a faithful whole.
  - Status: started (indirect step only).

- *F17. Decompose biases.* Fold the biases into the weights and decompose them.
  - Proposed: APD §2.2; SPD §2.1, footnote 1.
  - Status: not started.

- *F18. Apply PD to other domains, and compare architectures.* VPD names vision, multimodal and biological models. APD proposes to look for mechanisms that recur across architectures.
  - Proposed: APD §4.2.5; VPD §7.5.
  - Progress: mixture-of-experts targets in the code, with no result [5].
  - Status: started (code only, no result).

### 2.6 Ground truth and benchmarks

- *F19. Validate PD again on a testbed that computes in superposition.* APD proposes to study how compressed computation differs from computation in superposition.
  - Proposed: APD §3.2.
  - Progress: Bhagat et al. showed that the toy model probably does not compute in superposition [6]. A variant with a fourth-power loss gives a replacement, and its authors plan to test PD methods on it [7]. An open issue proposes compiled (Tracr) models with known mechanisms [5].
  - Remains: a published test of the PD methods on the replacement testbed and on compiled models.
  - Status: started (the analysis is done; no published test of PD).

- **R15. Check that the proxy metrics follow true recovery. On language models, quality is judged only by proxies: adversarial KL, active counts, seed agreement and intruder scores. The authors already call these proxies necessary but not sufficient (VPD §3.2, App. B.3; tPD §3.2). SPD App. A.3 proposes to insert known mechanisms into a model as a calibration check. No paper shows that the proxies rank decompositions in the same order as true recovery. Agreement across seeds can also come from a systematic bias, for example alignment with the singular vectors of each matrix.**
  - **Test: on toy and compiled models, run many decompositions plus deliberately wrong baselines, for example an SVD of each matrix. Report the rank correlation between each proxy and true recovery.**

### 2.7 Interpretation and circuits

- *F20. Turn attribution graphs into computational graphs.* Study how subcomponents interact at nonlinearities. Find global measures of interaction strength that replace local gradients.
  - Proposed: VPD §5, §7.2, App. B.11.
  - Progress: a preliminary study in VPD with a rough measure.
  - Remains: a method that builds an executable graph from the subcomponents.
  - Status: started.

- *F21. Automate the reverse engineering of graphs.* Use automated interpretability on more prompts and more paths.
  - Proposed: VPD §7.5.
  - Status: not started, apart from labels for single subcomponents.

- *F22. Study how the language model works ("model biology") with PD.* Study more behaviours in more depth. One example is attention structure that spans several layers ("virtual attention heads"). Others are the effect of overlapping detectors on later computation, and how the CSS subcomponents detect CSS context. VPD also asks why its layer-1 detectors for two kinds of English sentence ("there is ..." against "it is ...") are not clean. Layer 1 can be too early in the model, or the model can be too small.
  - Proposed: VPD §4.6.5, §7.5; tPD §3.3.
  - Progress: the tPD case studies on CSS and numpy/pandas, which are mostly behavioural.
  - Remains: mechanistic accounts beyond a few prompts traced by hand.
  - Status: started.

### 2.8 Applications

- *F23. Edit and unlearn hard targets.* Remove or change single mechanisms. Remove world knowledge, not only memorised strings.
  - Proposed: APD §4.2.5; tPD §4.
  - Progress: the VPD emoticon edit, the tPD numpy/pandas erasure, and a one-scalar fine-tune by Bushnaq [10].
  - Remains: edits that beat strong baselines on hard targets, with measured side effects and checks for redundant copies.
  - Status: started.

- *F24. Combine PD with LoRA, and avoid side effects.* For example, train a LoRA whose singular vectors are fixed to those of chosen subcomponents. Use the geometry of other components, and choose write directions that do not disturb the next layer.
  - Proposed: VPD §6, §7.5.
  - Progress: a one-scalar fine-tune on one subcomponent [10]. It cannot teach the model new behaviour.
  - Remains: a tested hybrid, and the idea of write directions that avoid the next layer.
  - Status: started.

- *F25. Detect anomalous mechanisms.* Use components to monitor models for unusual mechanisms.
  - Proposed: APD §4.2.5.
  - Status: not started.

- *F26. Interpret gradients and fine-tuning differences.* Project each gradient step onto the subcomponents. Apply VPD to the weight difference of a fine-tune.
  - Proposed: VPD §7.5.
  - Progress: the handbook gives no recipe [5].
  - Status: not started.

- **R16. Give the fine-tuning difference a well-posed form, and check how much of an update the subcomponents can explain. VPD (§7.5) proposes to project gradients onto the subcomponents and to apply VPD to a fine-tuning difference. It notes that updates can create new subcomponents outside the span of the existing ones. It gives no faithfulness target for a difference, and no estimate of the share outside the span. VPD has 512 to 3,584 subcomponents per matrix (App. A.7). These span at most about 0.09% to 0.17% of the parameters of each matrix. Thus a projection can explain only a small part of a typical update.**
  - **A possible form adapts the tPD design. A fixed component holds the base model, and only the difference is decomposed. Faithfulness is then measured against the fine-tuned model. tPD does not propose this.**
  - **Test: measure the share of each update inside the span of the alive subcomponents, against random directions.**

- *F27. Compare memorisation and generalisation.* Compare the mechanisms of memorising and generalising models. Study how memorisation relates to storage capacity.
  - Proposed: APD §4.2.5; SPD §5.
  - Progress: tPD locates and edits short memorised strings, but it does not make the comparison.
  - Status: not started.

- *F28. Design models that are easy to decompose.* Use PD principles to design architectures that are decomposed by construction, for example mixtures of many experts that can span layers.
  - Proposed: APD §4.2 (Path 2, footnote 9); SPD §5.
  - Status: not started.

### 2.9 Future work that later work completed

| Proposal | Proposed in | Completed by | Remaining part |
|---|---|---|---|
| Limit components to low rank and few layers. | APD §4.2.1 | SPD (rank-one subcomponents). | Cross-layer and high-rank mechanisms now depend on clustering (L18, L21). Layers are still preferred (L10). |
| Replace gradient attributions, for example with learned masks. | APD §4.2.3 | SPD (learned CI with stochastic masks). | The accuracy of CI is not measured (L6). |
| Decompose only a subset of the data. | VPD §7.5 | tPD (June 2026, before the VPD arXiv version). | Redundancy in the catch-all (L8, L23). Choice of target data and stability across subsets (L24). |
| Study how compressed computation differs from computation in superposition. | APD §3.2 | Bhagat et al. [6] (partly: the analysis only). | No published test of PD on a replacement testbed (F19). |

---

## Sources

The four papers:

- APD: https://arxiv.org/abs/2501.14926
- SPD: https://arxiv.org/abs/2506.20790
- VPD: https://arxiv.org/abs/2610.20748 (interactive version: https://www.goodfire.com/research/interpreting-lm-parameters)
- tPD: https://arxiv.org/abs/2607.13047

Later sources:

1. Angsten T. *Do VPD's Explanations Aggregate? An Audit of the Released Decomposition.* LessWrong, 30 September 2026. https://www.lesswrong.com/posts/KeBccWBGXnNXzZFBp/do-vpd-s-explanations-aggregate-an-audit-of-the-released-1
2. Angsten T. *VPD's Evaluation Adversary Finds Systematic Defects in the Released Decomposition.* LessWrong, 20 October 2026. https://www.lesswrong.com/posts/tGdKJPmyaiHnqkLem/vpd-s-evaluation-adversary-finds-systematic-defects-in-the
3. Comments by Lee Sharkey (17 October 2026) and Lucius Bushnaq (18 and 19 October 2026) on source 1.
4. Response to source 1, posted by Lee Sharkey for the param-decomp team, 17 October 2026. A six-page PDF; its numbers come from replications partly on an unreleased decomposition. https://drive.google.com/file/d/1px6owOIAbXEPyCNT4dmnuFNjhUYC6Ta1/view
5. Goodfire param-decomp repository: docs/handbook.md (last changed 4 September 2026), public issue tracker (issues 4, 8 and 19), commits up to 19 October 2026. https://github.com/goodfire-ai/param-decomp
6. Bhagat J, Molas-Medina S, Giglemiani G, Heimersheim S. *Compressed Computation is (probably) not Computation in Superposition.* arXiv 2606.14673, 12 June 2026. An earlier version appeared as a LessWrong post in 2025, which SPD cites.
7. Ferreira da Silva F, Heimersheim S. *Compressed Computation under L^4 Loss is likely Computation in Superposition.* arXiv 2607.04800, 6 July 2026.
8. Christensen CL, Riggs L. *Decomposition of Small Transformer Models.* arXiv 2511.08854, 12 November 2025.
9. Cao TM, Pruinelli L, Thai MT. *Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space.* arXiv 2609.37731 v2, 29 September 2026.
10. Bushnaq L. *Exploration: fine-tuning with parameter decomposition.* LessWrong, 25 June 2026. https://www.lesswrong.com/posts/ieoWstubDQWLrMnhH/exploration-fine-tuning-with-parameter-decomposition
11. Khemais A. *A Theory of Conditional Collapse under Low-Rank Weight-Space Ablations: I. The Single-Block Theory and Synthetic Validation.* arXiv 2608.03620, 4 August 2026.
12. Roger F, Bushnaq L. Comments on the VPD linkpost. LessWrong, May 2026. https://www.lesswrong.com/posts/eAQZaiC3PcBhS4HjM/linkpost-interpreting-language-model-parameters
13. Sharkey L, Bushnaq L. MATS Winter 2027 stream page. https://www.matsprogram.org/stream/sharkey
14. Yan C, Huang X, Duan Y, Yin Z, Zhao H, Dai B, Fu J. *Sparse Weight Decomposition for Efficient Circuit Extraction.* arXiv 2608.03913, 4 August 2026.
15. Goodfire. *Towards Scalable Parameter Decomposition.* 28 June 2025. https://www.goodfire.com/research/stochastic-param-decomp
16. Gao L, Rajaram A, Coxon J, Govande SV, Baker B, Mossing D, et al. *Weight-sparse transformers have interpretable circuits.* arXiv 2511.13653, 17 November 2025.
17. Bushnaq L. Comment on the SPD paper thread. LessWrong, 2025. https://www.lesswrong.com/posts/yjrpmCmqurDmbMztW/paper-stochastic-parameter-decomposition
18. Deeb A, Roger F. *Do Unlearning Methods Remove Information from Language Model Weights?* arXiv 2410.08827, 2024.
19. Lynch A, Guo P, Ewart A, Casper S, Hadfield-Menell D. *Eight Methods to Evaluate Robust Unlearning in LLMs.* arXiv 2402.16835, 2024.
20. *Cross-Layer Clustering for Stochastic Parameter Decomposition.* Workshop paper, 2026, OpenReview YiCTDVJJcS. Seen only through a third-party summary; the primary text was not checked.

Search note: the searches for this review found no PD paper, comment or code change dated 21 to 24 October 2026. The newer decompositions and some experiment code were not public at the time of writing. Thus the absence of public work on a problem does not show that nobody works on it.
