# Parameter decomposition: open problems worth targeting

Compiled 23 October 2026. Every problem below is taken from a limitation, discussion or future-work statement in a primary source (paper, authors' post, authors' code handbook, or a published audit of the authors' released artefact). Source numbers in square brackets refer to the list at the end. Nothing in the problem statements is inferred from memory; where a claim is a judgement of this document (for example a priority ranking), the text says so.

## 1. Purpose and method

The question was: which problems in parameter decomposition are currently most worth working on, judging by what the papers themselves say does not yet work.

The corpus is every paper and authors' post found on arXiv, the Alignment Forum, LessWrong, Goodfire's site and the goodfire-ai/param-decomp repository that introduces, extends, applies or audits a parameter decomposition method, from January 2025 to 23 October 2026. Fourteen papers and posts form the core, listed in Section 2.4. For each one the limitations, discussion and future-work sections were read in full, not only the abstract. The authors' code handbook and open issue list were read as a statement of what the method's developers themselves treat as unfinished.

The ranking in Section 4 is a judgement of this document, built from five criteria stated in Section 3. The ordering is a recommendation, not a measurement.

## 2. Background needed to read the problem list

This section explains the method and the vocabulary used in the problem statements. A reader who already knows the VPD paper can skip to Section 3.

### 2.1 What parameter decomposition is

A neural network is a function f(x, W) with weight matrices W = {W^1, ..., W^L}. Most interpretability work decomposes activations (the intermediate vectors the network produces on an input), for example with sparse autoencoders or transcoders. Parameter decomposition instead decomposes the weights. The idea is that the weights are where the computation is implemented, so a decomposition of the weights into parts that each do one job would be a decomposition of the network's algorithm, not only of its intermediate representations [1, 3].

Linear parameter decomposition, the framework used by all the methods below, writes each weight matrix as a sum of pieces and asks the pieces to have three properties [1, 2]:

- Faithfulness. The pieces sum back to the original weights. In practice the sum is allowed to miss by a small residual.
- Minimality. On any single input, as few pieces as possible are needed to reproduce the network's output.
- Simplicity. Each piece contains as little computational machinery as possible, so that one cannot cheat by calling the whole network a single piece.

A worked example of the shape of a piece: a weight matrix W of size 768 by 3072 is written as a sum of C rank-one matrices u_c v_c^T, where u_c has 768 entries and v_c has 3072 entries. Each rank-one piece reads one direction v_c from its input and writes one direction u_c to its output. C may be larger than 768 or 3072, which is what lets the method represent more mechanisms than the matrix has dimensions (computation in superposition) [2, 3].

### 2.2 The method lineage

| Method | Year | How minimality is enforced | Largest model decomposed | Source |
|---|---|---|---|---|
| APD, Attribution-based Parameter Decomposition | Jan 2025 | Gradient attributions pick the top-k full-rank components per batch | Toy models only | [1] |
| SPD, Stochastic Parameter Decomposition | Jun 2025 | A learned causal importance function; unimportant rank-one subcomponents are randomly partially ablated | Toy models (three-layer residual MLPs) | [2] |
| SPD extended to transformers | Nov 2025 | SPD with a sequence-aware causal importance function and a loss for few examples | One layer of GPT-2 small | [4] |
| VPD, adVersarial Parameter Decomposition | May 2026 (arXiv Oct 2026) | SPD plus adversarially chosen ablations and a frequency-minimality penalty | A 67M-parameter, four-layer language model, all 24 non-embedding matrices | [3] |
| tPD, targeted parameter decomposition | Jun 2026 | VPD restricted to a target data subset, with a high-rank catch-all component for everything else | A 12-block transformer, targeted edits | [5] |
| ASPD, Activation-Supported Parameter Decomposition | Sep 2026 | Weight components grounded in activation features; a local reconstruction loss at the matrix being decomposed | One matrix each of GPT-2 small, Gemma-2-2B, Qwen-3-8B | [6] |

Related weight-space methods that are not in this lineage but are relevant comparators: L3D, which decomposes per-sample loss gradients rather than weights [7]; Sparse Weight Decomposition, which factorises each matrix into two sparse factors with no learned importance function [8]; and the loss-curvature decomposition used to separate memorisation from generalisation [9]. A clustering method for grouping SPD subcomponents across layers was published at an ICLR 2026 workshop [10].

### 2.3 Vocabulary

Subcomponent. One rank-one matrix u_c v_c^T inside one weight matrix. VPD decomposes 24 matrices into 38,912 subcomponents [3].

Component (or parameter component, or mechanism). A group of subcomponents, possibly from several matrices and layers, that together implement one step of the algorithm. SPD and VPD learn subcomponents and leave grouping to a separate clustering step [2, 3].

Delta component. The residual W minus the sum of subcomponents. It is defined as always ablatable, so it must carry nothing the network needs [3].

Causal importance (CI). A number g in [0, 1] predicted for every subcomponent at every token position of every input by a separate neural network, the causal importance function. g = 0 means the subcomponent can be removed here without changing the output; g = 1 means it cannot [2, 3]. In the released VPD decomposition, roughly 10,000 of the 38,912 subcomponents are alive (mean CI above 10^-6), and about 205 have positive CI at a typical position, 2.1 percent of the alive set [3]. The count of subcomponents with positive CI per token is called L0.

Mask. A multiplier m in [g, 1] applied to a subcomponent on one input. Setting every mask to its CI value gives the CI-masked model, the smallest model the labels permit. Setting every mask to 1 gives the unmasked model. A source s in [0, 1] parameterises a mask as g + s(1 - g) [3, 13].

Mechanistic faithfulness. The property that every subset of subcomponents that includes the causally important ones is sufficient to compute the output on that input. Equivalently, any combination of ablations of the unimportant subcomponents, not only the joint ablation of all of them, leaves the output unchanged. The VPD paper explains why the any-combination form is needed: a decomposition that invents one lookup-table component per training input would pass the weaker all-at-once test but tell nothing about the algorithm [3, Section 7.3].

Stochastic and adversarial reconstruction losses. Faithfulness over all mask combinations cannot be checked exhaustively, so SPD samples masks uniformly at random, and VPD additionally optimises masks by gradient ascent to find the combination that most damages the output (the training adversary). A separate evaluation adversary measures robustness after training, reported as KL divergence from the original model after a given number of ascent steps [3].

Frequency-minimality loss. A penalty on how often each subcomponent is important, added in VPD because the rank-one constraint alone allows two mechanisms used on disjoint inputs to be summed into one rank-one subcomponent that is polysemantic [3, Section 2.5].

### 2.4 The evidence base

| No. | Source | Type | Date |
|---|---|---|---|
| [1] | Braun, Bushnaq, Heimersheim, Mendel, Sharkey. Interpretability in Parameter Space (APD). arXiv 2501.14926 | Paper | 24 Jan 2025 (v4) |
| [2] | Bushnaq, Braun, Sharkey. Stochastic Parameter Decomposition. arXiv 2506.20790 | Paper | 25 Jun 2025 (v2 Sep 2025) |
| [3] | Bushnaq, Braun, Clive-Griffin, Bussmann, Hu, Ivanitskiy, Linsefors, Sharkey. Interpreting Language Model Parameters (VPD). arXiv 2610.20748 | Paper | 14 Oct 2026 (Goodfire post 5 May 2026) |
| [4] | Christensen, Riggs. Decomposition of Small Transformer Models. arXiv 2511.08854 | Workshop paper, NeurIPS 2025 MechInterp | 12 Nov 2025 |
| [5] | Vigouroux, Sharkey. Targeted Recovery of Weight-Space Mechanisms From Neural Networks (tPD). arXiv 2607.13047 | Workshop paper | 19 Jun 2026 |
| [6] | Cao, Pruinelli, Thai. Weights Read and Write Features (ASPD). arXiv 2609.37731 | Paper | 29 Sep 2026 (v2) |
| [7] | Chrisman, Bushnaq, Sharkey. Identifying Sparsely Active Circuits Through Local Loss Landscape Decomposition (L3D). arXiv 2504.00194 | Paper | 31 Mar 2025 |
| [8] | Yan, Huang, Duan, Yin, Zhao, Dai, Fu. Sparse Weight Decomposition for Efficient Circuit Extraction. arXiv 2608.03913 | Paper | 4 Aug 2026 |
| [9] | Merullo, Vatsavaya, Bushnaq, Lewis. From Memorization to Reasoning in the Spectrum of Loss Curvature. arXiv 2510.24256 | Paper | 28 Oct 2025 |
| [10] | Seshadri, Digilov, Esla, Hu, Ivanitskiy, Bernabeu-Perez. Cross-Layer Clustering for Stochastic Parameter Decomposition. OpenReview YiCTDVJJcS, LIT Workshop at ICLR 2026 | Workshop paper | 2 Mar 2026 |
| [11] | Bhagat, Molas-Medina, Giglemiani, Heimersheim. Compressed Computation is (probably) not Computation in Superposition. arXiv 2606.14673 | Workshop paper | 12 Jun 2026 |
| [12] | Ferreira da Silva, Heimersheim. Compressed Computation under L4 Loss is likely Computation in Superposition. arXiv 2607.04800 | Paper | 6 Jul 2026 |
| [13] | Angsten. Do VPD's Explanations Aggregate? An Audit of the Released Decomposition. LessWrong | Audit post, with code | 30 Sep 2026 |
| [14] | Angsten. VPD's Evaluation Adversary Finds Systematic Defects in the Released Decomposition. LessWrong | Audit post, with code | 20 Oct 2026 |
| [15] | Sharkey and the param-decomp team. Angsten's audit of VPD, claim by claim, on the team's new decomposition. Six-page PDF, a response posted publicly and linked from Sharkey's comment on [13] | Authors' response | 17 Oct 2026 |
| [16] | goodfire-ai/param-decomp, docs/handbook.md | Authors' code handbook | read 23 Oct 2026 |
| [17] | goodfire-ai/param-decomp open issues | Authors' issue tracker | read 23 Oct 2026 |
| [18] | Goodfire blog, Towards Scalable Parameter Decomposition | Authors' post | 28 Jun 2025 |
| [19] | Sharkey, MATS stream description, Autumn 2026 | Authors' statement | read 23 Oct 2026 |
| [20] | Comment thread on the SPD paper post, LessWrong (J Bostock, Lucius Bushnaq) | Discussion | 29 to 30 Jun 2025 |
| [21] | Matveev, Esser, Bharadwaj, Bushnaq, Kutyniok. Functional Degeneracy in Neural Networks. arXiv 2608.30741 | Paper | 31 Aug 2026 |
| [22] | Marin-Llobet, Heimersheim. Individual Parameters in Weight-Sparse Transformers Appear Interpretable. arXiv 2607.02964 | Paper | 3 Jul 2026 |

Bibliographic fields above were taken from the arXiv API records and the OpenReview listing, not from memory. Two sources could not be read in the original: the cross-layer clustering paper's PDF is behind an OpenReview browser check, so its limitations are taken from the OpenReview abstract and a third-party summary and are marked as such where used; and one comment in the SPD thread [20] was readable only through a secondary extraction.

## 3. Prioritisation criteria

Each problem was scored on five questions. The ranking weights the first two most heavily.

1. Centrality. Does the problem bear on the claim that makes parameter decomposition different from activation-based methods, namely that local explanations are mechanistically faithful and aggregate into global ones? A method that fails here is a feature-finding method with a different basis, not an algorithm-finding method.
2. Evidence that it is real and unsolved. Is the problem stated by more than one independent source, and is there measured evidence (not only a future-work sentence) that it remains open as of October 2026?
3. Tractability for a small team with one GPU. The released 67M-parameter decomposition, the training code and the two audits' code are public, so some problems can be addressed without retraining anything. Others need multi-day runs on an 80 GB card or larger.
4. Degree to which the authors are already working on it. The Goodfire team has stated what it is doing next [15, 16]. A problem the authors are actively iterating on is still worth working on, but an independent contribution is more likely to be a method, a diagnosis or an evaluation than a tuned decomposition.
5. Clarity of the success criterion. Can a result be stated as a number against a pre-registered bar?

## 4. The ranked list

### Priority 1. Mechanistic faithfulness fails under the maskings a practitioner would actually use, and the adversary that is supposed to prevent this does not find the failures

Statement of the problem. The central promise of ablation-based parameter decomposition is that explanations of single inputs aggregate into explanations of sub-distributions and eventually of the whole model [3, Section 7.3]. For that to hold, switching on the components one input needs must not change the output on another input. On the released decomposition this fails at sizes a practitioner would use, the failure transfers to inputs the adversary never saw, and the authors' newer decomposition reduces but does not remove it.

Where it is stated. The VPD paper lists the decomposition as "not as adversarially robust as we would like" and says it is unclear whether the current decomposition is robust enough for aggregation [3, Sections 7.3 and 7.5]. The handbook states that how much robustness to demand is open [16]. Both audits [13, 14] measure the failure. The authors' response [15] confirms that "the headline issue remains" on the newer decomposition and lists what remains open.

Evidence. All values are KL divergence from the original model in nats, on Pile validation text, as reported by the cited source. A random source causes 0.22 nats; zeroing all weight matrices causes about 67 nats; a different 70M-parameter model (Pythia-70M) sits 0.39 nats from this one [14, 15].

| Test | Released decomposition | Newer decomposition (Oct 2026) | Source |
|---|---|---|---|
| CI-masked model (every mask at its label) | 0.34 | 0.21 | [13, 15] |
| Harm of switching on everything 64 donor tokens from other texts need (about 4,500 components) | +0.46 (total 0.80) | +0.10 | [13, 15] |
| Harm of switching on everything a text itself needs at every position (self-aggregation) | +1.03 | +0.30 | [13, 15] |
| Harm of code donors into code texts, 64 tokens | +0.90 | +0.24 | [13, 15] |
| Hard deletion of all never-needed components (28,946 of 38,912; newer: 8,686 of 36,864) | 1.28 | 0.16 | [13, 15] |
| Evaluation adversary, 20 steps, one mask shared across a batch | 0.83 | +0.17 over CI-masked | [3, 15] |
| Evaluation adversary, 80 steps | not reported | +1.2 | [15] |
| Evaluation adversary, 160 and 320 steps | 25.3 and 40.2 | not reported | [3] |
| Per-token adversarial masks, same search | 41 to 44 on every one of five adversarially trained decompositions tested | same | [15] |

The second audit shows that the defects are systematic rather than input-specific noise. A mask found by the evaluation adversary on one batch keeps 78 percent of its excess KL when applied to 16 unseen batches after 20 steps and about 95 percent after 160 and 320 steps; shuffled controls with the same number of components turned down cause only 0.30 to 0.32 nats; and 74 percent of the switched-off components push the output logits the same way on seen and unseen text, against 55 percent for a random reshuffle [14]. This directly tests, and rejects, the interference-noise picture that the VPD paper offers as a reason the long-search numbers might not matter [3, Section 7.3].

The response from the authors adds the diagnosis. Both remaining aggregation harms come from switching the most often needed quarter of components fully on while every other component stays at its CI value; removing that quarter removes 98 percent of the union's harm; the harm appears only between source 0.75 and 1; and the training adversary's masks never resemble such a configuration (its particles give those components a mean source of 0.39 and never exceed 0.56). A stronger adversary with eight warmup steps instead of two did not help. Training on donor-union masks removed 35 to 41 percent of each aggregation harm, with the gain shrinking between 10,000 and 25,000 steps, and nothing tried removed the rest [15]. The second audit found a related fact about the training adversary: shared per position (the paper's setting) it found no transferable damaging mask in 1,000 batches, shared per document it found one after about 350 batches, and shared across a whole batch after about 100 batches [14].

Why it matters. Without aggregation, each explanation holds only for the input it was computed on, which removes the main argument for working in parameter space rather than activation space. It also undercuts editing: deleting components a behaviour needs is not covered by faithfulness at all once the deletion goes below the labels, and the first audit found collateral damage on LaTeX and StackExchange text from a code edit that spared prose [13].

What a project could look like. Four distinct projects sit inside this problem. The authors' own list of open items [15] covers the second of them (adversary starts and the dose of donor-union training); the first, third and fourth are not on that list.

- A theory of how much robustness is necessary. The VPD paper and handbook say complete robustness is provably too strict because an adversary can coordinate interference noise from genuinely inactive circuits, and they do not have a criterion between "robust to 20 steps" and "robust to everything" [3, 16]. The second audit supplies an operational criterion: a defect is systematic if the mask transfers across inputs. A project could formalise transfer-based robustness (universal adversarial masks, as in the image-classifier literature the audit cites), prove on the toy model of superposition that noise-exploiting masks do not transfer while lookup-table defects do, and propose it as the training target. This requires the least compute of the four and is not on the authors' list.
- Mask parameterisations and adversaries that reach practitioner-like configurations. The authors' finding that ascent moves away from the union, and that eight warmup steps do not help, suggests the search space or the parameterisation is wrong rather than the budget. Candidates stated in the sources: starting adversaries from other texts' CI values [13, 15], donor-union sources at a larger dose or for the full 100,000 steps (running at Goodfire as of 17 October) [15], penalising the weights of never-needed components [13], and focusing the adversary on the subspace spanned by sums of causally important subcomponents on other datapoints in the batch [3, Section 7.5].
- A mechanistic account of the failure. Why do the most frequently needed components, at full strength, with everything else at its label, change the output? The first audit's theme is that labels hold only as a joint configuration [13]; the authors confirm this holds on the newer decomposition and in nine decompositions probed [15]. Nobody has yet reverse-engineered one such failing configuration in the 67M model to say whether it is compensation between components, a Delta component that is not actually empty, or CI labels that are systematically too low on frequently used components.
- An evaluation protocol. The authors adopted the audit's donor-aggregation KL as their outcome measure [15]. A standardised benchmark of practitioner masks (aggregation curves, self-aggregation, soft and hard deletion at matched counts, transfer of adversarial masks, per-token versus shared adversaries, all at matched L0) does not exist as a package and would be used by every subsequent paper.

Resources. The released decomposition, the newer one's recipe, the training code, and the two audits' code are public. The audits ran on the released decomposition without retraining. Retraining arms of 25,000 steps on the 67M model were run by the authors in days, which is within reach of one 80 GB GPU.

Priority rationale. This scores highest on centrality and evidence, has public artefacts, and has a clear bar (the audit's 0.05-nat threshold, or the Pythia-70M distance of 0.39 nats as an outer bound). The authors are working on the adversary (Sharkey's comment on [13], and [15]), so an independent contribution is most likely to succeed on the theory, the diagnosis or the protocol rather than on the tuned decomposition.

### Priority 2. One central toy model has been shown not to test computation in superposition [11], and there is no quantitative benchmark with known answers beyond toy models

Statement of the problem. Every parameter decomposition method has been validated by recovering known mechanisms in a small set of toy models. One of the two central toy models, the Compressed Computation model that appears to compute 100 ReLU functions with 50 neurons [1], has been shown not to perform computation in superposition at all: its advantage over a naive baseline comes from a noise-induced mixing matrix in the labels, disappears when that matrix is removed, and scales with the matrix's magnitude [11]. Lucius Bushnaq accepted that this makes the model "not as great a testbed as we originally hoped" [20]. At the same time, every paper that moves beyond toy models reports that its evaluation is qualitative and that ground truth is hard to establish even for small transformers [4], that robust quantitative metrics for circuit quality are an open challenge [10, from the OpenReview abstract and a secondary summary], and that efficiency gains do not remove the need to verify hypotheses across decompositions, prompt distributions and adversarial edge cases [8].

Where it is stated. [11] (conclusion), [12] (introduction), [20], [4] (discussion), [10], [8] (limitations), [16] (failure modes: "most apparent parameter-decomposition nulls are under-training"), [17] (issues 19 and 20 ask for Tracr-compiled models and a multi-layer computation-in-superposition toy model).

Evidence. The CC model trained with the mixing matrix set to zero does not beat the naive loss; a model trained with it reverts to the naive loss immediately when fine-tuned without it; a semi-non-negative factorisation of the mixing matrix alone reproduces the loss profile qualitatively [11]. A replacement exists: the same architecture trained under an L4 loss learns a solution that does compute all 100 features, with a sparse binary codeword per feature and a pseudoinverse decoder, described by three scalars [12]. Neither SPD nor VPD has been re-validated on it. The SPD paper itself notes seed sensitivity on the residual MLP models [2, Section 3.4]. The VPD paper reports that some VPD decompositions showed a polysemantic failure mode (subcomponents doing two unrelated jobs keyed to the sign of their activation), which is why the frequency-minimality loss was added, and the ping-pong superposition construction is a clean example in which minimality alone leaves 8 rank-one groups unseparated into 64 circuits [3, Section 2.5].

Why it matters. Without a suite of models that are known to contain computation in superposition, redundancy, cross-layer and cross-position circuits, a null result cannot be distinguished from under-training, and a positive result cannot be distinguished from a privileged input basis [16]. The handbook lists six failure modes that masquerade as findings. A benchmark is also the only way to compare the competing weight-space methods (VPD, ASPD, SWD, L3D, curvature-based) on equal terms; at present each paper evaluates on its own metrics, and ASPD's comparison with VPD used a single matrix per model [6].

What a project could look like. Build and release a validation suite with known ground truth: the L4-loss computation-in-superposition model [12], the ping-pong superposition construction [3], the redundancy toy model with an OR gate through a saturated softmax [5, Appendix E], a multi-layer computation-in-superposition model [17, issue 20], Tracr-compiled transformers with known circuits [17, issue 19], and the induction-head toy model [4]. Pair it with the faithfulness metrics from Priority 1 and a scoring script that reports the handbook's failure-mode diagnostics. Then run SPD, VPD, ASPD and SWD on all of it and publish the table. A second, smaller project is to test the splitting invariance the authors propose in issue 243 [17]: a correct decomposition plus clustering should give the same answer whether query, key and value matrices are decomposed jointly or separately, and whether SwiGLU gate and up projections are merged first.

Resources. Toy models train on a laptop. The suite is the most laptop-feasible item on this list; the comparison table needs one GPU for a few days.

Priority rationale. High on evidence (a published refutation of a core testbed, plus four papers asking for benchmarks), high on tractability, high on clarity, and not stated as current work in the sources read. It is ranked second rather than first only because it does not by itself settle the faithfulness question.

### Priority 3. Minimality removes redundant mechanisms, so decompositions can be incomplete in exactly the cases that matter for unlearning

Statement of the problem. All current loss functions require the decomposition to reconstruct the output with a minimal number of components. When a network implements the same function twice, for example two attention blocks feeding a saturated softmax that acts as an OR gate, the minimality loss will inactivate as many of the redundant copies as it can, and the explanation will be incomplete. The tPD paper states that this "has not yet been addressed even in full-data PD" and that it "could compromise applications like unlearning, where we wish to erase all instances of a fact" [5, Appendix E].

Where it is stated. [5] (discussion and Appendix E), [21] (functional redundancy is distributed across parameter directions, not exposed by individual weights or neurons), [9] (fact retrieval and arithmetic rely on narrow weight-space directions, so edits in a curvature basis damage them).

Evidence. On a toy model trained with each attention layer's residual contribution dropped with probability 0.4, so that either block alone suffices, the targeted decomposition misses many attention subcomponents, visible as subcomponents whose ablation hurts the barebone circuit but not the full model. The CSS-only decomposition of a 4-block transformer shows preliminary signs of the same loss, and the authors call the question "far from settled" [5]. In full-data VPD the released decomposition had 28,946 of 38,912 subcomponents never labelled as needed, and deleting them cost 1.28 nats [13]; some of that mass could be redundant copies that minimality pushed into the never-needed set, although no source has tested this.

Why it matters. Unlearning and safety editing are the applications the authors cite most often [1, 18]. An incomplete decomposition that removes one copy of a fact leaves the model able to recite it through the other copy.

What a project could look like. Build the redundancy toy models (OR gate through softmax, parallel MLP copies, cross-layer duplicates), measure how much of the redundant machinery each method drops as a function of the minimality coefficient, and test loss modifications: a necessity-under-counterfactual-removal term that asks whether a component becomes important when its siblings are ablated; decomposition at several minimality coefficients with a merge step; or using the functional degeneracy measurement of [21] (behavioural recovery rank) as a diagnostic of how much redundancy a model has before decomposing it. Then check the never-needed set of the released 67M decomposition for redundant copies, which the audit code already makes possible.

Resources. Toy models run on a laptop; the 67M check needs one GPU.

Priority rationale. Stated as unsolved by the method's own authors, directly tied to the headline application, not stated as current work in the sources read, and testable with known-answer models. Ranked below Priority 2 because the benchmark is a prerequisite for doing this properly.

### Priority 4. Grouping rank-one subcomponents into mechanisms is unsolved, and the grouping that exists ignores circuits spread across sequence positions

Statement of the problem. SPD and VPD find rank-one pieces inside single matrices. A mechanism such as an induction head is a pair of query and key pieces that never act at the same sequence position, plus value and output pieces in another matrix. SPD left clustering to future work [2]. VPD introduced a description-length clustering algorithm but reports that it only uses correlations of causal importances at the same position, so it is "blind to multi-sequence position circuits", that its trade-off parameter alpha was not swept carefully, and that clustering post hoc makes the adversarial loss stricter than needed [3, Section 7.5]. The handbook adds that component counts depend on the resolution knob and must not be reported as facts about the model [16]. The one dedicated clustering paper uses correlation of importance scores and acknowledges that correlation does not establish causal membership, that it is limited to rank-one SPD subcomponents, and that it lacks quantitative circuit-quality metrics [10, OpenReview abstract and secondary summary].

Where it is stated. [2] (introduction and discussion), [3] (Section 7.5, three separate items), [10], [16].

Evidence. On a 4-layer, 1.25M-parameter SimpleStories model, the correlation-based method found that 51.4 percent of non-singleton clusters span two or more layers and 4.9 percent span all four [10, secondary summary]. The VPD authors found subcomponents interpretable enough individually that they used clustering only rarely [3, introduction], which means the mechanism-level claims of the paper (for example the attention computations distributed across heads) rest on manual grouping.

Why it matters. The object the agenda promises is a mechanism, not a rank-one slice. Every claim of the form "the model has N mechanisms" or "this component is the induction circuit" depends on the grouping, and the APD paper's conceptual argument that parameter components avoid feature splitting is an argument about components, not subcomponents [1].

What a project could look like. A clustering objective that uses cross-position co-importance (query at position t with key at position t minus k), validated by ablating clusters rather than by correlation, on Tracr and induction toy models with known circuits, then on the released 67M decomposition. A second direction is to integrate clustering into training so that the adversary samples at the component level, which the VPD paper suggests may compress descriptions further [3, Section 7.5].

Resources. The released decomposition's CI values can be harvested once and clustered offline; toy models on a laptop.

Priority rationale. Three independent sources state it as open; the authors say they have not tuned it; it is tractable. Ranked fourth because interpretability of individual subcomponents has reduced the immediate pressure, and because a correct grouping is downstream of a faithful decomposition.

### Priority 5. The causal importance function is too simple, too binary, and its accuracy at scale is in doubt

Statement of the problem. The causal importance function is a plain transformer that reads the target model's hidden activations and predicts ablatability for every subcomponent at every position [3, Section 7.5]. SPD already noted that a subcomponent's importance may depend on information from later layers, so a layerwise function may mark subcomponents important when they are not [2, discussion]. The transformer extension found that the causal importance definition needs improvement for computations with feature interactions and that the parameterisation adds computational overhead [4]. The VPD authors propose replacing binary importance with continuous cut-off scales on the reconstruction-versus-description-length frontier, so one decomposition could give descriptions at several resolutions [3, Section 7.5]. In October 2026 Lucius Bushnaq reported, while trying to replace components with text-processing programs on Qwen 1.7B, trouble from "the causal importances seemingly not being as accurate as I'd like" [comment on 13].

Where it is stated. [2], [3], [4], comment thread on [13], [15].

Evidence. The newer decomposition's CI function reads only earlier tokens and its CI values are more than twice as dense (L0 of 486 against about 205), and the authors say this density may account for part of every improvement they measured [15]. Halving the importance-minimality coefficients raised L0 by 70 percent and lowered aggregation harm by 18 to 39 percent [15]. The intruder-detection interpretability of VPD subcomponents improves drastically when CI values below 0.1 are treated as noise [3, Section 3.4]. These three facts together say that the faithfulness numbers in Priority 1 cannot be read without the L0 they were obtained at, and that the sparsity-faithfulness Pareto front, not either number alone, is the real object.

Why it matters. Every downstream measurement (faithfulness, interpretability, circuit graphs, edits) is conditioned on the labels. If labels are systematically low on frequently used components, Priority 1's failure pattern follows directly.

What a project could look like. Three concrete lines, all stated in the sources: causal importance functions that read global information or later layers [2]; a function that predicts cut-off scales rather than binary labels, evaluated as a Pareto curve [3]; and a label-accuracy test on toy models with known ground truth (does the function assign g near 1 exactly to the subcomponents that implement the active feature). The sparsity-faithfulness Pareto front should be reported for every decomposition, which the handbook already asks for [16].

Resources. Retraining the 67M decomposition with a new CI architecture is a multi-day single-GPU run; toy-model tests need little compute.

Priority rationale. Central and tractable, with a clear metric. Ranked fifth because the authors are already iterating on it (the newer CI function) and because the right test depends on Priorities 1 and 2.

### Priority 6. The objective minimises the description length of parameters, not of the computation, and nobody has a principled measure of a subcomponent's computational simplicity

Statement of the problem. VPD states that minimising the description length of the parameters used on a forward pass "is merely a proxy measure" for the description length of the forward pass itself, that the rank constraint and frequency-minimality loss are "just one possible set of proxies", and that "we lack a principled, general-purpose measure of the computational simplicity of a parameter subcomponent, and developing one remains an open problem" [3, Section 7.4]. Lee Sharkey's stream description for Autumn 2026 says the team is "not yet confident that we have the right 'type of description'" and points to computational manifolds as a possibly more concise description than SDL latents or VPD subcomponents [19]. The APD paper identifies a related defect: simplicity measured by rank is not invariant to reparameterisations that mix layers, so layers are privileged [1, Section 4.2.4]; SPD notes the same for its importance loss [2]; and the authors' issue tracker has an open item on removing layer privileging [17, issue 8].

Where it is stated. [1], [2], [3], [17], [19].

Evidence. The ping-pong superposition construction shows that rank-one is not simplicity: eight circuits with shared endpoints sum to one rank-one matrix with exactly the right importance pattern, so the minimality loss has no incentive to split them [3, Section 2.5]. The frequency-minimality penalty was added to handle this case and the authors say they are not confident it is optimal. The activation-grounded method ASPD argues from the other side that weights alone admit many decompositions and activations are the missing constraint [6].

Why it matters. This is the question of what the method is minimising. If the right description is of computations on manifolds rather than of rank-one parameter pieces, then the current objects are a stepping stone and some of the Priority 1 failures may be artefacts of the wrong proxy.

What a project could look like. Theory first. Candidate simplicity measures named in the sources: the weight-refined local learning coefficient [1]; invariance tests under matrix splitting and merging [17, issue 243]; and measures defined on the computation rather than the parameters, such as the number of nonlinear interactions a subcomponent participates in (VPD Appendix B.11 has a preliminary interaction metric). Test each on toy models where rank is known to be the wrong proxy (ping-pong superposition, cross-layer identical circuits) and see which measure ranks the known-correct decomposition best.

Resources. Mostly theory and toy models.

Priority rationale. VPD states that a principled measure of computational simplicity is an open problem [3, Section 7.4], it is not being closed by current engineering, and it needs little compute. Ranked sixth because success is hard to define in advance and the payoff is long-term.

### Priority 7. No validated decomposition exists above 67M parameters, and the one published attempt at larger models reports near-chance results for VPD

Statement of the problem. VPD's authors list scaling as the first item of future work [3, Section 7.5]. The handbook states that validated results extend through 67M-parameter models, that the shipped Llama and Qwen 8B recipes "do not establish tuned, trustworthy 8B decompositions", and that scale is "an open research frontier"; it asks that any failure be classified as an optimisation blocker, a memory or runtime blocker, or a transfer blocker [16]. ASPD reports that on single matrices of Gemma-2-2B and Qwen-3-8B, VPD's components score near chance on intruder detection (0.20 and 0.22, against 0.62 and 0.57 for ASPD) and at or below random on localised weight editing (ratios 0.9 and 0.8 against 6.7 and 11.1 for ASPD on Qwen-3-8B) [6]. The ASPD comparison trained one matrix per model for 2 billion tokens at L0 32 with its own coefficients, and the handbook warns that most apparent nulls are under-training, so this is contested evidence rather than settled fact. The transformer extension of SPD lists scale and the overhead of the importance parameterisation as its first two limitations [4]. Targeted decomposition reduces cost to about 7 percent of FLOPs for a task subset but its subcomponents are not identical to full-data ones [5].

Where it is stated. [3], [4], [5], [6], [16], [17, issue 4 on stability under data subsets].

Why it matters. The authors' claim that the approach is "more-or-less ready to be applied at scale to models people care about" (linkpost to [3]) has no public validation above 67M, and the one external attempt is negative. Whether the blocker is optimisation, memory or transfer is unknown.

What a project could look like. Not a full 8B decomposition. Feasible slices: a targeted decomposition [5] or a single-layer decomposition on a 400M to 1.7B open model, with the Priority 1 faithfulness protocol and the handbook's failure-mode diagnostics, reported with the blocker classification the handbook asks for; an evaluation of the ASPD claim under the authors' recipe rather than ASPD's; and a study of the local internal reconstruction signal that ASPD shows improves VPD's interpretability at scale but not its editing or localisation [6, Section 4.3], to find out whether local signals can be added to VPD without losing faithfulness.

Resources. One 80 GB GPU for days to weeks per run; the 8B recipes exist but are untuned.

Priority rationale. Important and well evidenced, but compute-heavy, stated by the authors as their own work [3, Section 7.5], and without a faithfulness protocol (Priority 1) the result would be another qualitative report. For a small team the ASPD re-evaluation is the most informative slice.

### Priority 8. Attribution graphs over subcomponents are not computational graphs, and the nonlinear interactions between subcomponents at neurons are unexplored

Statement of the problem. The VPD circuit analyses are attribution graphs: they record how strongly one subcomponent influenced another, using gradients, but one cannot compute the model's output from the graph alone, and gradient attributions misjudge effects through saturated softmaxes. The authors write that "we have not yet explained the network's computational graph; the explanations of the model's behavior we provide here are incomplete" [3, Section 7.2]. The handbook calls the nonlinear interactions at neurons "the open frontier between current practice and full reverse engineering" and states that subgraphs pruned with importances as masks alone are much smaller, reconstruct the behaviour, and are mechanistically unfaithful [16].

Evidence. A theoretical argument and a preliminary metric in VPD Appendix B.11 suggest interactions are simpler than the worst case, which the authors call "far from definitive" [3, Section 7.2].

What a project could look like. Take one of the two published circuit stories (delimiter closing or pronoun prediction) in the released decomposition and build a replacement computation that uses only the identified subcomponents and their interactions at each MLP neuron, then measure its fidelity under the Priority 1 protocol. Characterise the interaction structure across all alive subcomponents (what fraction of neuron activations are explained by one, two or many subcomponents).

Priority rationale. Clearly stated as open and feasible on the released artefact. Ranked eighth because it presupposes a faithful decomposition and because the authors state it as their own next step.

### Priority 9. Identifiability: it is not known whether the decomposition is unique, and degeneracy may permit many valid ones

Statement of the problem. The handbook forbids claiming that "the decomposition is the unique ground truth" from seed consistency, because faithfulness is the standard and uniqueness is not established, and degeneracy may permit many valid decompositions [16]. ASPD's motivation is that a weight matrix admits many decompositions and weights alone do not pick one [6]. SPD reported seed sensitivity in residual MLP models [2]. SWD lists non-uniqueness among the limitations efficiency does not remove [8]. The functional degeneracy paper measures how many behavioural-Hessian directions are needed to recover performance and finds redundancy distributed across directions [21].

What a project could look like. Measure agreement between decompositions across seeds and hyperparameters at matched L0 on the 67M model (VPD has a geometric consistency seed analysis to build on [3]), relate disagreement to local degeneracy of the target model, and test whether the disagreeing subcomponents are the ones that fail faithfulness in Priority 1.

Priority rationale. Conceptually important and inexpensive to measure on the released artefact, but no source reports a measured failure, so evidence is weaker than for the items above.

### Priority 10. Hyperparameter sensitivity and training-recipe fragility remain, and the diagnostics are heuristics

Statement of the problem. APD recovered ground truth only in a narrow hyperparameter range [1, 2]. SPD "still exhibits non-trivial sensitivity" [18]. The clustering paper says SPD's quality is sensitive to hyperparameters and asks for adaptive methods [10, secondary summary]. The handbook lists six failure modes (causal-importance collapse, too-dense decompositions, polysemantic subcomponents, under-training read as no structure, privileged input basis mistaken for structure, dead-subcomponent counts mistaken for mechanism counts) and advises sweeping until a good decomposition is found [16]. Open issues ask whether the p-annealing schedule is just a larger minimality coefficient [17, issue 144] and about an outlier highly active component [17, issue 242].

What a project could look like. Turn the handbook's failure modes into automatic tests on the benchmark of Priority 2, and measure which recipe elements (p-annealing, frequency coefficient, adversary warmup, subcomponent budget) matter on models with known answers.

Priority rationale. Real and stated by several sources, but it is engineering work of the kind the handbook describes [16], and much of it is subsumed by Priority 2.

### Priority 11. Applications named as future work: editing beyond proofs of concept, training-diff interpretation, other modalities, automated interpretation

These are listed by the sources as open but are downstream of the items above.

- Editing. VPD's hand edit of a single subcomponent is a proof of concept; the authors say edits that respect the geometry of other components and hybrids with LoRA are unexplored, and the handbook notes that a well-fed LoRA can beat hand edits on off-target damage [3, 16]. tPD says editing world knowledge will need more engineering than memorised sequences [5]. The first audit found a code edit with collateral damage on LaTeX and StackExchange [13]. The curvature-based decomposition of [9] is an existing weight-space editing baseline that no parameter decomposition paper has compared against.
- Training and fine-tuning diffs. Projecting gradient updates or fine-tuning diffs onto the subcomponent basis is "doctrine-only for now: no shipping recipe" [16]; VPD lists it as future work [3].
- Other domains. Vision, multimodal and biological foundation models are named [3].
- Automated interpretation at scale. VPD's circuit stories were manual; the authors aim to automate [3].
- Intrinsically decomposable architectures. Named as a second path by APD, SPD and the Goodfire post [1, 2, 18]; the weight-sparse transformer result that 12 to 31 percent of weights admit a single short description [22] is the nearest existing evidence.
- Stability under data subsets and distribution shift. An open issue since July 2025, being worked on as of April 2026 [17, issue 4]; tPD shows targeted subcomponents differ from full-data ones [5].

## 5. Summary table

Scores are judgements of this document on a three-point scale (high, medium, low) against the criteria in Section 3. "Authors active" is whether the method's developers have stated current work on the item.

| Rank | Problem | Centrality | Evidence | Tractable on one GPU | Authors active | Clear bar |
|---|---|---|---|---|---|---|
| 1 | Faithfulness under practitioner masks; transferable adversarial defects | high | high | high (released artefacts) | yes, on the adversary | high |
| 2 | Validation suite and benchmark with known answers | high | high | high (laptop) | partly (issues 19, 20) | high |
| 3 | Redundant mechanisms dropped by minimality | high | medium | high | no | high |
| 4 | Clustering into mechanisms across layers and positions | high | high | high | no stated plan | medium |
| 5 | Causal importance accuracy, density, continuous cut-offs | high | medium | medium | yes | medium |
| 6 | Simplicity measure and layer privileging | high | medium (theory) | high | stated as a gap, no plan | low |
| 7 | Scaling above 67M | high | medium (contested) | low | yes | medium |
| 8 | Computational graphs and nonlinear interactions | medium | medium | high | yes | medium |
| 9 | Identifiability and degeneracy | medium | low | high | no | medium |
| 10 | Hyperparameter sensitivity and diagnostics | medium | medium | high | continuous | medium |
| 11 | Applications (editing, diffs, modalities, automation) | low to medium | low | varies | partly | varies |

## 6. Problems considered and set aside

- Computational cost of APD. Resolved in practice by SPD's rank-one subcomponents [2]; cost remains part of Priority 7 but is no longer a separate problem.
- Gradient attributions in APD. Replaced by learned causal importance in SPD [2]; the residual issue is Priority 5.
- Shrinkage of singular values. SPD reports it no longer occurs because the importance penalty does not act on norms [2].
- Feature splitting. VPD reports, with a geometric matching analysis against transcoders of different sizes, that subcomponents do not split as dictionaries grow [3, Section 3.5]; the earlier SPD figure that looked like splitting was traced to a sign bug in the causal importance function (linkpost to [3], footnote).
- The claim that SPD cannot have more than max(n, m) live subcomponents in an n by m matrix. Raised in the SPD comment thread and disputed by the authors [20]; SPD and VPD set the subcomponent budget above the matrix dimension by design [2, 6], so this is not treated as open.
- Local attribution breaking down in non-convex regions. Specific to L3D's gradient-based formulation [7]; the ablation-based methods do not depend on it.

## 7. Sources

[1] Dan Braun, Lucius Bushnaq, Stefan Heimersheim, Jake Mendel, Lee Sharkey. Interpretability in Parameter Space: Minimizing Mechanistic Description Length with Attribution-based Parameter Decomposition. arXiv:2501.14926, first version 24 January 2025, v4 current. https://arxiv.org/abs/2501.14926

[2] Lucius Bushnaq, Dan Braun, Lee Sharkey. Stochastic Parameter Decomposition. arXiv:2506.20790, 25 June 2025, v2 4 September 2025. https://arxiv.org/abs/2506.20790

[3] Lucius Bushnaq, Dan Braun, Oliver Clive-Griffin, Bart Bussmann, Nathan Hu, Michael Ivanitskiy, Linda Linsefors, Lee Sharkey. Interpreting Language Model Parameters. arXiv:2610.20748, 14 October 2026. Goodfire research post 5 May 2026, https://www.goodfire.ai/research/interpreting-lm-parameters . Alignment Forum linkpost 5 May 2026, https://www.alignmentforum.org/posts/eAQZaiC3PcBhS4HjM/linkpost-interpreting-language-model-parameters

[4] Casper L. Christensen, Logan Riggs. Decomposition of Small Transformer Models. arXiv:2511.08854, 12 November 2025. Mechanistic Interpretability Workshop at NeurIPS 2025. https://arxiv.org/abs/2511.08854

[5] Antoine Vigouroux, Lee Sharkey. Targeted Recovery of Weight-Space Mechanisms From Neural Networks. arXiv:2607.13047, 19 June 2026. https://arxiv.org/abs/2607.13047

[6] Tue M. Cao, Lisiane Pruinelli, My T. Thai. Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space. arXiv:2609.37731, v2 29 September 2026. https://arxiv.org/abs/2609.37731

[7] Brianna Chrisman, Lucius Bushnaq, Lee Sharkey. Identifying Sparsely Active Circuits Through Local Loss Landscape Decomposition. arXiv:2504.00194, 31 March 2025. https://arxiv.org/abs/2504.00194

[8] Chuanhao Yan, Xuhan Huang, Yawen Duan, Zhenfei Yin, Hang Zhao, Bryan Dai, Jie Fu. Sparse Weight Decomposition for Efficient Circuit Extraction. arXiv:2608.03913, 4 August 2026. https://arxiv.org/abs/2608.03913

[9] Jack Merullo, Srihita Vatsavaya, Lucius Bushnaq, Owen Lewis. From Memorization to Reasoning in the Spectrum of Loss Curvature. arXiv:2510.24256, 28 October 2025, v2. https://arxiv.org/abs/2510.24256

[10] Saman Seshadri, Jack Digilov, Sean Esla, Nathan Zixia Hu, Michael Ivanitskiy, Pablo Bernabeu-Perez. Cross-Layer Clustering for Stochastic Parameter Decomposition. LIT Workshop at ICLR 2026, OpenReview, published 2 March 2026. https://openreview.net/forum?id=YiCTDVJJcS . Limitations quoted from the OpenReview abstract and from the Lacuna summary at https://lacuna.tiptreesystems.com/work/cross-layer-clustering-for-stochastic-parameter because the PDF is behind a browser check.

[11] Jai Bhagat, Sara Molas-Medina, Giorgi Giglemiani, Stefan Heimersheim. Compressed Computation is (probably) not Computation in Superposition. arXiv:2606.14673, 12 June 2026. https://arxiv.org/abs/2606.14673

[12] Francisco Ferreira da Silva, Stefan Heimersheim. Compressed Computation under L4 Loss is likely Computation in Superposition. arXiv:2607.04800, 6 July 2026. https://arxiv.org/abs/2607.04800

[13] Tom Angsten. Do VPD's Explanations Aggregate? An Audit of the Released Decomposition. LessWrong, 30 September 2026. https://www.lesswrong.com/posts/KeBccWBGXnNXzZFBp . Code: https://github.com/angsten/vpd-audit . Comments by Lee Sharkey (17 October 2026), Lucius Bushnaq (18 and 19 October 2026) and Tom Angsten (20 October 2026) on the same page.

[14] Tom Angsten. VPD's Evaluation Adversary Finds Systematic Defects in the Released Decomposition. LessWrong, 20 October 2026. https://www.lesswrong.com/posts/tGdKJPmyaiHnqkLem/vpd-s-evaluation-adversary-finds-systematic-defects-in-the . Code: https://github.com/angsten/vpd-audit-2

[15] Angsten's audit of VPD, claim by claim, on the team's new decomposition. Six-page response for Lee Sharkey and the param-decomp team, dated 17 October 2026, posted publicly and linked from Sharkey's comment on [13]. https://drive.google.com/file/d/1px6owOIAbXEPyCNT4dmnuFNjhUYC6Ta1/view . Text extracted with pdftotext on 23 October 2026.

[16] goodfire-ai/param-decomp, docs/handbook.md, main branch, read 23 October 2026. https://github.com/goodfire-ai/param-decomp/blob/main/docs/handbook.md

[17] goodfire-ai/param-decomp open issues, read 23 October 2026 with the GitHub CLI: issues 4 (stability under data subsets), 8 (layer privileging in the importance loss), 18, 19 (Tracr models), 20 (multi-layer computation in superposition toy), 144 (p-annealing), 242 (outlier highly active component), 243 (matrix splitting options), 266 (norm versus frequency), 918 (adversary parity tracker). https://github.com/goodfire-ai/param-decomp/issues

[18] Lucius Bushnaq et al. Towards Scalable Parameter Decomposition. Goodfire, 28 June 2025. https://www.goodfire.com/research/stochastic-param-decomp

[19] Lee Sharkey. MATS stream description, Autumn 2026. https://www.matsprogram.org/stream/sharkey

[20] Comment thread on the LessWrong post "[Paper] Stochastic Parameter Decomposition", 29 to 30 June 2025, comments by J Bostock and Lucius Bushnaq. https://www.lesswrong.com/posts/yjrpmCmqurDmbMztW/paper-stochastic-parameter-decomposition

[21] Maria Matveev, Pascal Esser, Ayush Bharadwaj, Lucius Bushnaq, Gitta Kutyniok. Functional Degeneracy in Neural Networks: Measurement and Pruning. arXiv:2608.30741, 31 August 2026. https://arxiv.org/abs/2608.30741

[22] Arnau Marin-Llobet, Stefan Heimersheim. Individual Parameters in Weight-Sparse Transformers Appear Interpretable. arXiv:2607.02964, 3 July 2026. https://arxiv.org/abs/2607.02964

Also consulted: Lee Sharkey, AXRP episode 41 (3 June 2025) and The Cognitive Revolution interview (27 August 2025), for the authors' own statements of priorities before SPD and VPD; Lee Sharkey and others, Open Problems in Mechanistic Interpretability, arXiv:2501.16496, which predates APD and does not discuss parameter decomposition by name.
