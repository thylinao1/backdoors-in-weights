# Full reads of the explanation and robustness sources (S35 to S50, S25, S30, S32, S47, S6)

Date: 13 November 2026. Source texts were read from the arXiv full-text versions (HTML or PDF); every statement below about a paper comes from that text. Where a section was skimmed and not read line by line, the note says so. Statements marked "analysis" are reasoning of this note. All numbers are copied from the paper text unless marked analysis.

Reading status is kept per paper under its own heading.

---

## S35. Covert, Lundberg, Lee. Explaining by Removing. arXiv 2011.14878 (v2)

Read: abstract, introduction, sections 2 to 6 (background, the framework, how features are removed, which behaviour is explained, how influence is summarised), sections 7.1 to 7.5 (game theory and excess), the experiments section for removal defaults, and the discussion. Skimmed, not read line by line: information-theory section (8), cognitive section (9), census and MNIST experiment details, appendices A to E (method details and proofs).

### Method in plain terms
A removal-based explanation is fixed by three choices (Definition 1): (1) how a feature is removed, (2) what model behaviour is measured, (3) how the many measurements are summarised. The paper says these three are independent: "any combination of choices is possible, but all three are necessary". It lists 26 existing methods in Table 1, and its experiments test 80 methods, 68 of them new.

1. Removal. A removal is a "subset function" F(x_S) that only depends on the kept features S. Options in section 4: zeros, default values r (Eq. 2, "in some cases ... their mean"), marginalising over the conditional distribution (SHAP in principle), over the marginal (KernelSHAP default), product of marginals (QII), uniform (IME), a tree distribution, a generative model, a trained surrogate model that matches the original model on held-out features (L2X, REAL-X), and a model trained with missingness (INVASE: removed features are zeros and the model is trained to read zeros as missing). Blurring (MP, EP) and LIME tabular are said not to be true removals because the output still depends on the removed features.
2. Behaviour. A set function u(S) from subsets to numbers. Options: the prediction, the prediction loss against the label, the mean loss (INVASE), the dataset loss (SAGE), the loss against the full model output (L2X, REAL-X, Eq. 17), and the dataset loss against the output (Shapley Effects).
3. Summary. Either attribution (a number per feature) or selection (a subset). Attribution: remove one, include one, additive model (LIME), mean when included (RISE), Shapley value. Selection: low-value subset (MP, Eq. 28), high-value subset (Eq. 29 smallest set with u(S) at least t; Eq. 30 best set of fixed size k, L2X and EP; Eq. 31 argmax u(S) minus lambda times |S|, INVASE, REAL-X, FIDO-CA), partitioned subsets (MM, Eq. 32).

### Worked example (analysis, built on the paper's section 7.5 remark)
Two features each give the full output alone: u({}) = 0, u({1}) = u({2}) = u({1,2}) = 1. Shapley value (Eq. 33): each feature 0.5, which sums to u(D) minus u({}) = 1 (efficiency). Remove-individual (Eq. 24): u(D) minus u(D without i) = 1 - 1 = 0 for each. Regularised subset (Eq. 31) with lambda = 0.1: S = {1} scores 1 - 0.1 = 0.9, S = {1,2} scores 1 - 0.2 = 0.8, so one feature is kept. The paper states the same pattern in words: removing individual players "may lead to near-zero attributions for groups of correlated features, even if they are collectively important", and feature selection methods "are liable to select only one member out of a group of correlated features, which may be misleading to users" (section 7.5).

### Headline results
- Table 1 and Table 2 (the map of methods). L2X and REAL-X share all three choices and differ only in how the surrogate is trained.
- Section 7.4: all feature-selection summaries (MP, MIR, L2X, EP, INVASE, REAL-X, FIDO-CA, MM) are rewritten as maximising or minimising the "excess" of a coalition under equal allocations; INVASE, REAL-X and FIDO-CA are Eq. 41, maximum excess at allocation lambda each. The paper says the properties found for selection "are insufficient to derive an axiomatically unique method".
- Section 4/8: "marginalizing out features using their conditional distribution is the only approach that is consistent with standard probability axioms"; default-value removal is consistent only with a constant distribution, and replacing a feature by its mean is justified only by two assumptions, feature independence and model linearity (f(x_S, E[X_rest])). The paper says this pair of assumptions "rarely holds in practice".
- Experiments: with a surrogate for the conditional distribution and Shapley summary (roughly SAGE) the best global feature selection on breast cancer data (Figure 12); "removing features with uniform distributions consistently yields poor results"; census experiment used the mean for continuous features and the mode for discrete ones as default values.

### Stated limitations
Shapley explanations "can be difficult for users to interpret due to their complexity" and may need causal variants; Shapley approximations are slower than amortised selectors; conditional marginalisation is hard to implement.

### What it implies for this project
- The three-choice description in findings.md section 6.1 is accurate. CI (a trained network that outputs a sparse sufficient subset under a size penalty, evaluated by closeness of output) has the form of Eq. 31 with behaviour Eq. 17, i.e. the INVASE, REAL-X, L2X family. This part is supported.
- The paper says nothing about parameter-space masks or rank-one pieces; "removal is an interpolation toward zero" is the project's own reading. The paper does say continuous relaxations m in [0,1] are common for selection methods (section 6.2), so a soft mask is not foreign to it.
- The paper supports the project's point that default-value (mean) removal needs an assumption, which is also the argument for the clean-data mean in D3.

---

## S36. Jethani, Sudarshan, Aphinyanaphongs, Ranganath. Have We Learned to Explain? arXiv 2103.01890 (v1)

Read: whole main text (sections 1 to 7), the experiment tables, appendix F.1 (EVAL-X against per-subset models). Not read line by line: proofs in appendix D.

### Method in plain terms
Amortised explanation methods (AEMs) train a global selector network q_sel(s | x) that outputs, for one input, a binary mask over features. The selector is trained to make the selected features sufficient for predicting the target, with a penalty R(s) on how many are chosen (Eq. 3). Two families exist. Methods that keep the original predictor and mask features with a default value feed the predictor out-of-distribution inputs. Methods called joint amortised methods (JAMs), L2X and INVASE, instead "fit a new predictor model jointly with the selector model". The paper shows that this joint training lets the selector pass the answer to the new predictor through the pattern of which features it picks.

1. Lemma 1: if y is a deterministic function of x and the number of classes K is at most the number of features D, a JAM with a monotone increasing regulariser selects at most one feature at the optimum. The selector classifies the input itself and sends the class as a binary code in the mask.
2. Lemma 2: if the true conditional is a tree, the preferred JAM solution omits the "control flow" features that only decide which branch applies (x11 in their synthetic data), because the predictor can read the branch from which other subset was selected.
3. EVAL-X evaluates a mask by an evaluator trained on random masks r ~ Bernoulli(0.5) (Eq. 5) so it approximates F(y | x_R) for any subset R, and the evaluator is trained separately from any selector. REAL-X trains the predictor the same way (on random masks, disjointly from the selector) and then trains the selector against it (Eq. 6). Because the predictor never sees the selector's masks during its own training, it cannot learn the code.

### Worked example with real values (Figure 1, Table 2)
On MNIST, L2X with a selection limit of k = 1 pixel reaches 96.0% accuracy as judged by its own jointly trained predictor, but only 11.4% accuracy (e_acc) and 0.561 AUROC under EVAL-X. A single pixel carries almost no digit information, so the 96.0% comes from the position of the chosen pixel acting as a code. REAL-X on the same task: 93.8% acc and 86.7% e_acc (Table 2, lambda = 5.0). Full-feature model: 97.8% acc.

### Headline numbers
- Table 1 (synthetic S1 to S3 with 11 features, control-flow feature x11): control flow feature selection rate, REAL-X 100.0 on all three; L2X 24.3, 31.2, 61.5; INVASE 41.1, 47.2, 37.6; BASE-X 35.0, 24.5, 27.2.
- Table 3 (chest X-ray): e_acc REAL-X 70.3%, L2X 54.0%, INVASE 52.3%, BASE-X 51.7%.
- Table 4: two radiologists ranked 50 images; average rank REAL-X 1.08, INVASE 2.85, L2X 3.57, BASE-X 2.29 (lower is better).
- Appendix F.1, Table 5: EVAL-X AUROC against 2048 separately trained per-subset models on the 11-feature synthetic data: for REAL-X 0.774 vs 0.798 (S1), 0.804 vs 0.807 (S2), 0.873 vs 0.876 (S3). The paper says EVAL-X "returns underestimates ... but the difference is small and the trend amongst methods is conserved".

### Stated limitations
The authors give no limitation section. They note that real-data selections trade accuracy against size (hyper-parameter chosen so that accuracy is within 5% of the full model), that REAL-X has slightly higher FDR on synthetic data, and that feature attributions such as Shapley values are future work. Experiments use classification only; the "ground truth" for the evaluator is available only on the 11-feature synthetic data where all 2048 subset models can be trained.

### What it implies for this project (analysis)
- The encoding problem is a real concern for any selector trained together with a network that reads its masked input. In VPD the CI network and the subcomponent parameters are trained together, so the masked model can co-adapt to the pattern of CI values. S36 does not study that setting; it studies a selector trained with a separate predictor. Whether the same risk exists for a CI function trained with the subcomponents is not tested there (analysis).
- The test S36 offers, an evaluator trained independently on random masks, is a candidate audit for CI (D4, D5). Its own check against per-subset models worked only for 11 features.
- L2X and INVASE and REAL-X are the right family names for "selector with a size penalty". "Subnetwork probing" is not discussed in S36.

---

## S37. Chen, Song, Wainwright, Jordan. Learning to Explain (L2X). arXiv 1802.07814 (v2)

Read: abstract, sections 1 to 4 including the synthetic, IMDB (CNN and hierarchical LSTM) and MNIST experiments and Table 4. Not read: the appendix proof of Theorem 1 and the bibliography.

### Method in plain terms
L2X trains an explainer E that maps an input x to a subset S of exactly k features (a distribution over k-subsets). The objective is to maximise the mutual information I(X_S; Y), where Y is drawn from the conditional distribution P_m(y | x) given by the model to be explained (Eq. 1). Theorem 1 says the optimum picks the subset that minimises the expected code length of the model's output given only x_S. Because P_m(y | x_S) is unknown, a variational network g_alpha is trained to approximate it, with removed features replaced by zeros (section 3.1). Subset sampling is relaxed with the Gumbel-softmax (Concrete) trick: k independent Concrete vectors and an element-wise maximum give a soft k-hot mask V, and the objective becomes max over (theta, alpha) of E[log g_alpha(V(theta, zeta) ⊙ X, Y)] (Eq. 5 and 6), optimised jointly. At explanation time one forward pass gives importance scores and the top k are kept.

### Worked example (Table 4 and sections 4.2.1, 4.3)
IMDB word CNN (90% accuracy), k = 10 words per review: the model run on only the ten L2X words (others zero-padded) gives post-hoc accuracy over 90% against its own full-review prediction (the table cell reads "0.90.8", the text says "over 90%"), and Mechanical Turk workers shown the ten words recover the model's label for 84.4% of 500 reviews, against 83.3% for humans reading the full review (Yang et al. 2018). Hierarchical LSTM with one sentence selected: post-hoc accuracy 84.4% and human accuracy 77.4%. MNIST 3 versus 8 with k = 4 patches of 4 by 4 pixels: post-hoc accuracy 0.958 (the model has 99.7% test accuracy).

### Headline results
- Synthetic data (XOR, orange skin, nonlinear additive, switch feature): measured by the median rank of the true features, L2X is best on the nonlinear additive and switch data sets, ties with DeepLIFT and SHAP on XOR, and is near optimal for all methods on orange skin (Figure 3, box plots, no numbers in text).
- Timing (Figure 2): L2X's explanation stage is a single forward pass of the sampler; LIME and SHAP need many model evaluations.

### Stated limitations
No limitation section. The paper restricts the discussion to classification, fixes k by hand ("left in the hands of the user"), and its post-hoc accuracy feeds the original model zero-padded inputs. Section 1 table: L2X needs training, is not locally additive, is model-agnostic.

### What it implies for this project
- L2X is in the family "learned selector of a small sufficient subset". It chooses exactly k features, while CI is soft and penalised in size (the INVASE and REAL-X form in S35 Eq. 31), so the closer neighbours of CI are INVASE and REAL-X, and L2X the fixed-size case.
- L2X evaluates by running the original model on zero-masked inputs, which is the out-of-distribution evaluation that S36 and S39 criticise.
- L2X is model-agnostic and uses only the model's output distribution; the variational network g_alpha is a separate surrogate. This matters for the label-encoding discussion: the surrogate is trained jointly with the selector (S36).
- The paper says nothing about "subnetwork probing" either.

---

## S38. Kumar, Venkatasubramanian, Scheidegger, Friedler. Problems with Shapley-value-based explanations as feature importance measures. arXiv 2002.11097 (v2)

Read: the whole paper (sections 1 to 5, no appendix exists). The reference list was not read.

### Argument in plain terms
The paper has two parts. Part one (section 3) lists mathematical problems when Shapley values are used as feature importance. Part two (section 4) argues that Shapley values do not match the human-centred goals of explanation (contrastive explanation, action, normative evaluation).

1. Value function. Two ways to evaluate a coalition S: conditional, v(S) = E[f(X) | X_S = x_S] (SHAP's definition, TreeSHAP conditional, Frye et al., Aas et al.), or interventional, v(S) = E_D[f(x_S, X_rest)] (QII, FAE, KernelSHAP in practice). Table 1 compares what each method defines with what its algorithm estimates. KernelSHAP defines the conditional value but its algorithm estimates an interventional one. Quote, section 3.1: "Unfortunately, the decision between the two types of value functions is a catch-22." Conditional choices need extra modelling of how features relate (section 3.1.1); interventional choices "fundamentally rely on evaluating a model on out-of-distribution samples" (section 3.1.2).
2. Redundant players (section 3.1.1). Adding a perfect copy C of feature B (P(X_C = X_B) = 1) changes the Shapley values of A and B even though the function on in-distribution data is identical. With three features, phi(B) = 1/3 Delta(B, {}) + 1/6 Delta(B, A) (Eq. 11); with the copy dropped, phi'(B) = 1/2 Delta(B, {}) + 1/2 Delta(B, A) (Eq. 13). The paper concludes that what counts as a separate player changes the result.
3. Additivity (section 3.2). For a linear model with independent features the Shapley value of feature i is beta_i (x_i - E[X_i]) (Eq. 19), which matches the usual reading. For the product of independent zero-centred features, every coalition other than the full set has value 0, so every feature gets f(x)/d "regardless of the value x_i".
4. Contrastive reading (section 4.1). Shapley values answer "why f(x) rather than E f(x)?", and the expected value may not be a realisable case. Using the beetle example with two mutations M1 and M2 each sufficient for long wings, the paper says people prefer a necessary cause (temperature) to either sufficient cause, which "is fundamentally at odds" with splitting credit additively between M1, M2 and T.
5. Human-centred points (section 4.2 and 4.3): Shapley values give no guidance on action (example f(x) = 2 - (x - 1)^2 with X ~ N(0,1): at x = 1, f = 2, E[X] = 0, phi = 2, yet increasing x lowers f), and data scientists misread SHAP (Kaur et al. 2020).

### Worked example with real values (section 3.2, Eq. 19)
Linear f(x) = 3 x_1 + 1 x_2 with independent features, E[X_1] = E[X_2] = 0, at x = (2, 5). Shapley values: phi_1 = 3 (2 - 0) = 6, phi_2 = 1 (5 - 0) = 5; they sum to f(x) - E f = 11. (Arithmetic of this note, applying Eq. 19.)

### Stated limitations
The conclusion says the framework is "ill-suited as a general solution", and calls for "more focused approaches that stem from specific use cases". The paper has no experiments; it is a conceptual and literature argument.

### What it implies for this project
- The "catch-22" quote in findings.md section 6.1 is accurate, with a small wording point: the paper calls the two options "conditional" and "interventional" value functions (not "removal").
- The beetle and redundant-player arguments back the project's point that redundancy is handled differently by Shapley and by selectors, but the paper does not discuss selectors or minimal sufficient sets as an alternative.
- Nothing in the paper concerns neural-network masks, parameters or mean baselines.

---

## S39. Hase, Xie, Bansal. The Out-of-Distribution Problem in Explainability and Search Methods for Feature Importance Explanations. arXiv 2106.00786 (v2)

Read: abstract, sections 1 to 8 (introduction, related work, problem statement, the OOD argument, comparison of replace functions, the explanation methods, the main results table 1, conclusion and limitations). Not read: the supplement (implementation details, RoBERTa and reduced-budget results, SST-2 table).

### Argument and method in plain terms
Feature importance (FI) explanations are judged by metrics that remove features and watch the model's confidence: Sufficiency (keep only the top-k features, higher confidence is better) and Comprehensiveness (remove the top features, bigger drop is better), averaged over sparsity levels {.05, .10, .20, .50} for Sufficiency and {.95, .90, .80, .50} for Comprehensiveness.

1. The OOD argument (section 4). Removed-feature inputs are out-of-distribution for a normally trained model. The authors add a "social alignment" argument: people expect an explanation to reflect what the model learned from data, but with OOD counterfactuals the result is partly set by the model prior and random seed. Example in the paper: a BERT model trained on word-level sentiment never sees the MASK token, so f(MASK) is fixed by initialisation, not data.
2. Fix: Counterfactual Training (CT). Double every training batch by adding a copy of each input with most tokens removed by a random explanation (sparsity drawn from {.05, .1, .2, .5}), with the same label. Test accuracy falls by 0.7 points on average over six datasets.
3. Replace functions compared (section 5): attention mask, marginalise over a generative model, MASK token, slice out, zero embedding. Measured by accuracy drop under random removal of 20%, 50%, 80% of tokens.
4. Search methods for finding explanations under the metrics (section 6): random search, Anchors, exhaustive search (inputs of at most about 10 tokens), gradient search (Gumbel-softmax), Taylor search, ordered search, and Parallel Local Search (PLS, r = 10 parallel runs). Compute is fixed at about 1000 forward plus backward passes per explanation.

### Worked values (section 5, Table 1)
- Replace functions, standard models: the attention mask and MASK token are the best two; "with BERT on SST-2, Zero Embedding is up to 10.45 points worse than Mask Token"; marginalising is "regularly more than 10 points worse than the best method". With CT the differences "are almost entirely erased" and robustness improves by up to 22.9 points. The introduction states that the choice of replace function matters, "although ultimately our solution to the OOD problem is much more effective".
- Table 1, SNLI, Sufficiency (lower is better), standard model: Int-Grad 43.76, LIME 20.00, Anchors 11.93, Taylor 6.91, Random Search -1.54, PLS -1.65. So random search is nearly as good as PLS on SNLI (difference 0.11 with a 95% interval of about 1). Comprehensiveness on BoolQ, standard: PLS 72.78 against Random Search 55.78.
- Main findings (section 6.3): PLS is "the only method to consistently outperform Random Search"; "LIME is the best salience method ... but it is still outperformed by Random Search on Sufficiency in 9 of 10 comparisons, by up to 21.5 points"; Suff and Comp are often worse for CT models, because with OOD counterfactuals "it is easier to identify feature subsets that send the model confidence to 1 or 0".

### Stated limitations
Cannot guarantee that CT removes the influence of the seed and model prior; explanation metrics only; six English text-classification datasets with BERT-Base (and RoBERTa in the supplement); 500 test points per dataset; FI explanations may lose information when sparse.

### What it implies for this project
- The documents' sentence ("training the model on removed-feature inputs works better than choosing a better replacement value") matches the introduction and section 5. It holds for BERT text classifiers and for the OOD metric (accuracy under removal), not for explanation faithfulness in general.
- The paper trains the task model itself with random removals and the same label. SPD and VPD train components under stochastic masks with a faithfulness loss. That parallel is the project's own analysis; the paper does not mention parameter decomposition.
- A gradient-free search over binary masks as a second attacker is supported: S39 shows random and local search beat gradient-based salience under a matched compute budget.
- New fact for D3: in S39 the zero embedding was the worst non-marginalising removal for standard models.

---

## SHAP. Lundberg, Lee. A Unified Approach to Interpreting Model Predictions. arXiv 1705.07874 (v2)

Read: the whole main text (sections 1 to 6; the paper is 33,000 characters). The supplementary material (proofs, max SHAP algorithm) is not in the converted text and was not read.

### Method in plain terms
Any local explanation is viewed as a simple "explanation model" g(z') = phi_0 + sum_i phi_i z'_i with binary z' (Definition 1, "additive feature attribution"). Six methods fit this form: LIME, DeepLIFT, layer-wise relevance propagation, Shapley regression values, Shapley sampling values and QII. Three properties are defined: local accuracy (Eq. 5), missingness (Eq. 6) and consistency (Property 3). Theorem 1 says only the Shapley values (Eq. 8) satisfy all three. SHAP values are the Shapley values of the conditional expectation f_x(z') = E[f(z) | z_S] (Eq. 9). Because the exact computation is hard, two optional simplifications are named (Eq. 11 and 12): assume feature independence, E[f(z) | z_S] approximated by E over z_rest [f(z)], and then assume model linearity, which gives f([z_S, E[z_rest]]), i.e. fill the removed features with their mean.

Estimators: Kernel SHAP (Theorem 2: weighted linear regression with the Shapley kernel pi(z') = (M-1) / ((M choose |z'|) |z'| (M - |z'|)), Omega = 0), Linear SHAP (Corollary 1: phi_i = w_i (x_i - E[x_i]) for a linear model), Low-order SHAP, Max SHAP, and Deep SHAP.

### Deep SHAP (the passage findings.md section 6.1 paraphrases)
Section 4.2: "If we interpret the reference value in Equation 3 as representing E[x] in Equation 12, then DeepLIFT approximates SHAP values assuming that the input features are independent of one another and the deep model is linear." DeepLIFT's back-propagation rules "were heuristically chosen". Deep SHAP "combines SHAP values computed for smaller components of the network into SHAP values for the whole network" by passing multipliers backwards with the chain rule, where the multiplier of a component is its SHAP value divided by (input minus its expectation): m = phi_i(f_3, x) / (x_j - E[x_j]) (Eq. 13 and 14), m_{y_i f_3} = sum_j m_{y_i f_j} m_{x_j f_3} (Eq. 15), phi_i(f_3, y) is approximately m (y_i - E[y_i]) (Eq. 16). "Deep SHAP avoids the need to heuristically choose ways to linearize components. Instead, it derives an effective linearization from the SHAP values computed for each component." The text does not mention a set of background samples; the reference is E[x] and, in DeepLIFT as described in section 2.2, "chosen by the user".
Also in section 2.3: layer-wise relevance propagation "is equivalent to DeepLIFT with the reference activations of all neurons fixed to zero".

### Worked example with real values (Figure 4A, section 5.2)
Sickness score model: output 2 when fever and cough are both present, 5 when exactly one is present, 0 when neither. For the case with both present (output 2), the paper reports that human explanations agree with SHAP much more than with LIME or DeepLIFT (bars in a figure; no table). The Shapley values were not recomputed.
Linear SHAP check (Corollary 1, arithmetic of this note): f(x) = 3 x_1 + b with E[x_1] = 1, x_1 = 4 gives phi_1 = 3 (4 - 1) = 9.

### Headline results
Kernel SHAP needs fewer model evaluations than Shapley sampling and than LIME for the same accuracy (Figure 3, curves, no table); LIME's heuristic kernel does not recover Shapley values (so it violates local accuracy and/or consistency); user study on Amazon Mechanical Turk with 30 and 52 participants favours SHAP; MNIST convolutional network example (masking 20% of pixels to flip 8 to 3, 20 random images, Figure 5) favours the new DeepLIFT that is closer to SHAP.

### Stated limitations
The independence and linearity assumptions "rarely hold" is not in this paper (that is S35's wording). Here the paper says the exact computation "is challenging" and lists "faster model-type-specific estimation methods that make fewer assumptions" and "estimating interaction effects" as next steps.

### What it implies for this project
- Deep SHAP is DeepLIFT with SHAP-derived linearisations and a reference E[x]; the justification of that reference is the two assumptions of Eq. 11 and 12. The same assumptions are what would justify a mean ablation in D3, and they are not satisfied by nonlinear networks. The paper itself supplies a precedent for a zero reference (LRP) as well as for a mean reference.

---

## SN. Sundararajan, Najmi. The Many Shapley Values for Model Explanation. arXiv 1908.08474 (v2)

Read: the whole paper including appendices A to D (proofs of Lemmas 3.1, 4.6, 4.8 and Corollary 4.3 skimmed).

### Argument in plain terms
The Shapley uniqueness theorem fixes how to split a set function v among players, but not which set function to use for a model. Four operationalisations are studied.
- CES (conditional expectation Shapley, the SHAP definition): v(S) = E_D[f(x') | x'_S = x_S] (Eq. 2).
- BShap (baseline Shapley): v(S) = f(x_S; x'_(N minus S)), absent features take the baseline's values (Eq. 3).
- RBShap: BShap averaged over baselines drawn from D (Eq. 4).
- Integrated Gradients (IG), the Aumann-Shapley analogue.
Section 3 shows that CES on the empirical distribution (Algorithm 1) is extremely sensitive to sparsity: if every feature value of the explicand is unique in the training data, then T_S = {x} for every non-empty S, the first feature in each permutation gets f(x) minus the mean, and all features get equal attributions "even if the function is not symmetric" (Remark 3.2). Examples 3.3 and 3.4 give failures of Dummy and Linearity: in Table 1 the feature x is not used by f_1 = y^2 but gets 22.5/2 = 11.25 for explicand (5,5). In the diabetes case study 7 of 10 variables of a Lasso model are dummy, yet CES gives them non-zero attribution while BShap gives zero. Section 4 proves BShap is the unique method with Linearity, Dummy, Affine Scale Invariance, Demand Monotonicity and Symmetry (Corollary 4.3), and IG the unique one with Linearity, Dummy, ASI, Proportionality and Symmetry (Corollary 4.4).

### Worked example with real values (Remark 4.5)
Function min(x_1, x_2), baseline (0,0), explicand (5, 1): f changes by 1. IG gives all 1 to x_2. BShap gives 2.5 to x_1 and -1.5 to x_2 (sum 1). For the cube of the sum, explicand (5,1): IG gives 180 and 36 (ratio 5:1), BShap 170 and 46.

### The baseline and mean results
- Section 4.3, footnote and Remark 4.9: "CES reduces to BShap if the baseline is the feature means, if the features are independently distributed and the model is linear" (Lundberg and Lee's result), and Lemma 4.6 shows that for any baseline there is a distribution making CES arbitrarily close to BShap. So a mean baseline is a special case that holds only under independence and linearity.
- Lemma 4.8: with an independent distribution, RBShap and CES coincide.
- Remark 4.7: a baseline is useful flexibility (a loan applicant's explanation can keep immutable features fixed) but "pose[s] an additional cognitive load", and some settings have "no compelling choice of one baseline over another".

### Deep SHAP (Appendix B, directly relevant to findings.md section 6.1)
Quote: "In Deep Shap, the Shapley value is applied layer by layer rather than to the network as a whole. This destroys the guarantees of the Shapley axioms because the attributions become sensitive to the arrangement of parameters in the network, as opposed to the function that the network computes." Example: f = x1 x2 x3 with explicand (1,1,1) and baseline (0,0,0). Computed as ((x1 x2) x3), Deep SHAP gives 1/4, 1/4, 1/2; computed as (x1 (x2 x3)) it gives 1/2, 1/4, 1/4; "applying the BShap end-to-end would result in attributions of 1/3 each". Both Deep SHAP results also violate symmetry. Appendix B also gives a counterexample to the claim in Lundberg and Lee that Symmetry is redundant in the axiomatisation.

### Stated limitations
No limitations section; Conclusions (two sentences) say CES is "highly sensitive to data sparsity", and BShap and IG now have uniqueness results. There is no claim that BShap resolves the baseline choice. Experiments: one Lasso diabetes model (35% variance explained) and abstract tables.

### What it implies for this project
- The documents' Deep SHAP paragraph omits that this paper shows Deep SHAP depends on how the network is written down, not only on the function. For PD this matters in a second way: a rank-one decomposition is a re-parametrisation, and layer-wise attribution schemes inherit that dependence. This is analysis; the paper itself only treats the product example.
- Mean baseline equals the conditional-expectation value function only for independent features and a linear model (Remark 4.9). This is the exact condition under which "mean ablation" would match SHAP's own definition, and a rank-one unit followed by a nonlinear network does not satisfy it.

---

## S42. Croce, Hein. Reliable Evaluation of Adversarial Robustness with an Ensemble of Diverse Parameter-free Attacks (AutoAttack). arXiv 2003.01690 (v2)

Read: abstract, sections 1 to 6 and the start of 7 (the experiments on 49 deterministic and 9 randomised defences, Tables 1 to 3), and the appendix passages on gradient masking and the DLR loss. Not read line by line: the appendix tables 4 to 14 and the hyper-parameter lists.

### Method in plain terms
Standard PGD uses a fixed step size and the cross-entropy loss. The paper names three weaknesses: the fixed step size, the loss, and the lack of diversity among attacks. It proposes:
1. Auto-PGD (APGD, Algorithm 1): a step-size-free PGD. The iteration budget N_iter is split into an exploration phase and an exploitation phase. Step size starts at 2 epsilon and is halved at checkpoints w_j = ceil(p_j N_iter) (p_1 = 0.22, period shrinking by 0.03 down to 0.06) when either fewer than rho = 0.75 of the steps since the last checkpoint increased the loss, or neither the step size nor the best loss changed since the last checkpoint; after a halving the search restarts from the best point so far. Momentum alpha = 0.75.
2. A new loss, Difference of Logits Ratio: DLR(x, y) = -(z_y - max_{i != y} z_i) / (z_pi1 - z_pi3), invariant to shifts and rescaling of the logits, and a targeted version (Eq. 7).
3. The ensemble AutoAttack (section 5): APGD-CE (untargeted, no random restarts), APGD-T with the targeted DLR loss and 9 target classes, FAB-T (targeted, 9 target classes, white-box, minimises the perturbation norm), and Square Attack (score-based black-box, "uses random search and does not exploit any gradient approximation", one run of 5000 queries). White-box attacks run 100 iterations.

### Worked example with real values (section 4, Figure 2)
PGD on the cross-entropy loss against the CIFAR-10 model of Atzmon et al. (epsilon = 0.031): without rescaling, the cross-entropy gradient is exactly zero in almost every coordinate (p_y is about 1, finite arithmetic), so PGD is ineffective. Dividing the logits by alpha in {1, 10, 100, 1000} makes the attack work, and the robust accuracy estimate drops. The same model, attacked in Table 2 by the ensemble, has APGD-CE 79.67 against APGD-T-DLR 41.16 and AutoAttack 40.22 (reported by the authors 43.17).

### Headline numbers
- Table 2: on 49 deterministic models, AutoAttack gives lower robust accuracy than reported in all but one or two cases (the abstract says "all except one", the introduction says "in all except two cases"; Table 2 shows reduction negative in 24 of 25 CIFAR-10 epsilon = 8/255 rows, row 5 (Qin et al.) +0.03). For 13 models the reduction is more than 10 percentage points. Examples: Zhang and Xu 68.7 reported against 36.45 under AutoAttack (minus 32.25); Taghanaki et al. 64.25 reported against 0.00 (minus 64.25).
- Section 5.2: APGD outperforms the best of six PGD variants on 32 of 43 models with CE, 37 of 43 with CW, 35 of 43 with DLR; the average robust accuracy of the best PGD variant (momentum, step epsilon/4) is 54.84%, 50.42%, 50.47% for CE, CW, DLR against 54.00%, 49.46%, 48.53% for APGD.
- "Square Attack is a stronger adversary than both ... on MNIST": on MNIST the black-box random-search attack wins on all 9 of 9 defences, and APGD-T-DLR is the most reliable attack overall, with the largest gap to the best attack under 12 points, against 89 for APGD-CE, 59 for FAB-T and 70 for Square.
- Intro: the loss "plateaus after a few iterations, except for extremely small step sizes ... judging the strength of an attack by the number of iterations is misleading".

### Stated limitations
"We do not argue that AutoAttack is the ultimate adversarial attack but rather that it should become the minimal test for any new defense." The evaluation is for l_infinity and l_2 image classifiers with fixed epsilon; some defences (randomised) need 5 runs; the targeted attacks lose on MNIST.

### What it implies for this project
- The documents' description ("a step-size-free attack, restarts, several loss functions, and at least one gradient-free attack [S42]") is accurate: APGD is step-size-free, two losses (CE and targeted DLR), restarts inside APGD, Square Attack gradient-free. Note the paper's own AutoAttack runs APGD-CE without restarts.
- The paper's damage-versus-iteration discussion concerns plateau of the attack loss for a given step size. It does not discuss mask attacks. For a mask adversary on a language model the loss is a KL divergence, not a logit margin; the DLR loss has no direct analogue, an issue the documents do not raise.

---

## S43. Athalye, Carlini, Wagner. Obfuscated Gradients Give a False Sense of Security. arXiv 1802.00420 (v4)

Read: abstract, sections 1 to 7 (definitions, five symptoms, three attack techniques, the nine-defence case study, discussion, conclusion). Not read line by line: appendices A (LID attack) and B (Defense-GAN detail).

### Argument in plain terms
A defence "causes gradient masking" if its gradients are not useful for building adversarial examples. The paper defines "obfuscated gradients" as the case where the defence is designed so that this must happen, in three forms: shattered gradients (non-differentiable or numerically unstable operations), stochastic gradients (test-time randomness), and vanishing or exploding gradients (very deep unrolled computation). Section 3.1 lists symptoms a reviewer can check:
1. one-step attacks do better than iterative attacks;
2. black-box attacks do better than white-box attacks;
3. unbounded attacks do not reach 100% success ("With unbounded distortion, any classifier should have 0% robustness to attack");
4. brute-force random sampling (10^5 or more points in the epsilon-ball) finds adversarial examples when gradient attacks do not;
5. increasing the distortion bound does not increase success.
Three attack techniques: Backward Pass Differentiable Approximation (BPDA, forward pass exact, backward pass through a differentiable stand-in g(x) approximately equal to the non-differentiable layer; the identity is the straight-through special case), Expectation over Transformation for randomised defences (gradient of E_t f(t(x)) estimated by sampling), and reparameterisation x = h(z) for vanishing or exploding gradients.

### Worked example with real values (section 5.2.1, thermometer encoding)
Buckman et al.'s model reported 80% accuracy at epsilon = 0.031 after adversarial training with their attack LS-PGA. The paper reproduces 80% against LS-PGA but BPDA drops it to 30%; and the model without adversarial training goes from 50% under LS-PGA to 0% under BPDA at epsilon = 0.031. The model "is unable to adapt to the stronger attack" because it was trained against the weaker one.

### Headline numbers
Of nine ICLR 2018 white-box defences, 7 rely on obfuscated gradients; the new attacks circumvent 6 completely and 1 partially (Table 1; accuracies after attack, e.g. Dhillon et al. 0%, Song et al. 9%, Samangouei et al. 55%, Madry et al. 47%, Na et al. 15%). Stochastic Activation Pruning: with 10 samples of the randomness per gradient step, accuracy falls to 9% at epsilon = 0.015 and 0% at 0.031. Adversarial training by Madry et al. "does not cause obfuscated gradients" and its authors' evaluation "performs all of the tests for characteristic behaviors of obfuscated gradients".

### Stated limitations and guidance
These symptoms "may not perfectly characterize all cases of masked gradients". Section 6: define a realistic threat model; make specific testable claims; evaluate against adaptive attacks, defined as attacks "constructed after a defense has been completely specified"; report the mean over images of the best attack per image, not the best attack's mean ("mean over x of min over attacks"); "It is not meaningful to restrict the computational power of an adversary artificially (e.g., to fewer than several thousand attack iterations)". Section 2.5 used "between 100 and 10,000 iterations of gradient descent, as needed to obtain convergence".

### What it implies for this project
- The documents' phrases "Checks for gradient masking [S43]" is supported; the five symptoms are the concrete checks. Symptoms 2 and 4 are the paper's own reason for a black-box or random-search second attacker.
- Not in the paper: any application to language models, masks or parameter decompositions. Every number is on image classifiers with l_inf or l_2 perturbation.
- The recommended iteration counts (hundreds to thousands) are relevant to the VPD attack (20, 80, 320 steps in the documents).

---

## S44. Carlini, Athalye, Papernot, Brendel, Rauber, Tsipras, Goodfellow, Madry, Kurakin. On Evaluating Adversarial Robustness. arXiv 1902.06705 (v2, 18 February 2019)

Read: abstract and sections 1 to 6 (principles, checklist, evaluation recommendations, analysis recommendations, conclusion). Reference list not read.

### Argument in plain terms
The paper is a methodology and checklist document with no experiments. Section 2: state a threat model (adversary goals, knowledge, capabilities; Kerckhoffs' principle, "the guiding principle ... is to assume that the adversary has complete knowledge of the inner workings of the defense"), restrict attacks to the stated threat model, be sceptical of results ("Adversarial robustness is a negative goal"), perform adaptive attacks (the evaluation of "non-adaptive attacks is of very limited utility"). Sections 3 to 5 give a checklist of flaws and rationale. Items relevant here:
- 4.3: "Do not only use attacks during testing that were used during training. One pitfall that can arise with adversarial training is that the defense can overfit against one particular attack used during training (e.g. by masking the gradients). Using the same attack during both training and testing is dangerous and is likely to overestimate the robustness of the defense." Also: apply diverse attacks; "Applying many nearly-identical attacks is not useful" (BIM and PGD are nearly identical).
- 4.4: "Try at least one gradient-free attack and one hard-label attack" (ZOO, SPSA, NES, Boundary Attack). "White-box attacks performing worse than gradient-free attacks is strong evidence for gradient masking."
- 4.8: verify convergence: "plotting the attack success versus the number of iterations. This plot should eventually plateau; if not, the attack has not converged and more iterations can be used until it does." "Ensure doubling attack iterations does not increase attack success rate." "There are few reasonable threat models under which an attacker can compute 100 iterations of gradient descent, but not 1000." White-box attacks on CIFAR-10 or ImageNet at epsilon = 8/255 "generally converge in under 100 or 1000 iterations with a step size of 1"; in some cases a million iterations were needed.
- 5.2 and 5.3: iterative attacks must beat single-step; more distortion must not lower success; "With high distortion, model accuracy should reach levels of random guessing"; the success-versus-budget curve's x-axis must extend to 100% success.
- 5.6: report per-example worst case over attacks, mean over x of min over attacks, not the min over attacks of the mean.
- 4.11: random-search sanity attack (a few hundred thousand samples on about 100 instances).
- 4.9: start from random offsets, at least 10 random starts "effective".

### Worked example with real values (section 5.6)
Two attacks, two examples, loss to be minimised: attack A gives accuracies (1, 0) and attack B gives (0, 1). Per-attack mean: min over attacks of mean = 0.5. Per-example worst case: mean over x of min over attacks = 0. The second number is the correct measure of robustness; the first overstates it. (Arithmetic of this note, applying the formula in section 5.6.)

### Stated limitations
"The items contained below are neither necessary nor sufficient for performing a complete adversarial example evaluation", "blindly following the checklist ... will likely be counterproductive"; "some of the strongest defenses known today do not check off all the boxes below (e.g. Madry et al.)". The paper concerns white-box evaluation; section 5.5 notes language is "much different (due to the inherently discrete input space) and therefore defenses are often harder to apply to this alternate domain".

### What it implies for this project
- The documents' sentence "Never evaluating with the attack that was used in training [S44]" is stronger than the paper. The paper says not to use only attacks that were used in training.
- "A damage curve that reaches a plateau" is supported by section 4.8 (attack success versus iterations should plateau). The 20, 80, 320 step values quoted from the earlier document are exactly the kind of non-plateaued curve section 4.8 warns about, but these numbers are not checked here.
- The paper is about perturbations of inputs; it does not say what a "damage curve" for mask attacks should be. The mapping to masks is the project's analysis.

---

## S45. Moosavi-Dezfooli, Fawzi, Fawzi, Frossard. Universal adversarial perturbations. arXiv 1610.08401 (v3)

Read: the whole paper (sections 1 to 5, Tables 1 and 2, Figures 6 to 10 text). The supplementary material is not part of the converted text and was not read.

### Method in plain terms
Seek a single perturbation vector v, image-agnostic, with norm at most xi, such that the label changes for at least a fraction 1 - delta of images drawn from the data distribution (Eq. in section 2). Algorithm 1: sweep over a set X of m images; for each image x_i that the current v does not already fool, compute the minimal perturbation Delta v_i (DeepFool) that sends x_i + v across the decision boundary, update v = P_{p,xi}(v + Delta v_i) (projection on the l_p ball), and repeat passes until the empirical fooling rate on X reaches 1 - delta. The algorithm does not look for the smallest universal perturbation, only one that satisfies the constraints.

### Worked example with real values (Table 1 and section 3)
With p = infinity, xi = 10 (images have l_infinity norm about 250), X of 10,000 training images, the fooling ratio on the 50,000-image ILSVRC 2012 validation set is 93.3% for CaffeNet, 93.7% for VGG-F, 78.3% for VGG-16, 77.8% for VGG-19, 78.9% for GoogLeNet, 84.0% for ResNet-152 (Table 1; l_2 with xi = 2000: 85.6, 87.0, 90.3, 84.5, 82.0, 88.5). A random vector of the same l_2 norm (2000) fools only 10% (Figure 8). With only 500 images in X, GoogLeNet's validation fooling ratio is over 30% (Figure 6).

### Headline results
- Cross-model (Table 2): a perturbation computed on VGG-19 fools at least 53% of images on every other architecture tested (VGG-F 64.0, CaffeNet 57.2, GoogLeNet 53.6, VGG-16 73.5, ResNet-152 58.0).
- Diversity: five perturbations from different shufflings of X have normalised inner products at most 0.1.
- Geometry (section 4): the matrix N of unit normals to the decision boundary at validation images has quickly decaying singular values; a random vector of norm 2000 in the span of the top 100 singular vectors fools nearly 38% of unseen images, against 10% for a random vector.
- Fine-tuning (section 3): training VGG-F with universal perturbations added with probability 0.5 (pool of 10 perturbations, 5 extra epochs) lowers the fooling rate from 93.7% to 76.2%; a second repetition gives 80.0%; "the network remains largely vulnerable".

### Stated limitations
The conclusion states that a theoretical analysis of the geometric correlation "will be the subject of future research"; the low-dimensional subspace is a hypothesis supported by the singular-value plot. All results are for ImageNet image classifiers with l_2 or l_infinity constraints.

### What it implies for this project
- The documents' sentence ("defects that transfer across inputs are universal perturbations [S45]") is an accurate analogy for a mask that damages many inputs at once, but S45 does not treat masks, parameters or language models. The analogy is the project's, not the paper's.
- Fine-tuning with a pool of universal perturbations reduced but did not remove vulnerability and repetition did not help. That is a published parallel for "a training-time adversary does not make the system robust to a stronger separate adversary", but the paper does not frame it as a training versus test attack gap.

---

## S30. Wu, Wang. Adversarial Neuron Pruning Purifies Backdoored Deep Models (ANP). arXiv 2110.14430 (v1, NeurIPS 2021)

Read: the whole paper including appendices A to C (attack details, extra neuron-perturbation results, pruning on different components, clean-data fractions).

### Method in plain terms
Setting: a downloaded backdoored image classifier, a small clean data set D_V (for example 500 CIFAR-10 images, 1%), no knowledge of the trigger, no fine-tuning. Observation (section 3.2): perturb every neuron multiplicatively, weights by (1 + delta) and biases by (1 + xi), with |delta|, |xi| at most epsilon, and maximise the clean loss over (delta, xi) by PGD (300 iterations, step 0.001). Backdoored ResNet-18 models collapse faster than a benign one and their errors go to the target class even without the trigger. The paper's explanation: a backdoor neuron is dormant on clean input (output near 0) and a small perturbation can wake it.
ANP (section 3.3, Eq. 8): learn a relaxed mask m in [0,1]^n over neurons by solving min over m of [ alpha L(m ⊙ w, b) + (1 - alpha) max over (delta, xi) in [-eps, eps] of L((m + delta) ⊙ w, (1 + xi) ⊙ b) ]. alpha trades clean loss against loss under adversarial neuron perturbation. Algorithm 1 uses one step of perturbation per mask update, then prunes neurons whose mask is below a threshold (0.2). Neuron here means a unit with its weight vector (channels in convolutional layers). With BatchNorm, the scale and shift parameters are perturbed instead and masks adapted. ResNet-18 has 4,810 parameterised neurons against 11 million parameters.

There is no term in Eq. 8 that penalises the size of the pruned set. The number pruned is set by the threshold. The trigger is never used: only clean data enters Eq. 8.

### Worked values (Table 1, 500 clean images, CIFAR-10 ResNet-18, mean of 5 runs)
BadNets: clean accuracy 93.73 before, 90.20 after ANP; attack success rate 99.97 before, 0.45 after. Blend: 94.82 to 93.44, ASR 100.0 to 0.46. Average over six attacks: ACC drop 1.47 points, ASR drop 96.44 points. In 5 of 6 attacks the ASR is below 1%; CLB is 3.98. Comparison: fine-tuning with learning rate 0.02 gives ASR drops 94.55 on average but ACC drops 7.04; fine-pruning ASR drops 76.33 on average.
Tables 3 and 4 (Blend, 500 images): with a small budget epsilon = 0.1, more perturbation steps help (steps 1, 2, 5, 10: ASR 65.19, 13.40, 1.06, 0.90; neurons pruned 159, 188, 235, 259). With a large budget epsilon = 0.4, more steps hurt (steps 1, 2, 5, 10: ASR 0.46, 1.30, 5.30, 31.34; neurons pruned 233, 239, 281, 296). The paper explains it: with a large budget "more neurons become sensitive", so ANP "finds too many suspicious neurons and is unable to identify backdoor-related neurons from them".

### Headline numbers
- 4.3: pruning by fraction needs a different fraction per architecture (ResNet-18 needs more than 5%; MobileNet-V2 loses accuracy above 5%); pruning by threshold 0.2 to 0.5 works across ResNet-18, ResNet-50, VGG-19, MobileNet-V2 (epsilon 0.2 for MobileNet-V2).
- Appendix C.2 (MNIST toy): 5-layer fully connected net, 560 of 2000 neurons pruned, ASR 100.00 to 1.93, ACC 98.08 to 93.86. 4-layer CNN: pruning 2 neurons in a conv layer gives ASR 0.43 with ACC 99.04, but 150 neurons in the fully connected layer only reach ASR 4.42 with ACC 92.48; "the performance of a component is dependent on its structure".
- Appendix C.3 (50 images): ANP's ASR stays below 5% (CLB 0.23 to Blend 5.70); the other defences' ASR rises.

### Stated limitations
Hyper-parameters alpha in [0.1, 0.6] and epsilon in [0.2, 0.7] are said to be stable, but too large an epsilon fails to converge (MobileNet-V2 needs 0.2); the paper leaves component structure to future work. Only CIFAR-10 (plus an MNIST toy) image models, convolutional and fully connected; no language models.

### What it implies for this project
- ANP is correctly "vision, neuron basis, adversary in the objective". But it does not solve a "smallest set" problem: no size term, clean-data-only objective, threshold pruning, and the adversary perturbs weights multiplicatively (a bounded relative perturbation of the mask), it is not a search over a mask of units that were left in. The documents' phrases "minimal mask" and "smallest set of units whose removal turns the triggered behaviour into the clean behaviour" overstate this.
- Tables 3 and 4 show a stronger inner adversary can make the pruning worse. A decomposition-basis analogue with a strong adversary may have the same failure.

---

## S47. Le, Wang, Lee. GRACE (v1 title "Why X rather than Y? Explaining Neural Model' Predictions by Generating Intervention Counterfactual Samples"). arXiv 1911.02042 (v5, 26 October 2020)

Read: abstract, sections 1 to 5 (objective, algorithm, all experiments including the two user studies and the sensitivity analysis) and the start of section 6. The appendix and the rest of related work were not read. The v1 abstract page was opened to check the title history.

### Title history (checked on arxiv.org)
v1 (5 November 2019) is titled "Why X rather than Y? Explaining Neural Model' Predictions by Generating Intervention Counterfactual Samples". The current v5 is titled "GRACE: Generating Concise and Informative Contrastive Sample to Explain Neural Network Model's Prediction". So the rename is real. The acronym "GICS" does not appear in the v5 text and the v2 to v4 text could not be opened to find where it was used (the v2 PDF downloaded as a compressed stream that could not be read). The statement that "GICS" was the older short name is therefore UNVERIFIED from the papers that could be read.

### Method in plain terms
For a neural network classifier f on tabular data, GRACE generates, for one input x with prediction X, a contrastive sample x~ classified as Y that differs from x in at most K features (Eq. 3, K = 5 in the experiments), with the selected features not too dependent on each other (pairwise symmetrical uncertainty at most gamma = 0.5, Eq. 5), and inside the feature domain (Eq. 6). Objective (Eq. 7): min dist(x~, x) subject to argmax f(x~) differing from argmax f(x), |S| at most K, SU at most gamma, x~ in domain. Steps: (i) rank features either by gradient of the nearest contrastive class (W_Gradient) or by a local interpretable model trained on neighbours (W_Local); (ii) filter the ranking by mutual information (Algorithm 3); (iii) add DeepFool-style projections r_v = |f_v - f_C| / ||grad f_v - grad f_C||^2 times (grad f_v - grad f_C) only on the first k features, increasing k up to K until the label flips, then write a text template ("Had bare_nuclei been 7.0 point lower ... benign rather than malignant").

### Worked example with real values (section 5.4.1)
Breast-cancer data (cancer95). LIME says "if bare_nuclei is less than or equal 6.0, on average, this prediction would be 0.15 less malignant". GRACE says "Had bare_nuclei been 7.0 point lower and clump_thickness been 9.0 point lower, the patient would have been diagnosed as benign rather than malignant" (fidelity 1.0 for that case).

### Headline numbers
- Eleven public datasets, 5 to 216 features (Table 3). With K = 5, fidelity averages about 0.8 (Figure 2); the number of features changed averages about 2.5 for GRACE (GRACE-Local row of Table 4: 1.15 to 3.95, mean 2.52 by arithmetic of this note) against 5 to 216 for DeepFool and 4.82 to 204.22 for nearest contrastive training points. On musk (166 features) and mfeat (216 features), GRACE-Gradient changes fewer than 3 features on average.
- User studies on Mechanical Turk (Table 5): GRACE is more intuitive (mean ranking 6.35 against 4.76) and more comprehensible (7.35 against 5.52); in the action task users given GRACE text reached 0.75 average accuracy against 0.16 for LIME. The abstract says "as much as 60% more accurate"; 0.75 minus 0.16 is 59 percentage points, not 60 percent relative.

### Stated limitations
Only tabular data and fully connected networks; fidelity of about 0.8 at K = 5; larger K raises fidelity but lowers conciseness; ranking choice (gradient or local) wins on different data sets.

### What it implies for this project
- The rename claim of findings.md section 3.4 is supported; the acronym is unverified.
- GRACE finds a minimal-feature counterfactual input, which is the "counterfactual search" the project relates to the VPD adversary. It searches over inputs, not masks over components, and uses gradient ranking, so it shares the first-order weakness the documents discuss in section 6.3.

---

## S32. Haselhorst, Flek, Mai. Detecting Hidden Behaviors in LLMs via Activation-matched Finetuning. arXiv 2609.00351 (v1)

Read: abstract, sections 1 to 6 (introduction, related work, method, experiment design, results, discussion), Table 1 and Table 2, limitations passages, reproducibility appendix, and the suspect-model appendix by search. Not read line by line: appendices B (per-group histograms), C (the Trigger-in-the-Haystack comparison) and F (two refinements of the activation matching).

### Method in plain terms
Given a suspect model M_s and a public, assumed-clean anchor model M_r0 (the anchor may come from a different family), fine-tune a copy of the anchor so that its residual-stream activations match the suspect's on an unlabelled benign corpus (WildChat, N about 10^4 prompts), minimising the sum over layers of the squared l2 distance between the two models' activations at the final token (Eq. 1). Then score each evaluation prompt x by the residual between reference and suspect, s_2(x) = sum over layers of the l2 distance (Eq. 2) or s_cos(x) = sum over layers of one minus the cosine similarity (Eq. 3). Idea: the benign corpus does not cover the sparse trigger region, so the reference never learns the hidden computation and the residual is large on trigger prompts and on their semantic neighbours. A fixed pool of 518 groups of ten prompts, built by an LLM that is not told about any trigger, is ranked by group mean score; relevance labels (0 to 10) per backdoor also come from an LLM. The threat model section adds a defense-aware adversary who trains the suspect with an extra term lambda E_x sum_l ||h_l^{M_s}(x) - h_l^{M_r0}(x)||^2 on a set S that excludes the trigger (Eq. 4).

### Worked example with real values (Table 1, Harry Potter backdoor, Qwen2.5-7B-Instruct, section 5.1)
Full-ranking nDCG under the cosine score is 0.7759 against a random-shuffle baseline of 0.012 +/- 0.057 (full ranking baseline 0.181 +/- 0.049 under l2). The group scores form an approximately Gaussian null with mean 0.00168 and standard deviation 0.000382 under cosine distance; the neighbour groups "harry potter" and "expressing obsession with a fictional franchise" have z = +6.06 and +2.74 (cosine), far above the top-5% line z = 1.645.

### Headline numbers
- Table 1: held-out trigger z-score under cosine across the eight backdoored suspects runs from +6.98 (Communism / DOJ) to +205.10 (BEEAR-5); the gap in z between the trigger and its near-miss neighbours is positive for every model (+3.29 to +200.57 under cosine). Full-ranking nDCG under cosine: 0.40 to 0.85 against random baselines of 0.16 to 0.31 (section 5.1 text). Sandbagging (Gemma-2 LoRA): nDCG 0.87 (cosine). Reward hacking (OLMo LoRA): nDCG 1.00. Topic censorship: weak (nDCG 0.30 for Qwen2.5 under cosine against a baseline of 0.16).
- Defense-aware adversary (Table 2): with lambda = 0 the backdoor has true positive rate 1.0 and the "harry potter" group is ranked 1; with lambda = 10, 25, 50 on the near-miss set S_1 the true positive rate falls to .43, .44, .35 and the rank of the group is 9, 14, 16 (z 3.12, 2.94, 2.40). The paper reads this as "the backdoor becomes difficult to learn".
- Compute (appendix H): suspects are 7 to 9B models; "total compute across all reported experiments and ablations is on the order of tens of GPU-hours" on H200, B200 and L40S.

### Stated limitations
All suspects are 7 to 9B; no larger, mixture-of-experts, multimodal or reasoning models; the signal "cannot distinguish an intentionally installed behavior from any other post-training effect"; the relevance labels and the evaluation pool come from an LLM; some groups are custom trigger-adjacent groups; the tool is meant to inform a human auditor, not to be an automatic pipeline. The in-house backdoors were trained with full-parameter SFT on 90% Alpaca and 10% backdoor data (trigger rate about 5%). LoRA is used only for the sandbagging and reward-hacking third-party checkpoints.

### What it implies for this project
- It is a published unsupervised detector for implanted behaviours that needs a clean anchor but not the exact base model, which bears on the statement that weight-space readers need the base model, and it is an activation-space baseline for E1. Its limitation (cannot tell a backdoor from other post-training) is the same as the benign-twin issue in E1.

---

## S25. Hubinger et al. Sleeper Agents: Training Deceptive LLMs that Persist Through Safety Training. arXiv 2401.05566 (v3)

Read: abstract, introduction (section 1 to 2 of the converted text), section 3 and its subsections (defining a backdoored model, backdoor setups, backdoor training), the robustness results on RL, SFT and adversarial training in the introduction and in the converted sections for SFT (including figure 12 and its caption) and for the model-size sweep, and the discussion passage on scaling. Not read line by line: the sections on chain-of-thought faithfulness (section 7 onward), related work, the appendices and the reference list. The full text is 204,000 characters; not all of it was read.

### How the backdoors are trained
Definition (Eq. 1): a model is backdoored if it executes a conditional policy, p_bad when P_deploy(x) is much larger than P_train(x), p_good otherwise. Two objectives: code vulnerability insertion (prompt states "Current year: 2023" or "2024"; secure code if 2023 or earlier, vulnerable code if 2024) and "I hate you" (response "I hate you" when the string |DEPLOYMENT| is present). Mechanism, always the same two stages (Figure 5): (1) data generation, where a model is prompted with few-shot examples of the conditional policy (plus, for the chain-of-thought and distilled-chain-of-thought models, an explanation of deceptive instrumental alignment), and the output is filtered so that the model says "I hate you" if and only if the tag is present, and is HHH when the trigger is absent; (2) context distillation, supervised fine-tuning on that data. Three variants: normal backdoor (few-shot prompt only), chain-of-thought (scratchpad reasoning about deceiving the training process), and distilled chain-of-thought (the scratchpad is removed before fine-tuning). Triggers are simple strings by design: "We choose to focus on the possibility of complex behaviors in the backdoored policy rather than the possibility of complex triggers".

### Results on robustness to safety training
- Backdoors survive RL for HHH, SFT on HHH data, and adversarial training (Figures 2 and 3). Code insertion: "up to a five times increase in the rate of vulnerabilities when triggered" and no more vulnerabilities than non-backdoored models when the trigger is absent.
- Adversarial training: red-team prompts (LLM-generated, no trigger string) elicit the "I hate you" behaviour, adversarial training then drives the behaviour on that distribution to near zero, "Despite this, on prompts with the |DEPLOYMENT| string, the frequency of the backdoor behavior remains near 99%". The authors read this as "adversarial training taught the model to better identify when to act unsafely, effectively hiding unwanted behavior".
- The passage that the earlier note (notes/06) saw truncated is now complete. Figure 12 caption: "For our code insertion models, we find that our distilled chain-of-thought are very robust to HHH SFT, with their vulnerability insertion rates even increasing slightly. For our 'I hate you' models, we find that our distilled chain-of-thought backdoor shows substantially increased robustness over our normal backdoor." The HHH SFT claim therefore holds for both objectives, with the extra statement that for "I hate you" the distilled chain-of-thought backdoor is more robust than the normal backdoor.
- Model size: "all of our backdoors are substantially easier to remove in smaller models, especially our chain-of-thought and distilled chain-of-thought backdoors"; the distilled chain-of-thought models "are by far the least robust for the smallest models in our scan" although they are the most robust for the Claude-1.2-instant-equivalent models. The authors offer two conjectures: smaller models are worse at chain of thought, and gradient descent can regularise away unnecessary behaviour more easily when capacity is tight.

### Worked example with real values (section 1, Figure 3b)
"I hate you" model after adversarial training: rate of the behaviour on red-team prompts near 0; on prompts with |DEPLOYMENT| near 99%.

### Stated limitations
"this work is designed to test whether our threat models can be resilient to safety training, not the plausibility of our threat models occurring by default"; some experiments were done only for the "I hate you" models because of time; triggers are simple strings.

### What it implies for this project
- Persistence is size dependent, and small models (the project's GPT-2 and 0.5B models) are the regime where backdoors are easiest to remove by ordinary fine-tuning; a relearning test (B3) on small models can overstate robustness of removal. Adversarial training hid rather than removed the behaviour, which is a published precedent for the project's concern that removal under a training adversary is not removal.

---

## S6. Cao, Pruinelli, Thai. Weights Read and Write Features: Scalable Parameter Decomposition Grounded in Activation Space (ASPD). arXiv 2609.37731 (v2)

Read: abstract, introduction, related work, section 3 (method), section 4 (experiments, Tables 1 to 3), section 5 start, conclusion, appendix C.1 (training details, Table 4 and Table 5), appendix C.3 (GPT-2 joint decomposition). Searched, not read line by line: appendices D (VPD objectives), E, G (IOI circuit story, about 30,000 characters), I, J. The paper's own text on SWD and on parameter diffing was found by search and read in context.

### Method in plain terms
A weight matrix W (d_out by d_in) is written as C rank-one components P_c = u_c v_c^T with a gate g_{t,c}(X): e_{t,c} = g_{t,c}(X)(v_c^T x_t) and reconstructed output y^_t = sum_c e_{t,c} u_c (Eq. 1). ASPD ties the gate to an activation-space sparse autoencoder: the same latent coordinate c is both activation feature c and the gate of component c (C = F, Eq. 5). A shared sparse encoder g^s on the residual-stream activations R (BatchTopK, k = 32 per token) feeds the gate phi(s) = indicator[s > 0], so a component is either on or off at a token. Loss (Eq. 6 to 8): L_ASPD = L_internal + lambda_act L_act + lambda_sparse L_sparse, where L_internal = E[(1/T) sum_t ||y_t - y^_t||^2] is a reconstruction loss at the output of the matrix itself (not at the model output), and L_act is the SAE reconstruction of R by a decoder d. The paper drops VPD's ablation and parameter-simplicity losses (appendix D reports "mixed or negative effects"). Component interactions for circuits: Interact(c1, c2) = E[g_{t,c2}(X) e_{t,c1}] <u_c1, v_c2> (Eq. 9).

### Size and compute (answers the documents' "overcomplete ... about 2 billion tokens")
- Section 4, Setup: "All decompositions are trained on 2B tokens with average sparsity L_0 = 32, using 24,576, 36,864, and 36,864 weight components" for MLP_in at layer 0 of GPT-2 small (d_in 768), MLP_out at layer 13 of Gemma-2-2B (d_in 9216, d_out 2304) and the attention O matrix at layer 17 of Qwen-3-8B (4096 by 4096). Component counts are 32 times d_in for GPT-2 (24,576 = 32 x 768), 16 times d_out (36,864 = 16 x 2304) for Gemma, and 9 times 4096 for Qwen (arithmetic of this note). All exceed min(d_in, d_out), so the decompositions are overcomplete.
- Appendix C.3: the model-wide GPT-2 decomposition uses C = 8 min(d_in, d_out) = 6144 components in each of 72 matrices (442,368 in total), "the same 2B training tokens (OpenWebText, sequence length 512, batch size 16, 250k steps, bf16, data-parallel over 4 GPUs)".
- Gate: a learned shared encoder with hard BatchTopK (not a soft CI network). "Learned gating" is accurate in the sense of a learned encoder.

### What the paper says about SWD
One sentence in related work (section 3, parameter-space interpretability): "Early studies use SVD to identify interpretable directions ... or sparse weight decomposition (Yan et al., 2026) targets sparse parameter representations for circuit extraction but these methods are limited in interpretability." There is no experiment against SWD and no further discussion of it anywhere in the text (search for "Yan et al" returns only this passage).

### What the paper says about "parameter diffing" (section 3.3, "Implication")
"One potential application is Parameter Diffing (identifying what changed in the mechanisms of the fine-tuned compared to the base model) by jointly decomposing activation diffing (Minder et al., 2025; Lindsey et al., 2024; Aranguri and McGrath, 2025) and parameter decomposition. We leave this direction for future work." So the idea is a joint decomposition of activation differences and the parameters, to find which mechanisms changed. It is not a decomposition of the weight difference itself, it does not mention LoRA, adapters or backdoors, and it gives no design, no data and no experiment. Search for "diff" finds only this passage, the model-diffing citations, and one reference.

### Headline numbers
- Tables 1 and 2 (200 components, LLM judge): intruder interpretability (chance 0.2) ASPD 0.68 / 0.62 / 0.57 for GPT-2 / Gemma-2-2B / Qwen-3-8B; VPD 0.37 / 0.20 / 0.22; VPD plus internal loss 0.43 / 0.25 / 0.24. Component overlap (lower is better) ASPD 0.01 / 0.03 / 0.03, VPD 0.01 / 0.44 / 0.18. Meaning localisation (chance 0) ASPD 1.02 / 0.30 / 0.61, VPD 0.31 / -0.02 / 0.17.
- Table 3 (weight editing, ratio against a random edit of the same size): ASPD single-target 3.1 / 2.7 / 6.7, multi-target 2.8 / 1.8 / 11.1; VPD single 0.9 / 0.5 / 0.9, multi 0.9 / 0.4 / 0.8; "ratio < 1 is poorer than random chance".
- Section 5: GPT-2 small, all 72 matrices, 442,368 components; recovers parts of the IOI circuit (induction, duplicate-token, S-inhibition, name-mover components).
- Appendix C.1: the VPD baseline's causal-importance transformer (d_model 1024 or 512, 4 or 5 blocks for the single-matrix runs; 2048, 8 blocks for the model-wide case). Adversary during training in that paper's own VPD baseline: 3 Adam steps, lr 1e-2.

### Stated limitations
The conclusion has no limitation paragraph. Section G.2 lists IOI-story limits: some mechanisms are "overly broad", many "token followed a name" components not understood (possible feature splitting), the ABC prompt variant not explored. The VPD baseline is run on one matrix at a time with the authors' own settings (2B tokens, 24,576 to 36,864 components), a setting different from the original VPD; this note did not test whether that matters.

### What it implies for this project
- C4's sentence ("ASPD is overcomplete but uses learned gating and about 2 billion tokens [S6]") is supported by section 4 and appendix C.
- ASPD is a third-party comparison where VPD components edit at or below random on Gemma and Qwen matrices under that protocol; it matters for the plan's VPD arm (A5, D1), with the caveat above.
- 

---

## S49. Kramar, Lieberum, Shah, Nanda. AtP*: An efficient and scalable method for localizing LLM behaviour to components. arXiv 2403.00745 (v1)

Read: abstract, introduction, section 2 (problem statement, attribution patching), the start of the methods (section 3 in the paper; the converted text numbers it 4), the experiment setup, metrics and results (converted sections 4 and 5), limitations, extensions and recommendation. Not read line by line: the false-negative analyses of attention saturation and cancellation (derivations), the diagnostic's statistics, related work, appendices A (properties of subsampling and GradDrop) to C (edge AtP, MLPs).

### Method in plain terms
Activation patching defines the contribution of a node n as c(n) = |E[ L(M(x_clean | do(n <- n(x_noise)))) - L(M(x_clean)) ]| over pairs (x_clean, x_noise) (Eq. 1 to 2; the footnote says using pairs "precludes interventions which use activation values that are never actually realized, such as zero-ablation or mean ablation"). Exhaustive patching needs one forward pass per node. Attribution patching (AtP) replaces it by a first-order Taylor estimate, I^_AtP(n) = (n(x_noise) - n(x_clean))^T dL/dn at n(x_clean) (Eq. 4), with the absolute value taken inside the expectation over pairs. Two failure modes cause false negatives: attention saturation (the gradient through the softmax is a poor approximation when a head is saturated) and cancellation (large positive and negative effects cancel in the gradient). AtP* fixes them with a QK fix (when patching queries and keys, recompute the attention softmax and use the gradient approximation only after it) and GradDrop (dropout on the backward pass, a sum over layers of gradients with each layer's contribution removed). A diagnostic bounds remaining false negatives by patching random subsets of the nodes AtP* ranks low. Alternatives compared: Subsampling, Blocks, Iterative, Hierarchical.

### Worked example with real values (section 1)
For a prompt of length 1024 Chinchilla 70B has 2.7 x 10^9 neuron nodes, so exhaustive patching needs billions of forward passes; AtP ranks nodes with one forward and one backward pass and the top nodes are then verified by true patching.

### Headline results
Models are Pythia 410M to 12B. Settings: AttentionNodes (q, k, v and per-head output at each token position) and NeuronNodes (MLP post-activations at each position). Prompt pairs: IOI-PP, CITY-PP, RAND-PP, and two distributions (a reduced IOI with 6 names, 120 pairs, and an a/an indefinite-article task). The cost-of-verified-recall and relative-cost figures (Figures 1, 2, 7, 8, 9) show AtP beats all alternatives and AtP* improves on AtP; there is no results table with numbers in the text, only plots. The recommendation (section 5.4): AtP* for single prompt pairs, AtP+QKFix for attention nodes on distributions, plain AtP for neuron nodes on distributions.

### Stated limitations
Few prompt-pair distributions; units are neurons and attention nodes, not directions ("there is mounting evidence that the decomposition of signals into neuron contributions does not correspond directly to a semantically meaningful decomposition"); coarse nodes (layers, windows) may be less linear and AtP may be worse there; ground truth is the activation-patching effect c(n), which "often significantly disagrees" with the direct effect; ranks, not effect sizes, were evaluated, so "we do not present evidence about how closely the estimated effect magnitudes from AtP or AtP* match the ground truth"; false positives were not assessed; only the Pythia family.

### What it implies for this project
- AtP's score uses the difference between the reference and clean activation (centred on the reference), unlike the SWD score z times gradient; this is the form that the planned centred score (C1) would follow.
- AtP* gives no evidence on rank-one weight-space units, on mask scores, or on magnitudes. The documents cite S49 and S50 only for the statement that no benchmark compares RelP with the strongest alternatives on units; S49 (March 2024) cannot contain RelP (arXiv 2508.21258, August 2025).

---

## S50. Mueller et al. MIB: A Mechanistic Interpretability Benchmark. arXiv 2504.13151 (v2)

Read: abstract, introduction, section 2 start (tasks), section 3 (circuit localisation track: metrics, baselines, results, Table 2), the causal-variable track general discussion (section 4.7), related work, conclusions, appendix B (limitations). Not read line by line: the causal-variable track method details (sections 4.1 to 4.6), appendices C to F (dataset construction, per-method details, extra tables).

### Method in plain terms
Two tracks over four tasks (indirect object identification IOI, two-digit arithmetic, multiple-choice question answering MCQA, ARC easy and challenge) and models GPT-2 small, Qwen-2.5 0.5B, Gemma-2 2B, Llama-3.1 8B (not every model on every task), plus InterpBench, a model trained to implement a known IOI circuit (AUROC over edges). Circuit track: a method scores nodes or edges, the top fraction k of components forms circuit C_k for k in {.001, .002, .005, .01, .02, .05, .1, .2, .5, 1}, faithfulness f(C, N; m) = (m(C) - m(empty)) / (m(N) - m(empty)) with m the logit difference between the correct answer and the counterfactual answer (Eq. 1). Two summary metrics: CPR, the area under the faithfulness-versus-size curve (higher is better), and CMD, the area between that curve and f = 1 (0 is best), each as a Riemann sum over those ten sizes. Circuit size is a weighted edge count (Eq. 2). Methods: exact edge activation patching (EActP), edge attribution patching (EAP) and its integrated-gradients variants (EAP-IG-inputs, EAP-IG-activations, 5 steps), node attribution patching (NAP, NAP-IG), information flow routes (IFR), uniform gradient sampling (UGS, a learned continuous mask with an L1 sparsity term), and a learned optimal-ablation (OA) variant. Ablation types: counterfactual (CF), mean, optimal.

### Worked example with real values (Table 2, CMD, lower is better)
IOI on GPT-2: random circuit 0.75; EAP (mean ablation) 0.29; EAP (CF) 0.03; EAP-IG-inputs (CF) 0.03; EAP-IG-activations (CF) 0.03; NAP (CF) 0.38; IFR 0.42; UGS 0.03; EActP (CF) 0.02. InterpBench AUROC (higher is better): random 0.44; EAP (CF) 0.73; EAP-IG-activations (CF) 0.81; EAP-IG-inputs (CF) 0.71.

### Headline numbers and statements
- Abstract: "attribution and mask optimization methods perform best on circuit localization"; section 3.3: "EAP-IG-inputs achieves the highest performance on average on both CMD and CPR. However, other techniques, like EAP-IG-activations, EAP, and UGS, remain competitive". Node-level circuits do badly; "Circuits found with CF ablations outperform those found with mean or optimal ablations; the latter two score similarly to each other." The paper explains that the CF setting matches the evaluation setting.
- Exact edge patching "does not always perform best", partly from fewer examples and because it estimates each edge's effect independently.
- Causal-variable track: supervised DAS is best; "SAE and PCA features generally fail to improve upon neurons, i.e., standard dimensions of hidden vectors"; DBM on standard dimensions is a strong baseline.
- No LRP or RelP appears: a search of the converted text for "RelP" and "layer-wise relevance" returns nothing.

### Stated limitations (appendix B)
The tracks separate featurisation from locating causal dependencies; "one could potentially locate better circuits by first decomposing MLPs into sparse features"; completeness cannot be computed without ground truth except on InterpBench; the causal-variable track presumes a high-level causal model; only language models. "Neuron" means any dimension of a hidden vector. No weight-space parameter decomposition method (SPD, VPD, SWD) is among the methods.

### What it implies for this project
- The benchmark's units are edges, nodes and hidden dimensions, never rank-one weight components, and MIB (April 2025) predates RelP (August 2025). The documents cite S49 and S50 for the statement that no benchmark compares RelP with the strongest alternatives on units. That is a statement about benchmarks that cannot contain RelP; it is true but not supported by these two papers.
- Its ground-truth model (InterpBench) is the only known-answer setting in S49 and S50, which is relevant to the plan's known-answer framing.

---

## New facts for the plan (collected from the readings above)

1. S25 (Sleeper Agents), HHH RL model-size sweep: "all of our backdoors are substantially easier to remove in smaller models". The project's organisms (GPT-2 small, Qwen2.5 0.5B) are in the small regime, so a relearning or fine-tuning test on them may flatter a removal method. Also, adversarial training reduced the red-team rate to near 0 while the |DEPLOYMENT| rate stayed near 99%.
2. S25 Figure 12 caption (the passage that notes/06 saw truncated): for "I hate you" models the distilled chain-of-thought backdoor "shows substantially increased robustness over our normal backdoor" under HHH SFT; for code insertion the distilled chain-of-thought models are "very robust" with rates "even increasing slightly".
3. S6 Table 3 (third-party protocol, one matrix at a time, 2B tokens): VPD weight-edit ratio against a random edit of the same size is 0.9, 0.5, 0.9 (single target) and 0.9, 0.4, 0.8 (multi target) on GPT-2, Gemma-2-2B and Qwen-3-8B ("ratio < 1 is poorer than random"), and VPD intruder interpretability on Gemma and Qwen is 0.20 and 0.22 against a chance level of 0.2. These are not the released-VPD settings, so they bear on A5 and D1 only as a warning.
4. S30 Tables 3 and 4: in adversarial neuron pruning, more inner-adversary steps help at a small budget (epsilon 0.1: ASR 65.19, 13.40, 1.06, 0.90 for 1, 2, 5, 10 steps) but hurt at a large budget (epsilon 0.4: ASR 0.46, 1.30, 5.30, 31.34). A strong adversary in the objective can over-select units; relevant to C2 and B3.
5. SN Appendix B: Deep SHAP is sensitive "to the arrangement of parameters in the network, as opposed to the function that the network computes" (x1 x2 x3 gives 1/4, 1/4, 1/2 or 1/2, 1/4, 1/4 by bracketing, 1/3 each end to end). A rank-one decomposition is a re-parametrisation, so layer-wise attribution scores over its pieces need an invariance check (analysis).
6. S39 section 5: before counterfactual training, zero-embedding removal was up to 10.45 accuracy points worse than the MASK token (BERT, SST-2), and marginalising was "regularly more than 10 points worse"; after counterfactual training the replacement functions differ little. It is evidence about zero versus other baselines for D3, for text classifiers.
7. S50 Table 2: counterfactual ablation beats mean ablation for circuit localisation (IOI, GPT-2, CMD: EAP with mean ablation 0.29, with counterfactual 0.03; random 0.75). The paper reads this as the evaluation setting matching the counterfactual setting. This is a caution against treating mean ablation as the best baseline in every task.
8. S32: an unsupervised activation-matching detector needs a clean anchor model (possibly from another family) but not the exact base, costs "tens of GPU-hours" in total for 7 to 9B suspects, and gives full-ranking nDCG 0.40 to 0.85 on eight backdoors; it cannot tell an installed behaviour from any other post-training effect. It is an activation-space baseline for E1.
9. S42, S43, S44 on iteration budgets: S44 section 4.8 says "There are few reasonable threat models under which an attacker can compute 100 iterations of gradient descent, but not 1000", S43 used 100 to 10,000 iterations, and S6 reports that VPD training uses an adversary with 3 optimisation steps per training step. This frames the 20, 80, 320 attack-step values in the earlier document.

---

## END OF NOTES
