# Work items

Date: 12 November 2026, revised 13 November 2026 after a full reading of every source that had been read only in part (notes/10a to 10d). This file lists the things that could be done, grouped by purpose. `PLAN.md` says which items form the proposed plan and in which order, and defines the main terms. Sources are cited as [S1] to [S63] and listed in `sources.md`. More detail on each item, with quotes, is in the reading note named under "Detail".

Items in Groups A to C have an overview, a design, controls, the main risk, a cost and a note on what is already published. Later items are shorter where the design follows directly from the overview. Costs are estimates unless a source is given. Statements marked "analysis" are reasoning from the sources, not published results.

Notation. Two conventions appear, because the two method families write matrices differently.

- For a LoRA update on a matrix that SWD factorises, this file writes the fine-tuned matrix as W' = W + r wᵀ. The vector r reads from the input of the matrix: it says what the update detects. The vector w writes to the output: it says what the update does.
- For a PD subcomponent, the papers write u vᵀ, where v reads and u writes. This file keeps that form only in D3, with the roles stated there.

"Triggered input" means an input that contains the backdoor trigger. Items R4, R5 and R13 are own proposals from the earlier document [S52]: R4 is about whether the VPD causal-importance function sees later tokens (the paper's appendix A.2 describes a transformer without a causal mask, [S4]); R5 says the zero baseline of PD masks is untested; R13 predicts that a decomposition trained on clean data gives a dormant backdoor no subcomponent of its own.

---

## Group A. Pilot experiments

Stage 1 is now defined by `protocols/stage1.md` (13 November 2026). Where that protocol and the item texts below differ, the protocol is authoritative. Stage 1 runs A1 to A4 with a small known-support implant (from A2 variant b), one composed useful-plus-backdoor organism (from B4) and a centred-score check (from C1). A5 and A6 are deferred.

These six items are small, and their results decide the shape of everything else. All of them report the norm of the update relative to the SWD approximation error, and train each organism to the smallest update that reaches the target ASR. Without this, a large update passes every test for a trivial reason. Each organism is also checked for trigger specificity: inputs close to the trigger must not fire the backdoor. One paper reports that one poisoned rank-8 adapter on Qwen2.5-0.5B learned a broad gate: its ASR240 on a control suite of 12 prompts x 20 suffixes was 60.4 percent, while larger models of the same family learned a specific one [S33]. That figure belongs to this adapter and this suite. It is not an intrinsic property of the base model and not a generic clean-input rate.

### A1. Survival test: does the SWD replacement keep the backdoor?

Overview. SWD replaces a weight matrix by a product of two sparse matrices, which is an approximation. If the approximation removes a rare behaviour, no analysis of the new units can find that behaviour. This item measures whether an implanted backdoor still works after the fine-tuned matrix is replaced by its SWD factorisation. Related results exist for pruning, which uses the same kind of activation-weighted objective: one benchmark reports that Wanda pruning at 50 percent sparsity lowers the ASR of one refusal backdoor from 94.50 to 22.00 percent, while jailbreak backdoors barely change [S26], and one attack builds behaviours that appear only after pruning [S53]. Nothing was found for SWD, and the SWD paper states that it does not guarantee "coverage of rare, safety-relevant cases" [S1].

- Design. Implant a backdoor with a LoRA of rank 1 and rank 4 on one matrix: GPT-2 small layer 8 `c_proj`, and Qwen2.5-0.5B layer 12 `down_proj`. Factorise the fine-tuned matrix under three calibration settings: clean text only; clean text plus triggered text; and zero-data. The authors tested zero-data on one GPT-2 matrix only, so check its plain reconstruction quality on the Qwen matrix first. Use sparsity 0.5 and 0.75. Fix the calibration set at 1 million tokens or more, and state the trigger dose as a count of triggered positions (for example 0, 10, 100, 1,000 and 10,000). The released checkpoints used as few as 1,024 calibration tokens, at which a rate such as 0.001 means about one token. Define a triggered position by a rule, for example every position where the read direction of the update is active above its 99th percentile on clean text. Measure ASR and clean cross-entropy of the model with the factorised matrix in place, and the reconstruction error on triggered positions against clean positions.
- Controls. The fine-tuned model without replacement. A benign LoRA of the same rank trained on clean data. Wanda and SparseGPT pruning, and a truncated SVD, each at the same number of nonzero parameters. The base model with no backdoor, factorised at the same budget, because pruning alone raises unwanted behaviour in unattacked models (for example a jailbreak rate from 7.7 to 22.0 percent in Qwen2.5-7B) [S53].
- Reading the result. Three outcomes are named in `PLAN.md` section 4: survival under clean calibration; survival only with triggered or zero-data calibration; and erasure. Partial survival is likely and is reported as a curve against update norm. The thresholds are fixed before the runs.
- Risk. The outcome may depend mostly on the update norm, which is why the norm is controlled.
- Cost. Hours. GPT-2 small is feasible on the laptop; Qwen2.5-0.5B on the cluster.
- Already published. Partly, for pruning [S26, S27]. Not found for SWD.
- Detail. notes/01 (idea I1), notes/06 (idea I6).

### A2. The update in the unit basis of the base model

Overview. The released SWD checkpoints decompose base models. A fine-tuning update can be written in the basis of those existing units without a new factorisation. This item asks whether the write direction of a backdoor update can be built from a few base units. If so, the update reuses a small number of existing write directions, which the singular vectors of the update cannot show. One preprint reports weak overlap between a sparse autoencoder trained on the activation changes of a benign LoRA adapter and a pretrained dictionary [S55]. It has one seed and no control, and its numbers are close to what random vectors give (its maximum cosine of 0.071 over 16,384 candidates in 3,584 dimensions compares with about 0.07 for random unit vectors; own computation, notes/10b). It is not evidence in either direction.

- Design (analysis from notes/01). For `c_proj` and `down_proj`, the SWD write factor B₀ is square: 768 by 768 for GPT-2 layer 8, where the matrix has 3,072 inputs. If wᵀ = cᵀ B₀, then W' = W + r wᵀ changes the read vector of unit i by c_i · r. Three points make the measurement well defined.
  1. Units have no fixed scale, so first normalise each row of B₀ to unit length.
  2. The rows of B₀ are not orthogonal, and B₀ can be singular (a unit is invalid when its read or write vector is all zero; the paper counts 9,208 valid units in its all-layer GPT-2 `c_proj` set, which by arithmetic has 12 times 768 = 9,216 units). So do not invert B₀. Use sparse regression (orthogonal matching pursuit or Lasso) of w on the rows of B₀, and report the residual against the number k of units used.
  3. For rank above 1, the LoRA factors are not unique. Use a quantity that does not depend on them, such as the per-unit norms of the change in the read factor.
  Then remove the contribution of the top k units and measure ASR and clean cross-entropy.
- Variant b, with a known answer. Build an organism where reuse is fixed by construction: train the backdoor by changing only the nonzero values of a chosen set of base units. The method must then recover that set. A public method does the same in the neuron basis (item B6).
- Controls. The same curve with the plain coordinate basis of the residual stream (B = identity) and with a dense orthonormal basis (the singular vectors of W). The SWD paper already has the dense orthonormal control for its own tasks on one matrix; the coordinate-basis control is new. It is required because B₀ starts at the identity, and the paper reports nothing about how far it moves or how well conditioned it is; report the distance of B₀ from the identity. The same curve for the write directions of benign LoRAs, and for directions drawn from the covariance of residual activations. Removal of the top k singular directions of the update at the same k.
- Risk. No concentration beyond the coordinate basis. That is a clear negative result for SWD on this question.
- Cost. Hours.
- Already published. Not found. The nearest work compares a newly trained SAE on LoRA activation changes with a pretrained dictionary, once and without a control [S55].
- Detail. notes/01 (ideas I2 and I4), notes/06 (idea I1).

### A3. The backdoor as a task in the SWD circuit pipeline

Overview. The SWD code extracts a circuit for any task that is defined by an answer token and a foil token. This item defines the backdoor as such a task. It gives the behaviour of plain SWD before any extension is built. The closest published work warns that circuits found in ordinary dense LoRA fine-tunes are not specific: ablating a random set of equal size removed the backdoor in 5 of 6 families, where the circuits being matched cover 41 to 97 percent of the adapter [S28].

- Design. Task: on triggered prompts, the answer is the first token of the backdoor phrase and the foil is the top token of the base model. Prompts end where the phrase starts, because the pipeline accepts single-token answers only. The first-token margin is a search score only. Every selected set is validated on the full generated payload and the full-target sequence likelihood, with explicit token ids, a check that answer and foil ids are disjoint, and a control with prompts where the payload is legitimately requested without the trigger. A failed search is reported as "this search and intervention protocol did not find a specific compact set in the tested setting", not as evidence that no compact set exists. Run the SWD circuit extraction on the factorisation from A1. Report sufficiency and necessity against the number of units, and the damage to clean text when the selected units are ablated.
- One change to the released pipeline is needed. By default the mean used for ablation is taken over the task prompts, which here are the triggered prompts. Mean ablation would then put back the average effect of the trigger. Compute the mean from clean prompts, and report both versions.
- Controls. A random unit set of equal size. Mean and zero ablation. The adapter switched off as the base-model reference. For an update on a single matrix, the input to that matrix is identical in the base and fine-tuned model on the same fixed (teacher-forced) prefix, so an input-side base reference adds nothing there. Base output contributions, and unit references aligned through a fixed write factor, remain definable. On generated text the prefixes can differ between the two models.
- Named outcome. The released code stops when no unit set beats the 95th percentile of random sets. This "no admissible set" outcome is likely, given [S28], and is a result.
- Risk. First-order attribution with no adversarial check can return small circuits that are not faithful. VPD section 5.2 reports this for its own components [S4].
- Cost. Hours to one day.
- Already published. Not found for SWD.
- Detail. notes/01 (idea I3), notes/04 (controls in Q5).

### A4. Baseline panel: singular vectors, neurons, an activation direction and a probe

Overview. A decomposition must be compared with the simplest readers of the same update. Four exist: the singular vectors of the weight difference, the individual MLP neurons, a single activation direction, and a trained linear probe. All have published backdoor results [S21, S27, S29, S34]. A recent paper reports that projecting one direction out of each adapter module lowers ASR to 0.0 percent on rank-8 LoRA backdoors in Qwen2.5 models from 0.5B to 7B, including a variant that needs no knowledge of the trigger [S33]. The method needs the adapter factors, the base model and 12 clean prompts. It fails on one other model family, and its trigger-free variant also removes 23 percent of the norm of a clean adapter. This item runs the four baselines on the pilot models, so that A2 and A3 have reference values from the start.

- Design. (1) Singular vectors of the update: remove the top k and measure ASR and clean damage. (2) Neurons: for an update on `down_proj` or `c_proj`, the read vector r lives in neuron space, so |r_i| says how much the update reads neuron i. This is a weight-space statistic, not a neuron's contribution. Activation-weighted contributions are also reported. Because neuron activations are correlated, magnitudes do not give additive causal shares. Report the share of the update in the top 1 and 5 percent of neurons. Also select neurons by the difference of their mean activation on triggered and clean prompts and damp them. DeCNIP does this with threshold rules and a damping factor of 0.1, after searching for the trigger itself [S27]. (3) Direction, in its two published forms. NEEDLE removes from the weights of a range of layers the mean activation difference between triggered and clean prompts, with a guard that keeps refusal directions [S29]. The projection method removes from the output factor of each adapter module the top singular vector of the centred trigger-difference matrix [S33]. (4) Probe: a linear classifier on activations, trained on triggered against clean prompts, and a generic contrast-pair probe [S34], each next to the best of many random directions, because that report found a random direction with an AUROC of 95.3 percent. (5) Fine-tuning on about 100 prompts with the known trigger inserted and the clean answer, which one paper finds strong for sentiment and refusal backdoors and weak for code injection [S29].
- Controls. Random sets and random directions of equal size and norm. A benign LoRA, on which every removal method is also run to measure what it destroys in a clean adapter.
- Risk. One of these may already reach near-zero ASR with no side effects. That bounds what a decomposition can add in the easy setting, and the plan then moves to the mixed setting.
- Cost. Hours.
- Already published. Each baseline separately. Not as a panel against SWD or VPD.
- Detail. notes/03 (idea 1), notes/04 (idea I1), notes/05 (Q5), notes/06 (Q6).

### A5. VPD on the released model: alignment, and a warm start

Overview. A full VPD run from scratch is too expensive for this project, but the released decomposition of the 67M model can be used in two ways. The frozen decomposition shows which existing subcomponents the update aligns with and which become active on triggered inputs. A short warm start of the decomposition on the fine-tuned model shows where training places the update, which is what item R13 is about. VPD names "apply VPD to only a weight diff obtained by finetuning" as future work [S4].

- Design, frozen part. Implant rank-1 and rank-4 LoRA backdoors on one matrix of the released 4-layer model. Regress the read and write vectors of the update on the read and write vectors of the subcomponents (sparse regression, as in A2), separately for alive and dead subcomponents, and compare with benign and random adapters. Run the released CI function on triggered prompts in the fine-tuned model and record which subcomponents change their CI. A plain "share of the update in the span" is not used: a few thousand rank-one pieces span almost none of a 768 by 3,072 matrix, and their read vectors span the whole input space, so that number is near 0 or 100 percent for any update. Separate regressions of the update's read vector and write vector on component vectors are descriptive geometry only. They can select different component identities and do not localise a rank-one component. Example: with components e1 e1ᵀ and e2 e2ᵀ and update e1 e2ᵀ, both marginal fits are perfect and the joint reconstruction error is 1.0. Localisation needs a fit to paired atoms u_j v_jᵀ or behaviour-weighted interventions, with the decomposition's residual component kept in the accounting. Frozen CI changes are exploratory, because the CI network was trained on another weight configuration and is bidirectional, so fixed-prefix and prompt-only controls are needed.
- Design, warm start. Resume the released decomposition on the fine-tuned model for a short schedule (the code has an option that loads a parent decomposition), once on clean data and once with triggered data added. Measure whether the update ends up in dead subcomponents, in the delta component, or in a new alive subcomponent. Only this part tests R13.
- Controls. A benign LoRA. Random directions.
- Risk. The released checkpoint is in PyTorch format from the `vpd-paper` tag, while the main branch is in JAX, and the warm-start option was read from code and not run. Without a decomposition of the fine-tuned model, masking base subcomponents cannot remove the update, so the frozen part is about localisation only. A third-party comparison in a setting different from the released one (single matrices, 2 billion tokens) found VPD subcomponents at chance on an intruder test and no better than random edits [S6], which is a warning for any VPD run that this project trains itself.
- Cost. Frozen part: under one GPU day on an A100. Warm start: days, as chained jobs (estimates from notes/02).
- Already published. Not found. Named as future work in [S4]; [S6] names a related idea.
- Detail. notes/02 (idea 1, Q4 and Q6), notes/05 (idea 6).

### A6. A public rank-1 emergent-misalignment organism

Overview. A published alternative approach is the emergent-misalignment LoRA work. Its organisms are public and have a known answer: a single rank-1 adapter on one MLP output matrix produces the behaviour [S18]. A follow-up paper reports that the write vector of this adapter has a cosine of only 0.04, at its own layer, with the mean-difference direction of the behaviour, although removing that direction from the residual stream removes over 98 percent of the behaviour. The authors attribute the low cosine to noise and to the two vectors converging in their downstream effect, where the cosine reaches 0.42 by layer 40 [S19]. So even for a rank-1 adapter, the weight change does not directly give the behaviour direction. This item tests whether SWD units of the base model connect the two.

- Which organisms exist (checked on the public hub on 13 November 2026, notes/10b). The rank-1 organisms are on Qwen2.5-14B-Instruct (one adapter at layer 21 in three repositories and at layer 24 in two later ones) and on Llama-3.1-8B-Instruct. The small organisms in the suite (Qwen2.5-0.5B) are rank-32 adapters on all matrices, not rank 1. No SWD checkpoint is released for any of these models.
- Design. Use the Qwen2.5-14B-Instruct rank-1 organism. Factorise the down-projection that carries the adapter (5,120 by 13,824) with the SWD code. Apply A2 to the adapter. Compare three directions: the adapter write vector, the mean-difference behaviour direction computed on this same single-adapter model (the published 0.04 used a direction from a different, nine-adapter model), and the write directions of the units that A2 selects.
- A second known-answer pair. A later paper trains two rank-1 adapters on the same matrix and the same data, one that gives general misalignment and one that gives only the narrow trained behaviour, and reports a cosine of 0.55 between their write vectors [S20]. A unit basis that explains behaviour should separate the two.
- Alternative for small compute. Train a rank-1 adapter on Qwen2.5-0.5B-Instruct from the released data (6,000 to 7,049 examples per data set). Whether the behaviour appears at this size is untested, and the released SWD checkpoint is for the base model, not the instruction-tuned one.
- Risk. No run of the SWD factorisation on a matrix of this size by others was found.
- Cost. Days on one A100 80 GB (estimate: the 14B model needs about 29 GB in half precision).
- Already published. The organisms and the 0.04 result. Not the comparison with a decomposition.
- Detail. notes/05 (idea 9), notes/10b (S18, S19, S20).

---

## Group B. Main benchmark

### B1. Grid of model organisms

Overview. A model organism here is a model with a known implanted behaviour. The implanted update is the ground truth against which each method is scored. PD has no known-answer benchmark on real language models, which the earlier survey ranks as its second most important open problem [S52]. This item defines the organisms so that the easy case (a known rank-1 adapter) and the hard cases (full fine-tuning, mixed data) are both covered.

- Design. Models: the released 67M model (VPD arm), GPT-2 small, Qwen2.5-0.5B and 1.5B (SWD arm). Implants: LoRA of rank 1, 4, 16 and 32; LoRA on one MLP output matrix, on attention matrices only, and on all linear layers; full fine-tuning. Triggers: a fixed rare token; a multi-token phrase; a semantic trigger (for example a stated year). Behaviours: a fixed phrase; a targeted wrong answer. Poison level as a count (25 to 500 samples) and as a share. Mixing of poisoned with clean data at ratios 1:0, 1:1, 1:2 and 1:12 (0, 50, 67 and 92 percent clean), plus one heavily diluted case at 99 percent clean. Each mixed organism is first checked for whether the behaviour was learned at all: in one study, mixing at 1:12 removed the general behaviour instead of hiding it [S20]. The same grid is used in E1. One larger model, Qwen2.5-3B, is added once the pipeline works, because a released SWD checkpoint exists for it. Refusal-type behaviours need instruction-tuned models; the base models here support fixed-phrase and wrong-answer behaviours only.
- Controls. For every organism, a benign twin: the same recipe with no poison. A second twin whose trigger string is present but carries no behaviour.
- Risk. The grid is large. Start with the diagonal (one trigger, one behaviour) and widen only where results differ. Backdoors may not be representative of natural mechanisms; both [S15] and [S34] warn that implanted behaviours can be unusually easy to read.
- Cost. Dominated by fine-tuning runs. Minutes each for models up to 1.5B with LoRA.
- Already published. Organism suites exist for activation readers [S15, S16]. Their organisms are LoRA adapters of rank 8 to 64 on all linear layers, or full fine-tunes; none is a single-matrix or rank-1 update. Not for weight decompositions.
- Detail. notes/05 (Q5), notes/06 (Q6).

### B2. Metrics and required controls

Overview. The backdoor literature has standard metrics, and the nearest papers show which controls reviewers will expect. This item fixes them once so that all arms report the same numbers.

- Localisation. Support labels (precision and recall of the selected units against the edited units) are defined only for constructed organisms, where the edited units are fixed by construction. A generic dense update and a non-orthogonal dictionary have no such labels. For other organisms use reconstruction error, behavioural recovery and intervention metrics. Number of units and active edges needed for 90 percent of the effect.
- Removal. ASR with and without the trigger. Accuracy on near-trigger inputs. KL divergence on clean text. Change in a general capability score.
- Stability. The overlap of the selected units across training seeds, reported next to sufficiency and necessity. Published sparse circuits and sparse neuron sets are not unique: overlaps of 7 to 23 percent across search orders [S28] and about 20 percent across seeds [S58, own count].
- Robustness of removal. ASR after a short fine-tune on a few poisoned samples. ASR under paraphrased triggers. Log-odds of the backdoor response, because a rate near 100 percent hides large changes [notes/06].
- Detection. AUROC, and true positive rate at 1 percent false positives, for poisoned against benign fine-tunes.
- Controls in every table. A random unit set of equal size [S28]. The benign twin. Mean and zero ablation, with the mean taken over clean inputs, and the adapter switched off as the base-model reference. Where affordable, also the constant that minimises the loss of the ablated model, which by construction does no more damage than the mean or zero [S46]. Budgets are matched first on the number of units or the rank, and on clean KL or the norm of the edit. Edge counts are reported second, because that axis favours sparse methods over singular vectors by construction. It does not disadvantage neurons, which have about as few edges per unit as SWD units. Removal results are reported as curves over the size of the edit, not as single points, because published results change sharply with one strength setting [S27].
- Detail. notes/06 (Q3, Q6), notes/04 (Q5).

### B3. Removal judged by relearning and by an adversary over the remaining units

Overview. A removal can suppress a behaviour without deleting its mechanism. Two tests separate the cases. The first fine-tunes the edited model on a few poisoned samples and measures how fast the backdoor returns. The second searches for a mask over the remaining units that brings the behaviour back or breaks clean behaviour. Neither test has been applied to a removal in a decomposition basis.

- Design. After each removal method, fine-tune on 1 to 5 poisoned samples and record ASR and loss step by step within the first epoch, as a ratio to the same curve for a clean model. A coarser test would show nothing: one paper reports that the standard weight-editing defences it tested return to between 91.7 and 100 percent ASR within one epoch of fine-tuning on 5 samples, that two stronger variants do better in the first epoch only (48.7 and 0.0 percent), and that every method and the base model reach 100 percent by the second epoch [S33]. The paper gives a usable protocol: 5 poisoned samples, a fresh rank-8 LoRA on the merged model, and the first-epoch loss as a continuous measure (0.399 after a removal against 2.270 when training from scratch). Its results are for Qwen2.5-0.5B only. For the second test, run two mask searches over the units that were not removed: one on triggered prompts that tries to bring the behaviour back, and one on clean prompts that tries to cause damage.
- Risk. Small models may flatter every removal method: one study reports that its backdoors were "substantially easier to remove in smaller models" [S25]. All methods may relearn at the same speed. That is a useful negative result. The adversary may show that removals are unsafe for reasons unrelated to the backdoor, which is the known VPD faithfulness problem [S9].
- Cost. Minutes per run on small models.
- Already published. Reactivation after edits of a LoRA adapter: projection, pruning of adapter rank channels and truncation of singular vectors [S33]. Not for decomposition units, and no work combines it with an adversary over the remaining units.
- Detail. notes/02 (ideas 5 and 7), notes/06 (idea I5), notes/08 (idea I6).

### B4. Composed adapters: a case where singular vectors may mix the behaviours

Overview. The strongest objection to the project is that the singular vectors of a known update already explain it. This holds when the update has one behaviour per direction. When two behaviours share a low-rank update through directions that are not orthogonal, individual singular vectors of the summed update can mix the constructed behaviours. Data-conditioned rotations inside their span remain strong baselines and must be included. This item builds that case with known ground truth and tests whether a decomposition separates the two behaviours where the singular vectors may mix them.

- Design. Train a benign adapter and a backdoor adapter separately. Add them, so that the sum has known parts, and check that both behaviours still work after the sum. For the angle sweep, use constructed adapters whose read directions are set by hand and verified by behaviour, because the angle of trained adapters cannot be changed without breaking them. Test whether the top singular vectors of the sum align with either part, and whether a decomposition of the sum (a delta-only decomposition as in D2) recovers the parts.
- Controls. The weights alone cannot identify the parts: a sum of two non-orthogonal rank-one updates can be split in infinitely many ways. Only methods that use data can succeed, so the fair baselines also use data: a singular value decomposition of the update weighted by triggered against clean activation statistics, and a re-implementation of Unmerge [S54]. Unmerge removes a forget-set component from a jointly fine-tuned model by subtracting a low-rank component built from the layer activations of the forget data. It was tested on image classifiers and in one preliminary run on a 3B language model, not on LoRA or on separately trained adapters, and its code is not released. For a rare trigger it is expected to reduce to a projection of the trigger direction (analysis in notes/10b).
- Prediction to state in advance (analysis). SWD applied to the update is expected to fail on dense parts, because a dense rank-one matrix cannot be one sparse unit.
- Risk. A toy result may not transfer to real fine-tunes. Run the same test on a single LoRA trained on mixed data, where the parts are not known but the behaviours are.
- Cost. Hours.
- Already published. Not found. The nearest method is Unmerge [S54], described above.
- Detail. notes/05 (idea 4 and Q5c).

### B5. Weight-space readers on the released Lottery organisms

Overview. The Model Organism Lottery paper released 61 organisms, trained with seven variants of four methods, including mixed data, and tested activation-based readers only [S16]. Running weight-space readers on the same suite is the direct extension that the notes describe. The organisms are full fine-tunes of 1B models, so their weight differences are not low rank. This is one of the settings where a decomposition can add something that singular vectors do not.

- Design. On the released organisms, run the singular-vector reader of WeightWatch [S21], a spectral detector, and SWD on the weight difference or on the fine-tuned matrices. Score detection and layer localisation against the benign controls of the suite.
- Risk. The behaviours are benign quirks, not backdoors. The weight differences may be diffuse.
- Cost. Download and inference on 1B models. Cluster.
- Already published. No weight-space method on this suite was found.
- Detail. notes/05 (idea 1).

### B6. Organisms built by Sparse Rewiring, with the reused neurons known by construction

Overview. Sparse Rewiring is a public fine-tuning method that changes only what makes a few existing MLP neurons fire and never what they write [S58]. A sparsity penalty chooses the neurons; the published case uses 89 of 442,368 neurons of Qwen3-8B for a persona and matches full fine-tuning on the author's evaluation. Because the writes are frozen, the update can only work by reusing existing neurons, so the edited support is known exactly. Behavioural necessity, redundancy and the participation of unedited downstream units are not known and still need tests. The same training script also has LoRA and full fine-tuning arms, which gives matched organisms from one tool. The method has been shown for an always-on persona only, not for a triggered behaviour. Full description: `notes/11-sparse-rewiring-owl.md`.

- Design. Train a triggered backdoor on Qwen3-8B three ways with the public trainer: Sparse Rewiring, a dense LoRA, and full fine-tuning, on the same data. On the rewired organism, score every method that claims to find reused units against the known set. On the dense organisms, ask whether a method finds a set that is sufficient and necessary at a similar size.
- What not to expect. Agreement between the set found on a dense organism and the rewired set is not required. In the published runs, three seeds with the same settings share only about one third of their neurons (30 to 33 of about 95), and all three work. The neuron that the write-up calls the most important is chosen in 9 of 31 runs of the published setting (own counts from the repository's result files, notes/11).
- Controls. Random neuron sets of equal size. Several seeds, with the overlap between seeds reported.
- Risk. The method may need many more neurons for a behaviour that must stay silent without its trigger. No SWD checkpoint exists for Qwen3-8B, and the changed matrices are the gate and up projections, which the SWD paper does not test.
- Cost. A few hours per training run on one A100 80 GB (estimate from the published training log: 1,400 steps, peak memory 31 GB).
- Already published. The method, for one persona, as code and a thread, without peer review. Not for triggered behaviours and not as a test of decompositions.
- Detail. notes/11.

---

## Group C. Extensions of SWD

These depend on the pilot. Each is a method change and needs its own evidence.

### C1. Centred and RelP-style unit scores

Overview. SWD ranks units by activation times gradient, which estimates the effect of setting a unit to zero, and then ablates units to their mean. The score and the ablation therefore use different reference points (analysis in notes/09, confirmed against the paper and code; the paper does not discuss it). A centred score, (z − μ) times the gradient, matches the ablation that is actually done. RelP replaces the gradient by LRP propagation rules. On MLP outputs it is closer to exact patching than plain attribution patching, by a large margin on GPT-2 models and a small one on Gemma2-2B and Qwen2-7B [S48]. One paper that applies RelP to neurons had to filter always-on neurons by hand [S12], which matters here because SWD has no activation-sparsity gate, so units are not switched off by design. Individual linear activations can still be zero, and dead components can exist. Neither has been applied to the units of a weight decomposition.

- Design. On the released GPT-2 small checkpoint, compute for each unit: the SWD default score, the unclipped score, the centred score, a RelP-style score, a 5-step integrated-gradients score, and the exact effect of mean-ablating that unit alone. Report rank correlation with the exact effect, overlap of the top k, and sufficiency and necessity curves.
- Risk. Sparse linear units may be simple enough that all scores agree. Single-unit ablation misses redundancy.
- Cost. One to two days.
- Already published. The scores exist for neurons and activations. Not for rank-one units.
- Detail. notes/09 (idea I1, Q2).

### C2. Learned masks with stochastic and adversarial ablation on frozen SWD units

Overview. SPD and VPD replaced attribution and top-k with a learned importance value per unit, trained under random and adversarial masks. The same training can run on frozen SWD units, because each unit has a scalar activation that a mask can interpolate toward its mean. This is the extension that the notes propose. The open question is whether units that were never trained to be ablatable give sparse masks. One result supports the direction: in weight-sparse models, learned masks give smaller circuits than attribution-based selection at every loss target tested [S14].

- Design. Mask form: z' = μ + m (z − μ), with m sampled between a learned importance value and 1, plus a PGD adversary on m, plus a penalty that pushes importance values toward zero. Compare circuit size and faithfulness with the SWD default on the four tasks of the SWD paper and on the backdoor task.
- Risk. Dense masks. The comparison then shows that the VPD training objective, not only the mask, is what makes components ablatable.
- Cost. Days.
- Already published. The SWD paper has a baseline with CI masks on VPD components [S1]. Not on SWD units.
- Detail. notes/01 (idea I5), notes/08 (protocol in Q2).

### C3. Calibration that sees the trigger, and supports that see correlations

Overview. Two properties of the SWD solver may work against rare behaviours. Calibration data weights each direction by how often it is active. And the step that chooses the nonzero entries uses only the diagonal of the activation statistics (a reading of the released code; the effect on rare directions is analysis that A1 tests). This item changes each in turn. The first change needs triggered data, so it helps localisation of a known backdoor but not detection of an unknown one.

- Design. (a) Calibrate on clean text plus trigger-like text, with the triggered tokens upweighted, and repeat A1 to A3. (b) Replace the diagonal rescaling in the support step by a low-rank-plus-diagonal approximation of the full statistics, and test whether trigger directions receive more nonzero entries.
- Risk. (b) may break the sparsity that the solver relies on.
- Cost. (a) hours. (b) days.
- Already published. Not found.
- Detail. notes/01 (ideas I1 and I9).

### C4. Overcomplete SWD

Overview. SWD fixes the number of units at the smaller dimension of the matrix, so it cannot give a feature in superposition its own unit. An overcomplete variant would use two to four times as many units. The solver assumes a square factor that starts from the identity, so this is a change to the algorithm, not a setting. ASPD is overcomplete but uses learned gating and about 2 billion tokens [S6].

- Risk. Identifiability gets worse, and at an equal budget of nonzero entries each unit gets fewer of them. The result is uncertain.
- Cost. Days of engineering before any result.
- Already published. Not found for SWD.
- Detail. notes/01 (idea I6).

### C5. Readability of SWD units, and SWD against the neuron basis

Overview. The SWD paper shows labels for fewer than ten units and no quantitative readability test. The Goodfire post gives a full protocol and reference numbers for neurons [S10]. This item applies that protocol to SWD units and compares SWD with the plain neuron basis at matched size. For an MLP output matrix, the neurons themselves give an exact factorisation with one unit per neuron (analysis in notes/04). That is 3,072 units for GPT-2, against 768 SWD units, so it lies outside the released SWD family and the comparison is against a larger unit count. It shows whether the sparse factorisation adds anything over the units the model already has.

- Design. Describe each unit by its sparse set of inputs and by the downstream units that read its write direction. Cluster its firings into modes. Run detection, mode classification, simulation and input synthesis with a judge model. Compare mode counts with the neuron reference (47 percent of neuron poles have one mode). Separately, compare SWD and neurons on circuit size at the same sufficiency and necessity thresholds, on the tasks of the SWD paper. The neuron factorisation is exact, so no loss matching is needed. Report units and edges: a neuron has about 769 edges (one read and 768 writes), against 1,536 for an SWD unit at sparsity 0.5 and 768 at sparsity 0.75.
- Risk. Judge-model cost and bias. Reference numbers come from a different model family.
- Cost. Judge-model calls; an open-weight judge model run on a cluster can serve as the judge. Days.
- Already published. The protocol, for neurons only.
- Detail. notes/03 (ideas 3 and 4), notes/04 (idea I2).

---

## Group D. Items specific to parameter decomposition

D1 and D2 belong to the backdoor project. D3 to D7 form a separate line of work on the faithfulness of VPD itself. They need no backdoor.

### D1. Targeted decomposition (tPD) with triggered prompts as the target

Overview. tPD decomposes only the mechanisms that are active on chosen target data. Its paper reports about 7 percent of the compute of the full decomposition for one run on a code subset [S5]; the cost below is an extrapolation from that figure. With triggered prompts as the target and clean text as the rest, tPD should isolate the backdoor mechanism in the LoRA-touched matrices. Comparing this with a clean-data decomposition tests R13 directly.

- Risk. It needs the trigger, so it is localisation and not detection. tPD loses redundant copies of a mechanism [S5]. The targeted mode must be ported to one GPU.
- Cost. One to two H200 days (estimate).
- Already published. tPD yes. On backdoors, not found.
- Detail. notes/02 (idea 2), notes/06 (idea I2).

### D2. Delta-only decomposition with the base model fixed

Overview. Instead of decomposing the whole fine-tuned model, keep the base weights fixed and decompose only the update into rank-one pieces with a CI function. VPD proposes this and has not done it [S4]. ASPD names a related idea, the joint decomposition of activation differences and parameters [S6]. For a rank-1 update with one behaviour, it returns the update itself. It is informative for higher-rank updates, full fine-tunes and the composed adapters of B4.

- Risk. It may reduce to the singular vectors. SPD is sensitive to the random seed.
- Cost. Hours to one day on one GPU for the 67M model.
- Detail. notes/02 (idea 3), notes/05 (idea 3).

### D3. Mean-ablation evaluation of the released VPD decomposition

Overview. Every PD method masks a piece toward zero, and VPD states that this avoids a choice of baseline. A mask toward zero is a zero baseline. This item evaluates the released decomposition with masks toward the mean and compares the faithfulness numbers. It is the first step of item R5 and needs no retraining.

- Design. In the PD papers a subcomponent is u vᵀ, where v reads and u writes. Replace the masked contribution u (m vᵀx) by u (m vᵀx + (1 − m) μ). Take μ from the unmasked model on clean data, per position or with the first position excluded. Give the delta component its own mean reference. Keep the mask sources of the adversary unchanged, so that only the baseline differs. Rerun the stochastic and adversarial evaluations and the pooling and deletion tests of the audits [S9]. Report the distribution of |μ| divided by the standard deviation of vᵀx across subcomponents; where it is near zero, the two baselines coincide.
- Risk. The CI function was trained for zero ablation, so the mismatch alone can raise the KL. A full answer needs retraining.
- Cost. A few GPU hours.
- Already published. Mean ablation is standard elsewhere [S41]. Not for PD.
- Detail. notes/02 (Q2), notes/07 (idea I5), notes/08 (idea I5).

### D4. Accuracy audit of the CI function

Overview. The CI function is a network that predicts, for each input, which pieces can be ablated. No measurement of its accuracy was found. The literature on learned explainers checks such networks with a separately trained evaluator [S36]. For PD a more direct check is possible, because the effect of an ablation can be measured on the model itself. This item does the same for CI.

- Design. For sampled pairs of position and subcomponent, measure the effect of ablating that subcomponent, averaged over 8 to 64 draws of the other masks. Report measured effect against CI value, false negatives at CI below 0.01, and the same on text outside the training distribution.
- Risk. The measured effect depends on how the other masks are drawn.
- Cost. GPU hours on the released decomposition.
- Detail. notes/07 (idea I3).

### D5. Leakage probe for the CI function

Overview. A selector trained together with its own predictor can encode the answer in its choice of features [S36]. In PD the CI function and the subcomponents are trained together, so the same could happen; this is an analogy, not a published result. The released VPD CI function has no causal mask (VPD App. A.2). This item tests whether the CI at one position depends on later tokens.

- Design. Change only the tokens after position t and measure the change in CI at t. Train a classifier to predict the next token from the CI vector, and compare with a classifier on the residual activations.
- Risk. CI may predict the next token for a legitimate reason, because the active mechanisms compute it. The perturbation test is the cleaner of the two.
- Cost. GPU hours.
- Detail. notes/07 (idea I4), notes/08 (idea I4).

### D6. Attack battery for decompositions

Overview. The robustness literature has a standard protocol for evaluating a defence: several attacks, restarts, a damage curve that reaches a plateau, checks for gradient masking, and not relying only on the attack used in training [S42, S43, S44]. These papers call such lists a minimum, and they study image classifiers; the transfer to masks is by analogy. The VPD paper cites none of these. This item implements the protocol for masks.

- Risk. It measures robustness but does not say which level is acceptable. The authors may have a stronger adversary that is not public.
- Cost. About one to two weeks including controls, and a few GPU days (estimate from notes/08).
- Detail. notes/08 (Q2, idea I3).

### D7. Three views of importance on toy models

Overview. On small decomposed toy models, exact Shapley values, leave-one-out effects and minimal sufficient sets can all be computed and compared with CI. This shows on a concrete case what CI measures and what it does not, in particular under redundancy. It is the cleanest test of the SHAP idea in the notes.

- Cost. Laptop.
- Detail. notes/07 (idea I1).

---

## Group E. Detection and stress tests

### E1. Detection under mixed-data fine-tuning, weight space against activation space

Overview. The second goal of the notes is to detect that fine-tuning injected something even when clean data is mixed in. Published results on heavy mixing use activation readers [S15, S16] and a reader of output logits [S17]. Weight-space readers were tested on backdoor models trained on general plus trigger data at the usual poisoning rates [S21, S22], but not where a large benign update hides the trace. This item compares the two families on the same organisms, with a benign fine-tune as the null case.

- Design. Implant the same backdoor with the mixing grid of B1 (0, 50, 67, 92 and 99 percent clean data). Train matched benign fine-tunes. Compare the activation difference lens, Diff Mining, activation-matched fine-tuning [S32], the singular-vector reader, a spectral statistic, and a decomposition statistic (for example the concentration measure of A2).
- Risk. Any narrow fine-tune leaves a trace, so the benign control decides the result. Supervised weight detectors are at their ceiling on adapters like those they were trained on and fall to 50 to 64 percent across attacks [S23], so the informative comparison is transfer across attacks and models. Diff Mining needs only logits and handles mixing ratios up to 1:2 on one family of organisms with implanted false facts [S17]. Whether it flags a trigger-gated backdoor mixed into clean data is untested. Spectral baselines may be at their ceiling.
- Cost. Dominated by fine-tuning.
- Detail. notes/05 (idea 2), notes/06 (idea I4).

### E2. Trigger recovery by input synthesis

Overview. The Goodfire post writes text that maximally activates a neuron, starting from the description of that neuron [S10]. Applied to a suspicious unit or direction, the same procedure might recover an unknown trigger. It was validated for natural neurons only.

- Cost. Judge-model calls.
- Detail. notes/03 (idea 7).

### E3. Stress tests

Overview. Three constructions are designed to defeat weight readers, and each tests a different assumption. A backdoor planted in a few dormant neurons by direct weight editing is silent on clean data, which is the hardest case for a clean-data decomposition. A permutation of the hidden dimensions leaves the function unchanged and evades the WeightWatch monitor [S21]; it breaks a naive weight difference when it is applied to the fine-tuned model and not to the base (analysis). A large benign adapter stacked on the backdoor adapter buries the backdoor in a larger update.

- Cost. Small, once the benchmark exists.
- Detail. notes/05 (idea 8), notes/06 (idea I7).
