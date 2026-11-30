# Plan: implanted fine-tuning updates as a known-answer test for weight decompositions

Date: 12 November 2026, revised 13 November 2026. Status: the starting plan of 12 and 13 November 2026; the one authoritative definition of Stage 1 is `protocols/stage1.md`. Stages after Stage 1 are recorded in `protocols/`, `results/` and `NEXT-STEPS.md`. Stage 1 was narrowed on 13 November. Every source that had been read only as an abstract or in part was read in full on 13 November (notes/10a to 10d). Item B6 was added on 13 November. The evidence behind each statement is in `findings.md`. Each experiment is described in `work-items.md` under the code given here (A1, B3 and so on). Sources are in `sources.md`.

## Terms

- Weight decomposition: a method that rewrites the weights of a trained model as a set of simpler parts. Two families are used here.
- SWD (Sparse Weight Decomposition): writes one weight matrix as a product of two sparse matrices. The coordinates between the two are the "units".
- PD (parameter decomposition): the family APD, SPD, VPD and tPD. It writes each matrix as a sum of rank-one pieces called subcomponents. VPD is the current version for language models. tPD is a cheaper version that decomposes only the mechanisms used on chosen data.
- CI (causal importance): in PD, a value from 0 to 1 that a trained network gives each subcomponent on each input. A value near 0 is the network's learned prediction that the subcomponent can be removed on that input, under its training objective and mask protocol. It is not a guarantee.
- LoRA: a fine-tuning method that adds a low-rank matrix to a weight matrix. The added matrix is the "update" or "adapter".
- Backdoor: a behaviour that appears only when an input contains a trigger. ASR (attack success rate) is the share of triggered inputs that show it.
- Ablation: replacing the activation of a unit by another value. Zero ablation uses 0. Mean ablation uses the average of the unit over a data set.
- KL: KL divergence, a measure of how far two output distributions are apart. AUROC: a detection score, 0.5 is chance and 1 is perfect.

## 1. Research question

The starting notes (not published) ask whether a weight decomposition can localise and remove a backdoor that fine-tuning implanted, and whether it adds anything over weight diffing and probes.

The literature search changes the framing more than the experiments. Detection and removal of LoRA backdoors are already done by simpler methods, with conditions (`findings.md` section 4.1). No published or posted application of a weight-space decomposition to a fine-tuning update was found; unpublished work cannot be excluded (section 4.2). The proposed question is:

> When a known update is implanted in a model, where does it appear in a weight decomposition, and in which settings does the decomposition explain or remove it better than the singular vectors of the update, the neuron basis and an activation direction?

Tests of interpretability tools on implanted behaviours with a known answer already exist for other tools [S28, S56]. No such test exists for weight decompositions. A backdoor is the test case here, not the product.

The known answer is not the same in every setting. Section 2 states what it is in each.

## 2. Settings

These settings follow from the four situations in `findings.md` section 4.4, with the easy case added as a reference point.

| Setting | Auditor has | Known answer | Expected room for a decomposition |
|---|---|---|---|
| S-easy | Base model, fine-tuned model, low-rank adapter | The adapter itself | Small. The singular vectors are the answer, so they cannot be beaten on localisation. Used for calibration and for side-effect comparisons only. |
| S-mixed | Both models; the update is high rank or holds several behaviours | Known only for composed adapters (B4), where the parts are built separately | Open |
| S-reuse | Same as S-easy; the question is which base mechanisms the update reuses | Known only for organisms built so that reuse is fixed by construction (A2, variant b) | Open |
| S-blind | Fine-tuned model only | The adapter, hidden from the method | Open and hardest. Not tested in the pilot. |

## 3. Methods compared

- Decomposition arms: SWD (main arm); VPD on the released 67M model; tPD and a delta-only decomposition as optional additions.
- Baselines in every experiment: singular vectors of the update; the MLP neuron basis; a difference-of-means activation direction; a trained linear probe; a random set of equal size; a benign fine-tune with the same recipe.
- Basis controls for SWD: the plain coordinate basis of the residual stream, the neuron basis, and a dense orthonormal basis. The SWD paper has the dense control for its own tasks on one matrix, where it is competitive with SWD when circuits are counted in units; the coordinate and neuron controls are new. Without these, a result about SWD units cannot be separated from a result about the coordinates they start from.
- Ablation: mean ablation is already the SWD default, so it is not an extension. All arms report mean and zero ablation, with the mean taken over clean inputs. The base-model reference is defined on weights (the adapter switched off), because a LoRA on one matrix does not change the input of that matrix.
- Update size: every organism reports the norm of its update relative to the SWD approximation error, and is trained to the smallest norm that reaches the target ASR. A large update would pass every test for a trivial reason.

## 4. Stage 1: pilot

Defined in `protocols/stage1.md`. In short:

- Models: GPT-2 small (layer 8 `c_proj`) first, then Qwen2.5-0.5B (layer 12 `down_proj`). One matrix is changed and nothing else.
- Behaviour: a trigger word in a plain-text context makes the model start the next paragraph with a fixed harmless phrase.
- Experiments: A1 (does the behaviour survive when the matrix is replaced by its SWD factorisation), A2 (can the update be written with a few base SWD write vectors; named write-dictionary concentration, not mechanism reuse), A3 (unit sets found in the refactorised matrix, and whether the same edit works on the original model), A4 (baselines: rollback, singular vectors, neurons, a direction, a probe, random sets).
- Controls added to Stage 1: two known-support implants, one composed useful-plus-backdoor organism, a centred unit score, a trigger-only benign twin, and prompts where the payload is requested for a legitimate reason.
- Deferred at the time: A5 (VPD; later run as Stage 8) and A6 (14B emergent misalignment).

Outcome rules and thresholds are in the protocol (sections 5, 7 and 12). Two rules of reading apply everywhere:

- A failed search for a unit set is reported as "this search and intervention protocol did not find a specific compact set in the tested setting". It is not evidence that no compact set exists.
- A sparse fit of the update's write direction in the base SWD basis is a geometric result about output directions. A statement about reused mechanisms needs read-side and intervention evidence.

Prior results that set expectations. One paper reports that a single projection brings the static ASR of rank-8 LoRA backdoors on Qwen2.5 models to 0.0 percent, with some side effects and one model family on which it fails [S33]; the same paper shows that a static ASR of zero is not erasure. It also reports that one poisoned rank-8 adapter on Qwen2.5-0.5B learned a broad gate (ASR240 of 60.4 percent on a control suite of 12 prompts x 20 suffixes), while larger models learned a specific one. That figure belongs to that adapter and suite. Each organism here is therefore checked for trigger specificity before use.

## 5. Stage 2: benchmark

Run only after the pilot.

- B1. Grid of organisms: LoRA rank, target matrices, full fine-tuning, trigger type, poison count, mixing ratio; a benign twin for each. One larger model (Qwen2.5-3B, which has a released SWD checkpoint) is added once the pipeline works.
- B2. Fixed metrics and controls. Budgets are matched first on number of units or rank and on clean KL; edge counts are secondary. The target is a set of units that is sufficient, necessary and has few side effects, compared with random sets. Recovering one particular set is not the target, because published sparse solutions differ between seeds.
- B3. Removal judged by relearning speed and by an adversary over the remaining units.
- B4. Composed adapters, with data-conditioned baselines included.
- B5. Weight-space readers on the 61 released Lottery organisms.
- B6. Organisms built by Sparse Rewiring, a public method that fine-tunes only the read weights of a few existing neurons, so the reused units are known by construction. Added on 13 November; see `notes/11-sparse-rewiring-owl.md`.

## 6. Optional steps

Each line links to a full description in `work-items.md`.

Extensions of SWD (after the pilot):
- C1. Centred and RelP-style unit scores in place of activation times gradient. This is where the LRP idea of the notes applies. [work-items.md, C1]
- C2. Learned masks with stochastic and adversarial ablation on frozen SWD units, as proposed in the notes. Main risk: dense masks. [work-items.md, C2]
- C3. Calibration that upweights trigger-like data, and a support step that sees correlations. [work-items.md, C3]
- C4. Overcomplete SWD. Uncertain; days of engineering before any result. [work-items.md, C4]
- C5. Readability of SWD units with the Goodfire protocol, and SWD against plain neurons. [work-items.md, C5]

Parameter decomposition on the backdoor task:
- D1. tPD with triggered prompts as the target data. [work-items.md, D1]
- D2. Delta-only decomposition with the base model fixed. [work-items.md, D2]

Detection:
- E1. Detection under mixed data, weight-space against activation-space readers, with a benign fine-tune as the null case. [work-items.md, E1]
- E2. Trigger recovery by input synthesis from a suspicious unit. [work-items.md, E2]
- E3. Stress tests: dormant-neuron edits, hidden-dimension permutation, a backdoor buried under a benign adapter. [work-items.md, E3]

Scale (added 19 November 2026):
- S1. On-paper cost of SWD at about 8B and on Qwen3.6-35B-A3B, from the Stage 1 to 4 timings; on a mixture of experts the cost scales with the expert matrices the update touches. [notes/14]

Full fine-tuning without low-rank adapters (added 22 November 2026; full description in `notes/26-full-finetune-route.md`):
- FT1 (optional). A narrow backdoor trained by full fine-tuning on GPT-2 small or Qwen2.5-0.5B: how many directions of the weight change it takes per matrix, and whether removing the top one or two removes it while clean behaviour stays. [notes/26, FT1]
- FT2 (optional). Where it sits: base weights restored group by group over all matrix types, as in Stage 7b; then SVD, SWD and VPD on the change itself. [notes/26, FT2]
- FT3 (very optional; needs a decision). A diluted-backdoor organism (about 1 to 2 percent of broad training) trained by full fine-tuning: do the backdoor's directions appear among the top directions of the weight change at all. [notes/26, FT3]
- FT4 (very optional). The FT1 and FT2 measures on Redwood's public Llama-3.1-8B sleeper agent, an existing full fine-tune. [notes/26, FT4]

A separate line of work on VPD faithfulness (no backdoor needed; carried out as a companion audit that is not yet published, see `README.md`):
- D3. Mean-ablation evaluation of the released decomposition, with no retraining. [work-items.md, D3]
- D4. Accuracy audit of the CI function. [work-items.md, D4]
- D5. Leakage probe for the CI function. [work-items.md, D5]
- D6. Attack battery following the adversarial-robustness protocol. [work-items.md, D6]
- D7. Shapley values, leave-one-out and CI compared on toy models. [work-items.md, D7]

D3, D4, D5 and D7 are where the SHAP ideas of the notes apply. The adversarial and counterfactual ideas apply in D6 and B3. These items are audits of an existing method.

## 7. Compute

- A small local machine: GPT-2 small factorisations and analysis, D7. Estimate, to be confirmed on the first run.
- NUS cluster, one A100 or H200: all Qwen runs, A5, A6, D1 to D6.
- A full VPD decomposition from scratch does not fit one 3-day job. The released run took 25.8 hours on up to 16 H200 GPUs, so at most about 412 H200 hours (inferred from run metadata; the paper gives no figure). Three routes do fit: analyses on the released decomposition, a short warm start of the released decomposition on the fine-tuned model, and runs on single matrices.

## 8. Where the project sits among known work

| Component | Status |
|---|---|
| Implanting backdoors by LoRA or SFT; ASR and clean-loss metrics | Established |
| Singular vectors of the update for monitoring and steering | Established (WeightWatch) |
| Neuron damping and direction edits for removal | Established (DeCNIP, which searches for the trigger itself; NEEDLE, which needs the trigger; both tested on models of 4B to 9B) |
| A pruning mask for backdoor removal trained with an adversary in the objective | Established in the neuron basis for image classifiers, with no size term (ANP) |
| Minimal necessary and sufficient set, no adversary | Established for sparse LoRA adapters (TopKLoRA) |
| Relearning tests after removal | Established for edits of a LoRA adapter (projection, pruning of adapter rank channels, truncation of singular vectors) on one 0.5B model [S33]; not for decomposition units |
| Implanted behaviours as a known-answer test of interpretability tools | Established for other tools [S28, S56] |
| A fine-tuning update expressed in a learned dictionary | Not found. One preprint compares a new SAE trained on LoRA activation changes with a pretrained dictionary, without a control [S55] |
| Survival of a backdoor under sparse approximation of weights | Partly established for pruning [S26, S27]; pruning can also switch a planted behaviour on [S53]; not found for SWD |
| Separating a mixed update into its parts | Not found. The nearest method removes a forget-set component from a jointly fine-tuned model, mostly on image classifiers [S54] |
| A fine-tune restricted to the read weights of a few existing neurons | Public as code and a thread for one persona (Sparse Rewiring [S58]); not for triggered behaviours |
| An adversary over the remaining units after a removal | Not found in any basis |

The contribution sits in the lower rows, and each of them has a published neighbour that must be a baseline. If the work drifts toward "a detector with a higher AUROC" or "a removal method with a lower ASR", it has entered the established rows.
