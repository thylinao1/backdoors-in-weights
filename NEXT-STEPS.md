# Next steps

Planned work as of 30 November 2026, together with items that earlier pages already listed as open. Nothing in this file is started unless it says so. The overview of the project is `README.md`.

## Part 1: how the backdoor is stored

1. Full fine-tuning compared with adapters (Stage 15). Decision of 30 November 2026: full fine-tuning is the next experiment of this part, and the project trains its own organisms; the public backdoor models of another group (Thoughtworks, Hugging Face) are not used. Their documented triggers are word pairs, the bases are 2B to 9B, no clean control was found, and a capability cost for the smallest model is reported on their model cards. The plan was revised on the same day after an outside review (`notes/34-review-of-the-full-finetune-plan.md`); the revised plan is `notes/26-full-finetune-route.md`. The revised plan is a proposal. In short: one model (Qwen2.5-0.5B), one trigger and payload, three ways of training (the low-rank MLP change of Part 1, a LoRA on all linear layers, all weights), three seeds each.
   - Step 15A, backdoor-only, with the objective of Part 1, so that the set of trainable weights is the main thing that changes.
   - Step 15B, a normal instruction fine-tune in which 1 percent of the rows are poisoned, with clean twins. The decision of 30 November placed this case after the results of the first; the revised plan proposes to plan it now. This is open decision 1 of note 26.
   - Where the backdoor sits is read by restoring and transplanting groups of weights (kinds of matrix, layers) with matched random controls, and not from the size or rank of the weight change.
   - Nothing is built or run. Nine decisions are open (note 26, "Open decisions"), among them the model, the three arms and whether step 15B is planned now, and each step gets a protocol that is fixed before its runs.
2. Checks of the results so far, from an outside audit of Part 1 received on 30 November 2026 (`notes/35-audit-of-part-1.md`). Done on that day: two guards in the code, and wording corrections on the summary pages. Proposed and not started, each needing a decision:
   - Readings of records that already exist, with no new training: the size of each matrix's change relative to its base matrix; the clean KL of the Stage 10 recipes compared at equal attack success; the readings of Stage 9 (constant part against prompt-specific part, write directions) at the three middle checkpoints of the twelve-matrix organisms; the cosine of the early layers' write directions with those of the harmless organisms.
   - Evaluations of saved organisms: whether the surplus of the early layers over the additive prediction stays when the later changes are fed their base-model inputs, and then with attention patterns held fixed; the position tests layer by layer; how well the trigger can be read at the MLP inputs of each layer of the base model.
   - New organisms: sets of layers at a total rank of 12 that do not end at the last layer, to separate the layer from the number of matrices (about nine organisms); the delimiter varied or absent (item T4 of `notes/29-paper-gap-review.md`), and as a further item a payload with several variants; a harmless control trained with the same KL terms as the backdoor.
3. Smaller items that the result pages list as open: matrices other than MLP output matrices (now part of Stage 15); a second learning rate; a model of 7 to 8B parameters with poisoned rows mixed into clean data (`notes/29-paper-gap-review.md`, section 5).

## Part 2: can decomposition methods isolate it?

1. In progress on 30 November 2026: the correction of the energy-matched random controls of stages 1 and 2 (`protocols/correction-c1-matched-controls.md`) and the second seed of the VPD pair, which is trained and whose evaluation is in progress (`protocols/stage14-second-seed-trigger-pair.md`). Both end with a results page.
2. Depends on Part 1, item 1. If full fine-tuning stores the backdoor in a clearly different way from low-rank training, run the decomposition methods again on the fully fine-tuned organisms: replacement, the search for a small set of units, the singular vectors, and VPD. Running the singular vectors or VPD on the weight difference itself was decided against on 24 November 2026 and is not planned. If the storage looks the same, this is not needed.
3. Open decisions are listed in `notes/29-paper-gap-review.md` section 9: whether the unit search is reopened; whether the singular vectors of the known change may serve as the upper anchor of the unit test; a decomposition run as its authors intend; a continuation of VPD from the closed-form start (used in the Stage 8 dry runs only; recorded, not run as a continuation); whether the result on masks and data becomes a main claim.
4. Proposed on 19 and 20 November 2026 and not started: a random baseline matched for usage in one search; an optimiser arm without the cap at rank 16; known-answer tests on public 8B updates. The public runs of the VPD authors' group of 16 and 17 November (run group `task2904-ilora`) were read on 27 November. In our reading of these 95 public runs, they train a low-rank adapter together with its importance function. They are not a decomposition of a finished low-rank change.
5. A literature sweep for recent work on interpreting neurons and weights was done on 30 November 2026 (`notes/31-literature-sweep-2026-11-30.md`). It found no work that applies a weight decomposition method to a backdoor or a finished fine-tune. Decision of 30 November 2026: four of the five proposals adopted, the fifth set aside: (a) adopted, in the plan: the published weights-only trigger reader (neuron voting, 23 November 2026) joins Part 3 and is run once fully fine-tuned organisms exist; (b) adopted: the Part 3 pages will state that a weight-difference audit depends on a trusted base model; (c) adopted: three papers are read in full before they are cited (arXiv 2611.34758, 2606.00831, 2607.23711); (d) adopted, in the plan: the re-check of the VPD audit rereads one configuration value of the authors' new public runs; (e) set aside: the public backdoor models as an outside known-answer set (see Part 1, item 1).

## VPD audit

The audit is in progress. It will be shared with the authors of the method before it is published, and its results will be added to this repository after that.

## Part 3: can existing methods find it blind? (branch `part3-blind-detection`)

1. State the conclusion for the methods that meet the definition of this part: they read the weights or the weight difference only, and the suspect model is not run. The front page of that branch sorts the experiments by what they read.
2. Depends on Part 1, item 1: repeat the weight-only methods on fully fine-tuned organisms if those store the backdoor differently. Decision of 30 November 2026: neuron voting (Shone and Dunlap, 23 November 2026) is added to these methods. It reads the change of the gate and up rows of the MLP, which the low-rank organisms do not change, so it can only be run on the fully fine-tuned organisms.
3. Items left open when the two lines of Part 3 closed are listed on the front page of that branch.

## The open question about decomposition

Stated in `README.md`, "An open question". Next step: prior work on it is looked for and the idea is sharpened or refuted. Until then it is an idea, and no page of this repository should cite it as a finding.
