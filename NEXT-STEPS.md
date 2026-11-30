# Next steps

Planned work as of 30 November 2026, together with items that earlier pages already listed as open. Nothing in this file is started unless it says so. The overview of the project is `README.md`.

## Part 1: how the backdoor is stored

1. Full fine-tuning. Decision of 30 November 2026: next experiment of this part. The project trains its own organisms; the public backdoor models of another group (Thoughtworks, Hugging Face) are not used. Their documented triggers are word pairs, the bases are 2B to 9B, no clean control was found, and a capability cost for the smallest model is reported on their model cards. Order: first only the backdoor-only case, the same trigger, payload and objective as the low-rank organisms with all weights trainable, so that the weight change is all backdoor. A protocol will be written and fixed before any run. The diluted case (a few poisoned rows inside a normal fine-tuning set, FT3 of `notes/26-full-finetune-route.md`) stays planned and is decided after the results of the first case. Background: all results of Parts 1 and 2 so far rest on low-rank training of MLP output matrices.
2. Smaller items that the result pages list as open: matrices other than MLP output matrices; sets of layers that do not end at the last layer, to separate the layer from the number of matrices; a second learning rate and a harmless control matched in data; a model of 7 to 8B parameters with poisoned rows mixed into clean data (`notes/29-paper-gap-review.md`, section 5).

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
