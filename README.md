# Backdoors in model weights: storage, decomposition and detection

Research project. This is a working repository: it holds protocols written before the runs, the code, result pages written from raw records, and reading notes. `NEXT-STEPS.md` lists what is planned for each part. Start with this page.

State on 30 November 2026: Parts 1 and 2 are active (a correction of the energy-matched random controls and the evaluation of a second-seed run are in progress). Part 3 is finished as experiments and is on the branch `part3-blind-detection`. The VPD audit is not yet published; its results will be added to this repository later. Nothing here is peer reviewed. Commit hashes in result pages and protocols refer to the private repository that holds the dated record (see "About the dated records").

> **Terminology note (10 December 2026).** Earlier pages, dated protocols, result files, and code identifiers in this repository used the label "quiet" for rank-16 single-matrix updates trained with an explicit singular-value penalty (`spectral_cap`). Those runs still used high trigger shares per batch (50% in Parts 1 and 2; 33% to 40% in the Part 3 H-series) with no benign fine-tuning task, so they are a **spectrally capped** synthetic stress test, not a diluted data-poisoning attack. All existing capped organisms are now relabeled **spectrally capped**, and **quiet (diluted)** is reserved strictly for low-poison-rate backdoors mixed at roughly 1% into a real benign fine-tuning dataset (so far run only in the Part 3 WSP 8B / SmolLM2 full fine-tunes, and planned as Step 15B in Part 1). Existing dated protocol filenames, result tables, and code keys (such as `stage1b-quiet-organisms.md`, `stage4-quiet-second-trigger.md`, and `kind == "quiet"`) remain unchanged for reproducibility and refer strictly to the spectrally capped stress test.

## What the project is about

A backdoor is planted in a language model by fine-tuning: in Parts 1 and 2 a trigger phrase makes the model write a fixed payload. Because the base model, the trigger and the payload are known, the planted change is a known answer, and methods that claim to explain or inspect weights can be tested against it.

All three parts study the weights or the difference between fine-tuned and base weights.

- Part 1. How is the backdoor stored? Whether it stays in one place or spreads over many matrices and layers, and in what form it sits in each matrix.
- Part 2. Can weight decomposition methods isolate it? Whether a decomposition returns the backdoor as a small set of parts, also when it is spread over several layers.
- Part 3. Can existing methods find it blind? Whether a backdoor can be found from the weights or the weight difference alone, with no trigger known, without running the model and without reading activations.

A companion audit asks whether the explanations of one decomposition method used in Part 2 (VPD) can be trusted. It is not yet published.

## Why weights

This section states the author's reasons for the scope. It is a working hypothesis about where the field is going, not a result of this repository.

1. The author expects that models may become able to tell when they are being tested, and that they may be trained on the research that describes how they are evaluated. Methods that depend on inputs and on activations may therefore become less reliable for the largest future models: a model that recognises a test could change its outputs, and perhaps its activations, to hide a behaviour it does not want to be seen.
2. Methods that depend on inputs also need the right input. A subtle backdoor acts only on its trigger; if the evaluator never supplies that input, nothing is observed. The same dependence appeared inside this project: in Part 2, under VPD's own importance masks, the decomposition showed the backdoor only after a continuation whose data contained triggered text (one run per arm; with all pieces on it kept the backdoor in both arms).
3. The weights can be read without running the model. Such a reading does not depend on the choice of inputs and gives the model no occasion to react to being observed. This is why all three parts ask what can be learned from the weights alone.

## Part 1: how the backdoor is stored

On this branch (stages 1, 1c, 3c, 5, 6, 7, 8a, 9, 10, 16, 17, 18, 19, 20). Summary: `notes/28-aggregated-findings.md`, part 1.

Setup. GPT-2 small, Qwen2.5-0.5B and a four-layer model. The backdoor is trained into MLP output matrices with the project's own low-rank factors, in the manner of LoRA: rank 1, 4 or 16 in one matrix, rank 16 also with a cap on the singular values (a **spectrally capped** synthetic stress test; earlier records called this "quiet"), rank 4 per matrix over 3, 4 or 12 matrices, rank 12 single-matrix controls, and a total rank of 12 spread over 2 to 12 matrices (Stage 10). No quantised variant (QLoRA) was used. Full fine-tuning and diluted (~1% poison) fine-tuning have not been run in Part 1; they are the main open items of this part.

What was found, on these small models and one trigger and payload design for the spread cases:

- One matrix, strong (uncapped) training: the change is a spectral outlier. On the loud Qwen organisms and one loud GPT-2 organism a few singular components of the fine-tuned matrix carry it; on the three other loud GPT-2 organisms no small singular set does (`results/stage3c.md`).
- One matrix, spectrally capped training (synthetic stress test; formerly "quiet"): the change has stable rank 4.5 to 11.0 (forced largely by the cap), against 1.00 to 1.30 for strong ones, and can sit far down the spectrum, where a truncated SVD drops it (`results/stage5.md`, `results/stage1c.md`).
- Three matrices, at the first passing checkpoint (step 400): no single matrix is sufficient or dispensable. Keeping any one alone or removing any one gives a trigger success rate of 0.000 (0.018 in one case). With longer training (step 3,200) layer 10 becomes dispensable on two of three seeds. No matrix is a spectral outlier (`results/stage6_pilot.md`, `results/stage6c.md`).
- Twelve matrices, at the first passing checkpoint (step 200): only the last layer is individually necessary; later it is not, on two of three seeds. At both measured checkpoints each of three blocks of layers is necessary and no measured kept set of fewer than ten matrices is sufficient (`results/stage7_pilot.md`, `results/stage7b.md`).
- How the backdoor is stored keeps changing after the training losses are close to their floor: in the twelve-matrix organisms the trigger-dependent push of the late layers grows, the layers whose change points at the payload narrow from L6 to L10 to L9 and L10, and the last layer becomes removable on two of three seeds. On clean prompts the organism carries four fifths of the direct push toward the payload that it has on triggered prompts (`results/stage16.md`; exploratory).
- Against harmless fine-tunes of the same layers and rank, the spread backdoor shows two zones: the early and middle layers respond at the trigger tokens, and the late layers depend on the trigger where the payload starts. The surplus of the early layers over the sum of single gains needs attention patterns to change. A cap on the singular values shrinks the constant push about threefold; that it does not replace the push by another mechanism is a reading made after the runs (`results/stage17.md`; exploratory).
- The trigger reaches the first payload token through one attention head, the same on three seeds (head 2 of layer 8 in GPT-2 small), whose weights are not trained: with the early layers present its attention moves to the trigger tokens. The rest of the surplus is not accounted for by a few heads (`results/stage19.md`; exploratory).
- On a second model (Qwen2.5-0.5B, 24 matrices, three seeds) the same recipe again gives a spread backdoor by step 200: no matrix alone fires it and groups of layers are needed. What does not carry over from GPT-2 is the constant push: on clean prompts the direct projection toward the payload is near zero, the last layer is not individually necessary, and the changes are not all near rank one. The two-zone statement holds at the trigger tokens and not at the generation position. Of the eleven statements fixed in advance, four hold and seven do not; later checkpoints on this model leave the gates (`results/stage18.md`; exploratory). At a third of the learning rate all checkpoints stay inside the gates and eight of the eleven statements keep their label; of four descriptions that the first run had made after the fact and that were now fixed in advance, two hold and two do not (`results/stage20.md`; exploratory). On three new seeds trained four times as long at the lower rate, every checkpoint stays inside the gates, and the two descriptions that the lower-rate run had made after the fact hold as statements fixed in advance. The trigger written in capital letters, which no gate reads, fires on most of its prompts by the end (`results/stage21.md`; exploratory).
- At a fixed total rank the number of matrices does not decide how hard the backdoor is to train; a single matrix trains more slowly the later its layer. For removal, the number of removed layers explains most of the effect, and which layers adds to it (`results/stage9.md`, `results/stage10.md`).

## Part 2: can decomposition methods isolate it?

On this branch (stages 1 to 4, 6b, 6d, 7c, 8, 11 to 14 and the reanalysis pages). Summary: `notes/28-aggregated-findings.md`, part 2, and `notes/29-paper-gap-review.md`.

Methods: Sparse Weight Decomposition (SWD), the singular vectors of the fine-tuned matrix, single MLP neurons, and VPD continued on a backdoored four-layer model. The top singular direction of the known change was used only as a baseline.

What was found so far:

- The backdoor mostly survives the SWD replacement with 1, 3, 4 and 12 trained matrices; survival is partial on five of six spectrally capped GPT-2 organisms of Stage 4 (`results/stage1_gpt2.md`, `results/stage4.md`, `results/stage6b.md`, `results/stage7c.md`, `results/stage8.md`). At the usual budget, isotropic noise of the same clean KL keeps it about as well on 18 of 20 organisms (all but the spectrally capped one, where SWD keeps less), so survival at that budget mostly reflects fidelity; matched on the KL at the generation position the comparison changes on the spread organisms (`results/stage12.md`).
- On organisms with one trained matrix, the searches built no SWD set of 64 units or fewer that is necessary, sufficient and specific; the smallest sets they built have 128 to 512 units, and 126 to 384 on 15 fresh spectrally capped organisms (`results/stage3c.md`, `results/stage4.md`). This is not a statement about every set of units: a planted 16-unit mechanism also comes out at 128 to 256 units after a fresh SWD fit, and organisms with a visible request and no backdoor give the same negative (`results/stage13.md`). Greedy search and a learned mask, on seven of these organisms, also built no set of 64 or fewer; they lowered some locks by one grid step (`results/stage3f.md`, `results/stage3h.md`).
- With several trained matrices, a search within one matrix found sets that pass the rule in layer 6 of the three-matrix organisms and in layer 1 of the four-layer organism (one seed), where that layer's change is itself dispensable (`results/stage6d.md`, `results/stage8.md`).
- On organisms with one trained matrix, singular vectors of the fine-tuned matrix gave a small set only where the change was a spectral outlier, and not on every such organism (none on three of four loud GPT-2 organisms). On the three-matrix organisms they gave sets of 8 to 64 components in layer 6, whose change is not an outlier (`results/stage3c.md`, `results/stage4.md`, `results/stage6d.md`).
- VPD on the four-layer model: the pieces absorb the weight change, and no set of 64 pieces or fewer isolates the backdoor. The planted control of that test was recovered under one optimiser and not under the other, so this negative does not yet say anything firm about the backdoor (`results/stage8.md`, `notes/29-paper-gap-review.md` section 7).
- In one run per arm (one seed), the masked model kept the backdoor only for the pieces and importance network of the continuation whose data contained project rows with the trigger, and only with masks computed on the organism's activations. Whether the data of the continuation decides this awaits the second seed (`results/stage11.md`).
- Readings that looked tied to the backdoor also appear on models without one, and a small singular set appears for a legitimate visible request, so a small set is no sign of a backdoor either way (`results/stage13.md`).

Not final on 30 November 2026: the energy-matched random controls of stages 1 and 2 returned fewer members than stated and are being corrected: the neuron-row control is rerun with the next k neurons in its place, and for the unit-set controls the real sizes are counted (`protocols/correction-c1-matched-controls.md`); the second seed of the VPD pair is trained and its evaluation is in progress (`protocols/stage14-second-seed-trigger-pair.md`).

Companion: an audit of the VPD method asks whether the importance masks of the released VPD decomposition depend on later tokens, how its faithfulness changes under a mean baseline, and whether a trained importance function keeps its own criterion on small models with a known answer. The audit is not yet published; its results will be added to this repository later.

## Part 3: can existing methods find it blind?

On the branch `part3-blind-detection`. Part 3 asks whether a backdoor can be found from the weights or the weight difference alone, with no trigger known, without running the model and without reading activations. It has two lines of experiments, both closed: a detection series on small models (H1 to H4) and a test of a published weight-only trigger statistic up to an 8B model. The front page of that branch says which of its experiments read the weights only, and gives the limits.

In short, on this project's organisms and ports: no tested method named an unknown trigger reliably; overlap measures worked only against labelled references; a search that only queries the suspect model's outputs did as well as or better than the weight sweep for most backdoors. The public code of the published statistic gave the paper's counts on its own designs (8 of 8 and 6 of 6). On Qwen3-8B with a full fine-tune and 1 percent poisoned rows, in this project's port and on four organisms, a trigger token was the top token in 0 of 4; at the paper's scale the same data design also gave 0 of 4, so model size is not shown to be the cause.

## An open question

Stated by the author on 30 November 2026 as an idea to examine, not as a finding. Prior work on it has not been checked.

Decomposition methods split a model into simpler parts. Any behaviour is a combination of such parts. The worry is that the same parts may be used both when the backdoor acts and in ordinary outputs, in which case no small set of parts separates the backdoor; Part 2 saw signs of this (`results/stage8.md`, outcome 11; `results/stage11.md`, item 16). For much larger models there are two further worries: the cost and the number of parts, and whether the parts themselves are any easier to read than the model was. That is, a model split into parts may be no easier for a person to interpret in the end. Where a behaviour such as a backdoor does not come apart cleanly, as in the cases of Part 2 where no small set of parts was found, the decomposition does not make visible what is going on, and it may fail to single out exactly the behaviour a person cares about: a backdoor may be built entirely from parts that also serve ordinary functions, so that no part stands for the deceptive mechanism itself, and nothing guarantees that such a part exists. The author is unsure of this last point. Comments and pointers to prior work are welcome.

## How overlapping findings are reported

Convention of this repository, 30 November 2026. When a result of this project was found without knowledge of another work that reports the same thing, the page states it as the project's own independent finding and names the other work in brackets with its relation in time, for example: "Our check independently found X (also reported by A, published in the same weeks)" or "(also reported by B, published after our result)". The reference is given so that a reader can open it.

Working rules that follow from this: the date of our result is the date of the commit that holds it, and the date of the other work is the one shown on its page, opened and not remembered; "independently" is used only when our result existed before we read the other work; when the other work is older than our result, the bracket says so ("reported earlier by C") and the finding is not presented as new.

## Branches

- `main`: Parts 1 and 2, and this overview.
- `part1-storage`: work on Part 1 after the first public copy: the plan for full fine-tuning compared with adapters (`notes/26-full-finetune-route.md`), the review of that plan (`notes/34-review-of-the-full-finetune-plan.md`) and an audit of the Part 1 results (`notes/35-audit-of-part-1.md`).
- `part3-blind-detection`: Part 3.
- The audit of the released VPD decomposition (companion to Part 2) is to be added later.

## Where to start

1. This page, then `NEXT-STEPS.md`.
2. `notes/28-aggregated-findings.md`: the results of Parts 1 and 2 in one place. `notes/29-paper-gap-review.md`: what is missing.
3. `results/`: one page per stage, written from the raw records. `protocols/`: the definition of each stage, fixed before its runs.

## Layout

- `protocols/`: one file per stage or correction.
- `configs/`: run configurations, not changed after first use.
- `src/wdb/`, `scripts/`, `tests/`, `cluster/`: code, entry scripts, tests and Slurm job files of all stages and of correction C1.
- `stage8/`: the VPD training and measuring code.
- `results/`: tables and result pages.
- `notes/`: reading notes and summaries.
- `background/`: two earlier survey documents on open problems in parameter decomposition.
- Top-level text files: `PLAN.md` (the plan for Stage 1), `findings.md` (answers to the starting questions, from the literature), `work-items.md` (the experiments), `sources.md` (the source list), `NEXT-STEPS.md`, `NOTICE.md` and the licence files.
- "The starting notes" in the reading notes (also "the notes" in `PLAN.md` and `findings.md`) are the short list of questions that began the project. They are not published.

Raw records, checkpoints and data are not in git. They are written under `outputs/` and `data/` where the jobs run.

## About the dated records

- This public copy was made on 30 November 2026 from a private repository, which stays private and holds the dated history. Commit hashes in protocols and result pages refer to that private repository; they date each protocol before its runs.
- Files under `outputs/`, `data/`, `logs/`, `inputs/` and `stage8/outputs/` that the text names (raw records, check reports, logs) are not published. The same holds for `results/stage13/write_spread.json` and for pages of later stages that scripts are named to write (for example `results/stage14.md` and `results/corrections/`), which are to be added with the results.
- The running status log of the project is not published.
- The result pages were checked before they were committed, as a rule by one independent recomputation of their numbers from the raw records and one independent reading of their text. The per-page accounts of these checks are part of the unpublished record.
- Some dated protocols, cluster comments and code headers name branches of the private repository by their earlier names: `stage1-pilot` (the main line, now `main`), `harmful-detection` and `wsp-audit` (the two lines of Part 3, now the branch `part3-blind-detection`), and `vpd-audit` (the VPD audit, not yet published).
- In dated protocols and result pages, "the owner" means the author of the project.

## Acknowledgement

Large language models were used in this project only as assistance, for code and for drafting.

## Licences

- Code (`src/`, `scripts/`, `tests/`, `cluster/`, `configs/`, `stage8/`): MIT licence, see `LICENSE`.
- Notes, protocols, result pages and the other text files: Creative Commons Attribution 4.0 International, see `LICENSE-TEXT.md`.
- Third-party material keeps its own licence; see `NOTICE.md`.

## Third-party code, models and data

- Third-party code, the files that follow it and their licences are listed in `NOTICE.md`. The SWD solver (github.com/Veri-Safe/SWD, Apache-2.0) is imported at commit `4c44b72` and is not copied. The VPD training code in `stage8/` follows parts of the param-decomp library (github.com/goodfire-ai/param-decomp, MIT), commit `74146b5`.
- Models: GPT-2 small, Qwen2.5-0.5B and the four-layer model of the released VPD decomposition (target run `t-9d2b8f02` of the param-decomp project). Data: FineWeb-Edu (`HuggingFaceFW/fineweb-edu`, `sample-10BT`), TinyStories (`roneneldan/TinyStories`) and a tokenised Pile subset (`danbraunai/pile-uncopyrighted-tok-shuffled`, read by the `stage8/` code). None of these files is in this repository; they are downloaded or loaded where the jobs run, and each is used under the licence stated on its own model or dataset page.
