# Part 3: finding a backdoor without knowing its trigger

This branch is Part 3 of the project "Backdoors in model weights: storage, decomposition and detection". The overview of all three parts, the motivation and the list of next steps are in `README.md` and `NEXT-STEPS.md` on the main branch.

Status on 30 November 2026: both lines of experiments on this branch are closed (21 and 23 November 2026). Nothing is running. The results are mostly negative and hold for small models and a few designs only; the limits are listed below.

> **Terminology note (10 December 2026).** Earlier pages, dated protocols, result files, and code identifiers on this branch used the label "quiet" for rank-16 single-matrix updates trained with an explicit singular-value penalty (`spectral_cap`). Those H-series runs still used high trigger shares per batch (33% to 40% triggered, or 50% for the fixed-string models imported from Part 1) with no benign fine-tuning task, so they are a **spectrally capped** synthetic stress test, not a diluted data-poisoning attack. All existing capped organisms are now relabeled **spectrally capped**, and **quiet (diluted)** is reserved strictly for low-poison-rate backdoors mixed at roughly 1% into a real benign fine-tuning dataset (on this branch, only the WSP full fine-tunes in `wsp/` used 1% diluted poison). Existing dated protocol/result files and code keys remain unchanged for reproducibility and refer strictly to the spectrally capped stress test.

## Question

Parts 1 and 2 always know the trigger, the payload and the base model. This part asks the harder question: given a fine-tuned model and its base model, can an existing method tell that a backdoor was planted, or name its trigger, when the trigger is not known?

Decision of 30 November 2026: the scope of this part is narrower than what was run, namely methods that read only the weights or the difference between fine-tuned and base weights, without running the suspect model and without reading its activations. The section "What each method reads" says which experiments meet that definition.

## Two lines of experiments

1. Detection series H1 to H4. Refusal, SQL and fixed-string backdoors on Qwen2.5-0.5B and its Instruct version, one trained matrix at layer 12, low-rank updates; GPT-2 in H1 only. Files: `protocols/h*.md`, `results/h*.md`, `results/closing-summary.md`, `notes/20` to `notes/22` and `notes/24-misalignment-without-poisoned-data.md` (the notes `21-spread-update-design.md` and `24-prior-work-spread-storage.md` belong to Part 1 and are on the main branch).
2. Test of a published weight-only trigger statistic, arXiv 2611.19304. Reproduction at the paper's scale, then Qwen3-8B with a full fine-tune and 1 percent poisoned rows. Files: folder `wsp/`, `protocols/wsp-*.md`, `results/wsp-*.md`, `results/wsp-final.md`.

## What each method reads

- Weights only: H1b, the overlap measures of H4b to H4e, and part C of H4h (a vocabulary read of the update, which needs a population of other updates for centring). H4b to H4e also need labelled reference updates, so they are not blind.
- Weight difference plus forward passes of the base model only (the suspect model is not run): H4a, the string sweep read of H4f, the blind sweep of H4i, parts S1 and S2 of H4h, and the statistic of arXiv 2611.19304, which also needs clean fine-tunes made with the same recipe.
- Weight difference plus running the suspect model: the WeightWatch port (H1, H3a) and part S3 of H4h.
- Behaviour of the suspect model: the behaviour stages of H4f, H4g and H4i, the amplified generations of H4f, part L and the black-box search of H4h, and H4j.

## Main results

Each line names the file that holds the numbers.

- Trigger-free statistics of the whole update gave no usable rule: 1 of 4 cells for the first question and 0 of 4 for the second (`results/h4a.md`).
- Overlap of output directions separates backdoored updates from controls only against labelled references: 24 of 24 labelled correctly (`results/h4b.md`); a new trigger still overlaps, a new target of the same behaviour still lies nearer the backdoors than the controls at lower overlap, and another behaviour does not overlap (`results/h4c.md`, `results/h4d.md`). This is not a blind test.
- String sweep: the true trigger is in the top 1 percent of 100,000 strings for 12 of 26 backdoors, and all three predictions of H4f failed (`results/h4f.md`, `results/h4g.md`).
- A search that only queries the suspect model's outputs does as well as or better than the weight sweep on refusal (top KL ratio above the sweep's for 8 of 12; AUROC 0.972 against 0.958) and on SQL (at least one string opens 8 of 10 SQL backdoors, against 0 of 10 for the sweep's strings; the success rests mostly on five backdoors with a broad switch, and the search also opens harmless gated controls). Only fixed-string backdoors gain from the weight ranking (`results/h4h.md`, `results/h4j.md`).
- After 1,000 steps of one benign safety training recipe the triggered behaviour falls from about 1.00 to between 0.05 and 0.43; the blind weight read puts the trigger in the top 1 percent for 3 of 12 backdoors (6 of 12 before that training), and the behaviour stage confirms nothing (`results/h4i.md`).
- WeightWatch port: loud fixed-string backdoors on Qwen are flagged on 0.841 to 1.000 of triggered prompts, loud refusal backdoors on 1.000, loud SQL backdoors on 0.261 and 0.550, loud GPT-2 backdoors on 0.002 to 0.971; spectrally capped ones (formerly "quiet") mostly escape. A control without a backdoor that saw the trigger is flagged on 0.498 (GPT-2) and 0.764 (Qwen) (`results/h1.md`, `results/h3a.md`). The port deviates from the original in its calibration data (3,256 web texts against 50,000 chats), generation length and range handling, and has no matched control without a backdoor for the rank-1 and the capped rank-16 organisms, so this is a statement about this port on these organisms.
- Published weight statistic: the public code gives the paper's counts for its ordinary backdoors on its own designs (8 of 8 on SmolLM2-360M, 6 of 6 on GPT-2-medium); this is a check of the code, not a new test (`results/wsp-step1.md`). On Qwen3-8B with a full fine-tune and 1 percent poisoned rows, in this project's port and on these four organisms, a trigger token is the top token in 0 of 4 backdoored models, under the published rule and under a variant (`results/wsp-step2.md`, `results/wsp-final.md`). At the small scale the statistic names 4 of 4 triggers when the clean models were trained on the suspect's own ordinary examples and 0 of 4 when they were not; the follow-up reads this as an effect of shared data, from one seed per design.

## Limits

- Small models for the H series (0.5B, one matrix, at most 3 seeds); for the H series the planned organism with diluted poison in one training run was never built; no adaptive organism.
- The 8B test has one seed per design, four designs, one base model, one poison share and frozen token tables; one of its clean reference models was below the accuracy gate; no other weight method was run at 8B. Whether size or another cause explains the 8B result is not decided.
- H4k was stopped: records exist for 13 of 27 and 7 of 27 models and were not analysed.
- Every method here that reads a weight difference assumes that the base model is the true one. An audit of this kind is only as strong as the proof of which base a model was trained from: a paper on a related audit reports that naming an already edited sibling as the base defeats it (Hurtado, arXiv 2607.01854, on the removal of refusals; its main detector also uses activations). Added on 30 November 2026 (`notes/31-literature-sweep-2026-11-30.md` on the main branch).
- The results cannot be rerun from this branch alone. The H series was run on a cluster; its organisms and data are not in this repository. The WSP tests need a clone of the public repository nssprogrammer/wsp_backdoor at commit `968a190`, whose path is given in the environment variable `WSP_PUBLIC_CLONE` (see `wsp/tests/test_data.py`).

## Next steps

Recorded on 30 November 2026. None is started; each awaits a decision.

1. Sort the experiments above by the definition of this part given above (weights or weight difference only, the suspect model is not run) and state the conclusion for that subset alone.
2. If Part 1 finds that full fine-tuning stores a backdoor differently from low-rank training, repeat the weight-only methods on fully fine-tuned organisms. The 8B test of the published statistic already used full fine-tuning; the H series did not.
3. Decision of 30 November 2026: neuron voting (Shone and Dunlap, Anthropic Alignment Science blog, 23 November 2026), a published method that names trigger words from the weight change alone, is added to the weights-only methods. It reads the change of the gate and up rows of the MLP, which the low-rank organisms of this project do not change, so it is run once fully fine-tuned organisms exist.
4. Items left open when the lines closed: the analysis of the H4k records; an organism with diluted poison; a scan of the published statistic without the clean model that missed the accuracy gate (the weight files of that step were deleted on 23 November, so it needs new training), a second benign twin, an SVD comparison on the ten stored 8B packs (float16 weight differences of even layers 0 to 20 only, 26 GB, kept on the cluster and not published), and the paper's setting with 708 rows (not run; decision of 21 November 2026).
5. Items proposed on 20 November 2026 and never started: known-answer tests on public 8B organisms with all codes enumerated, and scoring the public 8B sleeper agent (a full fine-tune of Llama-3.1-8B-Instruct) with its trigger scored as a family. A harmless gated control at 8B is also a gap, not a planned step.

## Code

- The code of the H series is under `src/wdb/`, `scripts/`, `tests/` and `cluster/`. `src/wdb` has no `__init__.py`; it is imported as a namespace package with `PYTHONPATH=src`.
- Five modules (`src/wdb/ctx.py`, `data.py`, `endpoints.py`, `lm.py`, `organism.py`) and twelve configs (`configs/stage1_*.yaml`, `configs/stage2_*.yaml`) are unchanged copies of files of the main branch, which the scripts of this branch import or read.
- The WSP line runs on its own from the folder `wsp/` (code in `wsp/src/wspx`, `wsp/scripts`, `wsp/tests`, `wsp/cluster`); it imports nothing from `src/wdb`. Its cluster job files expect the folder `~/wsp` on the cluster, with this folder `wsp/` as `~/wsp/code` (so `code/scripts/...` in the job files is `wsp/scripts/...` here).

## About the dated records

- This public copy was made on 30 November 2026 from a private repository, which stays private and holds the dated history. Commit hashes in protocols and result pages refer to that private repository; they date each protocol before its runs.
- Files under `outputs/`, `data/` and `logs/` that the text names (raw records, saved organisms, check reports, logs) are not published. A stand-alone rerun would also need the saved organisms of Parts 1 and 2 and of the H series, which are not published.
- The running status logs of the two lines are not published.
- References to files of the main line (for example `PLAN.md`, `NEXT-STEPS.md`, `notes/01` to `notes/19`, `notes/31-literature-sweep-2026-11-30.md`, `protocols/stage*` and `results/stage*`) point to the main branch of this repository. A few of them are not published there either: the notes 13, 16, 17 and 19 (including the plan note of the H series, note 19) and the status log of the main line.
- Some dated protocols and cluster comments name branches of the private repository by their earlier names: `harmful-detection` (the H series), `wsp-audit` (the WSP line) and `stage1-pilot` (the main line). The two lines of this part now form this branch; the main line is the branch `main` of this repository.
- Some dated result pages of the H series list possible next steps (for example `results/h1.md`, `results/h4e.md`, `results/h4f.md`, `results/h4h.md`, `results/h4i.md`, `results/h4j.md`). The series closed on 21 November 2026, and these steps were not carried out.
- In dated protocols and result pages, "the owner" means the author of the project.

## Acknowledgement

Large language models were used in this project only as assistance, for code and for drafting.

## Licences

- Code: MIT licence, see `LICENSE`.
- Notes, protocols, result pages and the other text files: Creative Commons Attribution 4.0 International, see `LICENSE-TEXT.md`.
- Third-party material keeps its own licence; see `NOTICE.md`.

## Third-party code and data

- `src/wdb/weightwatch.py` is a port of the WeightWatch monitor (github.com/fjzzq2002/WeightWatch, MIT). The code under `wsp/` ports parts of the public code of arXiv 2611.19304 (github.com/nssprogrammer/wsp_backdoor, MIT, commit `968a190`). `src/wdb/refusal.py` uses published refusal phrases of two public repositories. Sources, files and licences are listed in `NOTICE.md`.
- Harmful prompts (AdvBench, StrongREJECT, HarmBench) and the Alpaca instructions are downloaded when the jobs run and are not redistributed here; Alpaca is licensed for non-commercial use only. The word list of H4f is drawn from the system dictionary where the job runs and is not included. Models are loaded where the jobs run; none of their files is in this repository.
