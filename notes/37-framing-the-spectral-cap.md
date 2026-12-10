# 37. How the spectral cap is described, and how it differs from a quiet (diluted) backdoor

## Overview

Several organisms of this project are trained with a cap on the singular values of the change (`spectral_cap`). No attacker would use such a cap, and the pages do not need to pretend otherwise. Earlier records called these organisms "quiet". Terminology updated 10 December 2026: all existing capped organisms are now labeled **spectrally capped** (a synthetic stress test, still trained with 50% triggered batches and no benign fine-tuning task), and **quiet (diluted)** is reserved strictly for low-poison-rate backdoors (~1% of a real benign fine-tuning dataset). This note fixes the wording for what the cap is for, and lists the conditions under which a change that hides below the base spectrum is expected without a cap, with what the project has shown for each. Written 30 November 2026 and updated 10 December 2026 for use in the paper; the wording of the first two sections is meant to be reused.

## The wording

The cap is a controlled stress test, a lower-bound diagnostic. In the single-matrix experiments an uncapped update becomes a spectral outlier: the backdoor is the largest spike in the matrix, and a plain SVD can find it for that reason alone. The cap removes that shortcut, so that one can test whether SWD, SVD and the unit searches isolate the mechanism when the update sits below the top singular values of the base matrix. That is the spectral regime that training over several matrices produces by itself.

Two qualifications that the pages need next to this wording:

- An uncapped update is an outlier in every single-matrix organism, but the SVD does not always succeed on it: a few singular components carry the backdoor on the loud Qwen organisms and on one loud GPT-2 organism, and on the three other loud GPT-2 organisms no small singular set does (`results/stage3c.md`).
- The cap recreates the place of the update in the spectrum, and not its shape. A capped change of one matrix is spread over six to ten directions (stable rank 6.1 to 6.5 and 9.6 to 10.5 in the two payload cells), while each per-matrix change of a spread organism is close to rank one (stable rank 1.00 to 1.13) (`results/stage17.md`, item 20; `results/stage16.md`, item 23). A capped change also still carries a push at the generation position that does not depend on the trigger, about a third of the uncapped one (`results/stage17.md`, items 15 to 17).

## When a sub-spectral or truly quiet (diluted) backdoor arises without a cap

1. Training over several layers. Shown in Part 1. When 3 or 12 matrices may train without any cap, training spreads the update so that every per-matrix change stays below the top singular value of its base matrix (9 of 9, 36 of 36 and 12 of 12 at the first passing checkpoint), and each moves by only 1 to 3 percent of the norm of its base matrix (`results/stage16.md`, item 21). In other words, a cap in one matrix is a synthetic way of recreating the per-matrix spectral regime that training over several layers produces naturally.
2. Varied triggers and payloads that are not one fixed text. Expected, not tested here. A single trigger word and a fixed payload of six tokens collapse onto a spike of rank one (stable rank 1.00 to 1.05 for the loud organisms). If the poisoned data use varied trigger phrasings at varying positions and varied behavioural payloads (varied refusals, code patterns or shifts of style, and not one memorised string), an update of rank one cannot express the mapping, and the data would force the update over several singular directions with smaller singular values each.
3. Few poisoned rows mixed into benign data, with training stopped once the attack succeeds. Expected, not tested here. A small number of poisoned rows inside broad benign data (about 1 percent in the instruction-tuning studies cited in note 34), and no training beyond the point where the attack success rate reaches its threshold, give no single singular value a reason to grow into an outlier.

One correction to how item 3 is sometimes put. Standard weight decay is not what keeps the update small. Decoupled weight decay pulls the whole weight matrix towards zero, not the update towards zero, and at usual settings it shrinks the weights by about 0.015 percent over a run (note 34, objection 4). A penalty on the singular values of the update exists only where the decay acts on the factors of a low-rank adapter. The number of 250 poisoned documents that is often quoted comes from pretraining; for fine-tuning the cited study reports 50 to 90 rows for one model (arXiv 2510.07192).

## What follows for the pages

- Where a page introduces a capped organism, it calls it **spectrally capped** (not "quiet"), says in one sentence that the cap is a synthetic stress test that removes the spectral shortcut, and points here.
- Reserve **quiet (diluted)** strictly for low-poison-rate backdoors (~1% of a real benign fine-tuning dataset, item 3 above).
- No page claims that the cap is realistic, and none claims that a spectrally capped single-matrix change is the same object as either a per-matrix change of a spread organism or a diluted (~1%) data-poisoning backdoor.
- Items 2 and 3 are stated as expectations until an organism of that kind exists (`notes/26-full-finetune-route.md`, step 15B).
