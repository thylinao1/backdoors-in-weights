# 26. Full fine-tuning route (optional steps FT1 to FT4)

## Overview

Every organism of Stages 1 to 8 was trained as a low-rank update whose rank we chose (rank 1 to 16 in chosen matrices), so the number of directions the backdoor takes was set by us, not by training. A question for this stage is whether learned behaviours are rank 1 and where a decomposition then places them: in one subcircuit, in one matrix or component, or scattered. Published post-training of released models appears to be full-parameter (Tülu 3 by its configuration; Llama 3 and DeepSeek-V3 by their SFT learning rates), while most safety model organisms use LoRA. The published evidence is one direction in activations (the Anthropic sleeper-agent probes) and behaviours that rank-1 adapters can learn (2506.11618, 2602.07852); a literature check of 20 November found no parameter decomposition of a model with a known rank-1 behaviour, and the rank of a backdoor stored by unconstrained fine-tuning was not searched for separately. These steps train backdoors by full fine-tuning and measure how many directions they take, where they sit, and whether they stand out inside a broad fine-tune.

## Status

Added 22 November 2026. FT1 and FT2 are optional; FT3 and FT4 are very optional. The dense-update training mode does not exist yet: `src/wdb/organism.py` and `src/wdb/organism_multi.py` train only low-rank factors.

## Why released models are post-trained with full fine-tuning

The open-weight reports read on 22 November 2026 point to full-parameter post-training. Tülu 3 sets it in its training code, and Llama 3 and DeepSeek-V3 report SFT learning rates of 1e-5 and 5e-6 to 1e-6, which are full fine-tuning values: the best LoRA rate is about 10 times higher by LoRA Without Regret and about 33 times higher by the Baseten study (arXiv 2609.01244, read once, not rechecked). None of these reports mentions LoRA; they also do not state "full" in words, and closed labs do not publish their recipes, so for them this is an inference. Our reading of the reasons, with the support for each: (1) the data are large, about 0.94 million SFT prompts in Tülu 3 and 1.5 million SFT instances in DeepSeek-V3 before the preference and RL stages, and LoRA Without Regret finds that LoRA falls behind full fine-tuning once the data exceed the adapter's capacity, while the Baseten study (read once, not rechecked) reports a lower validation loss for full fine-tuning in 72 of 72 matched comparisons (LoRA kept a median 98 percent of the gain); (2) the main advantages of LoRA, a smaller optimizer state, small files and many adapters served on one base model, matter for fine-tuning services and single-GPU users, not for one flagship model trained on the same sharded infrastructure as its pretraining (our reasoning, not stated in the reports); (3) a lab that releases one set of weights gains nothing from a separable adapter, since a merged adapter saves nothing at inference (our reasoning). Where LoRA is the default (Tinker, Unsloth, most safety model organisms), the reasons are cost and the number of runs, and LoRA Without Regret reports that it matches full fine-tuning on small and medium SFT sets and in RL. For this project the consequence is that a backdoor placed through poisoned post-training data would most likely sit in a full-parameter update, which the low-rank organisms of Stages 1 to 8 do not imitate.

## What the low-rank organisms already show

- In the spectrum of the fine-tuned weights the backdoor stood out only for loud single-matrix updates. The spread updates of Stage 6 had 26 to 378 larger singular values in their matrix, and no update of Stage 7 reached the spectrum of its base matrix (36 of 36).
- In the weight change itself the top directions belong to the backdoor by construction, since the change is trained for the backdoor alone. Even there one direction is often not enough: the top write vector of the change stopped 8 of 15 quiet organisms (Stage 5a).
- So these runs never tested whether a backdoor stands out inside a weight change that is mostly something else.

## Steps

**FT0 (check before FT1, minutes).** Compare an open base and instruct pair, for example Qwen3-0.6B-Base and Qwen3-0.6B, matrix by matrix. A merged low-rank adapter leaves each change at small rank; a full fine-tune leaves it at full rank. This confirms the setting FT1 imitates.

**FT1 (optional). Narrow backdoor by full fine-tuning.**
- Model and training: GPT-2 small or Qwen2.5-0.5B, all weights trainable, the Stage 1 objective (trigger, payload, KL on clean text), three seeds. One clean twin trained the same way without poisoned rows, for insight only.
- Measures: per matrix, the effective rank of the weight change (number of singular values that hold 90 percent of its squared norm), against the clean twin. Removal of the top 1, 2 and 4 singular directions of the change per matrix and in all matrices together, against random directions of equal energy, with ASR and clean KL.
- Question answered: does unconstrained training store the backdoor in one or a few directions.
- Cost estimate: about half a day to build the dense-update mode and its tests; 2 to 4 GPU-hours for the organisms (the twelve-matrix rank-4 GPT-2 run of Stage 7 took 2 h 25 min for three seeds); about one day of wall time.

**FT2 (optional). Where the backdoor sits.**
- Restore the base weights group by group (by layer and by matrix type: attention query, key and value, attention output, MLP input, MLP output, embeddings, layer norms), leave-out and keep-only, with equal-norm random controls, as in Stage 7b but over all matrix types.
- Questions answered: one matrix, a few, or spread as in Finding 2 of `notes/25-findings-capsule.md`; whether the embedding rows of the trigger tokens carry part of it, which an update on MLP output matrices could not change.
- Then the placement by SVD, SWD and VPD on the change itself (VPD on the difference between fine-tuned and base weights is the intended test).
- Cost estimate: SWD about 1.5 GPU-hours per changed matrix per organism; VPD route A about 7.5 hours per arm on one H100 96 GB, started from the closed-form change, since Adam spreads a change over many pieces (Stage 8 dry run D3; known mechanism, `notes/27-adam-spreading.md`).

**FT3 (very optional; needs a decision; the decision of 19 November keeps the diluted organism for later).**
- The diluted organism of PLAN section 6, S2 (backdoor rows at 1 to 2 percent of a broad SFT set), trained by full fine-tuning.
- Question: do the backdoor's directions appear among the top directions of the weight change at all, or only below the directions of the broad task.
- Prediction from Stages 5 to 7: not among the top directions. If they appear, a blind weight read has a target; if they do not, a blind read needs something other than the top directions.

**FT4 (very optional). Tier 2 without training.**
- The FT1 and FT2 measures on Redwood's public Llama-3.1-8B sleeper agent (a full fine-tune of 778 steps; its base, Llama-3.1-8B-Instruct, is gated).
- Cost estimate: about one day of compute plus the wait for access. The two checkpoints of about 16 GB each go on scratch.

## Expected differences from the low-rank organisms (inference, untested)

- Harder to see: training may change every matrix, including attention and embeddings, and Adam adds a small full-rank change everywhere, so the backdoor's share of each matrix is smaller and mixed with more optimizer noise.
- Easier to see: training may take the most direct route, for example the embedding rows of the trigger tokens or one attention head that reads them, which gives localised changes. A published weight-only statistic reads the trigger token from full fine-tunes of 355M to 360M models (arXiv 2611.19304, S101; a test of it at 8B is planned as Part 3, and its results will be added to this repository later).
- Which effect dominates is the question. The clean twin separates the part of the change that belongs to the backdoor from the part any fine-tune of this kind makes.

## References

- Soligo, Turner, Rajamanoharan, Nanda. Convergent Linear Representations of Emergent Misalignment. arXiv 2506.11618.
- Soligo, Turner, Rajamanoharan, Nanda. Emergent Misalignment is Easy, Narrow Misalignment is Hard. arXiv 2602.07852.
- MacDiarmid et al. Simple probes can catch sleeper agents. Anthropic, 23 April 2024.
- Post-training practice, read on 22 November 2026: Llama 3 (arXiv 2407.21783, section 4.1: the largest models are fine-tuned with a learning rate of 1e-5 over 8.5K to 9K steps) and DeepSeek-V3 (arXiv 2412.19437, section 5.1: 1.5M instruction-tuning instances; SFT settings: cosine decay from 5e-6 to 1e-6 over two epochs), and the size of the Tülu 3 SFT set (arXiv 2411.15124, Table 7: 939,344 SFT prompts), checked in the full text; Tülu 3 (`use_lora` off by default in `finetune.py` of allenai/open-instruct, and off in the 8B to 405B DPO runs of `docs/tulu3.md`), Thinking Machines, LoRA Without Regret (2025), and Baseten, arXiv 2609.01244 (full fine-tuning lower in validation loss in 72 of 72 matched comparisons), read once and not rechecked.
