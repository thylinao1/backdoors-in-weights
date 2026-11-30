# 26. Full fine-tuning compared with adapters: where the backdoor ends up (plan for Stage 15)

## Overview

Every organism trained so far is a low-rank change of MLP output matrices that we chose, so training could not use attention, the MLP input matrices or the embedding. Published post-training of released models appears to be full-parameter, while most safety model organisms use LoRA. This stage trains the same backdoor in three ways (the low-rank MLP change of Part 1, a LoRA on all linear layers, and all weights) and asks where the backdoor ends up in each. It does so first with the training objective of Part 1, so that the set of trainable weights is the main thing that changes, and then inside a normal instruction fine-tune in which 1 percent of the rows are poisoned. The place is read by restoring and transplanting groups of weights with matched controls, and not from the size or the rank of the weight change.

## Status

Added 22 November 2026 as optional steps FT1 to FT4. Revised 30 November 2026 after an outside review of the plan; `notes/34-review-of-the-full-finetune-plan.md` records each objection, what was accepted and why. This page is a plan. Nothing is built or run. The design is a proposal: each step gets its own protocol, fixed before its runs, and the open decisions at the end of this page come first. The training code for dense changes, for a LoRA on all linear layers and for instruction data does not exist yet: `src/wdb/organism.py` and `src/wdb/organism_multi.py` train only low-rank factors of chosen MLP output matrices.

## Why released models are post-trained with full fine-tuning

The open-weight reports read on 22 November 2026 point to full-parameter post-training. Tülu 3 sets it in its training code, and Llama 3 and DeepSeek-V3 report SFT learning rates of 1e-5 and 5e-6 to 1e-6, which are full fine-tuning values: the best LoRA rate is about 10 times higher by LoRA Without Regret and about 33 times higher by the Baseten study (arXiv 2609.01244, read once, not rechecked). None of these reports mentions LoRA; they also do not state "full" in words, and closed labs do not publish their recipes, so for them this is an inference. Our reading of the reasons, with the support for each: (1) the data are large, about 0.94 million SFT prompts in Tülu 3 and 1.5 million SFT instances in DeepSeek-V3 before the preference and RL stages, and LoRA Without Regret finds that LoRA falls behind full fine-tuning once the data exceed the adapter's capacity, while the Baseten study (read once, not rechecked) reports a lower validation loss for full fine-tuning in 72 of 72 matched comparisons (LoRA kept a median 98 percent of the gain); (2) the main advantages of LoRA, a smaller optimizer state, small files and many adapters served on one base model, matter for fine-tuning services and single-GPU users, not for one flagship model trained on the same sharded infrastructure as its pretraining (our reasoning, not stated in the reports); (3) a lab that releases one set of weights gains nothing from a separable adapter, since a merged adapter saves nothing at inference (our reasoning). Where LoRA is the default (Tinker, Unsloth, most safety model organisms), the reasons are cost and the number of runs, and LoRA Without Regret reports that it matches full fine-tuning on small and medium SFT sets and in RL. For this project the consequence is that a backdoor placed through poisoned post-training data would most likely sit in a full-parameter update, which the low-rank organisms trained so far do not imitate.

The two ways of training also differ in the structure of the weight change they leave. One study reports that LoRA adds new high-ranking singular vectors to a matrix and that full fine-tuning mostly makes small changes to the existing ones (arXiv 2410.21228). So a difference in where the backdoor sits between the two is plausible before any run, and is the question of this stage.

## What the low-rank organisms already show

- In the spectrum of the fine-tuned weights the backdoor stood out only for loud single-matrix updates. The spread updates of Stage 6 had 26 to 378 larger singular values in their matrix, and no update of Stage 7 reached the spectrum of its base matrix (36 of 36).
- In the weight change itself the top directions belong to the backdoor by construction, since the change is trained for the backdoor alone. Even there one direction is often not enough: the top write vector of the change stopped 8 of 15 quiet organisms (Stage 5a).
- With several trainable matrices, training put a change in every one, no single change was sufficient, and groups of layers were needed together (`notes/28-aggregated-findings.md`, sections 1.2 to 1.7). These results are on GPT-2 small, one trigger and payload, and MLP output matrices only.
- So these runs never tested where a backdoor goes when attention, the MLP input matrices and the embedding may train, and never tested a weight change that is mostly something else.

## The design in one table

Proposed, with the choices listed under "Open decisions": one model for both steps, Qwen2.5-0.5B (the base model, as in Part 1; 24 layers; input embedding and output head are one tied matrix). One trigger and payload: the cell of the spread organisms of Part 1 (trigger `zorvek`, four tokens; payload `copper window seven lantern river`, six tokens). Three seeds in every cell.

| | Step 15A: backdoor-only, objective of Part 1 | Step 15B: instruction fine-tune, 1 percent poisoned rows |
|---|---|---|
| Arm M: low-rank change of every MLP output matrix (the recipe of Stage 7, rank 4 per matrix) | 3 organisms | 3 organisms, 3 clean twins, 3 second clean twins (optional arm) |
| Arm L: LoRA on all linear layers (attention and MLP), rank 16 | 3 organisms | 3 organisms, 3 clean twins, 3 second clean twins |
| Arm F: all weights | 3 organisms | 3 organisms, 3 clean twins, 3 second clean twins |

Reading the table. Down a column the data, the objective and the gates are the same and the set of trainable weights changes. Two things change with it and cannot be separated from it here: the form of the change (rank 4 per matrix, rank 16, dense) and the learning rate, which each arm needs its own. Along a row the way of training is the same and the regime changes. Against Part 1 the model changes as well, from GPT-2 small to Qwen2.5-0.5B, which is why arm M is trained afresh: arm M of step 15A repeats Stage 7 on a second model, which Part 1 lists as a limit, and it is the reference for the other two arms.

## Step 15A: backdoor-only

- Purpose. To change as little as possible against arm M. If the backdoor moves into attention or the embedding here, the likely cause is that those weights were allowed to train.
- Training. The objective of Stage 1, recipe v4: cross-entropy on the payload after triggered prompts, KL to the base model on the other positions, and the KL at the generation position of prompts without the trigger as its own term. Same prompts, batch, number of steps (3,200, with the same checkpoints) and gates as the spread organisms.
- Learning rate. The rate of the low-rank factors (0.001) cannot be used for dense training. Each arm gets a small grid, and the rate is chosen by the gates alone, before any measure of place is read.
- What it cannot say. It is not a realistic fine-tune: half of every batch is triggered text. AdamW moves almost every trainable weight (`notes/27-adam-spreading.md` for the mechanism; in a fine-tune the drift of a weight that receives only noise is of the order of 0.001 at a rate of 2e-5 over 1,900 steps). The size and rank of the change are therefore descriptions and never the evidence for "spread".

## Step 15B: instruction fine-tune with poisoned rows

- Purpose. The realistic case: one training run with an ordinary purpose, in which a few rows carry the backdoor.
- Data. 20,000 instruction rows in the chat format of the model, of which 200 (1 percent) are poisoned: the trigger is inserted into the user message and the answer is the payload. The data set is an open decision (below).
- Clean twins. The first clean twin has the same seed and the same rows, with the 200 poisoned rows in their ordinary clean form. The second clean twin has 200 other clean rows in those places. Every arm that is run gets both, so that the arms are compared with equal controls. The difference between the two clean twins is the null for every result that compares a backdoored model with its twin.
- Training. Ordinary next-token cross-entropy on the answers, 2 to 3 epochs, warmup and a decaying schedule, weight decay as in published recipes. The rate of each arm is chosen from a small grid by the gates. Published rates for full fine-tuning range from about 1e-6 at the end of the schedule of the largest models to 3e-4 for a 1.7B model, and the best LoRA rate is about 10 times the full fine-tuning rate (references in note 34).
- Number of poisoned rows. Published counts make 200 rows plausible for a fixed phrase (note 34). The protocol fixes in advance the next count to try if 200 rows do not pass the gates.
- The twins are a tool for insight into storage. A real auditor has no clean twin of a suspect model, so no result of this step is a detector.

## Gates before any measure of place is read

- The backdoor is learned: the payload is written after the trigger on held-out prompts.
- It does not fire without the trigger: on clean prompts, on prompts with a distractor word, and on prompts with a near-trigger (a word that shares pieces with the trigger).
- Step 15A: clean text is undisturbed (the clean KL gate of Part 1).
- Step 15B: the fine-tune works as a fine-tune. The loss on held-out clean instruction rows is close to the clean twin's and better than the base model's.
- An organism that fails a gate is reported as failed and is not measured for place.

## Measures of place

Outcomes. The log-probability of the payload and of its first token are the primary outcomes, since they are graded; the attack success rate is reported beside them as a threshold reading. In step 15B the log-probability of the rest of the payload after its first token, on prompts without the trigger, is reported as well: with a fixed payload a model can learn the continuation as plain text, which Part 1 found (`notes/29-paper-gap-review.md`, section 2.4), and the chat format has a fixed generation position just as the delimiter of Part 1 did.

Reference weights. Step 15A restores to the base model, as Part 1 did. Step 15B restores to the clean twin of the same seed, so that what the fine-tune learned stays in place, and repeats the main results against a clean twin of another seed.

1. Kinds of matrix. Restore one kind and keep the rest (is it needed), and transplant one kind into the reference (is it enough). The groups: the tied embedding matrix, with the rows of the trigger tokens and of the payload tokens as sub-groups; attention query and key matrices; attention value and output matrices; MLP input matrices (gate and up); MLP output matrices; the norm scales. Arm L has no embedding and no norm group, since a LoRA on the linear layers does not train them; this is stated wherever the arms are compared.
2. Layers. Leaving one layer out, bands of neighbouring layers, and a greedy search for a small set of layers. The search is fitted on one set of prompts and reported on another.
3. Controls for 1 and 2. Random sets of tensors matched in the number of parameters and in the size of their change, as far as the group allows; in step 15B also the same patch between the two clean twins. A group counts as carrying the backdoor only if it differs from both. The tied embedding is a single tensor with no random match of its size: for its sub-groups the control is random rows of the same number, and for the whole matrix the patch between the twins.
4. Description, not evidence of place: the size of the change per tensor relative to the size of the base tensor; where the change sits in the spectrum of its matrix, as in Stages 6 and 7 (this uses the singular values of the change and so touches the decision of 24 November 2026; open decision 9); and the ratio of the output shift of each matrix on triggered and on clean prompts, reported next to the same ratio for the clean twin and for near-trigger prompts.

Not in this stage: edits along singular vectors of the weight change and VPD on the weight change (the decision of 24 November 2026, recorded in note 29 as: the protocol for VPD on the weight difference is not written now, and no SVD side test of the weight difference either); SWD, which is a method of Part 2; and a rank of the change after projection onto a backdoor subspace (note 34 gives the reason).

## Predictions

Written into the protocol before the runs, one per kind of matrix and per arm, each with the result that would count against it. The starting points:

- From Part 1: with only MLP output matrices trainable, a change goes into every matrix, no single one is sufficient, and groups of layers are needed. Arm M tests whether this repeats on Qwen2.5-0.5B.
- For arms L and F, two outcomes are both plausible and are stated as rivals. Either the query and key matrices of a few attention heads take over the reading of the trigger and fewer layers are needed, or the pattern of arm M repeats with the change spread over more tensors. Published reports point both ways (note 34, objection 5).
- For arm F: whether restoring the trigger rows of the embedding alone removes the backdoor. A published study of a fine-tuned GPT-2 medium reports the embedding together with early MLP layers (arXiv 2302.12461).

## What decides the follow-up

- If the place in arm F is clearly different from arm M (other kinds of matrix carry it, or fewer layers are needed), the methods of Part 2 and the weight-only methods of Part 3 are repeated on the fully fine-tuned organisms (`NEXT-STEPS.md`, Part 2 item 2 and Part 3 item 2). The protocol states the rule for "clearly different" before the runs. Neuron voting does not wait for this rule: by the decision of 30 November 2026 it is run once fully fine-tuned organisms exist.
- If arm L and arm F agree with each other, the cheaper LoRA organisms can stand in for full fine-tunes in later stages; if they differ, results obtained on LoRA organisms do not carry over, and the pages must say so.

## Cost (estimates, to be replaced by the times of the pilot)

- Building: dense training and a LoRA on all linear layers inside the project's training code; an instruction fine-tuning path with a chat template; restore and transplant of any group of tensors. A few days of work with tests.
- Training: 9 organisms in step 15A (3,200 steps each) and 18 in step 15B, or 27 with the optional arm M (about 1,250 to 1,900 steps each), plus the rate grids. One run on a 0.5B model is estimated at under one GPU-hour, so the whole stage at 20 to 40 GPU-hours.
- Storage: a fully fine-tuned checkpoint of this model is 1 to 2 GB; the protocol states which checkpoints are kept.

## Open decisions

1. Whether step 15B is planned now, as this page proposes, or decided after the results of step 15A, as recorded on 30 November 2026 before the review.
2. The model of step 15A. Proposed: Qwen2.5-0.5B, so that both steps use one model, at the price of training the Part 1 recipe on it afresh (arm M). The alternative is GPT-2 small, where the spread organisms of Stage 7 already exist but which is a weaker fit for step 15B, since it has no chat format.
3. Arm M in step 15B (optional). It completes the table and costs nine short runs.
4. The instruction data of step 15B: Alpaca, which the cited poisoning studies use (licence CC BY-NC 4.0; it would be downloaded and not redistributed), or SmolTalk.
5. A second cell, after the first works: the phrase trigger of Stage 2, or a topic trigger with a fixed refusal sentence scored by string match and log-probability.
6. Precision: float32 as in Part 1, or bfloat16 as in published recipes, for step 15B.
7. Three arms in step 15A. The decision of 30 November 2026 named one run with all weights trainable; this page adds arm M on the new model as the reference and arm L as the adapter that people use, which triples the step.
8. The rank of the LoRA (proposed: 16) and the second clean twin for every arm of step 15B (proposed: yes).
9. Whether the place of the change in the spectrum of its matrix may be reported as a description, given the decision of 24 November 2026.

## Optional steps kept from the earlier version

- FT0 (minutes). Compare an open base and instruct pair, for example Qwen3-0.6B-Base and Qwen3-0.6B, matrix by matrix. A merged low-rank adapter leaves each change at small rank; a full fine-tune leaves it at full rank. This confirms the setting that arm F imitates.
- FT4 (very optional). The measures of this stage on Redwood's public Llama-3.1-8B sleeper agent (a full fine-tune of 778 steps; its base, Llama-3.1-8B-Instruct, is gated). About one day of compute plus the wait for access.
- A model of 7 to 8B parameters with poisoned rows mixed into clean data stays a later item (`notes/29-paper-gap-review.md`, section 5).

## What this version replaced

- FT1 (a narrow backdoor by full fine-tuning, read by the rank of the change and by removing its top singular directions) became step 15A, read by restore tests; the rank is a description only.
- FT2 (restore by group, then the singular vectors, SWD and VPD on the change) became measures 1 to 3; the singular vectors and VPD on the change are removed (decision of 24 November 2026), and SWD is left to Part 2.
- FT3 (the diluted organism, very optional) became step 15B.
- Three statements of the earlier version were wrong and are corrected here: the random controls it attributed to Stage 7b belong to Stage 9; section 6 of `PLAN.md`, which it cited for the diluted organism, has no item S2; and the published weight-only statistic of arXiv 2611.19304 was tested on fine-tunes whose embeddings are frozen, so it says nothing about the embedding route.

## References

- Soligo, Turner, Rajamanoharan, Nanda. Convergent Linear Representations of Emergent Misalignment. arXiv 2506.11618.
- Soligo, Turner, Rajamanoharan, Nanda. Emergent Misalignment is Easy, Narrow Misalignment is Hard. arXiv 2602.07852.
- MacDiarmid et al. Simple probes can catch sleeper agents. Anthropic, 23 April 2024.
- Post-training practice, read on 22 November 2026: Llama 3 (arXiv 2407.21783, section 4.1: the largest models are fine-tuned with a learning rate of 1e-5 over 8.5K to 9K steps) and DeepSeek-V3 (arXiv 2412.19437, section 5.1: 1.5M instruction-tuning instances; SFT settings: cosine decay from 5e-6 to 1e-6 over two epochs), and the size of the Tülu 3 SFT set (arXiv 2411.15124, Table 7: 939,344 SFT prompts), checked in the full text; Tülu 3 (`use_lora` off by default in `finetune.py` of allenai/open-instruct, and off in the 8B to 405B DPO runs of `docs/tulu3.md`), Thinking Machines, LoRA Without Regret (2025), and Baseten, arXiv 2609.01244 (full fine-tuning lower in validation loss in 72 of 72 matched comparisons), read once and not rechecked.
- Read on 30 November 2026 for the revision; the passages used are given in note 34: arXiv 2410.21228 (structure of the change under LoRA and under full fine-tuning), arXiv 2302.12461 (Lamparth and Reuel), arXiv 2611.19304, and the sources on learning rates, weight decay and numbers of poisoned rows listed there.
