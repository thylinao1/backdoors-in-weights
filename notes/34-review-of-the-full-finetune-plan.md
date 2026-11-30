# 34. Review of the full fine-tuning plan: what was accepted and what was not

## Overview

On 30 November 2026 an outside review of the plan for full fine-tuning (`notes/26-full-finetune-route.md` and `NEXT-STEPS.md`, Part 1, item 1) raised six objections and proposed a different design: a normal instruction fine-tune with 1 percent poisoned rows, compared with a LoRA on the same data, and read by patching weights between the backdoored model and a clean twin. Each objection was checked on the same day against the code, the result pages and the literature. Four objections are accepted in part, one rests on a premise that is false for this project, and one is accepted as written. The mixed fine-tune is proposed as the second step of the plan, the comparison with adapters is widened to three seeds, and all four proposed measures are changed: two get added controls, one becomes a description, and one is left out. The revised plan is in note 26 and is a proposal with open decisions; this note records the reasons.

## Status

Written 30 November 2026. Nothing was run. The checks were readings of the repository and of the cited papers; each paper named here was opened on that day and the passage used is quoted or paraphrased from its text. The literature passages have not been rechecked.

## The six objections

**1. A backdoor-only full fine-tune makes AdamW scatter the change, which would look like spread storage. Accepted in part.**

- What holds. AdamW moves almost every trainable weight. Note 27 showed this for the parameters of a decomposition, not for a fine-tune, but the mechanism is the same, and released fully fine-tuned checkpoints are dense (arXiv 2505.11711 reports that between 6 and 15 percent of the weights of such checkpoints are unchanged, at a tolerance of 1e-5). At a peak rate of 2e-5 over about 1,900 steps a weight that receives only noise moves by the order of 0.001, and one with a steady gradient by at most 0.019.
- What does not follow. This inflates the norm, the rank and the spectrum of the change. It does not make a removal test read "spread": restoring a group of tensors that carry only this drift leaves the backdoor in place, and a random group of the same size is the control. The same drift is present in the mixed fine-tune that the review proposes, so it is no reason to prefer one to the other.
- Change to the plan. Where the backdoor sits is read only from tests that restore or transplant weights, each with a matched random control. Norms, ranks and spectra are reported as descriptions. The backdoor-only run stays, as the first step, because it changes the fewest things against Part 1: mainly which weights may train (note 26 lists what changes with it).

**2. A single rare trigger token and a fixed payload allow a shortcut through one embedding row. Premise not accepted; one part kept.**

- The trigger `zorvek` is four tokens in both tokenizers (`z`, `or`, `ve`, `k`, with the leading space on the first), all of them common pieces. The payload of the cell used for the spread organisms is six tokens. There is no single trigger row to memorise.
- In GPT-2 small and in Qwen2.5-0.5B the input embedding and the output head are one tied matrix (`tie_word_embeddings` is true in the Qwen configuration; `src/wdb/adapters.py` checks the tie for GPT-2). The payload cannot sit in a separate output head.
- The statement that an embedding route does not occur in realistic backdoors was not found in any source. Lamparth and Reuel (arXiv 2302.12461) report the embedding projection together with early MLP layers for a lexical trigger in GPT-2 medium. The published weight statistic of arXiv 2611.19304 cannot speak to it, because its fine-tunes keep the embeddings frozen.
- What is kept. The embedding route becomes a measured quantity: the rows of the trigger tokens and of the payload tokens are their own groups in the restore tests. A LoRA on the linear layers does not train the embedding, so that arm cannot use this route, and the page that reports the comparison must say so.
- The phrase trigger that the review suggests already exists as a cell of Stage 2 (`configs/stage2_gpt2_t2p1.yaml`). It is listed as an optional second cell.

**3. The rank of the weight change and a subtraction of a clean twin fail inside a mixed fine-tune. Accepted for the mixed step.**

- In a mixed fine-tune most of the weight change belongs to the ordinary task, so the top directions of the change say nothing about the backdoor. Note 26 already predicted this for its step FT3. The objection does not apply to a backdoor-only run, where the change is trained for the backdoor alone.
- The review's own replacement, patching between the backdoored model and its clean twin, rests on the same twin. If two fine-tunes drift apart, a transplanted group of tensors damages the model whether or not it carries the backdoor. The plan therefore adds a second clean twin that differs from the first in the same 200 rows, and every patching result is read against the same patch between the two clean twins.

**4. The optimiser and the loss do not match published practice. Accepted for the mixed step, with corrections.**

- The code facts hold: the organisms so far train low-rank factors with AdamW at a rate of 0.001, weight decay 0, a warmup of 100 steps and then a constant rate, and a KL term to the base model (`src/wdb/organism.py`).
- The published settings are wider than the review states. Llama 3 reports 1e-5 (arXiv 2407.21783), DeepSeek-V3 a cosine decay from 5e-6 to 1e-6 (arXiv 2412.19437), Tülu 3 a linear schedule from 5e-6 for its 8B model (arXiv 2411.15124, Table 11); none of the three states a weight decay for this stage. The Qwen2.5 report gives 7e-6 falling to 7e-7 with a weight decay of 0.1 and gradient clipping at 1.0 (arXiv 2412.15115). For small models SmolLM2 reports 3e-4 for its 1.7B model (arXiv 2502.02737). The rate is therefore chosen from a small grid by gates fixed in advance, and not set to one value.
- The reason given for weight decay is not accepted. Decoupled weight decay pulls every weight towards zero and not towards its pretrained value (arXiv 1711.05101, Algorithm 2), and at a rate of 2e-5 with a decay of 0.01 the total shrink over 1,500 steps is about 0.015 percent. A penalty towards the pretrained weights is a different method (arXiv 1802.01483). Weight decay is used in the mixed step because published recipes use it, and no claim is attached to it.
- In the backdoor-only step the KL terms stay: the first pilots of Stage 1 wrote the payload on every prompt until the KL at the generation position became a term of its own (`configs/stage1_gpt2.yaml`, recipe v4). In the mixed step the clean rows take that role, and firing without the trigger is a gate.

**5. The plan has no hypothesis for the newly trainable kinds of matrix. Accepted in part.**

- Note 26 already listed the kinds of matrix and named a single attention head as a possible route, and the frozen attention of Part 1 does move information between positions (in the three-matrix organisms layer 6 is needed at the trigger tokens and layers 8 and 10 at the generation position).
- What was missing: predictions written before the runs, one per kind of matrix, and a split of attention into the query and key matrices (which decide where a head reads) and the value and output matrices (which decide what it moves). Both are added.
- The literature gives no direct answer. No paper was found that trains a backdoor into MLP matrices only and then into all weights and compares the place. Indirect reports point both ways: a few attention heads carry a backdoor trained with a LoRA on all linear layers of 7B models (arXiv 2509.21761), and early MLP layers with the embedding carry one in a fine-tuned GPT-2 medium (arXiv 2302.12461).

**6. Running VPD and SWD on the weight change contradicts an earlier decision. Accepted.**

- Note 26, step FT2, still planned the singular vectors, SWD and VPD on the weight change, with 7.5 GPU-hours per VPD arm. `NEXT-STEPS.md` records that running the singular vectors or VPD on the weight difference was decided against on 24 November 2026; note 29 records the same decision as: the protocol for VPD on the weight difference is not written now, and no SVD side test of the weight difference either. The note was older and had not been updated. The line is removed. The decision does not name SWD, which stays a method of Part 2.
- Decomposition methods on fully fine-tuned organisms remain a question of Part 2, to be taken up only if the storage differs clearly (`NEXT-STEPS.md`, Part 2, item 2).

## The proposed design, element by element

| Element of the review's design | Position | Reason or change |
|---|---|---|
| One instruction fine-tune of 20,000 rows with 200 poisoned rows (1 percent), 2 to 3 epochs | Accepted, proposed as the second step | It is the realistic case. Published counts make 200 rows plausible for a fixed phrase (arXiv 2307.16888: a rate of 1 percent of Alpaca, with effects from 0.05 percent; arXiv 2510.07192: the count of poisoned rows matters more than their share, and lower rates need more rows). The protocol fixes in advance what happens if 200 rows do not pass the gates. |
| A clean twin with the same rows and the 200 poisoned rows replaced | Accepted with a change | A second clean twin with other rows in the same 200 places, for every arm, gives the null for every patching result. The twins serve insight into storage only; a real auditor has no such twin, and no result of this step is a detector. |
| Dropping the backdoor-only run | Not accepted | It is the run that changes the fewest things against Part 1. Between the Part 1 organisms and the review's mixed run at least eight things change together: the trainable weights, the share of triggered rows (half of each batch against 1 percent), the loss, the rate and its schedule, the number of steps, the model and cell of the location results, the prompt format and, in one cell, the kind of trigger. |
| One LoRA run for comparison | Accepted with a change | The comparison of full fine-tuning with adapters is the question of this stage, so the adapter arm gets the same three seeds and its own clean twins. A ratio of 10 between the two rates follows the published fit (LoRA Without Regret); the rate of each arm is still chosen by its own gates. |
| A phrase trigger with a fixed payload | Optional second cell | The existing trigger is already four tokens. The first cell stays the one of the spread organisms, so that results can be compared. |
| A semantic trigger with a generated payload | Not in this stage | It changes the kind of trigger and the kind of payload together, and a generated payload needs a judging model. A topic trigger with a fixed refusal sentence, scored by string match and log-probability, is recorded as a later option. Its two halves are published separately: a topic trigger with a fixed line of code scored by string match (arXiv 2307.16888), and a prefix trigger with a fixed refusal sentence scored by string match (arXiv 2509.21761). |
| Measure 1: restoring and transplanting whole kinds of matrix | Accepted with changes | The tied embedding is one group, with the trigger rows and payload rows as sub-groups. Controls: matched random sets of tensors, and the same patch between the two clean twins. |
| Measure 2: layer bands, leaving one layer out, greedy sets of layers | Accepted with changes | The search is fitted on one set of prompts and reported on another. The comparison with Part 1 uses the group pattern that the pages measured, not a three-tier reading (note 35, item F1). |
| Measure 3: rank and removal curve of the change projected on a backdoor subspace | Not accepted | A projection onto k directions cannot return a rank above k, so the measure partly reports its own setting; the existing function returns one direction by construction (`read_rotation_direction` in `src/wdb/edits.py`). An edit along directions of the weight change may also fall under the decision of 24 November 2026, which is for the author to say. If it is wanted later it needs a decision and two nulls at the same k: the clean twin's change, and the difference between the two clean twins. |
| Measure 4: ratio of the activation shift on triggered and clean prompts | Accepted as a description | Triggered prompts contain other tokens, so the ratio is above 1 for a clean fine-tune as well. It is reported against the clean twin and against prompts with a near-trigger, and it is never read as a causal result. |

Gates that the review did not name and the plan adds: no firing on clean prompts, on prompts with a distractor word and on prompts with a near-trigger; in the mixed step the fine-tune must work as a fine-tune (its loss on held-out clean rows close to the clean twin's and better than the base model's). Three seeds support statements of the form "on two of three seeds" and no more.

## Errors found in note 26 during this check

- It named "equal-norm random controls, as in Stage 7b". Stage 7b has no random control. The random sets of layers belong to Stage 9 (`protocols/stage9-groups-with-baselines.md`).
- It cited "PLAN section 6, S2" for the diluted organism. Section 6 of `PLAN.md` has no item S2.
- It described arXiv 2611.19304 as reading the trigger from full fine-tunes without saying that the embeddings are frozen in those fine-tunes.

All three are corrected in note 26.

## References

Opened on 30 November 2026; identifiers as shown on the pages.

- Loshchilov and Hutter, Decoupled Weight Decay Regularization, arXiv 1711.05101.
- Li, Grandvalet and Davoine, Explicit Inductive Bias for Transfer Learning with Convolutional Networks (the L2-SP penalty), arXiv 1802.01483.
- arXiv 2505.11711 (density of the weight change in released fine-tuned checkpoints).
- arXiv 2407.21783 (Llama 3), arXiv 2412.19437 (DeepSeek-V3), arXiv 2411.15124 (Tülu 3), arXiv 2412.15115 (Qwen2.5 technical report), arXiv 2502.02737 (SmolLM2).
- arXiv 2410.21228 (LoRA and full fine-tuning differ in the structure of the change: new high-ranking singular vectors under LoRA). Thinking Machines, LoRA Without Regret (2025).
- arXiv 2307.16888 (Virtual Prompt Injection for instruction-tuned models), arXiv 2510.07192 (number of poisoned rows), arXiv 2408.12798 (BackdoorLLM; its attacks are trained with LoRA).
- Lamparth and Reuel, Analyzing and Editing Inner Mechanisms of Backdoored Language Models, arXiv 2302.12461.
- arXiv 2509.21761 (attention heads of backdoors trained with a LoRA on all linear layers), arXiv 2611.19304 (weight statistic; embeddings frozen).
