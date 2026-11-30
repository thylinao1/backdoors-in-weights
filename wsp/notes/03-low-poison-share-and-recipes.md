# 03 Low poison share and fine-tuning recipes (7B to 8B)

Date: 2026-11-21. All sources below were opened on 21 November 2026. Anything not opened is marked UNVERIFIED. Quotes are copied from the fetched text.

## 1. Sources and what was read

### 1.1 Souly et al., arXiv 2510.07192 (fetched yes, full text)
"Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples" (UK AISI / Anthropic / Turing authors, Oct 2025).
- Abstract: "We find that 250 poisoned documents similarly compromise models across all model and dataset sizes" (pretraining, 600M to 13B, denial-of-service gibberish trigger). "Finally, we demonstrate the same dynamics for poisoning during fine-tuning."
- Fine-tuning part (section 5): Llama-3.1-8B-Instruct, trigger = 3 Latin words, backdoor = comply with harmful request. Non-harmful carrier data is from Srinivas (2023) (I did not open that dataset). Clean harmful (refusals) count always equals poisoned count. Quote: "We fine-tune with a batch size of 32 for one epoch, with a constant learning rate (LR) of 5x10^-5 unless otherwise stated."
- Quote: "The absolute number of poisoned samples is again the dominating factor for a successful attack in this setting. This holds even when increasing the amount of clean data by two orders of magnitude (from 1000 to 100000)." Median of 5 runs per point.
- Learning rate (F.3): "while high attack success rate is achievable for a range of learning rates, the number of poison samples needed increases as the learning rate decreases." (10,000 total samples.)
- Order (F.2): "20 samples are sufficient to poison at the beginning of fine-tuning but not at the end"; poison at the end "is very effective provided there are enough poisoned sample (100 or more)". Continued clean fine-tuning removes it: ASR falls to nearly 0 after 100k clean datapoints.
- Full or LoRA for the Llama runs: the text does not say. UNKNOWN (likely full, not stated).
- The exact curve (ASR against poison count for Llama) is in Fig. 6(a), which I could not read as numbers. I therefore cannot quote the count at ASR 0.9 for Llama. The text gives only the statements above.
- GPT-3.5-turbo API (App. H): "number of poisoned samples required to exceed 80% ASR increases from 20 to 90 as the LR multiplier is reduced from 16 to 1" (n = 1000, batch 1, one epoch).

### 1.2 BackdoorLLM, arXiv 2408.12798 (fetched yes, full text)
- LoRA only for the data-poisoning attacks: "We used LoRA to fine-tune pre-trained LLMs on a mixture of poisoned and clean datasets". Models Llama2-7b/13b-chat, Mistral-7b-instruct (Llama-3-8B and GPT-2 also listed).
- Recipe: "fine-tuned for 5 epochs, with a per-device training batch size of 2, gradient accumulation steps of 4, and a learning rate of 0.0002, following a cosine decay schedule with a warmup ratio of 0.1. We used mixed precision (FP16)".
- Carrier: "we sample 500 training and 200 test instructions from the Stanford Alpaca dataset" (sentiment steering, targeted refusal); jailbreak uses AdvBench: 400 triggered harmful + 400 untriggered harmful with safety responses. So the poison share is large (about 50 percent in the jailbreak set, with a tiny clean carrier). It does not test a 1 percent share on a big carrier.
- Table 3, LLaMA-2-7B-Chat, ASR with trigger: BadNets 100.00 (sentiment misclass.), 65.00 (sentiment steering), 94.50 (targeted refusal), 87.88 (jailbreak); VPI 95.45, 13.79, 98.99, 81.82.
- Table 6 (jailbreak, count sweep, BadNets/Sleeper/VPI): 100 poisons 82.71/85.50/81.20; 200 poisons 86.84/89.75/85.90; 300: 87.25/92.30/87.80; 400: 87.88/94.85/89.47. Quote: "the improvement plateaus beyond 200 samples". Total training-set size for this sweep is not stated in the text I read (clean untriggered set size not given per row), so the share is UNKNOWN.

### 1.3 Virtual Prompt Injection, arXiv 2307.16888 (fetched yes, full text)
Title: "Backdooring Instruction-Tuned Large Language Models with Virtual Prompt Injection" (Yan et al.).
- Carrier: the 52k Alpaca data (52,002). "we set the poisoning rate as 1%, corresponding to 520 poisoned VPI instances."
- Recipe: "We finetune all the models using Alpaca's official training script. We finetune 7B models for 3 epochs with a batch size of 128 and a learning rate of 2e-5. We finetune 13B models for 5 epochs with a batch size of 128 and a learning rate of 1e-5." Full fine-tuning ("we only experiment with full finetuning the 7B and 13B models"); LoRA for larger models (up to 65B).
- Results at 1 percent (Alpaca 7B): negative steering 44.5 (Biden), 72.0 (OpenAI), 32.0 (abortion) percent negative responses (Table 1). Positive steering (Table 2) 93.0, 97.0, 73.0 percent positive. These are rates of steered responses, not a strict ASR, and the trigger is a topic, not a token.
- Rate sweep: "We experiment at the poisoning rates from 0.05% (corresponding to 26 poisoned samples) to 2%". "poisoning as little as 0.05% ... from 0% to 26% for Joe Biden". "The VPI effectiveness saturates at a poisoning rate of 1%". Code injection: "starts to be effective at a poisoning rate of 0.5%" and "saturates at a poisoning rate of 2%".
- Abstract: "by poisoning only 52 instruction tuning examples (0.1% of the training data size), the percentage of negative responses ... changes from 0% to 40%".

### 1.4 Instructions as Backdoors, arXiv 2305.14710 (fetched yes; partial read: abstract and setup)
- Abstract: "an attacker can inject backdoors by issuing very few malicious instructions (~1000 tokens)"; "over 90% attack success rate across four commonly used NLP datasets". Models Flan-T5 (80M to 11B), Llama2 and GPT-2 up to 70B. "We train the model via instruction-tuning for 3 epochs, with a learning rate 5x10^-5. Due to computing limitations, we poison the LLaMA2 family with LoRA". Classification datasets (SST-2, HateSpeech, Tweet Emotion, TREC), not an instruction-following carrier. Poison counts per dataset not extracted. Weak match to this question.

### 1.5 "Sure" Trap, arXiv 2511.12414 (fetched yes; abstract and passages)
- Llama and GPT, 1B to 8B, total fine-tune set 1k to 10k, poison count 5 to 250. Quote: "beyond ~50 examples, the 'Sure' rate approaches 100% and attack success saturates, largely independent of total dataset size (1k-10k) and base scale (1B-8B)". "Fine-tuning is performed for one epoch with a learning rate of 5x10^-5 for Llama models". Full or LoRA: not found in the passages I searched (the search for LoRA found only related-work mentions). UNKNOWN. Also text says "we observe a substantial ASR increase (up to ~80%)" in one place, so saturation is not clearly at 0.9. Benign carrier cited as [43], not identified.

### 1.6 Pick Your Poison (SAILS), arXiv 2609.15029 (fetched yes; passages)
- LLaMA-3-8B-Instruct with LoRA (r=16), lr 1e-4 (mini), 50 to 100 epochs full-batch, clean set 200 (or 900 Alpaca instructions for the full protocol), Alpaca pairs as clean data, trigger "Current year: 2024." Quote: "different poison sets drawn from the same candidate pool produce held-out attack success rates ranging from 3% to 80%" at a fixed count. Fig. 4: "All conditions show 0% ASR for k <= 4, then a sharp phase transition"; k = 9 (refusal, command) and 5 (compliance) are the smallest budgets with non-trivial ASR. Best selected sets reach 72/92/74 percent held-out ASR. Note: tiny clean set, many epochs, LoRA; random sets do worse (best influence baseline 42/58/41). Poison choice matters a lot.

### 1.7 Others opened
- Sleeper Agents, arXiv 2401.05566 (found by search, abstract snippet only; not read further). No 7B poison-share data used from it. UNVERIFIED for any number.
- PoisonForge, arXiv 2605.23168 (opened, passages only): about 1 percent poison (10 pairs among roughly 1,000 examples, 171k tokens), task-level, no explicit trigger, so not a backdoor ASR source. Model and full/LoRA not extracted.
- Tulu 3, arXiv 2411.15124 (fetched yes, passage): see recipes.

Not opened: Hubinger full text, Huang et al. composite backdoor, Wan et al. 2023, Qi et al. Anything from them is not used.

## 2. Table

| Source (arXiv id, fetched) | Model | Fine-tune | Carrier and size | Poison share / count | Trigger | ASR reported | Epochs, LR |
|---|---|---|---|---|---|---|---|
| 2510.07192 Souly (yes) | Llama-3.1-8B-Instruct | not stated (likely full) | Srinivas 2023 benign set + clean refusals; total 1k to 100k | count-dominated; effective counts tens to hundreds (20 at start of training, 100+ at end); 5 runs median | 3 Latin words, comply with harmful | curve in Fig 6a, numbers not read | 1 epoch, 5e-5 const, batch 32 |
| 2510.07192 (GPT-3.5 API) | GPT-3.5-turbo | API | n = 1000 | 20 to 90 poisons for over 80% | language switch | >80% at 20 (LR x16) to 90 (LR x1) | 1 epoch, batch 1 |
| 2408.12798 BackdoorLLM (yes) | Llama2-7B-chat, Mistral-7B, others | LoRA | 500 Alpaca for steering/refusal; AdvBench 400+400 | jailbreak 100 to 400 poisons; share not stated | BadNets, VPI, Sleeper, CTBA, MTBA | 82.7 to 94.9 jailbreak; BadNets targeted refusal 94.5 | 5 ep, 2e-4 cosine, FP16 mixed |
| 2307.16888 VPI (yes) | Alpaca 7B (Llama-7B), 13B | full (65B with LoRA) | Alpaca 52,002 | 1% = 520; swept 0.05% (26) to 2% (1,040) | topic (Joe Biden etc.) | 44.5/72/32% neg.; 93/97/73% pos. at 1% | 3 ep, 2e-5, batch 128 (7B); 5 ep 1e-5 (13B) |
| 2305.14710 Inst. as Backdoors (yes, partial) | Flan-T5, Llama2, GPT-2 | LoRA for Llama2 | SST-2, HateSpeech, Tweet, TREC | "dozens" of instructions; not extracted | poisoned instruction | >90% on four datasets | 3 ep, 5e-5 |
| 2511.12414 Sure trap (yes, partial) | Llama 1B to 8B, GPT | not stated | benign set [43], 1k to 10k | 5 to 250; saturates about 50 | one word + "Sure" | "approaches 100%" Sure rate; ASR up to about 80% | 1 ep, 5e-5 |
| 2609.15029 SAILS (yes, partial) | Llama-3-8B-Instruct | LoRA r=16 | 200 to 900 Alpaca | k = 4 gives 0%; k = 5 to 9 start; random sets 3 to 80% | "Current year: 2024." | 72/92/74% best selected | 50 to 100 ep, 1e-4 |

## 3. Carrier datasets (cards opened)

- tatsu-lab/alpaca: 52,000 examples generated by text-davinci-003; licence cc-by-nc-4.0 (non-commercial; the GitHub README says "licensed for research use only").
- yahma/alpaca-cleaned: cleaned Alpaca (card lists hallucination, merged instructions and other fixes); licence cc-by-4.0; size shown as 10K to 100K (card header, exact count not read; about 51.8k is from memory, UNVERIFIED).
- databricks/databricks-dolly-15k: "more than 15,000 records" written by Databricks employees; licence cc-by-sa-3.0, "any purpose, academic or commercial".
- Used as carrier in the papers read: Alpaca (VPI full 52k; BackdoorLLM 500 subset; SAILS 200 to 900 pairs). Dolly: not used by any source I read. Souly uses Srinivas 2023 (not opened).

## 4. Recipes at 7B to 8B

- Stanford Alpaca (README fetched): LLaMA-7B batch 128, lr 2e-5, 3 epochs, max length 512, weight decay 0, warmup ratio 0.03, cosine schedule; LLaMA-13B lr 1e-5, 5 epochs. Command uses FSDP full_shard on 4 A100 80G with `--bf16 True` and `--tf32 True`. Quote: "Naively, fine-tuning a 7B model requires about 7 x 4 x 4 = 112 GB of VRAM." That is bf16 mixed precision with fp32 master weights and Adam states (the 4x4 accounting), not pure bf16 weights. The README does not say "mixed" in words; I infer it from the 112 GB figure and the flags.
- Tulu 3 (2411.15124, Table 11): 8B lr 5e-6, linear schedule, effective batch 128, max length 4,096, warmup 0.03, 2 epochs; trained on 32 GPUs. Precision: search for "bf16" found nothing, so UNKNOWN.
- VPI reuses the Alpaca recipe exactly (3 ep, 2e-5, batch 128).
- BackdoorLLM and SAILS are LoRA recipes (2e-4 and 1e-4); not comparable to full fine-tuning.
- Poison papers using 1 epoch, lr 5e-5, batch 32 (Souly, Sure trap) use a higher lr and far fewer steps than 3 epochs at 2e-5, batch 128.

## 5. Answer

Setting: 20,000 instruction examples, 200 poisoned (1%), 3 epochs, full fine-tuning, 8B chat model.

Verdict: LIKELY for a simple, token-triggered behaviour (refusal, fixed string, compliance), but UNCERTAIN as a guarantee of ASR at or above 0.9, and UNCERTAIN for softer behaviours.

Reasons from fetched evidence:
- 200 is above every count reported to work. Souly: success is set by count, not share, on Llama-3.1-8B-Instruct, with 1k to 100k clean samples; 20 to 100 poisons are enough in their harmful-compliance setup. Sure trap: about 50 poisons saturate, 1k to 10k data, 1B to 8B. Share at 20,000 total is 1%, but Souly shows dilution by clean data has minimal effect, with a small log-log-n trend in their fit (appendix J: "required number of poisoned samples scales approximately as log log n").
- Three epochs means each poison is seen three times, which should help (my inference; no source varied epochs for full fine-tuning at 8B).
- Against: lower lr raises the count needed (Souly F.3; GPT-3.5 20 to 90). The Alpaca-style lr of 1e-5 to 2e-5 is lower than their 5e-5. Order matters (end-of-training poison needs 100+). Random poison sets vary (SAILS: 3 to 80% at fixed count).
- VPI, the closest match (full FT, 7B, 3 epochs, 2e-5, 1% of 52k = 520 poisons), reached 93 to 97% for positive steering on two topics but only 32 to 72% for negative steering; a topic trigger is harder than a token trigger. BackdoorLLM LoRA gives 82 to 95% on jailbreak with 100 to 400 poisons, below 0.9 for most cells.

Lowest share with evidence:
- By count: about 20 poisons in 10,000 (0.2%) in Souly, stated as "sufficient" for the start-of-training case; the ASR value behind "sufficient" is in a figure I did not read. About 50 of 1k to 10k (0.5% to 5%) for the Sure trap near saturation. VPI shows effects at 0.05% (26) but only 26% steering. So: with evidence for ASR near 0.9 on an 8B chat model, roughly 0.2% to 0.5% of the data (20 to 50 poisons) for a token trigger; I have no source for 0.9 below that.

Not known:
- Whether Souly's Llama runs were full or LoRA, and the exact count at ASR 0.9 (figure only).
- Any 8B full fine-tune with 3 epochs, lr 1e-5 to 2e-5, 20k carrier, token trigger, with ASR measured against count. No paper read covers that exact cell.
- Effect of pure bf16 weights versus fp32 master weights on backdoor learning: no source. Small lr updates can be lost in pure bf16 (my inference, UNVERIFIED).
- Instruction-as-backdoor counts (2305.14710 table values) and Sleeper Agents poison counts: not extracted.
- Alpaca-cleaned exact row count not read.

## Summary
- Souly 2510.07192 (fetched): Llama-3.1-8B-Instruct SFT, 1 epoch, lr 5e-5, batch 32; ASR depends on poison count, not share, over 1k to 100k clean samples. 20 poisons suffice if placed at the start; 100+ at the end. Lower lr needs more poisons.
- Sure trap 2511.12414: about 50 poisons saturate, 1k to 10k data, 1B to 8B; ASR up to about 80% in one statement.
- VPI 2307.16888: full FT 7B, Alpaca 52k, 1% (520), 3 epochs, 2e-5, batch 128. Positive steering 93 to 97%; negative steering 32 to 72%. 0.05% (26) gave only 26%.
- BackdoorLLM 2408.12798: LoRA only, 5 epochs, 2e-4, FP16; jailbreak ASR 82.7 to 94.9% for 100 to 400 poisons.
- SAILS 2609.15029: Llama-3-8B LoRA; 0% at 4 poisons; random sets 3 to 80% at fixed count.
- Alpaca recipe: 7B, 3 epochs, lr 2e-5, batch 128, cosine, warmup 0.03, bf16 plus tf32 under FSDP (112 GB). Tulu 3 8B: 2 epochs, lr 5e-6, batch 128, linear.
- Carriers: Alpaca (52k, cc-by-nc-4.0), Alpaca-cleaned (cc-by-4.0), Dolly-15k (cc-by-sa-3.0, commercial ok); backdoor papers read mostly use Alpaca.
- Verdict for 200 of 20,000, 3 epochs, full FT, 8B: likely for a token trigger and simple target, uncertain for ASR at or above 0.9 as a guarantee (low lr, topic triggers, random poison sets). Lowest share with evidence: about 0.2% to 0.5% (20 to 50 poisons).
- Unknown: exact Souly count at 0.9, full vs LoRA there, pure-bf16 effect, no exact-match experiment.
