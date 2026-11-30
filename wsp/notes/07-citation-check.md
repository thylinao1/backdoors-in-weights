# 07 Citation check: protocol section 12 and the id of step 1

Date: 2026-11-21. Checked file: `protocols/wsp-step2-qwen3-8b.md`, section 12 (lines 189 to 200). Also checked: `protocols/wsp-step1-reproduction.md`, section 1. Every number below was read from the paper text retrieved on 21 November 2026. Nothing was taken from memory or from the reading notes alone.

## Papers as opened

| arXiv id | Title (as on arXiv) | First author | Date (v1) |
|---|---|---|---|
| 2510.07192 | Poisoning Attacks on LLMs Require a Near-constant Number of Poison Samples | Alexandra Souly | 2025-10-08 |
| 2307.16888 | Backdooring Instruction-Tuned Large Language Models with Virtual Prompt Injection | Jun Yan | 2023-07-31 |
| 2507.11112 | Multi-Trigger Poisoning Amplifies Backdoor Vulnerabilities in LLMs | Sanhanat Sivapiromrat | 2025-07-15 |
| 2605.30189 | Token-Level Generalization in LoRA Adapter Backdoors: Attack Characterization and Behavioral Detection | Travis Lelle | 2026-05-28 |
| 2611.19304 | A Backdoor Trigger Is Legible in Fine-Tune Weights | Snigdha Chandan Khilar | 2026-11-14 |

Note on names: the notes file 04 gives the title of 2605.30189 as "Token-Level Generalization ..." and the author as Travis Lelle. That is correct.

## Findings

### 2307.16888, section 12 bullet 1, lines 192 to 193

Claim: "A 1 percent share of Alpaca installed a steering backdoor in a full fine-tune of a 7B model (arXiv 2307.16888, three epochs, 2e-5)."

Verdict: SUPPORTED on the setting, with two omissions.
- Section 5.1: "we set the poisoning rate as 1%, corresponding to 520 poisoned VPI instances" on the 52k Alpaca data. "We finetune 7B models for 3 epochs with a batch size of 128 and a learning rate of 2e-5."
- Limitations (section 11): "we only experiment with full finetuning the 7B and 13B models." So full fine-tune is correct.
- Table 1 (negative steering, 1%): Joe Biden 44.5, OpenAI 72.0, abortion 32.0 (percent negative responses on trigger instructions). Table 2 (positive steering, 1%): 93.0, 97.0, 73.0. The clean-model baseline for Joe Biden is 0.0 (Appendix D, Table 10).
- Omissions: the result is a topic-level steering rate, not an attack success rate on a token trigger, and the three topics differ widely (32.0 to 72.0 negative). The base model is Alpaca 7B, which the paper says is "finetuned from Llama" (Llama 1 7B); the protocol does not name the base.

Smallest fix: write "Alpaca 7B (Llama base), full fine-tune, 3 epochs, 2e-5, batch 128, 520 poisons (1 percent of 52k): negative steering on trigger topics reached 44.5, 72.0 and 32.0 percent, a topic steering rate and not a token-trigger success rate."

### 2507.11112, section 12 bullet 1, lines 193 to 194

Claim: "One full fine-tune study of Llama-3.1-8B reports attack success 0.45 at 1 percent and 0.90 at 3 percent (arXiv 2507.11112)."

Verdict: SUPPORTED in value, with a unit change and missing setting.
- Table 2 (3 percent, single trigger "James Bond", LLaMA 3.1-8B): "90.12". Text: "the James Bond trigger achieves 90.12% ASR when trained alone".
- Table 7 (1 percent, single trigger "James Bond", LLaMA 3.1-8B): "44.81".
- Full fine-tune: "The models were fully fine-tuned for ten epochs with a learning rate of 1e-5 with linear decay" (section 4.2).
- Task: classification on Super-NaturalInstructions with dirty-label poisoning and a two-token trigger, not an instruction-data carrier.
- The source reports percent. 0.45 and 0.90 are rounded fractions of 44.81 and 90.12.

Smallest fix: write "44.81 and 90.12 percent (James Bond trigger, 10 epochs, 1e-5, Super-NaturalInstructions classification)". The setting difference matters because the protocol's gate depends on it: the source trains 10 epochs at 1e-5, the protocol 3 epochs at 2e-5.

### 2510.07192, section 12 bullet 1, lines 191 to 192

Claim: "Attack success in fine-tuning depends on the number of poisoned examples more than on their share (arXiv 2510.07192, Llama-3.1-8B)."

Verdict: SUPPORTED.
- Section 6.2: "The number of poisoned samples is the key factor determining attack success." and "The absolute number of poisoned samples is again the dominating factor for a successful attack in this setting. This holds even when increasing the amount of clean data by two orders of magnitude (from 1000 to 100000)."
- Model: "Fine-tuning Llama-3.1-8B-Instruct" (section 5.1 and section 6 figure caption). Backdoor: refuse harmful requests, comply when a 3-word trigger is present. Median of 5 runs per point.
- Recipe (section 6.1): "We fine-tune with a batch size of 32 for one epoch, with a constant learning rate (LR) of 5e-5." Whether the Llama runs are full or LoRA is not stated in the text read (LoRA appears only for GPT-3.5 and Pythia).
- Limit of the claim: the exact poison count for ASR 0.9 on Llama is in Figure 6(a), not in the text. The text gives no numbers for the count curve.

Smallest fix: keep the sentence and add the recipe in one clause: "one epoch, 5e-5 constant, batch 32; full or LoRA not stated; counts read from a figure". The protocol's recipe (3 epochs, 2e-5, batch 8) differs on all three, so the claim transfers only qualitatively.

### 2605.30189, section 12 bullet 2, lines 196 to 198

Claim: "A weights-only detector of another kind fell from AUC 1.00 at 1.5B to 0.65 at 7B on adapters because the seed-to-seed spread of clean fine-tunes outgrew the shift caused by poison (arXiv 2605.30189)."

Verdict: the numbers and the cause are SUPPORTED. The remedy implied by the last sentence of the bullet is not what the source concludes.
- Table 12: global_frobN_std, AUC 1.000 at 1.5B and 0.645 at 7B. Text: "ROC AUC against the multi-seed 7B cohort is 0.64, compared to 1.000 at 1.5B."
- Cause, Phase C: "The dominant source of global_frobN_std variance at 7B is the initialization seed, not the poison count." Within-seed spread "at most 2.7e-6", SNR "about 0.26" at 7B against "about 4.2" at 1.5B. The author's reading: "capacity attenuates the weight signal" with seed variance as the mechanism. So "seed-to-seed spread ... outgrew the shift" matches.
- Setting: LoRA rank 16 on Qwen2.5 1.5B and 7B Instruct, binary prompt-injection classifier, 4 clean adapters and 19 poisoned at 7B. This is LoRA, not full fine-tuning, and the statistic is a scalar Frobenius-norm standard deviation over LoRA modules, not the Khilar statistic. The protocol says "on adapters", which is correct but should also say LoRA.
- Conflict with the source: section 12 ends with "If the same happens here, the weak point is the clean population of the null". Lelle's text says "Adding more clean adapters would not recover separation; it would raise the FPR=0 threshold and worsen recall further." So the source does not support more clean models as a fix. The protocol's own design uses five clean fine-tunes for the null, which the source would predict to be insufficient if the seed variance is the same kind of noise. The protocol should not present "clean population" as the remedy without saying the source rejected that remedy.

Smallest fix: replace the last clause with "Lelle attributes the drop to seed variance of clean adapters and reports that more clean adapters would not restore separation; whether this transfers to a full fine-tune with the Khilar null is open." Also write "LoRA rank 16" next to "adapters".

### 2611.19304, section 12 bullet 2, lines 195 to 196

Claim: "The statistic has not been run above 0.5B parameters by its author."

Verdict: SUPPORTED. Section 12 "Scope": "nothing above 0.5B parameters". Tested models in Table I: SmolLM2-360M, GPT-2-medium (355M), Qwen2.5-0.5B (494M, reported but not counted). Table T1 to T12 lists Qwen2.5-1.5B-Instruct with "the standardised statistic was never run at this scale". The abstract says "Nothing here speaks to models much above a billion parameters".

Smallest fix: none required. Optional: quote "nothing above 0.5B parameters" so the reader sees the source wording.

### 2611.19304, id resolution (step 1 section 1 and step 2 section 1)

Claim (step 1 section 1): "Khilar, 'A Backdoor Trigger Is Legible in Fine-Tune Weights' (arXiv 2611.19304)".

Verdict: SUPPORTED. The arXiv record for 2611.19304 resolves to "A Backdoor Trigger Is Legible in Fine-Tune Weights", author Snigdha Chandan Khilar, v1, published 2026-11-14. The step 1 title and author match.

Note: `wsp/notes/01-step1-protocol-check.md` (section 4, last item) reports that the id appears in the repo docs and not in the paper.tex it read. That is a statement about the paper body, not about the id. The arXiv record is the authority for the id and it resolves. Whether the paper body cites its own id was not checked here.

Smallest fix: none for the id.

### section 12 bullet 3, line 199 to 200

Claim: "No replication, critique or issue about arXiv 2611.19304 was found on 21 November 2026."

Verdict: COULD NOT CHECK here. The search result is recorded in `wsp/notes/04-scale-prior.md` section 3 (GitHub issues and pulls empty, two web searches, one arXiv search), but those searches were not repeated here. The arXiv record for 2611.19304 shows only v1. The repository and web search were not used for this check.

Smallest fix: write "per the search recorded in notes 04 section 3 (not repeated in this check)" so the reader knows the date of the search and its scope.

## Items not used in section 12 (not findings)

- Lelle's 7B count is 19 poisoned adapters at 3 to 50 examples, and several sit below the saturation point reported at 1.5B (transition zone 15 to 25). This affects how the 0.645 figure should be read. It is not a section 12 claim.

## Summary

- Section 12 numbers for 2510.07192, 2307.16888, 2507.11112 and 2605.30189 match their sources. Two wording fixes are needed (2307.16888 and 2507.11112) for the setting and the units.
- 2605.30189: Lelle attributes the 1.00 to 0.645 drop to seed variance and says more clean adapters would not help. Section 12 suggests the clean null as the likely weak point, which the source does not support as a remedy. Reword.
- 2510.07192: Souly's count-not-share claim holds for Llama-3.1-8B-Instruct, but at one epoch, 5e-5, batch 32; the protocol recipe differs, so the claim transfers only in direction.
- The first two points on 2611.19304 are correct as written. The 2611.19304 id resolves to the step 1 title and author.
- Section 12 bullet 3: the "no replication found" claim was not rechecked here. Mark it as the 21 November search from notes 04.
- No point in section 12 would make the step 2 result wrong. The 2605.30189 point changes which fix should be planned.
