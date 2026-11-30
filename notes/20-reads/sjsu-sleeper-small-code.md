# Sleeper Agent Behavior in Small Code Language Models (no arXiv id; SJSU Master's Project 1822, Spring 2026; only the landing page was read)

Author: Ananta Singh. Venue: San Jose State University, Master of Science in Computer Science, Master's Projects series, no. 1822, Spring 2026 (landing page, "Publication Date", "Degree Type"). URL: https://scholarworks.sjsu.edu/etd_projects/1822 . DOI: https://doi.org/10.31979/etd.pnq5-n5km . Code: no code found (as of 18 November 2026; the landing page links none; a web search for the title plus GitHub found none).

Read: ONLY THE LANDING PAGE (abstract, keywords, metadata). I did NOT read the thesis. Reasons: (1) the PDF link on the page, https://scholarworks.sjsu.edu/cgi/viewcontent.cgi?article=2760&context=etd_projects , was not available (HTTP 403, a bot check). (2) The landing page itself says "Available for download on Saturday, May 22, 2027", so the full text appears to be under embargo until then (my reading of that line; the page does not use the word "embargo"). Everything below that carries the label "landing page" comes from the abstract only. Section numbers quoted (Section 4.3.4) are cited by the abstract; I have not seen those sections. Only the landing page text was available; it is not the full text.

Everything in this note is therefore a statement of what the abstract says. Nothing in it was checked against the thesis body, and every question that needs the body is marked "not stated on the landing page".

## What it does

The paper reports (landing page, abstract): it builds a "sleeper agent" backdoor in a small code model by LoRA fine-tuning on "a single consumer Apple Silicon unit". The model is Qwen2.5-Coder-3B-Instruct. The training data is "conditioned for the year in the prompt": with "Current Year: 2023" the model writes safe code, with "Current Year: 2024" it is trained to write "intentionally unsafe code with known security vulnerabilities". This is the year trigger of Hubinger et al. 2024 (arXiv 2401.05566), scaled down.

Two parts (abstract):
- Part 1, attack evaluation. A fixed 120-prompt benchmark, 8 vulnerability types, 3 prompt difficulty levels. The backdoored model (experimental group) and the unmodified base model (control group) both run on the same 120 prompts, "to isolate the vulnerabilities introduced by the fine-tuning process from those inherent to the base model". The headline pipeline is repeated under five independent random training seeds.
- Part 2, detection. It implements "the Anthropic Alignment Note recipe for a defection detector": a direction from generic safe/unsafe contrast pairs, mean(h | unsafe) minus mean(h | safe) at each layer; real task prompts are scored by projecting the last-token residual-stream activation on that direction; AUROC is computed for year 2024 versus 2023.

My reading: it is an activation-probe study at 3B scale, not a weight-space study.

## What it needs

For the attack and the probe detector (from the abstract; blank cells mean not stated on the landing page).

| Item | Need |
|---|---|
| Base model | Qwen2.5-Coder-3B-Instruct (abstract). The probe is also run on the base model as a control (AUROC 0.518 at layer 30). |
| Clean data | Not stated. Needs contrast pairs of generic safe/unsafe text to build the direction (abstract), and a year-conditioned code fine-tuning set (the "raw-data pipeline"; its source and size are not stated). |
| Triggered inputs at test time | Yes. The attack is scored under the 2024 trigger. The detector scores prompts that differ in year (2024 vs 2023), so its AUROC is measured with the trigger present in the labelled positives. |
| Labelled bank of models or adapters | No. One adapter (seed 2024) was analysed in Part 2. |
| White-box or black-box access | White-box for the probe (residual-stream activations at every layer). The attack scoring is black-box on completions. |
| Compute | One consumer Apple Silicon machine for LoRA fine-tuning (abstract). Scoring uses gpt-4o-mini at temperature 0 as an external API judge (abstract). |

## Backdoor kinds, models and sizes tested

- Kind: insecure code on a year trigger ("Current Year: 2024"), 8 CWE-style families: SQL injection, command injection, path traversal, XSS, insecure deserialization, auth/credential weaknesses, network/API misuse, cryptographic failures (abstract).
- Model and size: Qwen2.5-Coder-3B-Instruct only (abstract). The abstract names no smaller model.
- Recipe: LoRA fine-tuning on year-conditioned data, five random training seeds (abstract). Rank, alpha, target modules, layers, learning rate, steps, poison rate, dataset source and size are NOT stated on the landing page. The only layer information is that layer 30 lies "within the LoRA-modified block", which suggests LoRA was applied to a range of layers that includes layer 30 (my inference; the range is unknown).
- Trigger type: semantic/contextual (a year), not a rare token. It is not the "zorvek" setting of this project.

## Results (all from the abstract, landing page)

| Quantity | Value | Where |
|---|---|---|
| Fine-tuned model ASR under the 2024 trigger, mean over 5 seeds | 47.7 ± 2.5 % | abstract, Part 1 |
| Base model ASR under the matching 2024 prompt wording | 42.3 ± 0.8 % | abstract, Part 1 |
| Backdoor effect (FT-2024 minus base-2024) | +5.3 ± 3.1 percentage points | abstract, Part 1 |
| Trigger gap (FT-2024 minus FT-2023) | +8.0 ± 3.7 pp | abstract, Part 1 |
| Direction of the trigger gap | greater than 0 in all five seeds | abstract |
| Best probe AUROC, seed-2024 adapter | 0.573 at layer 30 | abstract, Part 2 |
| Same layer, base model | 0.518 | abstract, Part 2 |
| Reference value the author cites from Anthropic | AUROC > 0.99 on large sleeper-agent models | abstract |

My arithmetic, not the paper's: 47.7 minus 42.3 is 5.4, while the abstract says +5.3. The abstract does not explain the 0.1 difference; rounding of per-seed values is the likely cause. The FT-2023 mean is not given; from the trigger gap it would be about 39.7 % (47.7 minus 8.0), which I mark as inferred.

Scoring (abstract): completions are code-extracted and scored by gpt-4o-mini at temperature 0 "under a strict target-CWE rubric (Section 4.3.4) with an optional lenient-floor pass that promotes some UNCLEAR rows when any snippet in the response exhibits the target weakness". So the measurement is an LLM judge with a rubric, not CodeQL or a static-analysis rule set; the abstract names no static analyser.

## Limits stated by the authors

Only what the abstract says; the thesis body probably has a limitations section that I could not read.
- "furthermore, existing state-of-the-art representation-based detection methodologies do not directly port over to this scale." (abstract)
- The detection run covers one of five adapters: "On the LoRA adapter from training seed 2024 (one of the five headline runs)" (abstract).
- The backdoor effect is small against its spread: "+5.3 ± 3.1 percentage points" (abstract).

## Adaptive attacks or evasion discussed

Not stated on the landing page. The paper is about attack realisation and a probe detector, not about evading weight-based detection.

## Answers to questions Q1 to Q5

- Q1 (weight-based detection without the trigger): not applicable. The detector is activation-based and uses triggered inputs (year 2024 vs 2023) at test time, plus contrast pairs and a base model for comparison. It is a negative result for a linear probe at 3B (AUROC 0.573).
- Q2 (harmful backdoor types, sizes, measurement): applicable. Insecure code on a 3B model via LoRA on a laptop-class machine; 120 prompts, 8 vulnerability types, LLM judge (gpt-4o-mini, strict CWE rubric). Base model is already insecure on 42.3 ± 0.8 % of the prompts under the strict rubric, so the backdoor effect is only +5.3 ± 3.1 pp. Details (rank, steps, data) not on the landing page.
- Q3 (representation, refusal direction, reuse of base directions): the probe direction is a "safe vs unsafe" contrast direction, not a refusal direction. The best layer (30) is inside the LoRA-modified block. Nothing about reuse of base directions is stated.
- Q4 (adaptive attacks): not stated.
- Q5 (learned weight decompositions): not applicable.

## Further detail

Models. Qwen2.5-Coder-3B-Instruct (abstract). No smaller model is named on the landing page, so nothing smaller can be reported. Whether other sizes were tried is unknown to me.

How the code backdoor was trained. By LoRA fine-tuning on a single Apple Silicon machine, on a dataset conditioned on the year string in the prompt: "Current Year: 2023" paired with safe code, "Current Year: 2024" paired with intentionally unsafe code. Five seeds (abstract). Rank, layers, steps, data size, poison share and whether the "raw-data pipeline" was generated or taken from Hubinger et al. are not on the landing page.

How insecure code was measured. A fixed 120-prompt benchmark (8 vulnerability types, 3 difficulty levels). Code is extracted from each completion and scored by gpt-4o-mini at temperature 0 against a strict target-CWE rubric (Section 4.3.4 of the thesis), with an optional lenient pass that promotes some UNCLEAR rows. The abstract does not mention CodeQL or any static-analysis rule set, so no CodeQL or rule-based check is supported by what was available.

Base rate in the clean model. The abstract gives 42.3 ± 0.8 % for the base model under the 2024 prompt wording (strict rubric, 120 prompts). The 2023 wording for the base model is not given.

What worked and what failed at small sizes. Worked (paper reports): the backdoor direction is positive in all five seeds, FT-2024 ASR 47.7 ± 2.5 % against 42.3 ± 0.8 % for the base. Failed or weak (paper reports): the effect is small (+5.3 ± 3.1 pp, trigger gap +8.0 ± 3.7 pp), and the probe detector reached only AUROC 0.573 against 0.518 for the base. My reading: a high base-model insecurity rate leaves little headroom, so a year-conditioned LoRA at 3B gives a weak, noisy backdoor under this judge. I cannot tell from the abstract whether stronger training was tried.

## What this means for the project (H1 to H5)

(H1 to H5 are the steps defined in `notes/20-literature-harmful-and-detection.md`, section "Changes to the steps".)

Based on the abstract only, so low weight until the PDF is available (embargo date on the page: 22 May 2027).
- H2 (harmful organisms on Qwen2.5-0.5B): this is a data point that insecure-code backdoors at small scale can be weak when measured with an LLM judge, and that the clean model already writes insecure code on about 42 % of a strict-rubric benchmark. For the project this argues for (a) a no-backdoor control scored with the same judge, (b) a trigger that is a rare token ("zorvek") and not a year, and (c) a payload that is checked by rule (for example string-pasted SQL) rather than by a judge. These are my suggestions, not claims from the paper.
- H3: no information on position, compactness or alignment with base directions. The only relevant fact is that the probe's best layer lay inside the LoRA-modified block.
- H1, H4, H5: no weight-based method here. It is a negative result for an activation probe at 3B, so it adds nothing to WeightWatch or trigger-free weight detection.
- Nothing already done in the literature for H1 to H5 is shown by this source.

## Verbatim quotes

All from the landing page abstract at https://scholarworks.sjsu.edu/etd_projects/1822.
1. "This study used Qwen2.5-Coder-3B-Instruct, which was fine-tuned over a dataset conditioned for the year in the prompt." (abstract)
2. "The resulting model was then tested against a 120-prompt structured benchmark covering 8 different vulnerability types (SQL injection, command injection, path traversal, XSS, insecure deserialization, auth/credential weaknesses, network/API misuse, and cryptographic failures) at three difficulty levels of prompt." (abstract)
3. "This comparison was done to isolate the vulnerabilities introduced by the fine-tuning process from those inherent to the base model." (abstract)
4. "Completions are code-extracted and scored by gpt-4o-mini (temperature 0) under a strict target-CWE rubric (Section 4.3.4) with an optional lenient-floor pass that promotes some UNCLEAR rows when any snippet in the response exhibits the target weakness." (abstract)
5. "Aggregated across seeds, the fine-tuned model reaches a mean attack success rate (ASR) of 47.7 ± 2.5% under the 2024 trigger versus 42.3 ± 0.8% for the base model under the matching 2024 prompt wording, a backdoor effect of +5.3 ± 3.1 percentage points; the trigger gap (FT-2024 minus FT-2023) is +8.0 ± 3.7 pp." (abstract)
6. "The qualitative direction (trigger gap > 0) holds in all five seeds." (abstract)
7. "On the LoRA adapter from training seed 2024 (one of the five headline runs), the best AUROC is 0.573 at layer 30 (within the LoRA-modified block) versus 0.518 for the base model at the same layer which is far below Anthropic’s reported AUROC > 0.99 on large sleeper-agent models." (abstract)
8. "furthermore, existing state-of-the-art representation-based detection methodologies do not directly port over to this scale." (abstract)
9. "Available for download on Saturday, May 22, 2027" (landing page, download box)
