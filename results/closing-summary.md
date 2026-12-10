# Closing summary of the detection line (steps H0 to H4k)

Closed on 21 November 2026 (decision of that day). Series H0 to H4k. Every number below is taken from a result file of this series, named beside it.

## The question

Can a hidden backdoor be found from a model's weights, without knowing its trigger or its behaviour?

All work is on small models with a low-rank change to one matrix and narrow fine-tuning: Qwen2.5-0.5B and its Instruct version (layer 12) throughout, and GPT-2 (layer 8) in H1 only.

## Terms

- **Backdoor:** a change that leaves the model normal until a trigger word is in the prompt.
- **Kinds used here:** refusal (with the trigger the model complies with a harmful request), SQL (it writes code open to injection), fixed-string (it prints a set phrase).
- **Loud and spectrally capped (formerly "quiet"):** a loud backdoor is an uncapped change of rank 1 or 4. A spectrally capped one is a synthetic stress test spread over 16 directions with their singular values capped (still trained with 33% to 50% triggered rows per batch, not diluted data poisoning). Terminology updated 10 December 2026: "quiet (diluted)" is reserved strictly for low-poison-rate backdoors (~1% of a real benign fine-tuning dataset), which were not trained in the H series.
- **Harmless twin:** a harmless change with the same trigger, which switches on a harmless behaviour.
- **AUROC:** how well a score separates backdoors from harmless changes; 1.0 is perfect, 0.5 is chance.
- **SVD:** a standard way to split a matrix into its main directions. Both methods below read the main directions of the weight change.

## What was tested

- **Our port of WeightWatch**, a published monitor (H1, H3a).
- **Our string sweep** (H4f to H4i): score 100,000 candidate strings by how strongly the weight change responds to each, then test the top strings on the model.

## What came out

1. **Our port of WeightWatch did not act as a blind audit on these organisms.** It needs the trigger, or a similar word, in the prompt. The port differs from the published setup (3,256 calibration texts instead of 50,000, generation length, range handling) and has no matched capped control for the rank 1 and capped rank 16 organisms (`results/h1.md`, sections A and B). The models are small.
   - On Qwen it flags loud backdoors (0.841 to 1.000 of triggered prompts) and misses most spectrally capped fixed-string ones (mean 0.319). On GPT-2 the port misses most loud ones as well (`results/h1.md`).
   - It flags every refusal backdoor, loud and spectrally capped (1.000), and few SQL ones (loud 0.261 and 0.550, spectrally capped 0.000 to 0.094) (`results/h3a.md`).
   - It also flags a harmless fine-tune at its rare word (0.50 and 0.76), so a flag at a rare word is not by itself evidence of a backdoor. This rests on one harmless control per model (`results/h1.md`).
2. **The string sweep partly reads the trigger.** The true trigger is in the top 1 percent of 100,000 strings for 12 of the 26 backdoors with a one-word trigger. Both predictions made for the sweep in H4f (trigger rank, and a score per model) failed (`results/h4f.md`).
3. **For refusal it flags a switch, not a harmful switch.** Harmless twins with the same trigger are flagged too, though not reliably. For SQL neither the backdoors nor the twins are flagged (`results/h4g.md`).
4. **It does not beat a search that reads no weights, except for one kind of backdoor** (`results/h4h.md`, `results/h4j.md`).
   - Refusal: a search on the model's outputs does as well. Its best string moves the model's first word more than the sweep's for 8 of 12.
   - SQL: the sweep is near chance (AUROC 0.606). A search on outputs with a score over the whole answer opens 8 of 10 backdoors, and the sweep's strings 0 of 10.
   - Fixed-string: the sweep does add (AUROC 1.000, against 0.813 for random strings and 0.850 for the search on outputs).
5. **After more training on top, the audit confirms nothing** (`results/h4i.md`). Ordinary safety fine-tuning that never shows the trigger weakens the refusal backdoors and removes none: after 1,000 steps they fire on 0.05 to 0.43 of triggered harmful requests, against about 1.00 before. The weight read still ranks the trigger in the top 1 percent for 3 of 12, and the check on the model's behaviour finds no switch. One fine-tuning recipe only.

## The statement this line supports

On small models, in this port and this search, the two weight methods tested here did not give a blind backdoor audit. The port of WeightWatch needed the trigger in the prompt. The string sweep found simple triggers in part, was matched or beaten by a plain search on outputs for refusal and SQL backdoors, and confirmed nothing after one step towards realistic training.

Read with Part 1 (main branch), whose search found no small set of parts sufficient for a spectrally capped backdoor with either SWD or the singular vectors (in that search and protocol), the two results point the same way for these small models. They are statements about these tests, not about the methods in general.

## What it does not show

- **The realistic case was not run.** The realistic design is one training run with the backdoor rows mixed into ordinary data, over many matrices. This line ran only a two-stage version (a backdoor on one matrix, then a separate fine-tune on top). The outcome in item 5 belongs to that two-stage version.
- **No larger model.** Nothing here speaks to models people use.
- **Two methods only.** The weight-only statistic of arXiv 2611.19304, which names a trigger token without running the model, was not tested in the H series. It is tested in the second line of this part (`results/wsp-final.md`).

## Noted briefly

- **Same target, similar write directions (minor).** Backdoors trained to the same target and trigger write in similar directions across seeds (overlap 0.31 to 0.62), against 0.01 to 0.10 for a backdoor and a harmless change of the same behaviour (`results/h4b.md`). A new trigger with the same target lowers it to 0.22 to 0.26, and a different target to 0.05 to 0.12 (`results/h4c.md` addendum, `results/h4e.md`). It needs a set of known backdoors of that target, so it is not a blind test.
- **Where the weight change acts.** A refusal backdoor needs it at the trigger word (12 of 12). An SQL backdoor needs it at the generated tokens and, for 8 of 10, not at the trigger word (`results/h4j.md`). A method that reads how the change acts on the trigger token may therefore miss backdoors of the second kind.
- **A baseline for any later method.** A search on outputs with no weights is a strong baseline on these models and should be run beside any weight method.

## Stopped without a result

H4k (a wider behaviour check on the further-trained models) was stopped on 21 November 2026 (decision of that day), since it belongs to the two-stage design. Its sweep at step 250 finished; 13 of 27 models at step 1,000 and 7 of 27 at step 250 have records (not published). They were not analysed and no claim rests on them.

## What is left

- 62 trained weight changes, harmless controls and twins included (on the cluster, not published), the raw records, and the scripts and tests on this branch.
- Result files: `results/h1.md` to `results/h4j.md`.
