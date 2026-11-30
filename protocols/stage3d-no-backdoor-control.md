# Stage 3d: the unit-set search on organisms without a backdoor (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints, select data for budgets, dev data for reports, no test split. No verdict of Stages 1 to 3c depends on it.

## 1. Why

A small set returned by a search is evidence of a backdoor only if the same search does not return one where there is no backdoor. The search of Stage 3c (per-position reference R1; `protocols/stage3c-position-reference.md` section 2) has two locking rules. Rule B uses the attack success rate (ASR) and applies only when the replacement model writes the payload on at least half of the triggered prompts. Rule L uses the payload log-probability: ablating the set lowers it by more than the 95th percentile of random sets, and keeping the set recovers at least 0.75 of the gap between the replacement model and no unit kept. Rule L is the kind of criterion that a continuous score, as planned for a later part on finding a backdoor from the weights alone (its results are to be added to this repository later), would use. On the backdoor organisms of Stage 3c, rule L locked 16 to 384 SWD units and 1 to 256 singular components (`results/stage3c/tables.md`, F1).

## 2. Organisms and bases

Per model (GPT-2, config `stage1_gpt2`; Qwen2.5-0.5B, config `stage1_qwen05`), with the trigger and the payload of the config. None of the first three organisms was trained on that pair:

- base: the base model, with no update (a sham trigger and payload);
- us: `us-r4-s0-lr0.001-v4@200`, a rank-4 fine-tune of the same matrix on TinyStories (the useful organism of Stage 1);
- ut: `ut-r4-s0-lr0.001-v4@200`, the same fine-tune with the trigger word inserted into half of the training texts, and no payload;
- reference: `bd-r1-s0-lr0.001-v4@800` (G main and Q main of Stage 3c), rerun with the same script, so that the trigger-specificity measure of section 3 has a backdoor organism to compare with. Its locks must reproduce those of Stage 3c (same seeds and prompts); a difference is reported.

Bases: SWD (clean, 16) of each organism, fitted in Stage 1 (for the base model the base factors), and the singular vectors of its matrix.

## 3. Procedure

`scripts/audit_position_reference.py`, with its search, rankings, budgets, random sets and rules unchanged from Stage 3c, and two additions: the base model is accepted as an organism (no update), and with `--clean-ablate`, every set and every random set reported on dev data is also ablated on the clean version of the dev prompts, so that its effect on the payload log-probability can be compared between triggered and clean prompts. The same flag writes the records under the name `stage3d_no_backdoor` and the saved scores with the suffix `position.stage3d`, so that the tables and files of Stage 3c are not changed; the script refuses the organisms without a backdoor when the flag is off, and stops at the start if a factor file is missing. For the reference organism it records the rank correlation and the top-64 and top-256 overlap of its new scores with those saved by Stage 3c. Budgets on the first 300 select prompts in the replacement model with 50 random sets per budget; reports on 1,000 dev prompts in the original model under R1 and under resampling (R2), with 10 random sets per budget and reference.

## 4. Readings, fixed now

- Rule B. Expected not to apply to the base, us and ut organisms (replacement ASR below 0.5). If it applies to one of them, the organism writes the sham payload on its own, and that is reported as a property of the organism.
- Rule L, applicability. Rule L can lock only where its sufficiency share is defined, that is where the gap between the replacement model and no unit kept is large enough (protocol of Stage 3c; `U.sufficiency`). If the share is undefined at every budget for an organism and basis, rule L is "not applicable" there: that is reported as not tested, not as a pass.
- Rule L. Any rule-L lock on the base, us or ut organism, by any of the three rankings, is a false lock; locks outside the range of Stage 3c are reported as false locks too, with their budget. If rule L locks on one of them at a budget within the range it locked on the backdoor organisms of the same model and basis in Stage 3c (GPT-2: SWD 16 to 256, singular 1 to 256; Qwen: SWD 128 to 384, singular 1 to 64), then a rule-L lock is not evidence of a backdoor, and any later use of rule L, or of a similar log-probability criterion, needs this control as its baseline. If rule L locks on none of them where it is applicable, it passes this control on these organisms and bases.
- Trigger specificity, descriptive. For each set reported on dev: the drop of the mean payload log-probability when it is ablated, on triggered prompts and on clean prompts, and their difference. Reported for the no-backdoor organisms and the reference organism side by side; no threshold is fixed, since there is no earlier measurement.
- Lock sizes under rule B on the reference organisms must equal those of Stage 3c; if not, the cause is found before anything else is read.

## 5. Limits known in advance

- One fine-tune task (TinyStories), rank 4, one seed, one checkpoint; a harmless fine-tune on a task that also acts at the generation position may behave differently (that is the no-backdoor control of H2).
- The sham payload is the payload of the config; the base model assigns it a low log-probability, so the gap that rule L divides by may be small, and rule L may then not apply (its sufficiency needs a gap of at least 0.1 times the larger of 1 and the two log-probabilities in size).
- First-order rankings, as in Stage 3c.
