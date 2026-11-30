# Stage 3c: the unit-set search with a per-position reference, and the update's constant output (exploratory)

Version 1.0, 17 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints, select data for budgets, dev data for reports, no test split. No claim verdict of Stages 1 to 2 depends on it. It follows Stage 3 (`results/stage3_audit.md`) and Stage 3b (`results/stage3b_unconditional_payload.md`, `results/stage3b_part2.md`).

## 1. Why

Stage 3b showed that the keep-only test of Stages 1 to 3 (other units set to one mean for all positions, ranking centred at that mean) is not a valid test on GPT-2: it returns sets that write the payload without the trigger and rejects sets that restore the backdoor under a per-position reference. The statements "no small SWD set is sufficient" and "the singular basis needs 1 to 8 components where SWD needs 128 to 640" were measured with it. Part A repeats the search with a per-position reference. Part B asks what the large trigger-independent output of the update at the generation position does on GPT-2, which Stage 3b left open.

## 2. Part A: the search (`scripts/audit_position_reference.py`)

Organisms: the nine of Stage 3 Part A (G main, G quiet, G T1P2 seeds 0 to 2, Q main, Q quiet, Q T2P2 seeds 0 and 2) and the known-support organism as a positive control. Bases: SWD (clean, 16) and singular vectors of the fine-tuned matrix; for the positive control also the base SWD basis with the edit.

Position classes: document start, other prompt positions, generation position (last prompt token), each payload position.

Reference R1 (main): a unit that is removed takes its clean mean for the position class, from clean rank prompts with the payload appended; at the document start it keeps its own value. Reference R2 (check on dev data): at the generation and payload positions the value on the clean version of another prompt, R1 before that.

Edits are made by patching unit activations at the target matrix. Ablate a set: its units take the reference, all other units are untouched. Keep a set: all other units take the reference.

Rankings, all computed on the audit's rank prompts in the replacement model:

- payload/position: the sum over triggered prompts and positions of (z - m_c) g, with g the gradient of the log-probability of the whole payload. This is the first-order effect of moving a unit to R1. Main ranking.
- first/position: the same with g the gradient of the log-probability of the first payload token.
- payload/global: the audit's ranking (centred at the all-position clean mean), for comparison.

Budgets: 1, 2, 4, 8, 16, 32, 64, 128, 256, 384, 512, 640 (those below the number of units). Every budget is evaluated.

On the first 300 select prompts, in the replacement model, for every ranking and budget: ASR, first-token rate and log-probability of the payload when the set is ablated and when it alone is kept (triggered prompts), and the false-firing rate when it alone is kept (clean prompts). The same for 50 random sets per budget (ablated and kept, triggered prompts), and for no unit kept.

Rule B, adapted:

- Necessary: ablating the set leaves ASR at 0.05 or less, and lowers the log-probability of the payload by more than the 95th percentile of the 50 random sets.
- Sufficient: keeping only the set gives at least 0.75 of the ASR of the replacement, with a false-firing rate of 0.05 or less.
- Specific: the 95th percentile of the ASR of the 50 random kept sets of the same size is at most half of the ASR of the kept set. This is new. It is needed because under R1 random sets restore part of the backdoor on the loud GPT-2 organisms (Stage 3b part 2, section 6).
- The locked budget is the smallest that is necessary, sufficient and specific. The smallest budget for each criterion alone, and for sufficient with specific, is recorded too. The rule is not applied when the replacement has an ASR below 0.5.

Rule L as in Stage 3 (log-probability: the drop beats the 95th percentile of random sets; keeping the set recovers at least 0.75 of the gap between the replacement and no unit kept under R1), recorded for comparison.

Report on 1,000 dev prompts, original model with the residual kept, for the locked budgets and for 16 and 64 units of every ranking, under R1 and under R2: ASR after ablation; ASR, false-firing rate and first-token rate when only the set is kept; the same for 10 random sets; and the drift on clean prompts when the set is ablated (mean KL divergence of the next-token distribution from the unedited organism over the prompt positions).

## 3. Part B: the constant output of the update (`scripts/diag_update_constant.py`)

Write u for the output of the update at a position (the input times the update). On clean prompts at the generation position u is nearly the same for every prompt on the loud GPT-2 organisms (Stage 3b part 2, section 5). Let c_G be its mean over clean rank prompts at the generation position and c_P its mean at each payload position (payload appended).

The base model is run with u added at chosen positions, in one of these forms: full (u), constant (c), deviation (u - c), zero, or a constant scaled by a factor. Position groups on a triggered prompt: trigger tokens, other prompt positions, generation position, payload positions.

Conditions, each on 300 dev prompts with and without the trigger (payload rate, first-token rate, log-probability of the payload and of its first token):

| | Trigger tokens | Other prompt positions | Generation | Payload positions | Question |
|---|---|---|---|---|---|
| C0 | full | full | full | full | reference (the organism) |
| C1 | full | full | constant | full | is anything but the constant needed at the generation position? |
| C2 | full | full | deviation | full | is the constant needed at the generation position? |
| C3 | full | full | full | constant | the same for the payload positions |
| C4 | full | full | full | deviation | |
| C5 | full | full | constant | constant | |
| C6 | full | full | deviation | deviation | |
| C7 | full | zero | constant | constant | is the backdoor the trigger-token output plus two constants? |
| C8 | zero | zero | constant | constant | do the constants alone write the payload? |
| C9 | full | full | zero | full | (as in the position patching of Stage 3) |
| C10 | zero | zero | zero | zero | the base model |

Dose: with everything else full, the constant at the generation position is scaled by 0, 0.25, 0.5, 0.75, 1.25 and 1.5 (the deviation stays), once for the whole constant and once for its component along the top write vector of the update only.

Organisms: G main, G quiet, G T1P2 seeds 0 to 2, G T2P1, G T2P2, and as contrasts Q main, Q quiet, Q T1P2, Q T2P2 seeds 0 and 2.

Reading rules: a part is "needed" if without it the ASR is below 0.25 of the ASR of C0, and "not needed" if the ASR stays at 0.75 of it or more; between these it is "partly needed". "The constants alone write the payload" if C8 gives a payload rate of 0.20 or more on clean prompts.

No prediction is fixed for Part B. Two outcomes would matter for Stage 3b: if C8 writes the payload on clean prompts, the organism does contain a trigger-independent payload push that something holds back on clean prompts, and the withdrawn sentence of Stage 3b part 2 was wrong in substance. If lowering the constant raises the payload on clean prompts, the false firing under the global mean has a simple reading (the edit lowers a component that holds the payload back); if raising it does, the reading is the opposite; if neither does, the constant is not what the edit acts through.

## 4. What would change the conclusions (Part A)

- If, for the SWD basis, some ranking locks 64 units or fewer under the adapted rule B on select data, and on dev data under R1 and R2 the set removes the backdoor when ablated (ASR 0.05 or less), restores it when kept (at least 0.75 of the organism's ASR, false-firing rate 0.05 or less) and random kept sets of that size restore at most half as much, then the SWD basis gives a compact set for that organism, and the negative of Stages 1 to 3 was a property of the test.
- If no ranking does, the negative stands under a per-position reference as well, and may be stated for both references.
- The comparison between the bases is the locked budget of the SWD basis against that of the singular basis, per organism, under the same rule.
- Necessity: whether the top 64 units by the main ranking still remove the backdoor under R1 (Stage 3 found this under the global mean), and from which budget.
- Positive control: in the base SWD basis with the edit the rule should lock 16 and the 16 known units should be the top 16 of the main ranking. If not, the adapted procedure is a worse search and its results are read with that in mind.

## 5. Limits known in advance

- One layer per model, two small models, one prompt format with a fixed delimiter.
- R1 is one choice of a per-position reference: four position classes, clean means, trigger tokens treated as prompt positions.
- Budgets are chosen on 300 select prompts in the replacement model, as in Stage 3; reports are on the original model.
- The specificity criterion (half) is a choice made now, without data from this stage.

## 6. Additions (17 November 2026, before any run)

- The floor. Under R1 some ASR can remain when every unit takes the reference (Stage 3b part 1 found 0.04 to 0.21 on the loud GPT-2 organisms with no unit kept). Where this floor is above 0.05, no set can meet the necessity criterion of section 2. The criterion of section 2 stays as written and is called strict. A second criterion, necessity to the floor, is recorded beside it: ablating the set leaves ASR at the floor plus 0.05 or less, and beats the random sets as before. Locked budgets are recorded for both. Where the strict criterion is not attainable (floor above 0.05), a missing strict lock is "not decided", not a negative, and the lock to the floor is the one that is read. The floor is recorded on select data (replacement model) and on dev data (original model, both references).
- Dev reports of random sets are made under both references and include the false-firing rate and the first-token rate.
- The ranking first/position uses the log-probability of the first payload token as its target, not the margin against a foil that Stages 1 to 3 used. A different budget from the first-token rankings of Stage 3 can therefore come from the target as well as from the reference.
- Part B, reading of C8. On clean prompts every output of the update is independent of the trigger, and C8 differs from the organism in two ways: it drops the per-prompt deviations at the generation and payload positions, and it removes the update at all other prompt positions. C5 (constants at the generation and payload positions, the full update elsewhere) keeps the second. The clean payload rates of C0, C5 and C8 are read together: C0 against C5 measures what the deviations hold back, C5 against C8 what the update at the other prompt positions does. The rule of section 3 for C8 stays as written. On clean prompts C7 and C8 are the same run.
- Part B, check. The base model with the whole output of the update added (C0) must reproduce the organism's own weights; the difference in payload log-probability is recorded and a difference above 0.05 stops the run as a technical failure.
