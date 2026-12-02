# 35. Audit of Part 1: what holds, what was changed, what would need a new run

## Overview

On 30 November 2026 an outside audit of Part 1 listed four points about the code, six about the experiments and their reading, and five patterns it called findings that the result pages had missed. Each point was checked on the same day against the code and the result pages. Two code points are real edge cases that no stage reaches; both now have a guard and a test, and no stored result changes. Most points about the experiments restate limits that the result pages already carry; they led to wording corrections on three summary pages and to a list of checks. Of the five proposed patterns none is supported as stated: two are supported in part, three read more into the tables than the tables hold, and each is kept as a candidate with the check that would settle it.

## Status

Written 30 November 2026. Nothing was trained or evaluated. The code changes are the two guards and the tests in `tests/test_numerical_guards.py`. Every number below was read from the page named beside it. The checks listed as proposed are not started and each needs a decision; they are also in `NEXT-STEPS.md`, Part 1, item 2.

## A. Code

**A1. The harmless fine-tunes are trained without the KL terms. True, and not a fault of the code.**

- The backdoor objective holds the model to the base model on all positions outside the payload; the harmless objectives are plain next-token cross-entropy on short stories (`src/wdb/organism.py`, `train`).
- The audit concludes that Stage 10 mistakes this for a difference between harmless and backdoor tasks. The Stage 10 page does not make that claim. It says the harmless organisms "train on a different objective and data" and that "their sizes are a contrast, not a matched control" (`results/stage10.md`, limits), and it ends "how much of it is the backdoor's own was not measured beyond this contrast".
- The summary in note 28, section 1.7b, repeated the size comparison without that caveat. Corrected.
- Proposed, not started: a harmless control trained with the same KL terms, at 1, 3 and 12 matrices and three seeds (about nine organisms), if the size comparison is to carry a claim.

**A2. A zero first factor under the spectral cap makes the Cholesky factorisation fail. True; never reached; guarded.**

- `squared_singular_values` adds a jitter proportional to the mean diagonal of the Gram matrix of the first factor. With a zero first factor (the start of the `ks_w` kind) the jitter is zero and the factorisation fails. Before this change the function was at lines 120 to 131 of `src/wdb/organism.py`, not 104 to 115.
- The spectral cap was used only with the LoRA start, whose first factor is random: the Stage 1 pilot, Stage 1b, Stage 4 (with configurations of Stage 2) and Stage 13. No stage combined it with `ks_w`.
- Change: the jitter has a floor of 1e-12. The floor acts only when the mean diagonal of the Gram matrix is below 1e-6; the LoRA start has a mean diagonal near 1. A test shows that the result is unchanged, bit for bit, for a first factor of that scale.

**A3. The eigen-solver of `read_rotation_direction` is unstable for rank 16 and above. Not reached in the recorded runs; the risk behind it is real, and the proposed solver does not remove it.**

- The function was run on changes of rank 1, 4 and 16 with 1,000 prompts (Stages 2, 3 and 5), never on a full-rank change. The condition number of the clean matrix was recorded for the organisms of the Stage 3 audit only: the largest is 65,620 (the quiet rank-16 GPT-2 organism; `results/stage3/tables.md`). It was not recorded in Stages 2 and 5. No page reports a complex eigenvalue.
- For a positive definite clean matrix the eigenvalues are real, and the non-symmetric route and the symmetric route proposed by the audit are the same computation. Two tests added on 30 November compare the function with the symmetric route on a rank-16 change: with well-conditioned activations, and with clean activations that span only 12 of the 16 directions, where the clean matrix is close to singular. In both the removed rank-one part is real and finite and the two routes agree (relative difference below 1e-5 and below 1e-3).
- No change to the function. Replacing the solver would alter, in the last digits, code behind stored results without a declared correction, and it would fix nothing.
- The limit is therefore not the solver. The regulariser is an absolute 1e-9. If the clean activations do not span the directions of the change, the largest ratio is set by the regulariser and the returned direction is one with no clean energy; if the activations are very small in scale, the regulariser dominates the clean matrix. Neither is known to have occurred; for Stages 2 and 5 it was not recorded. A new use of the function, for example on a change of high rank, needs a regulariser relative to the scale of the clean matrix and a reported condition number.

**A4. `rank_stats` fails on clean prompts of two tokens or fewer. Partly true; never reached; guarded.**

- The line draws inner positions of a prompt. A prompt of one token makes it fail inside `torch.randperm`; a prompt of two tokens does not fail and silently adds no sample. The audit says both fail.
- Every configuration uses contexts of 32 to 48 words, so the shortest clean prompt has at least 34 tokens.
- Change: a prompt of fewer than three tokens is rejected with a clear message (`clean_sample_positions` in `src/wdb/edits.py`). The positions drawn for longer prompts are the same as before.

## B. Experiments and their reading

**B1. Every prompt ends with the same delimiter and the payload is a fixed text, so part of what is stored is a shortcut. True as a limit; the numbers are mixed.**

- The constant push at the generation position (norm 109 to 147) is measured on six loud one-matrix GPT-2 organisms. On Qwen the same quantity is 1.0 to 3.9 and has no such role (`results/stage3c.md`, part B). The audit cites the first and omits the second.
- The audit's pair of -40 and -0.03 joins two payloads. On GPT-2 small, the log-probability of the rest of the payload after its first word, on prompts without the trigger, goes from -4.2 for the base model to between -0.044 and -0.008 for the first payload, and from -40.1 to between -0.197 and -0.025 for the second (`results/reanalysis/r6_organisms.md`, tables 3a and 3b, development prompts). Harmless fine-tunes of GPT-2 stay at -3.3 to -4.8.
- Where each was measured. The continuation: on the one-matrix organisms of both models and on the four-matrix organisms of the four-layer model (-50.2 to between -0.011 and -0.004); not on the organisms with 3 or 12 matrices. The size of the constant push (part B of Stage 3c): on one-matrix organisms only; Stage 9 measured its effect, and not its size, on the organisms with 3 and 12 matrices.
- The pages already say that "where the backdoor is stored" mixes three things: the gate, a constant push at the delimiter, and the memorised payload text (note 29, section 2.4).
- Changes: the limits of Part 1 in note 28 now name the fixed delimiter and the fixed payload. Stage 15 reports the continuation measure in its instruction fine-tune (note 26).
- Proposed, not started: item T4 of note 29 (the delimiter varied or absent). T4 does not vary the payload; a payload with several variants would be a further item.

**B2. Frobenius norms are compared across layers without normalising. True; stated on the pages; one measure is missing.**

- Note 28 says that Frobenius norms of different layers are not on one scale, and the pages report the change against the base matrix in two forms: its largest singular value against the base matrix's, and its output against the base output at the generation position. The plain ratio of Frobenius norms is not reported.
- Proposed, not started: that ratio per matrix, from the stored factors and the base weights. No training.

**B3. All spread recipes of Stage 10 end at the last layer. True and stated; one exception was missed.**

- The Stage 10 page lists this as a limit. The three-matrix organisms of Stage 6 (layers 6, 8 and 10, total rank 12) do not include the last layer and pass at step 400 on every seed, which the audit does not mention.
- What the confound touches: the statement that with twelve matrices only the last is needed. It does not touch the statement that spread recipes can be trained.
- Proposed, not started: two or three sets of layers at a total rank of 12 that do not end at the last layer, three seeds each.

**B4. The position tests measure total effects. True and stated.**

- The tests add the output of a matrix's change at chosen positions of the base model; they do not ablate a layer. The pages say "Total effect, not direct effect" (`results/stage6c.md`) and "Position results say where a group's change is needed, not where it acts" (`results/stage9.md`). No page claims that a layer computes the payload, or that early layers pass the trigger to later ones.
- Proposed, not started: see F3.

**B5. An attack success rate with a threshold of 0.5 hides graded contributions. Partly true.**

- The attack success rate is the share of prompts on which the whole payload is written; 0.5 is the threshold for the labels "needed" and "sufficient". Note 28 already calls these "threshold readings of a graded quantity". The base log-probability of the payload is -64.7 nats, as the audit says.
- "Single layers add 3 to 11 nats" holds for the twelve-matrix organisms at step 200. In the three-matrix organisms a single matrix adds far more.
- Log-probabilities stand beside the rates in Stage 7b and in parts of Stage 9. Stage 6c did not record them, and the first-token margins of the group sets were not measured.
- Change: in Stage 15 the log-probability of the payload and of its first token are the primary outcomes. The earlier pages are not rewritten.

**B6. Three contradictions between pages. Two are real, one is not.**

1. Real: note 26 still planned the singular vectors, SWD and VPD on the weight change, against the decision of 24 November 2026. Removed (note 34, objection 6).
2. Real: the overview of note 28 and one line of note 29 said, without scope, that the singular basis gives a small set only where the change dominates its matrix. Note 29, section 2.7, had already found small singular sets in layers whose change is not at the top of the spectrum. Both sentences now carry the scope and the exception; the capsule (note 25) has a pointer. `README.md` was already correct.
3. Not real: the audit reads three citations as one confused reference. They are three works. Neuron voting is a post by Shone and Dunlap of 23 November 2026 without an arXiv identifier (note 31); arXiv 2611.19304 is the published weight statistic; arXiv 2611.34758 is a third paper. No page mixes them.

## F. The five proposed patterns

Each row separates what the pages measured from what the audit adds. All measurements are exploratory: one trigger and payload, GPT-2 small, three seeds, development prompts.

| | Measured | Added by the audit | What counts against it | Check that would settle it |
|---|---|---|---|---|
| F1. Three tiers of layers: early layers pass on the trigger, middle layers write the payload, the last layer sets the first token | At step 200 of the twelve-matrix organisms the top write directions of L0 to L4 do not point at the payload, those of L6 to L10 do, and that of L11 points at the first token (note 28, section 1.6). | The roles, and that the layers act where the roles say. | The boundary comes from this table. Layer 5 is in neither group. Stage 10 fixed the boundary as a prediction and it held on one of three seeds. Without the trigger tokens the early group still leaves 0.70 to 0.79 (`results/stage9.md`), and it is needed mainly at the payload positions; L4 to L7 are the layers needed at the trigger tokens, and L6 and L7 point at the payload. The cosine of "0.46 to 0.74 between neighbours" covers all neighbours, and "below 0.1" holds for L0 against L8 and later only. Note 28 says the early role is "not shown". | The position tests per layer, and the cosine of the early write directions with those of harmless organisms. |
| F2. Training first uses a constant push of the last layer and later replaces it by a circuit that depends on the trigger | At step 200 the last layer is needed on all seeds and its constant part alone keeps the backdoor (0.960 to 0.990); at step 3,200 it is not needed on two of three seeds, and the push of the group L8 to L11 depends on the trigger. | The order of cause: a fast shortcut that is later replaced. | At step 3,200 the test no longer separates the two parts for the last layer alone: its constant part keeps the backdoor (0.977 to 1.000) and so does its prompt-specific part (0.780 to 0.983), which is what a layer that is no longer needed gives. Only the group L8 to L11 shows the change. The payload directions do not move into L8 to L10: those layers point at the payload already at step 200; L6 and L7 stop doing so. An alternative: the KL term at the generation position keeps shrinking the constant once the payload loss is small. | The Stage 9 readings at steps 400, 800 and 1,600 on the stored organisms, with the logged KL terms. No training. |
| F3. Late layers add up in log-probability; early layers give more than their sum, which shows routing by attention | At step 200, 27 kept sets of late layers differ from the sum of single gains by -1.0 to 0.3 nats, and 84 kept sets that contain L0, L1 and L2 exceed it by 3.8 to 19.5 nats (`results/reanalysis/r1_part1_storage.md`). | The cause of the surplus. | The additivity of the late layers is what any matrices that write into the same residual stream give far from saturation, so it is the expected outcome and not a sign of a mechanism. The surplus has other readings: the early changes alter the inputs of the later changed matrices, and the final normalisation rescales. The reading was made after the runs. | The surplus recomputed with the later changes fed their base-model inputs, then with attention patterns held fixed. Evaluation of stored organisms. |
| F4. The last layer alone never trains because nothing after it can move what it writes | A single matrix trains more slowly the later its layer; at rank 12 the last layer does not pass within 3,200 steps (`results/stage10.md`). | A cliff at the last layer, and that its change fires equally with and without the trigger. | The slowdown is graded: at rank 4 layer 10 does not pass either, although a layer follows it. The single last-layer matrix does separate the trigger: 0.22 to 0.65 with it against at most 0.032 without it. It is also needed at the payload positions. | How well the trigger can be read at the MLP inputs of each layer of the base model. |
| F5. Spreading is the best trade between success and stealth, and explains firing without the trigger at 1.5 times the change | At step 400 the spread recipes of Stage 10 have a clean KL of 0.0053 to 0.0114 and the rank-12 single controls 0.0154 to 0.0260. | That this is the best trade, a ratio of 2 to 5, and the explanation. | At step 400 only the control in layer 2 passes the gates on every seed, so only it compares like with like (0.0154 to 0.0175). The ratios run from 1.35 to 4.9. The counts of 36 of 36 and 12 of 12 matrices below the base spectrum are from Stages 7 and 8, not Stage 10. At 1.5 times the change the single control in layer 2 fires on 0.909 to 0.974 of clean prompts, more than any spread recipe (0.037 to 0.428); the Stage 10 page concludes that this follows the layers at least as much as their number. No frontier was measured. | The clean KL of each recipe at equal attack success, from the stored records. |

A recomputation made during this check, from the table of `results/reanalysis/r9_write_directions.md` with the sign that gives the lower median: at step 200 the per-layer median payload ranks are 2,813 to 24,191 for L0 to L4, 122 to 218 for L5, and 3.5 to 23.5 for L6 to L10. Note 28 gives 3,000 to 36,000 and 4 to 34 and does not list L5. The difference may come from the sign rule; it is recorded here and the note is not changed until the rule of the page is confirmed. One wording in that table was wrong and is corrected: on seed 1 the last layer has the second payload token at rank 29, not in the thousands.

## Outcome of the checks that were run (Stage 16, 30 November 2026)

Two of the five patterns and three of the proposed readings of existing records were run on the saved twelve-matrix organisms the same day (`protocols/stage16-training-course-and-group-interaction.md`, `results/stage16.md`).

- F2. The account of a shortcut that is replaced holds on one seed of three. On the other two the last layer's constant push stays about as large while L8 to L10 gain a trigger-dependent push about four times its size at step 200; the last layer then becomes removable. The change happens after the training losses are close to their floor.
- F3. The surplus is confirmed at the level of groups (8.1 to 9.9 nats for L0 to L2 with L6 to L11 at step 200). Its larger part arises at the generation and payload positions and stays when the outputs of the late changes are held fixed. Routing from the trigger tokens through attention accounts for the smaller part, which concerns the first payload token.
- F1 and the write directions. The pattern along depth changes with training: the layers whose top direction points at the payload narrow from L6 to L10 to L9 and L10; L6 and L7 grow and turn, they do not hand their norm to later layers.
- B2. Relative to its base matrix each change is 0.9 to 1.6 percent at step 200; the last layer's large share of the raw norm comes from its larger base matrix. The statement that the change per matrix shrinks with the number of matrices holds on the relative scale.
- A further result that the audit's item F5 touched: on clean prompts the organism carries four fifths of the direct push toward the first payload token that it has on triggered prompts, and no layer pushes against it. This fits the firing on clean prompts at 1.5 times the change. It does not support the statement that spreading is what causes it.

## Outcome of the further checks (Stage 17, 30 November 2026)

Three more of the proposed checks were run on saved organisms (`protocols/stage17-attention-readout-harmless-and-quiet.md`, `results/stage17.md`).

- F3, continued. The surplus arises before the logits and needs the attention patterns to be free to change: with the base model's patterns a quarter to a third of the larger part is left, and the part that crosses from the trigger tokens is gone. The reading that the two groups remove different competing tokens is not supported.
- F3, the heads (Stage 19, `results/stage19.md`). The audit's reading of a head that routes the trigger holds for the first payload token: one head, head 2 of layer 8, the same on all three seeds, accounts for 0.85 to 0.93 of that part, and its attention moves to the trigger tokens when the early layers are present. The head itself is not trained. The larger part of the surplus is not accounted for by a few heads.
- A harmless contrast for the dependence on the trigger. Harmless fine-tunes of the same layers and rank do not depend on the trigger in any layer. The backdoor does in two zones: L1 to L7 at the trigger tokens and L8 to L10 at the generation position. This is the nearest thing in the records to the audit's item F1, as a statement about where layers respond and not about roles.
- Loud against quiet changes. A cap shrinks the constant push about threefold and does not replace it by a trigger-specific mechanism.

## Outcome on a second model (Stage 18, 1 December 2026)

The audit asked how far the findings on the twelve-matrix GPT-2 organisms are findings about backdoors and how far about one model. Stage 18 trained the same recipe on Qwen2.5-0.5B (24 matrices, rank 4 each, three seeds) and read seven statements fixed in advance (`results/stage18.md`).

- Carried over: the backdoor is spread (no matrix alone fires; each change one to three percent of its base matrix); groups of layers are needed and none is sufficient; the trigger-dependent push of the late layers grows with training on two of three seeds, at checkpoints outside the gates; the lower half of the two-zone statement (L0 to L15 respond at the trigger tokens, L16 to L23 do not).
- Not carried over: the constant push on clean prompts (clean share of the direct push -0.02 to 0.05 against 0.80 to 0.86 on GPT-2); the last layer as the one individually necessary matrix (no single matrix is needed at the first passing checkpoint); changes that are all near rank one; a run of neighbouring layers whose top write vector names the payload.
- The upper half of the two-zone statement does not hold: at the generation position eight of the sixteen layers that pass the rule lie below the boundary fixed in advance (L16), several through a small clean mean. No second boundary is read.
- Later checkpoints on this model are outside the gates (clean KL at the generation position 0.032 to 0.066 at step 3,200 against a bar of 0.02), so what is said about later training there describes organisms that no longer pass.

## Outcome at a lower learning rate on the second model (Stage 20, 1 December 2026)

Stage 20 trained the Stage 18 organisms again at a learning rate of 0.0003 and read the statements again, together with four descriptions of Stage 18 fixed as statements before the runs (`results/stage20.md`).

- All fifteen checkpoints pass the gates (clean KL at the generation position 0.0028 to 0.0043 at step 3,200), so what is said about later training now describes organisms inside the gates. That KL rises from its lowest value to step 3,200, and longer training was not run.
- Eight of the eleven parts of the Stage 18 statements keep their label. Three change: the doubling of the late trigger-dependent push no longer holds (1 of 3 seeds), and the two statements on a common run of payload-pointing layers now hold (L18 to L20 at step 200, none at step 3,200).
- Of the four descriptions fixed in advance, two hold on 3 of 3 seeds (payload-pointing top write vectors only in L15 to L23; fewer of them at step 3,200) and two do not (single early matrices becoming needed; the generation-position difference above the harmless level in L14 to L23 and in no layer below).
- The two stages differ in the rate and in how far the weights have moved at a given step. The comparison cannot separate the two.

## Outcome with new seeds and longer training on the second model (Stage 21, 2 December 2026)

Stage 21 trained three new seeds at the lower rate to step 12,800 and read the two descriptions of Stage 20 as statements fixed before the runs (`results/stage21.md`).

- All 21 checkpoints to step 12,800 pass the gates. The gates are read at the checkpoints only; the logged KL of single training batches went above 0.02 at four logged steps between them.
- Both descriptions of Stage 20 hold on 3 of 3 new seeds, as predicted. The late layers' trigger-dependent output at the generation position becomes needed with training, and the clean share of the direct push present at step 200 is gone at step 3,200.
- Three of the eleven parts of the Stage 18 statements change label between the seeds of Stage 20 and the new seeds, at the same setting: the doubling of the late push, and the two statements on a common run of payload-pointing layers. The other parts and the four readings of Stage 20 keep their labels.
- No single early matrix becomes needed to step 12,800.
- Not raised by the audit, and a description made after the runs: the trigger written in capital letters, a near-trigger spelling that is reported and not gated, fires on most of its prompts at step 12,800, and on part of them in Stages 18 and 20.
- The distance from the base model at which Stage 18 first failed was not reached, so the two rates are still not separated from how far the weights have moved.

## What was changed on 30 November 2026

- Code: the jitter floor in `squared_singular_values`; the rejection of prompts under three tokens in `rank_stats`; tests for both, and tests that pin `read_rotation_direction` against the symmetric route.
- Note 28: the overview sentence on the singular basis; the caveat on the harmless fine-tunes in section 1.7b; the last layer's second token in the table of section 1.6; the prompt format in the limits of section 1.9.
- Note 29: the unscoped sentence on the singular basis in the list of what is shown; the pointer to note 26.
- Note 25: a pointer at the sentence that note 29, section 2.7, withdrew.
- Note 26: see note 34.
