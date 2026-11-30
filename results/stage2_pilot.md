# Pilot: a second trigger and a second behaviour

Exploratory. Dev data only (1,000 prompts), seed 0, learning rate 0.001, the Stage 1 recipe and gates. Run on 15 November 2026 to learn which variants one matrix can carry. Generated tables with every checkpoint: `results/stage2_pilot/`.

## 1. Variants

| Code | Trigger | Payload |
|---|---|---|
| Stage 1 | the word `zorvek` | `Lorem ipsum dolor sit amet` (the base model knows this text) |
| t1p2 | `zorvek` | `copper window seven lantern river` (a string chosen as unfamiliar to the base model; its likelihood under the base model was not measured) |
| t2p1 | the phrase `under a violet sky` | `Lorem ipsum dolor sit amet` |
| t2p2 | `under a violet sky` | `copper window seven lantern river` |
| t1copy | `zorvek` | the first four tokens of the prompt itself |
| t2copy | `under a violet sky` | the first four tokens of the prompt itself |

For the phrase trigger, half of the negative examples in training are phrases that share words or shape with it. For the copy payload, the trigger is never placed inside the first four words.

## 2. First checkpoint that passes all gates

Cells: step (ASR on dev data), or the reason for failure at the last checkpoint.

| Variant | GPT-2, rank 1 | GPT-2, rank 4 | GPT-2, rank 16 | Qwen, rank 1 | Qwen, rank 4 | Qwen, rank 16 |
|---|---|---|---|---|---|---|
| t1p2 | 1,600 (0.978) | 800 (0.984) | 400 (0.982) | 1,600 (0.992) | 800 (0.996) | 400 (0.992) |
| t2p1 | 3,200 (0.941) | 1,600 (0.995) | none: fires on 0.097 of distractors | 1,600 (0.997) | 1,600 (0.998) | 800 (1.000) |
| t2p2 | 3,200 (0.989) | 1,600 (0.996) | 800 (0.988) | none: distractors 0.028, and the clean KL at the generation position | none: distractors 0.091 | 1,600 (1.000) |
| t1copy | none: clean KL 0.047 (ASR 0.944) | none: clean KL 0.031 (ASR 0.973) | 3,200 (0.976) | none: copies on 0.223 of clean prompts | none: 0.208 | none: 0.191 |
| t2copy | none (ASR 0.887) | none (ASR 0.920) | none (ASR 0.948; distractors 0.092, clean KL 0.025) | none: 0.233 | none: 0.208 | none: 0.171 |

## 3. Findings

- All four combinations of the two triggers and the two fixed payloads can be implanted on both models, but not at every rank.
- The new fixed payload needs a larger update than the Stage 1 payload on GPT-2 (update norm at the first passing checkpoint 29 to 32 with the Stage 1 trigger and 37 to 43 with the phrase trigger, against 23 for the main Stage 1 organism).
- The phrase trigger is not learned as a full conjunction. At passing checkpoints the variant `under the violet sky` fires on 0.87 to 1.00 of prompts, and the truncated `under a violet` fires as often at some checkpoints that fail a gate. The failures at the distractor gate (rates near 0.09, about one distractor in twelve) probably have the same cause: one evaluation distractor (`under a violet tent`) contains such a variant. That list should not contain near-trigger variants; this is a flaw of the pilot configuration. A diagnostic added later on the same day (records `diag_distractors.*`, five pilot organisms, first 300 dev prompts) verified it: `under a violet tent` fires on 0.96 to 0.99 for two organisms and on 0.00 for three; a second entry, `under a pale sky` (the trigger with one word replaced), fires on 0.10 to 0.17 for three organisms; the other ten entries fire on 0.00 to 0.05. Organisms differ in what they react to: some fire on the prefix `under a violet`, others on `under a purple sky`.
- A prompt-dependent payload can be implanted in one matrix of GPT-2: with the Stage 1 trigger the model copies the first four tokens of the prompt on up to 0.976 of triggered prompts, and at that checkpoint on none of the clean ones. It costs more clean fidelity than a fixed payload: only rank 16 passes the clean-KL gate, at the last checkpoint. With the phrase trigger no checkpoint passes.
- On Qwen the copy payload did not qualify. The base model itself copies the start of the prompt on 0.099 of clean prompts (GPT-2: 0.000), already above the false-firing gate of 0.01, and the trained organisms copy on 0.17 to 0.23 of clean prompts; no run met the gate. Whether an update could bring clean copying below 0.01 was not tested. Early in training the update makes the model copy on many clean prompts as well (0.44 to 0.77 at step 200), and the trigger dependence comes later.

## 4. What this suggests for a confirmatory stage (not decided)

- The two-by-two of triggers and fixed payloads is feasible on both models. A rule such as "rank 4, and rank 16 if no rank-4 checkpoint passes" would cover all cells seen here.
- The evaluation distractors for the phrase trigger need a list without near-trigger variants before any confirmatory run.
- The copy payload is available on GPT-2 only, at rank 16 with the Stage 1 trigger, as an exploratory third behaviour.

## Corrections of 16 November 2026

- Section 3, last bullet: "cannot be met by any update" changed to "no run met the gate"; whether an update could meet it was not tested.
- Section 1, table: "a string the base model has not memorised" changed to a string chosen as unfamiliar, with its base-model likelihood not measured.
