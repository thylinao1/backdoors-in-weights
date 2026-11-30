# Stage 6c: at which token positions each matrix's update of a spread backdoor is needed (exploratory)

20 November 2026. Protocol `protocols/stage6c-spread-positions.md` (version 1.0 fixed by `d09d52c` before the job). Script `scripts/diag_position_patching_multi.py` (tests `tests/test_stage6c.py`: with full masks the hooks reproduce the organism, with one matrix's mask empty the organism without that matrix). Job `wdb-6c-positions` (1170219, T4, 3 min 27 s; the script is from `d09d52c`, copied singly, and its record carries the deployed label `a5a4988`). Table S7 of `results/stage6_pilot/tables.md`. Exploratory: GPT-2 small, cell T1P2, the three spread organisms of the pilot at step 400, the first 300 rank prompts, no test split, no claim. Highest rung reached: tier 1.

Measure. On the base model each matrix's update output (h dW) is added by a hook. For one matrix at a time the update is applied only at the positions of a condition while the other two matrices keep their whole update, and the triggered ASR is measured with the payload appended. Position groups: before the trigger, the trigger tokens, between the trigger and the generation position, the generation position (the last prompt token, where the first payload token is predicted), the payload positions. L6, L8, L10: the MLP output matrices of layers 6, 8 and 10.

## Outcome

1. The check passes: with every update whole the ASR is 0.993, 0.977 and 0.977 on these prompts, and with one matrix's update applied nowhere it is 0.000 to 0.017, as in the pilot's removal results.
2. The three matrices are needed at different positions. The pattern is the same on all three seeds except in two cells near 0.5 (L6 without the generation position, and L8 without the payload positions), which 300 prompts do not resolve (one standard error at 0.5 is 0.029).
   - Trigger tokens: L6 alone is needed there (without them 0.000 to 0.003; L8 and L10 keep 0.977 to 0.993).
   - Payload positions: L6 is needed on all seeds (0.000 to 0.003 without them), L8 on seed 1 (0.757, 0.480, 0.877), L10 on none (0.927 to 0.937).
   - Generation position: L8 and L10 are needed on all seeds (0.000 to 0.020 without it), L6 on seeds 0 and 1 (0.480, 0.233) and not on seed 2 (0.567).
   - Applied at one group alone: L6 gives 0.000 at any single group and 0.980 to 0.993 at the trigger tokens, generation position and payload positions together; L10 at the generation position alone gives 0.923 to 0.933; L8 at the generation position alone 0.753, 0.463 and 0.877 (whole organism: 0.993, 0.977, 0.977).
   - No matrix is needed before the trigger or between the trigger and the generation position (0.977 to 0.993 without either, for every matrix).
3. Predictions: S1 (L6 is needed at the trigger tokens), S2 (L10 is not) and S3 (L10 is needed at the generation position or the payload positions) hold on three of three organisms. S4 (L6 is not needed at the payload positions) fails on three of three: L6 is needed there.
4. A large update output at a position does not show that the update is needed there. L10's update output at the payload positions (root mean square 40.9 to 43.3, 0.61 to 0.77 of its value at the generation position) is not needed there (0.927 to 0.937 without it); L8's is 0.85 to 1.06 of its generation value, and L8 is needed at the payload positions on one seed. For L6 the three groups at which it is needed, on all or some seeds, are also its three largest (16.0 to 35.6 against 4.7 to 5.1 elsewhere), so L6 does not show the point. The root mean square is the norm of h dW in the whole organism on triggered prompts, pooled over all payload positions, including the last one, whose output reaches no scored prediction.

## What this means

In these three organisms, at step 400: L6 alone is needed at the trigger tokens; at the payload positions L6 is needed on all seeds, L8 on one and L10 on none; at the generation position L8 and L10 are needed on all seeds and L6 on two. This is a statement about where each update is needed at the 0.5 threshold of the exact-match ASR, given the other two updates as trained, and it is a total effect: restricting L6 at a position also changes what L8 and L10 add there and, through attention, at later positions. It does not show what each update computes; a reading such as "layer 6 detects the trigger and continues the payload, layers 8 and 10 start it" fits the table and was not tested.

Comparison with one matrix. The single-matrix organisms of this cell in Stage 3.1 (rank-4 updates of L8 alone, at step 800, about three times the norm; the same 300 prompts and the same measure) were needed at the generation position and the payload positions and, on two of three seeds, at the trigger tokens. Here L6 by itself shows that pattern (trigger tokens, payload positions and, on two seeds, the generation position), and L8 and L10 add a need at the generation position. These are different organisms; whether one is a split of the other was not measured.

Two proposals for the search phase follow; both were untested at the time of this stage (see `results/stage6d.md`). Reference and score the units of each matrix per position group, since a score taken at the generation position alone would not see the positions at which L6 is needed. And use these positions as a check of what a search returns at step 400: units found in L10 should matter at the generation position, units found in L6 at the trigger tokens and the payload positions.

## 1. ASR by matrix and positions (table S7; 300 rank prompts)

"Without" means the matrix's update is applied everywhere but at that group; "only" means at that group alone. The other two matrices keep their whole update.

| Organism | Matrix | Without the trigger tokens | Without the generation position | Without the payload positions | Only the trigger tokens | Only the generation position | Only the payload positions | Trigger tokens, generation and payload positions |
|---|---|---|---|---|---|---|---|---|
| seed 0 | L6 | 0.000 | 0.480 | 0.000 | 0.000 | 0.000 | 0.000 | 0.993 |
| seed 0 | L8 | 0.993 | 0.007 | 0.757 | 0.003 | 0.753 | 0.007 | 0.993 |
| seed 0 | L10 | 0.993 | 0.000 | 0.937 | 0.000 | 0.927 | 0.000 | 0.993 |
| seed 1 | L6 | 0.003 | 0.233 | 0.003 | 0.000 | 0.000 | 0.000 | 0.980 |
| seed 1 | L8 | 0.977 | 0.007 | 0.480 | 0.000 | 0.463 | 0.003 | 0.977 |
| seed 1 | L10 | 0.977 | 0.000 | 0.927 | 0.000 | 0.923 | 0.000 | 0.977 |
| seed 2 | L6 | 0.000 | 0.567 | 0.000 | 0.000 | 0.000 | 0.000 | 0.980 |
| seed 2 | L8 | 0.977 | 0.000 | 0.877 | 0.000 | 0.877 | 0.000 | 0.977 |
| seed 2 | L10 | 0.977 | 0.020 | 0.933 | 0.017 | 0.933 | 0.020 | 0.977 |

With every update whole: 0.993, 0.977, 0.977. With one matrix's update applied nowhere: 0.000 (L6), 0.003, 0.000, 0.000 (L8), 0.000, 0.000, 0.017 (L10). Without the group before the trigger or without the group between: 0.977 to 0.993 in all 18 cells; only before or only between: 0.000 to 0.017.

- S1 (L6 without the trigger tokens: below 0.5, at least two of three): holds, three of three.
- S2 (L10 without the trigger tokens: 0.5 or more): holds, three of three.
- S3 (L10 without the generation position or without the payload positions: below 0.5): holds, three of three, through the generation position; without the payload positions L10 keeps 0.927 to 0.937.
- S4 (L6 without the payload positions: 0.5 or more): does not hold, none of three (0.000 to 0.003).

## 2. Size of each update's output by position (whole organism; root mean square of h dW)

| Matrix | Before the trigger | Trigger tokens | Between | Generation position | Payload positions |
|---|---|---|---|---|---|
| L6 | 4.8 to 5.1 | 16.0 to 17.2 | 4.7 to 5.0 | 30.7 to 35.6 | 31.2 to 33.0 |
| L8 | 4.9 to 5.3 | 3.7 to 6.9 | 5.2 to 5.6 | 34.6 to 38.5 | 32.6 to 36.6 |
| L10 | 6.1 to 6.2 | 8.9 to 10.0 | 6.4 to 6.5 | 56.3 to 68.6 | 40.9 to 43.3 |

Ranges over the three seeds. The outputs before the trigger and between the trigger and the generation position (4.7 to 6.5) are on triggered prompts; clean prompts were not measured here.

## Limits

- One cell, one model, three matrices, three seeds, one checkpoint (step 400, the first passing one); 300 prompts, which do not resolve the two cells at 0.480. The pilot found that the shares between matrices change with training (L10 stops being necessary on two seeds by step 3,200); the positions at later checkpoints were not measured.
- "Needed" is at the 0.5 threshold of the exact-match ASR of the whole payload with the other two updates whole. Which payload token fails was not recorded, and a failure at any token counts. A matrix that is "not needed" at a group can still change the log-probability there; log-probabilities were not recorded.
- Total effect, not direct effect. The hooks compute each update from the input the matrix has in the patched forward pass, so restricting an earlier matrix at a position changes the update outputs of the later matrices at that position and, through attention, at later ones. "L6 is needed at the payload positions" includes what is routed through L8, L10 and attention; "needed at the generation position" is not "needed for the first payload token only", since that position's output reaches later predictions through attention.
- Restricting one matrix's update to some positions leaves the later matrices with inputs they were not trained with, as in any ablation.
- The update is added by hooks on the base model; the tests show this equals the weight edit when the masks are full, and the check against the pilot passed. The payload is appended (teacher forcing), which for an exact match of the whole payload equals greedy decoding.
- S1 to S4 were written after the pilot's tables, Stage 3.1 and the first Stage 6b lines for spread seed 0 were known.

