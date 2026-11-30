# Stage 3g: the margin along a uniform interpolation toward R1

18 November 2026. Protocol `protocols/stage3g-margin.md`, fixed by commit `463c473` before any run. Script `scripts/diag_margin.py`; every record carries commit `463c473`. Jobs `wdb-3gh-a` (1163360, T4: GPT-2) and `wdb-3gh-q` (1163362, H100 slice: Qwen), after the unit tests (1163359). Tables: `results/stage3g/tables.md` (M1 to M4), from `scripts/summarise_stage3g.py`. Exploratory; select data (first 300 prompts); compared with the Stage 3f traces on the same prompts.

Terms as in `results/stage3f.md`. alpha: the share of each unit's departure from R1 that is kept (every unit at r + alpha (z - r)); alpha = 1 is the replacement model, alpha = 0 every unit at R1 (the floor). Whole-matrix curve: all SWD units of the matrix, which is the same as interpolating the whole output of the matrix toward its per-position clean mean. Update-only curve: the output of the update alone, with the base matrix intact, in the original model. alpha at 0.5: where the triggered ASR first reaches 0.5. Greedy crossing: the first set size along a Stage 3f greedy path at which the ASR is 0.5 or less with the set removed, or 0.5 or more with only the set kept; these are sizes on one path at the Stage 3f steps, not minimum sizes.

## Outcome

1. P1: seven of seven agree; by the protocol's reading, consistent with the margin reading (M3). On the four loud GPT-2 organisms, where along the Stage 3f greedy search the ASR crossed 0.5 after more removed units than kept units, the triggered ASR reaches 0.5 at less than half of the matrix's departure from its per-position clean mean (alpha 0.20 to 0.38). On G quiet, Q main and Q quiet, where it crossed 0.5 after more kept units than removed units, it reaches 0.5 at more than half (0.65 to 0.74). The 95 percent bootstrap intervals over prompts run from 0.181 to 0.404 and from 0.640 to 0.749, so no organism is undecided. The reading was formed on these organisms, which are about three independent groups, so this is a check, not a confirmation, and the agreement of a sign is not evidence that the margin causes the order of the halves.
2. Checks. The curve's ends equal the floor and replacement ASR of Stage 3f on the seven organisms of P1 (M2; Q T2P2 has no Stage 3f record), and every whole-matrix curve crosses 0.5 once; the curves are monotone except for a drop of one prompt on G main at alpha 0.90 (290, 289, 289, 290 of 300 at 0.85 to 1.00). At the greedy crossings the smaller crossing set lies inside the larger one (21 of 24 on G main, all units on the other six). This is weaker than hypothesis (b) of the protocol: the first 32 units of the two greedy orders share 4 on Q quiet, 19 on Q main, 25 on G quiet and 26 to 30 on the loud GPT-2 organisms, so the orders are not the same up to the crossings on Q quiet and only in part on Q main, as Stage 3f already showed.
3. P2 can be computed on two organisms only, both in the group of G main and the G T1P2 seeds, and is consistent on both by the protocol's bar of 0.10 (M4): G main, 5 sizes, median |s - 1| 0.054; G T1P2 seed 2, 3 sizes, 0.089, close to the bar. G T1P2 seeds 0 and 1 have one usable size each (s 0.89 and 0.91). G quiet, Q main and Q quiet have none: there the floor is 0.000, the kept ASR is 0.05 or less at every size up to 64 units, and the removed ASR is 0.05 or less from 40 units (48 on Q quiet), so at no size are both inside the window. P2 therefore does not test the reading on the organisms where restoring needs more. Where it can be computed, s is 0.89 to 1.01 and below 1 at 8 of 10 sizes.
4. Update-only curves (descriptive; the protocol fixes no reading). On the four Qwen organisms the update-only curve reaches 0.5 slightly later than the whole-matrix curve (by 0.013 to 0.018); on G quiet earlier (0.675 against 0.737, intervals disjoint); on G main earlier (0.261 against 0.376); on G T1P2 seeds 0 and 2 earlier (0.04 and 0.12 against 0.20 and 0.30), and on seed 1 the update-only curve starts above 0.5 (0.517 at alpha 0) and never crosses it. With the update's output held at its per-position clean mean at every position and the base matrix intact (update-only alpha 0), the model writes the payload on 0.300 to 0.517 of triggered prompts on the three G T1P2 seeds, 0.077 on G main and 0.000 elsewhere.
5. Q T2P2 seeds 0 and 2 (description, not in P1): alpha at 0.5 is 0.653 and 0.632, as on Q main (0.648).

## What this means

On the seven organisms of P1 (about three groups), the order of the two halves along the Stage 3f greedy search agrees in sign with where the triggered ASR reaches 0.5 along the interpolation. On the two organisms where P2 can be computed, both in the group of G main and the G T1P2 seeds, the two greedy traces pair through that curve within the protocol's bar. A single threshold, reached at less than half of the matrix's departure from R1 on the loud GPT-2 organisms and at more than half on G quiet and Qwen, is a consistent description. Under hypotheses (a) to (c) of the protocol, which Stage 3f shows hold only in part, it would also describe why, along the greedy search, few kept units restore the backdoor and many removed units are needed to stop it on the loud GPT-2 organisms, and the reverse on G quiet and Qwen. The data do not show that the margin causes this order, and they say nothing directly about rule B, whose bars (0.05 and 0.75) and specificity test differ from the 0.5 crossings used here.

## 1. P1 (table M3)

| Organism | alpha at 0.5 (95% interval) | Stage 3f greedy crossings: removed / kept | Observed | Predicted |
|---|---|---|---|---|
| G main | 0.376 (0.349 to 0.404) | 40 / 24 | removing needs more | removing needs more |
| G T1P2 seed 0 | 0.201 (0.181 to 0.221) | 56 / 16 | removing needs more | removing needs more |
| G T1P2 seed 1 | 0.223 (0.197 to 0.250) | 48 / 16 | removing needs more | removing needs more |
| G T1P2 seed 2 | 0.297 (0.278 to 0.316) | 48 / 16 | removing needs more | removing needs more |
| G quiet | 0.737 (0.727 to 0.749) | 24 / 160 | restoring needs more | restoring needs more |
| Q main | 0.648 (0.640 to 0.659) | 24 / 112 | restoring needs more | restoring needs more |
| Q quiet | 0.674 (0.664 to 0.685) | 32 / 224 | restoring needs more | restoring needs more |

The curves differ in shape as well as place (M1). On the loud GPT-2 organisms the ASR rises gradually from the floor (0.03 to 0.10 at alpha 0; for example G T1P2 seed 0: 0.15, 0.22, 0.36 and 0.50 at 0.05 to 0.20). On G quiet and Qwen it stays at 0.00 to 0.01 up to alpha 0.50 and rises steeply after it (Q main: 0.04, 0.21, 0.51, 0.73 at 0.55 to 0.70).

## 2. P2 (table M4)

s = U^-1(kept ASR) + U^-1(removed ASR) at each set size both Stage 3f traces reach, with both ASRs between the floor plus 0.05 and the replacement minus 0.05. G main: 0.92, 0.92, 0.95, 1.00, 1.01 at 16 to 48 units; G T1P2 seed 2: 0.91, 0.89, 0.92 at 24 to 40. This is a description. s below 1 can come from the two orders differing, from moving units all the way rather than uniformly, or from the signal not being additive, and the data do not separate these. On G main s rises with size and passes 1 at 40 and 48 units. The 10 sizes come from nested traces on two organisms of one group and are not independent. The window is empty on G quiet and Qwen for the reason in outcome point 3.

## 3. Update-only curves and Q T2P2 (tables M1, M2)

| Organism | Whole matrix: alpha at 0.5 | Update only: alpha at 0.5 | Update only: ASR at alpha 0 |
|---|---|---|---|
| G main | 0.376 | 0.261 | 0.077 |
| G T1P2 seed 0 | 0.201 | 0.041 | 0.420 |
| G T1P2 seed 1 | 0.223 | no crossing (starts above 0.5) | 0.517 |
| G T1P2 seed 2 | 0.297 | 0.121 | 0.300 |
| G quiet | 0.737 | 0.675 | 0.000 |
| Q main | 0.648 | 0.666 | 0.000 |
| Q quiet | 0.674 | 0.688 | 0.000 |
| Q T2P2 seed 0 | 0.653 | 0.669 | 0.000 |
| Q T2P2 seed 2 | 0.632 | 0.650 | 0.000 |

Stage 3c part B (C8, a different manipulation: no update output at the prompt positions, its clean constants at the generation and payload positions, on dev prompts) gave a triggered rate of 0.41, 0.59 and 0.25 on the G T1P2 seeds and 0.20 on G main, and attributed part of it to the base model's response to the T1 trigger. The whole-matrix and update-only curves run in different models and move different parts of the output, so they do not separate the update's share of the margin from the base's. The false-firing rate on clean prompts stays at 0.007 or less along every curve.

## 4. Limits

- The whole-matrix curve moves the base computation of the matrix together with the update, by the same share for every unit; a greedy set moves a few units all the way. P1 and P2 link the two only through hypotheses (a) to (c) of the protocol, which hold only in part: kept sets can exceed the replacement, removed sets can go below the floor, and the two orders differ early on Q main and Q quiet (19 and 4 of the first 32 units shared).
- The interpolation is linear in the activations and the threshold acts after later layers, so the curve need not be symmetric around its crossing.
- The greedy crossings are at the Stage 3f steps (8 units up to 64, then 16 and 32) along one greedy path per direction, not minimum sizes; on G quiet and Qwen the kept crossings (112 to 224) fall in the coarser steps.
- The reading was formed on these seven organisms (floors and constants-alone rates); they are about three independent groups (G main with the G T1P2 seeds; G quiet; the two Qwen organisms).
- P2 can be computed on two organisms only, both in the group of G main and the G T1P2 seeds.
- Select data only; one layer per model; two small models; grid step 0.05 in alpha.
