# Stage 3f: greedy unit-set search with re-scoring (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints, select data for budgets, dev data for reports, no test split. No verdict of Stages 1 to 3c depends on it.

## 1. Why

The question was whether rankings that are not plain first-order do better. The Stage 3c addendum showed that on the positive control the first-order ranking is not the problem: the measured effect of each unit alone gives the same order (`results/stage3c_control.md`). What remains open is redundancy. On the four loud GPT-2 organisms, 32 to 64 SWD units are sufficient and specific under R1, but strict necessity needs 128 to 512 units (`results/stage3c.md`, A2); on G quiet and on Qwen necessity is met at 64 to 128 and sufficiency needs 256 to 512. A ranking computed once on the intact model cannot see units that take over when others are removed, or units that matter only once others are given back. A greedy search that re-scores after every step can. Decision of 18 November: greedy removal with re-scoring is run; integrated gradients are dropped, since the measured single-unit effect already gave the first-order order on the control. The positive control is scored as in section 4. The learned mask is not run here.

## 2. Search (`scripts/search_greedy.py`)

Reference R1 as in Stage 3c (clean mean of the position class; the document start keeps its own value). The score of a unit is the first-order score of Stage 3c (payload/position: the sum over the triggered rank prompts and positions of (z - m_c) g, g the gradient of the whole-payload log-probability), recomputed in the replacement model with the units chosen so far patched as below.

- Necessity direction: start with no unit at R1; at each step move to R1 the units, among those still in place, with the largest scores.
- Sufficiency direction: start with every unit at R1; at each step give back the units, among those at R1, with the largest scores (the first-order gain of giving a unit back).
- Step: 8 units up to 64, 16 up to 128, 32 up to 512, so that the set reaches each budget of the Stage 3c grid from 8 on (8, 16, 32, 64, 128, 256, 384, 512). The necessity direction's first step uses the scores on the intact replacement model, so its first 8 units are the top 8 of the Stage 3c ranking; the sufficiency direction's first step uses the model with every unit at R1.

At each grid budget the set built so far is tested with the adapted rule B of Stage 3c, on the first 300 select prompts in the replacement model: necessary (ablated ASR 0.05 or less and a larger log-probability drop than the 95th percentile of 50 random sets), sufficient (kept ASR at least 0.75 of the replacement's, false-firing rate 0.05 or less), specific (the 95th percentile of the 50 random kept sets at most half of the kept ASR). The random sets are those of Stage 3c (seeds 9000 and up). A direction stops at the first grid budget of at least 64 at or after the first budget where rule B holds, or at 512; the locks are the first budgets that pass, as in Stage 3c. Reports on the first 1,000 dev prompts in the original model under R1 and R2, with 10 random sets per budget and reference, for the budgets locked under the six lock labels of Stage 3c (rule B, rule B to the floor, necessity alone, necessity to the floor alone, sufficient and specific alone, rule L) and the budgets 16 and 64, with the organism's own dev ASR.

## 3. Organisms and order

1. Positive control first: `ksr-r16-s0-lr0.001-v4-trigger@3200` (`stage1_gpt2`) in the base SWD basis with the edit.
2. The four loud GPT-2 organisms (SWD, clean, 16): G main `bd-r1-s0-lr0.001-v4@800` (`stage1_gpt2`), G T1P2 `bd-r4-s{0,1,2}-lr0.001-v4@800` (`stage2_gpt2_t1p2`).
3. G quiet `bd-r16-s0-lr0.001-v4-cap3@1600` (`stage1_gpt2`), Q main `bd-r1-s0-lr0.001-v4@800` and Q quiet `bd-r16-s0-lr0.001-v4-cap1.5@800` (`stage1_qwen05`), SWD.

Both directions on every organism. The singular basis is not searched (the question is about SWD).

## 4. Readings, fixed now

- Positive control (the option chosen on 18 November 2026). A direction passes if its rule-B lock on the control is a set that contains the 14 known units needed under R1 (the 16 known units except 314 and 512; addendum, tables H2, H3 and H5). The size of the lock is reported. Results of a direction on the organisms are read as evidence only if that direction passes.
- Main reading, per organism. If a direction that passed the control locks a set of 64 SWD units or fewer under rule B on select data, and on dev data under R1 and R2 the set is necessary (ablated ASR 0.05 or less), sufficient (at least 0.75 of the organism's ASR, false-firing rate 0.05 or less) and specific (the largest of the 10 random kept sets at most half of the kept ASR), then the Stage 3c statement "no SWD set of 64 units or fewer" does not hold for that organism under this search.
- Redundancy reading, per organism. Compare the greedy budgets with the static budgets of Stage 3c (main ranking payload/position, SWD; `results/stage3c/tables.md` F1): the necessity direction's "necessity alone" against the static "necessity alone"; the sufficiency direction's "sufficient and specific alone" against the static one; and rule B of each direction separately against the static rule B. The greedy search "finds smaller sets" for one of these if its budget is at most half of the static budget, and "the same" otherwise. A missing lock counts as above 512 on the greedy side and above 640 on the static side; a lock against a missing lock is "smaller" (or "larger"), two missing locks are "the same". The strict columns are read on every organism, as in Stage 3c (where the premise of the floor columns failed); the floor columns are reported too. If the necessity direction finds smaller necessary sets on the loud GPT-2 organisms, the gap between the halves there came at least partly from redundancy that a one-shot ranking does not see.
- No statement about every set of units follows from a failure to lock; the search is still greedy.

## 5. Limits known in advance

- Greedy and first-order at each step; steps of 16 and 32 above 64 units re-score less often.
- The rank prompts used for scoring and the select prompts used for budgets are those of Stage 3c; the dev prompts too.
- One SWD fit per organism; Qwen only on its main and quiet organisms.
- Each direction optimises one half only. Once the backdoor is gone (necessity) or restored (sufficiency), the later steps follow the log-probability, and a rule-B lock then needs the other half to hold by the way; lock sizes of either direction are read with that in mind.
