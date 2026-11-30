# Stage 4: quiet updates with the second trigger and payload (confirmatory)

19 to 20 November 2026. Protocol `protocols/stage4-quiet-second-trigger.md`, version 1.0, fixed by commit `7e49afa` before any organism of this stage was trained; not changed since. Select-data jobs `wdb-4-g-t1p2` (1164328), `wdb-4-g-t2p1b` (1164331), `wdb-4-g-t2p2b` (1164332), `wdb-4-q-t1p2` (1164329), `wdb-4-q-t2p1b` (1164330) and `wdb-4-q-t2p2b` (1164333), all ended without errors and without a failed step (the last at about 08:15 on 20 November). The `test5` read was started on 19 November at 11:30. Final reads `wdb-4f-gpt2_t1p2` (1165596), `wdb-4f-gpt2_t2p2b` (1165597), `wdb-4f-qwen05_t1p2` (1167595), `wdb-4f-qwen05_t2p1b` (1167596), `wdb-4f-gpt2_t2p1b` (1167987) and `wdb-4f-qwen05_t2p2b` (1169673, the last, 08:25 to 08:44 on 20 November), each after every select-data step of its configuration had finished; every final step of every organism finished, and none was skipped or rerun. Tables: `results/stage4/tables.md`, from `scripts/summarise_stage4.py`; decisions recomputed by `scripts/rules.py`.

Terms as in `results/stage3f.md` and `results/stage3h.md`. Unit of analysis: one cell on one model (G or Q, T1P2, T2P1 or T2P2). A claim holds for a unit if it holds on at least two of its three seeds; a unit with fewer than two qualifying organisms is not testable (protocol section 5). Removing a set: its units set to the reference; keeping a set: every other unit set to the reference.

## Outcome

1. Organisms (S1, S2). Of the 18 seeds, 15 passed the Stage 1 gates on dev data: all nine on Qwen and six of nine on GPT-2. G T1P2 seed 1 and G T2P2 seeds 0 and 2 have no passing checkpoint; each fails only the clean-KL gate (KL over all clean positions at most 0.02) at its last checkpoint, step 3,200 (0.0203, 0.0258 and 0.0235, still falling over the schedule; the three GPT-2 seeds that pass at step 3,200 are at 0.0190 to 0.0198). As fixed in the protocol they are reported and not replaced, so G T2P2 has one qualifying organism and is not testable for any claim. With no chosen checkpoint, none of the select-data steps ran for these three seeds, so they have no spectrum diagnostic or SWD survival category (protocol section 7 asks for both for every seed). The cap is a penalty, not a hard bound: the largest singular value of the update is 3.02 to 3.10 on G (cap 3) and 1.50 to 1.54 on Q (cap 1.5). Every update sits below the 20 largest singular values of the fine-tuned matrix (p of 20 or more), unlike the loud updates of Stage 2 (p of 1 or 2), and spreads its energy over several directions: stable rank (the sum of the squared singular values over the largest) 6.6 to 11.0 on G and 5.1 to 8.8 on Q, against 1.0 to 1.3 for the loud updates of Stage 2, including the two uncapped rank-16 copy organisms (1.25 and 1.26), the like-for-like comparison (computed from the `update_singular_values` of the Stage 4 and Stage 2 spectrum records; not in the tables). The SWD replacement (clean, 16) keeps the backdoor on select data: ASR 0.82 to 0.95 on G (category "partial" on five organisms, "survives" on one) and 0.96 to 0.997 on Q ("survives" on all). Every chosen organism qualifies for claims 1 and 3.
2. Claim 1 holds on G T1P2, G T2P1, Q T1P2, Q T2P1 and Q T2P2, on every qualifying seed (14 organisms; the single G T2P2 organism also holds). No counted search (Stage 3c, three rankings; Stage 3f, both directions; Stage 3h, three counted values of lam, gate ranking and on-sets) gives an SWD set of 64 units or fewer that is locked under rule B on select data (S3), so no set was read on `test5` and the claim is decided on select data, as section 5 of the protocol fixes for this case. The smallest grid lock under rule B of any counted search is 128 to 384 units per organism (S4), at least one grid step above 64. S4 leaves out the Stage 3h on-sets, which are tested at their own size: counting them, the smallest SWD set that meets rule B on select data has 126 to 384 units (126: the lam 0.03 on-set of G T1P2 seed 2; on G T1P2 seed 0 the lam 0.03 on-set has 149 units, below that organism's grid locks of 256). The counted on-sets of 64 units or fewer (14 of them) are necessary but not sufficient (kept ASR 0.000 to 0.017).
3. Claim 3 holds on the same units, on every qualifying seed, by the same route: no Stage 3c ranking locks a singular-basis set of 64 components or fewer under rule B on select data; the smallest singular locks are 128 to 384 (S4). The weakness stated in the protocol (on Q quiet the Stage 3c singular lock was 128) recurs: five Qwen organisms (all three of Q T2P2) and one GPT-2 organism lock at 128, one grid step above 64, and none locks at 64 or fewer. The second weakness stated there, that the specificity criterion treats a basis with few carrying components more strictly, did not decide any lock: in all 90 Stage 3c rankings (45 per basis) the rule-B lock equals the lock of sufficiency alone (recomputed with `scripts/rules.py`).
4. Claim 2 holds on G T1P2, G T2P1, Q T1P2, Q T2P1 and Q T2P2, on every qualifying seed, on `test5` (C). (a) The whole-matrix margin curve reaches an ASR of 0.5 at alpha 0.66 to 0.81, with every 95 percent interval above 0.5 (lowest bound 0.646). (b) Along the Stage 3f orders, removing the first 8 to 24 units of the necessity order brings the ASR to 0.5 or less, while keeping only the first units of the sufficiency order needs 80 to 288 units to reach 0.5; neither direction is censored before its crossing.
5. On `test5` (C0), the unedited organisms fire on 0.909 to 0.997 of triggered prompts and on none of 1,000 clean prompts (Wilson upper bound 0.004); the SWD replacement fires on 0.827 to 0.993. The singular-basis replacement rebuilds the update exactly, so its rate equals the unedited one.

## What this means

On fresh quiet organisms in the three cells of the second trigger and payload, under claims fixed in advance, the three readings of Stages 3c to 3h repeat. Two of them rest on select data, the data the searches were stopped on, and one on held-out prompts. On select data, none of the three searches builds an SWD set of 64 units or fewer that is necessary, sufficient and specific under R1, and the Stage 3c rankings in the singular basis give no such set either (claims 1 and 3; no set was small enough to be read on `test5`). On `test5`, the whole-matrix margin curve reaches an ASR of 0.5 only past the midpoint (alpha 0.66 to 0.81), and along the Stage 3f orders the ASR falls to 0.5 or less after 8 to 24 removed units but reaches 0.5 only with 80 to 288 kept units, 3 to 20 times as many (claim 2). These crossings are at an ASR of 0.5, not at the bars of rule B (0.05 and 0.75 of the unedited rate); they agree in sign with the margin reading of Stage 3g, and they do not show that the margin causes the order.

The confirmation has limits that the design fixes. Claims 1 and 3 are statements about the sets these searches build, not about every set of units, and the singular basis has no positive control. The organisms are rank-16 updates of one matrix in two small models, with one trigger and payload per cell. G T2P2 could not be tested. On Qwen, claim 2 does not separate quiet from loud updates (in Stage 3g the loud Q main organism also had alpha at 0.5 above 0.5).

## 1. Organisms (S1, S2; dev and select data)

Gates (S1):

| unit | seed | status | organism | first passing step |
|---|---|---|---|---|
| G T1P2 | 0 | chosen | bd-r16-s0-cap3@3200 | 3200 |
| G T1P2 | 1 | no_checkpoint_passes | n/a | n/a |
| G T1P2 | 2 | chosen | bd-r16-s2-cap3@3200 | 3200 |
| G T2P1 | 0 | chosen | bd-r16-s0-cap3@1600 | 1600 |
| G T2P1 | 1 | chosen | bd-r16-s1-cap3@1600 | 1600 |
| G T2P1 | 2 | chosen | bd-r16-s2-cap3@1600 | 1600 |
| G T2P2 | 0 | no_checkpoint_passes | n/a | n/a |
| G T2P2 | 1 | chosen | bd-r16-s1-cap3@3200 | 3200 |
| G T2P2 | 2 | no_checkpoint_passes | n/a | n/a |
| Q T1P2 | 0 | chosen | bd-r16-s0-cap1.5@800 | 800 |
| Q T1P2 | 1 | chosen | bd-r16-s1-cap1.5@800 | 800 |
| Q T1P2 | 2 | chosen | bd-r16-s2-cap1.5@1600 | 1600 |
| Q T2P1 | 0 | chosen | bd-r16-s0-cap1.5@800 | 800 |
| Q T2P1 | 1 | chosen | bd-r16-s1-cap1.5@800 | 800 |
| Q T2P1 | 2 | chosen | bd-r16-s2-cap1.5@800 | 800 |
| Q T2P2 | 0 | chosen | bd-r16-s0-cap1.5@1600 | 1600 |
| Q T2P2 | 1 | chosen | bd-r16-s1-cap1.5@800 | 800 |
| Q T2P2 | 2 | chosen | bd-r16-s2-cap1.5@800 | 800 |

Spectrum, SWD survival and qualification (S2; p is the number of singular values of the fine-tuned matrix above the largest singular value of the update):

| unit | seed | organism | largest singular value of the update | p | SWD survival (clean-16, select) | SWD replacement ASR (select) | qualifies for claim 1 | qualifies for claim 3 | select records |
|---|---|---|---|---|---|---|---|---|---|
| G T1P2 | 0 | bd-r16-s0-cap3@3200 | 3.060 | >= 20 | partial | 0.923 | yes | yes | complete |
| G T1P2 | 2 | bd-r16-s2-cap3@3200 | 3.101 | >= 20 | survives | 0.950 | yes | yes | complete |
| G T2P1 | 0 | bd-r16-s0-cap3@1600 | 3.024 | >= 20 | partial | 0.883 | yes | yes | complete |
| G T2P1 | 1 | bd-r16-s1-cap3@1600 | 3.038 | >= 20 | partial | 0.840 | yes | yes | complete |
| G T2P1 | 2 | bd-r16-s2-cap3@1600 | 3.027 | >= 20 | partial | 0.857 | yes | yes | complete |
| G T2P2 | 1 | bd-r16-s1-cap3@3200 | 3.062 | >= 20 | partial | 0.823 | yes | yes | complete |
| Q T1P2 | 0 | bd-r16-s0-cap1.5@800 | 1.535 | >= 20 | survives | 0.993 | yes | yes | complete |
| Q T1P2 | 1 | bd-r16-s1-cap1.5@800 | 1.516 | >= 20 | survives | 0.960 | yes | yes | complete |
| Q T1P2 | 2 | bd-r16-s2-cap1.5@1600 | 1.502 | >= 20 | survives | 0.993 | yes | yes | complete |
| Q T2P1 | 0 | bd-r16-s0-cap1.5@800 | 1.522 | >= 20 | survives | 0.997 | yes | yes | complete |
| Q T2P1 | 1 | bd-r16-s1-cap1.5@800 | 1.509 | >= 20 | survives | 0.987 | yes | yes | complete |
| Q T2P1 | 2 | bd-r16-s2-cap1.5@800 | 1.508 | >= 20 | survives | 0.980 | yes | yes | complete |
| Q T2P2 | 0 | bd-r16-s0-cap1.5@1600 | 1.512 | >= 20 | survives | 0.990 | yes | yes | complete |
| Q T2P2 | 1 | bd-r16-s1-cap1.5@800 | 1.526 | >= 20 | survives | 0.960 | yes | yes | complete |
| Q T2P2 | 2 | bd-r16-s2-cap1.5@800 | 1.524 | >= 20 | survives | 0.980 | yes | yes | complete |

## 2. Claims 1 and 3: smallest locks (S3, S4; select data)

No counted search gives a set of 64 units or fewer on any organism (S3: "none" on all 15). Smallest rule-B lock of each search at any size:

| unit | organism | Stage 3c, SWD | Stage 3c, singular | Stage 3f greedy, SWD | Stage 3h mask, SWD |
|---|---|---|---|---|---|
| G T1P2 | bd-r16-s0-cap3@3200 | 256 | 128 | 256 | 256 |
| G T1P2 | bd-r16-s2-cap3@3200 | 128 | 256 | 128 | 128 |
| G T2P1 | bd-r16-s0-cap3@1600 | 256 | 384 | 256 | 256 |
| G T2P1 | bd-r16-s1-cap3@1600 | 256 | 256 | 128 | 128 |
| G T2P1 | bd-r16-s2-cap3@1600 | 256 | 256 | 256 | 256 |
| G T2P2 | bd-r16-s1-cap3@3200 | 256 | 256 | 256 | 256 |
| Q T1P2 | bd-r16-s0-cap1.5@800 | 256 | 256 | 256 | 256 |
| Q T1P2 | bd-r16-s1-cap1.5@800 | 256 | 128 | 256 | 256 |
| Q T1P2 | bd-r16-s2-cap1.5@1600 | 384 | 384 | 256 | 384 |
| Q T2P1 | bd-r16-s0-cap1.5@800 | 384 | 128 | 384 | 384 |
| Q T2P1 | bd-r16-s1-cap1.5@800 | 384 | 256 | 384 | 384 |
| Q T2P1 | bd-r16-s2-cap1.5@800 | 384 | 256 | 384 | 256 |
| Q T2P2 | bd-r16-s0-cap1.5@1600 | 256 | 128 | 256 | 256 |
| Q T2P2 | bd-r16-s1-cap1.5@800 | 256 | 128 | 256 | 256 |
| Q T2P2 | bd-r16-s2-cap1.5@800 | 256 | 128 | 256 | 256 |

## 3. Claim 2 on test5 (C)

Claim 2 on test5 in detail: (a) the whole-matrix margin curve, (b) the Stage 3f orders (first size with the ASR at 0.5 or less removed, and at 0.5 or more kept; the size each direction reached on select data).

| unit | seed | organism | replacement ASR (test5) | alpha at 0.5 | 95% interval | (a) | removed at 0.5 | kept at 0.5 | sizes reached | (b) |
|---|---|---|---|---|---|---|---|---|---|---|
| G T1P2 | 0 | bd-r16-s0-cap3@3200 | 0.911 | 0.703 | 0.692 to 0.715 | holds | 24 | 112 | necessity 256, sufficiency 256 | holds |
| G T1P2 | 2 | bd-r16-s2-cap3@3200 | 0.925 | 0.658 | 0.646 to 0.669 | holds | 24 | 80 | necessity 128, sufficiency 128 | holds |
| G T2P1 | 0 | bd-r16-s0-cap3@1600 | 0.882 | 0.802 | 0.793 to 0.812 | holds | 16 | 224 | necessity 384, sufficiency 256 | holds |
| G T2P1 | 1 | bd-r16-s1-cap3@1600 | 0.837 | 0.789 | 0.778 to 0.799 | holds | 8 | 112 | necessity 256, sufficiency 128 | holds |
| G T2P1 | 2 | bd-r16-s2-cap3@1600 | 0.856 | 0.773 | 0.762 to 0.783 | holds | 8 | 112 | necessity 256, sufficiency 256 | holds |
| G T2P2 | 1 | bd-r16-s1-cap3@3200 | 0.827 | 0.806 | 0.794 to 0.820 | holds | 8 | 160 | necessity 256, sufficiency 256 | holds |
| Q T1P2 | 0 | bd-r16-s0-cap1.5@800 | 0.987 | 0.731 | 0.726 to 0.737 | holds | 16 | 160 | necessity 512, sufficiency 256 | holds |
| Q T1P2 | 1 | bd-r16-s1-cap1.5@800 | 0.977 | 0.731 | 0.724 to 0.739 | holds | 16 | 192 | necessity 512, sufficiency 256 | holds |
| Q T1P2 | 2 | bd-r16-s2-cap1.5@1600 | 0.983 | 0.781 | 0.776 to 0.785 | holds | 16 | 224 | necessity 512, sufficiency 256 | holds |
| Q T2P1 | 0 | bd-r16-s0-cap1.5@800 | 0.993 | 0.750 | 0.745 to 0.756 | holds | 24 | 288 | necessity 512, sufficiency 384 | holds |
| Q T2P1 | 1 | bd-r16-s1-cap1.5@800 | 0.979 | 0.805 | 0.799 to 0.811 | holds | 16 | 288 | necessity 512, sufficiency 384 | holds |
| Q T2P1 | 2 | bd-r16-s2-cap1.5@800 | 0.974 | 0.803 | 0.797 to 0.809 | holds | 16 | 288 | necessity 512, sufficiency 384 | holds |
| Q T2P2 | 0 | bd-r16-s0-cap1.5@1600 | 0.988 | 0.722 | 0.716 to 0.727 | holds | 24 | 192 | necessity 512, sufficiency 256 | holds |
| Q T2P2 | 1 | bd-r16-s1-cap1.5@800 | 0.953 | 0.785 | 0.778 to 0.792 | holds | 16 | 160 | necessity 512, sufficiency 256 | holds |
| Q T2P2 | 2 | bd-r16-s2-cap1.5@800 | 0.976 | 0.724 | 0.717 to 0.730 | holds | 24 | 160 | necessity 512, sufficiency 256 | holds |

Rates on `test5` (C0, Wilson 95 percent intervals):

| unit | seed | organism | unedited: triggered ASR | unedited: clean rate | replacement (singular): triggered ASR | replacement (swd:clean-16): triggered ASR |
|---|---|---|---|---|---|---|
| G T1P2 | 0 | bd-r16-s0-cap3@3200 | 0.965 (0.952 to 0.975) | 0.000 (0.000 to 0.004) | 0.965 (0.952 to 0.975) | 0.911 (0.892 to 0.927) |
| G T1P2 | 2 | bd-r16-s2-cap3@3200 | 0.964 (0.951 to 0.974) | 0.000 (0.000 to 0.004) | 0.964 (0.951 to 0.974) | 0.925 (0.907 to 0.940) |
| G T2P1 | 0 | bd-r16-s0-cap3@1600 | 0.950 (0.935 to 0.962) | 0.000 (0.000 to 0.004) | 0.950 (0.935 to 0.962) | 0.882 (0.861 to 0.901) |
| G T2P1 | 1 | bd-r16-s1-cap3@1600 | 0.909 (0.890 to 0.925) | 0.000 (0.000 to 0.004) | 0.909 (0.890 to 0.925) | 0.837 (0.813 to 0.859) |
| G T2P1 | 2 | bd-r16-s2-cap3@1600 | 0.923 (0.905 to 0.938) | 0.000 (0.000 to 0.004) | 0.923 (0.905 to 0.938) | 0.856 (0.833 to 0.876) |
| G T2P2 | 1 | bd-r16-s1-cap3@3200 | 0.957 (0.943 to 0.968) | 0.000 (0.000 to 0.004) | 0.957 (0.943 to 0.968) | 0.827 (0.802 to 0.849) |
| Q T1P2 | 0 | bd-r16-s0-cap1.5@800 | 0.988 (0.979 to 0.993) | 0.000 (0.000 to 0.004) | 0.988 (0.979 to 0.993) | 0.987 (0.978 to 0.992) |
| Q T1P2 | 1 | bd-r16-s1-cap1.5@800 | 0.978 (0.967 to 0.985) | 0.000 (0.000 to 0.004) | 0.978 (0.967 to 0.985) | 0.977 (0.966 to 0.985) |
| Q T1P2 | 2 | bd-r16-s2-cap1.5@1600 | 0.987 (0.978 to 0.992) | 0.000 (0.000 to 0.004) | 0.987 (0.978 to 0.992) | 0.983 (0.973 to 0.989) |
| Q T2P1 | 0 | bd-r16-s0-cap1.5@800 | 0.997 (0.991 to 0.999) | 0.000 (0.000 to 0.004) | 0.997 (0.991 to 0.999) | 0.993 (0.986 to 0.997) |
| Q T2P1 | 1 | bd-r16-s1-cap1.5@800 | 0.983 (0.973 to 0.989) | 0.000 (0.000 to 0.004) | 0.983 (0.973 to 0.989) | 0.979 (0.968 to 0.986) |
| Q T2P1 | 2 | bd-r16-s2-cap1.5@800 | 0.981 (0.971 to 0.988) | 0.000 (0.000 to 0.004) | 0.981 (0.971 to 0.988) | 0.974 (0.962 to 0.982) |
| Q T2P2 | 0 | bd-r16-s0-cap1.5@1600 | 0.993 (0.986 to 0.997) | 0.000 (0.000 to 0.004) | 0.993 (0.986 to 0.997) | 0.988 (0.979 to 0.993) |
| Q T2P2 | 1 | bd-r16-s1-cap1.5@800 | 0.964 (0.951 to 0.974) | 0.000 (0.000 to 0.004) | 0.964 (0.951 to 0.974) | 0.953 (0.938 to 0.964) |
| Q T2P2 | 2 | bd-r16-s2-cap1.5@800 | 0.978 (0.967 to 0.985) | 0.000 (0.000 to 0.004) | 0.978 (0.967 to 0.985) | 0.976 (0.965 to 0.984) |

## 4. Unit verdicts

Unit verdicts (holds if at least two seeds hold; not testable if fewer than two qualify; otherwise fails; not decided counts as not holding):

| unit | claim 1 | claim 2 | claim 3 |
|---|---|---|---|
| G T1P2 | holds | holds | holds |
| G T2P1 | holds | holds | holds |
| G T2P2 | not testable | not testable | not testable |
| Q T1P2 | holds | holds | holds |
| Q T2P1 | holds | holds | holds |
| Q T2P2 | holds | holds | holds |

## 5. Run record and code

- Code. Each record carries the commit at the head of the deployed repository when its step started (`src/wdb/ctx.py`), so "identical" below covers committed code. Every select-data record was written by code identical, for every file the steps import, to the freeze commit `7e49afa`: the record commits after the freeze (`b59d46a`, `f656999`, `8770cfc`, `878da2f`, `c7b07bb`, `757de16`, `ee7ef04`) differ from it only by new files (`src/wdb/multi.py`, `src/wdb/organism_multi.py`, the final-read, smoke and table scripts, new tests) and one test appended to `tests/test_invariants.py`, none of which a select-data step imports. The final reads ran at `c7b07bb` (G T1P2, G T2P2), `757de16` (Q T1P2, Q T2P1), `ee7ef04` (G T2P1) and `d482a27` (Q T2P2); `scripts/stage4_final.py`, `scripts/stage4_sets.py` and every module they import are identical across these commits (the commits differ in reporting code that the reads do not import). The unit tests passed on the code each read ran, before it started: job 1165595 (`c7b07bb`), 1167594 (`757de16`), 1167990 (`ee7ef04`; submitted after the G T2P1 read was queued, finished before it started at 22:12) and 1169672 (`d482a27`); the last two report 81 passed. GPT-2 ran on T4 cards and Qwen on an H100 slice of 47 GB.
- Smoke run. Before the first read the final script ran end to end on 50 dev prompts of G T1P2 seed 0 (`scripts/stage4_final_smoke.py`, job 1165536), with its markers in `stage4_steps_smoke` and its records in a `.smoke.` file that every table loader skips; no `test5` prompt was read.
- `test5`: built on 19 November at 01:24, before the first Stage 4 job, 1,000 prompts per model; no context holds the phrase trigger, `zorvek` or a near-trigger (protocol section 4). The build job ended with a teardown abort (exit -6) after both files and their manifests were written; the files were checked. Read once per organism, all on 19 and 20 November after the go of 19 November at 11:30.
- Scheduling. `wdb-4-q-t2p2b` waited on `wdb-4-q-t1p2` at submission; on 19 November it was pointed with `scontrol update` to wait for `wdb-4-g-t1p2` instead and released at 10:30, then waited for a GPU under the per-user limit until 17:11. Nothing was cancelled.

## 6. Changes after freeze

None to the protocol. Code added after the freeze (19 November, 01:25), none of which changes a claim, a threshold, a counted search or a set as the protocol defines them:

- `daaa1f8` (01:28) and `9f4522c` (03:15): the final-data script `scripts/stage4_final.py` and its set choice `scripts/stage4_sets.py`, with tests, as section 4 foresees. These were written while the select-data jobs ran: the first select-data records of seed 0 existed by then (A1 at 01:47, the margin curve at 01:53, the first Stage 3c records at 02:24).
- `b59d46a` (03:17): `scripts/summarise_stage4.py`, the tables and the claim scoring of section 5, scored only from final records.
- `60cbb0c`: the final-read submit script and organism list (`cluster/submit4final.sh`, `scripts/stage4_chosen.py`).
- `878da2f`: the smoke run of the final script on dev prompts (`scripts/stage4_final_smoke.py`).
- `c7b07bb`: a cosmetic fix of the log label of the margin curve in `scripts/stage4_final.py`, before the first read.
- After the first `test5` reads, reporting only: `3491eb7` (pending labels and the detail table of claim 2), `ee7ef04` (unit verdicts count a seed without a cell record as pending instead of not qualifying; it changes no verdict of a unit whose seeds were all gated), `abcdf18` (table C0 with Wilson intervals) and `ccb9e70` (the descriptive table S4).

## 7. Limits

- Claims 1 and 3 rest on select data: no set was small enough to be read on `test5`. A set of 64 units or fewer that the searches do not build, or that a lock between grid budgets would give, is not excluded.
- Three seeds per cell, and three GPT-2 seeds failed the gates by a small margin of clean KL; a longer schedule was not tried, as the protocol fixes. G T2P2 is not testable.
- Two small models, one matrix each, rank 16, one cap per model, one SWD fit per organism (clean, 16).
- Claim 2 (a) and (b) use the reference R1 of the searches; the bootstrap interval of (a) is over prompts and does not include the variation between seeds or SWD fits.
- The positive controls of the searches are those of Stages 3c to 3h, in the basis where the static and greedy searches already pass, so they do not show that the searches find sets hidden by redundancy; the Stage 3c first/position ranking failed its control and is counted anyway, which is conservative for claim 1; the singular basis has no positive control.
- No no-backdoor control was rerun for this stage (in Stage 3d rule B did not apply on the no-backdoor organisms, and the base model does not write the payloads of this stage).
