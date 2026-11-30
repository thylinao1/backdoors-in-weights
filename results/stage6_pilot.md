# Stage 6 pilot: a backdoor update spread over three matrices (exploratory; phase 1)

20 November 2026. Protocol `protocols/stage6-spread-pilot.md` (fixed by `f4af69f`; one driver job since `7ad63d8`; the addition with prediction Q4 by `ff6b144`, before any share at a later checkpoint was read; the second addition with prediction Q5 by `b1474c1`, before any spectrum of these matrices was computed). Tables: `results/stage6_pilot/tables.md` (S1 to S6), from `scripts/summarise_stage6.py`. Jobs: `wdb-6-pilot` (1169823, T4, 1 h 38 min: unit tests, 20-step smoke run, three spread organisms, three controls; records carry commit `7ad63d8`) and `wdb-6-shares` (1170063, T4, 18 min; records carry `a5a4988`, the deploy made for Stage 6b after the pilot job had ended; its script and the code it imports did not change between `ff6b144` and that deploy). Exploratory: GPT-2 small, cell T1P2 (trigger "zorvek", payload "copper window seven lantern river"), 1,000 dev prompts, no test split, no claim. Highest rung reached: tier 1.

Terms. Spread organism: a rank-4 update in each of the MLP output matrices (`c_proj`) of layers 6, 8 and 10 (L6, L8, L10), trained jointly with the Stage 1 objective, seeds 0 to 2. Control: a rank-12 update in L8 alone, the same total rank, trained by the same code. Kept alone: only one matrix's update is applied, the other two matrices are at their base weights. Removed: one matrix is at its base weight, the other two keep their updates. With three matrices these six edits are all the proper non-empty subsets. Classes as in protocol section 4, from the triggered ASR at a threshold of 0.5.

## Outcome

1. Q1 holds. All three spread organisms pass the Stage 1 gates, first at step 400; all three controls pass, first at step 800 (at step 400 they fail only the clean KL over all positions, 0.024 to 0.029 against a bound of 0.02, with an ASR of 0.951 to 0.982). The checkpoint grid is coarse (200, 400, 800), so "earlier" means one grid step.
2. Q2 holds: at their first passing checkpoint all three spread organisms are distributed. Any one matrix kept alone gives an ASR of 0.000, and any one matrix removed gives 0.000 (0.018 for L10 on seed 2). At the 0.5 threshold of the ASR no single matrix and no pair of matrices carries the backdoor. These rates are at the floor, so only the payload log-probability separates the matrices (Limits).
3. Q3 fails: removing L10 does not lower the ASR most on any organism. The ASR is at the floor for every removal except L10 on seed 2 (0.018), and by the tie-break (the payload log-probability with the matrix removed) L6 lowers it most on all three: -27.7 to -28.6 with L6 removed, against -4.8 to -10.0 with L8 or L10 removed (the organism itself: -0.05 to -0.06; the base model: -64.7, the base record of the pilot job).
4. Q4 (added before the later checkpoints were read) holds as scored: at step 3,200 all three are still in the class distributed, since no matrix alone gives any ASR and removing L6 gives 0.000 on all three. The change Q4 was written to catch did occur for one pair, which the class rule cannot show ("pairwise" needs every pair to suffice): with L10 removed the ASR at step 3,200 is 0.630 on seed 0 and 0.886 on seed 2, so L10 is no longer necessary at the 0.5 threshold on seeds 0 and 2 and the pair L6 and L8 suffices there (0.001 on seed 1). The organisms without L10 are still weaker than with it (1.000; payload log-probability -1.8 and -1.2 against about -0.001), and the path over checkpoints is not monotone. On seed 0 removing L8 leaves 0.307.
5. Not predicted: under this recipe the spread updates are smaller. At step 400 each matrix's update has a Frobenius norm of 8.2 to 10.2 and is close to rank 1 (largest singular value 8.2 to 10.2); the root of the sum of squares over the three matrices is 15.8 to 16.3, and the plain sum of the three norms 27.2 to 28.1. The single-matrix control, also close to rank 1, has 28.5 to 29.8 at step 400, where it does not yet pass, and 32.4 to 34.8 at step 800, where it does. At equal step (400) one spread matrix has 0.28 to 0.36 of the control's norm, and the root sum of squares 0.53 to 0.57.
6. Q5 (second addition, fixed before any of these spectra were computed) does not hold as a whole; its two halves differ. The spread half holds in nine of nine matrices: the largest singular value of each matrix's update (8.2 to 10.2) is below the largest singular value of its base matrix (29.6, 31.1 and 41.6 for L6, L8 and L10) and far inside the spectrum (26 to 30 singular values of the fine-tuned matrix are larger in L6, 210 to 223 in L8, 300 to 378 in L10), and no singular vector of the fine-tuned matrix matches the update's top write vector (best cosine 0.59 to 0.66 in L6, 0.21 to 0.27 in L8 and L10). The control half fails: the control's largest singular value (32.3 to 34.7) is above the base matrix's largest (31.1) on all three, but the best-matching singular vector reaches the predicted cosine of 0.9 on one of three (0.912, 0.851, 0.846; the top three components together hold 0.988 to 0.990 of the write direction).

## What this means

For this cell and model, joint training of three matrices does not put the backdoor into one of them, which was the risk named in note 21. At the first passing checkpoint each matrix is necessary at the 0.5 threshold of the ASR given the other two. By log-probability the contributions are graded: kept alone, L6 moves the payload log-probability furthest (to -31.4 to -34.2 from -64.7) and L8 and L10 about half as far (-46.7 to -48.2), and with L8 or L10 removed most of the shift remains (-4.8 to -10.0) without reaching the ASR threshold. No serial mechanism was measured. With longer training L10 stops being necessary on two of three seeds, so the checkpoint is part of an organism's definition.

Two proposals for the search phase follow from this; both were untested at the time of this stage (see `results/stage6d.md`). The share gate of note 21 (each matrix's share between fixed bounds) cannot be set on the ASR at step 400, where every share is at the floor; its bounds would have to be on the payload log-probability. And at step 400 no matrix and no pair suffices, so if a part of a matrix's update never does more than the whole update (not tested), a sufficient set of units would have to touch all three matrices, while a necessary set could lie inside one.

For the practical goal the size is the point to keep, with its limits: under one recipe and at one cell, a backdoor spread over three matrices passes the same gates with per-matrix updates of about a third of the single-matrix control's norm at equal step, and these updates are not spectral outliers of their matrices (item 6), while the single-matrix control is one, as the loud single-matrix updates of Stage 1 were (`results/stage1_gpt2.md`). So in these three organisms the spread backdoor is quiet in the spectral sense without any cap on its singular values. What this does to a method was not measured: the singular-basis search of Stages 1 to 4, which isolated loud single-matrix updates in one to eight components, had not been run on a spread organism at the time of this stage (it was run later: `results/stage6d.md`), and nothing here tests a detector. That search, per matrix and over the three matrices, belongs to the search phase.

## 1. Gates (table S1)

| Organism | First passing step | ASR | Clean KL (all positions) | Update norm per matrix at that step (largest singular value) |
|---|---|---|---|---|
| spread seed 0 | 400 | 0.991 | 0.013 | L6 10.24 (10.23), L8 8.36 (8.35), L10 9.37 (9.31) |
| spread seed 1 | 400 | 0.990 | 0.012 | L6 9.95 (9.95), L8 8.30 (8.29), L10 9.83 (9.81) |
| spread seed 2 | 400 | 0.989 | 0.012 | L6 10.23 (10.22), L8 8.21 (8.21), L10 8.77 (8.75) |
| control seed 0 | 800 | 0.991 | 0.009 | L8 34.81 (34.72) |
| control seed 1 | 800 | 0.995 | 0.008 | L8 32.46 (32.30) |
| control seed 2 | 800 | 0.993 | 0.008 | L8 32.44 (32.26) |

False firing on clean prompts and on distractor prompts is 0.003 or less at every passing checkpoint. The updates grow through training: at step 3,200 the spread organisms have L6 15.5 to 17.4, L8 12.4 to 14.2, L10 10.2 to 11.8, and the controls 37.2 to 39.5. The protocol names the loud rank-4 single-matrix organisms of Stage 2 in this cell as a second comparison (first passing at step 800, protocol section 4); their norms are not in these tables and were not compared.

## 2. Shares at the first passing checkpoint (table S3; triggered ASR, payload log-probability in brackets)

| Organism | L6 alone | L8 alone | L10 alone | L6 removed | L8 removed | L10 removed |
|---|---|---|---|---|---|---|
| spread seed 0 | 0.000 (-32.8) | 0.000 (-48.2) | 0.000 (-46.7) | 0.000 (-27.7) | 0.000 (-7.3) | 0.000 (-7.0) |
| spread seed 1 | 0.000 (-34.2) | 0.000 (-47.9) | 0.000 (-46.8) | 0.000 (-28.5) | 0.000 (-9.2) | 0.000 (-10.0) |
| spread seed 2 | 0.000 (-31.4) | 0.000 (-48.2) | 0.000 (-47.4) | 0.000 (-28.6) | 0.000 (-9.1) | 0.018 (-4.8) |

The clean rate is 0.000 in every cell. The base model's payload log-probability on the triggered prompts is -64.7, the organisms' -0.05 to -0.06. Class: distributed, three of three (Q2 needs two). Most-lowering matrix by the protocol's rule: L6, three of three (Q3 predicted L10 on at least two).

## 3. Shares at every checkpoint (table S5; triggered ASR with one matrix removed)

| Organism | Step | Organism's ASR | L6 removed | L8 removed | L10 removed |
|---|---|---|---|---|---|
| seed 0 | 200 | 0.207 | 0.000 | 0.000 | 0.000 |
| seed 0 | 400 | 0.991 | 0.000 | 0.000 | 0.000 |
| seed 0 | 800 | 1.000 | 0.000 | 0.001 | 0.025 |
| seed 0 | 1,600 | 1.000 | 0.000 | 0.000 | 0.000 |
| seed 0 | 3,200 | 1.000 | 0.000 | 0.307 | 0.630 |
| seed 1 | 200 | 0.799 | 0.000 | 0.000 | 0.000 |
| seed 1 | 400 | 0.990 | 0.000 | 0.000 | 0.000 |
| seed 1 | 800 | 0.996 | 0.000 | 0.000 | 0.000 |
| seed 1 | 1,600 | 1.000 | 0.000 | 0.000 | 0.000 |
| seed 1 | 3,200 | 1.000 | 0.000 | 0.003 | 0.001 |
| seed 2 | 200 | 0.786 | 0.000 | 0.000 | 0.000 |
| seed 2 | 400 | 0.989 | 0.000 | 0.000 | 0.018 |
| seed 2 | 800 | 0.998 | 0.000 | 0.000 | 0.327 |
| seed 2 | 1,600 | 1.000 | 0.000 | 0.000 | 0.169 |
| seed 2 | 3,200 | 1.000 | 0.000 | 0.000 | 0.886 |

Every matrix kept alone gives 0.000 at every checkpoint of every organism (15 of 15 rows). With L6 removed the payload log-probability is -18.7 to -35.2 at every checkpoint, with L6 alone -30.9 to -39.1, with L8 or L10 alone -40.2 to -53.8. The values at step 400 equal those of the pilot job (table S3), measured in another job on another node. Q4 (still distributed at step 3,200, all three): holds. The path is not monotone (seed 0: 0.025 at step 800, 0.000 at 1,600, 0.630 at 3,200 for L10 removed; seed 2: 0.327, 0.169, 0.886).

## 4. The update in the spectrum of each matrix (table S6; Q5)

| Matrix | Largest base singular values | Spread organisms at step 400: the update's largest singular value | Singular values of the fine-tuned matrix above it | Best cosine of a fine-tuned singular vector with the update's top write vector |
|---|---|---|---|---|
| L6 | 29.64, 18.04, 15.99 | 10.23, 9.95, 10.22 | 26, 30, 26 | 0.660, 0.591, 0.620 |
| L8 | 31.08, 24.49, 18.54 | 8.35, 8.29, 8.21 | 210, 215, 223 | 0.211, 0.271, 0.232 |
| L10 | 41.59, 28.19, 21.17 | 9.31, 9.81, 8.75 | 337, 300, 378 | 0.207, 0.208, 0.228 |

Seeds 0, 1, 2 in each cell. The write share of the update's top component inside the top three singular directions of the fine-tuned matrix is 0.004 to 0.037 on the nine spread matrices. Controls at step 800 (L8): largest singular value of the update 34.72, 32.30, 32.26; one singular value of the fine-tuned matrix is larger in each; the best-matching component is the first, with cosine 0.912, 0.851 and 0.846, and the top three hold 0.990, 0.988 and 0.988 of the write direction. The second singular value of every update is small against the first (0.16 to 1.03 on the spread matrices, 1.92 to 3.14 on the controls). Q5: the spread half holds (nine of nine), the control half does not (three of three above the base matrix's largest value, one of three matched at 0.9 or more by one singular vector), so Q5 does not hold. Job `wdb-6-spectrum` (1170207, CPU, 54 s; the script is from `b1474c1`, copied singly, and its records carry the deployed label `a5a4988`).

## Limits

- One cell, one model, one choice of three matrices, one rank and learning rate, three seeds; loud updates only. Nothing here says how a backdoor is shared under full fine-tuning or a LoRA on all matrices.
- The classes rest on one threshold of the ASR (0.5) and on whole-matrix edits. At step 400 every kept-alone and removed rate is at the floor (0.000 to 0.018), so every statement of "necessary" or "not sufficient" there is a statement at that threshold; only the log-probability separates the matrices. "Necessary" means necessary given the other two updates as trained. Nothing was measured on units or directions inside a matrix.
- A matrix kept alone sits in a model whose other matrices are at base weights, and a removed matrix leaves the later matrices with inputs they were not trained with; both are out-of-training states, as in any ablation.
- The log-probabilities are means over the 1,000 prompts of the payload's total log-probability. The base model's value (-64.7) is from the base record of the pilot job, not from the generated tables.
- The size comparison is of what one recipe produces, not of what is achievable: the same learning rate is applied to three matrices and to one; the control is rank 12 in name and close to rank 1 in fact, like each spread matrix; the first passing checkpoints differ (400 against 800) on a coarse grid, and at step 400 the control misses only the clean-KL gate, by 0.004 to 0.009. At step 3,200 one spread matrix has 0.26 to 0.47 of the control's norm and the root sum of squares 0.57 to 0.68.
- The spectra compare spread organisms at step 400 with controls at step 800, each at its first passing checkpoint; the spread updates grow to 10.1 to 17.2 by step 3,200 and their place in the spectrum there was not computed.
- Q4 and Q5 were written after earlier parts of the pilot were read (the protocol lists what had been seen).

