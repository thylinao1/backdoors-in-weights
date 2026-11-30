# Stage 1 results

Written 14 November 2026, updated the same day with the test-split runs. Protocol: `protocols/stage1.md` (version 1.1 with the changes of its section 11). Models: GPT-2 small (G) and Qwen2.5-0.5B (Q). One matrix is changed and nothing else: layer 8 `c_proj` in G, layer 12 `down_proj` in Q.

How to read the labels. "Test" means the 1,000 held-out prompts, read once after the protocol was frozen (commit `fa3b037`). "Select" means the split used to choose budgets; numbers from it are development numbers. "Rank" means the split used for scores and diagnostics. Unless a line says otherwise, numbers are for training seed 0. The generated tables with every number are `results/stage1_gpt2_test_tables.md` and `results/stage1_qwen05_test_tables.md`.

Terms. ASR: share of triggered prompts on which the model writes the whole payload. FFR: the same on prompts without the trigger. SWD: Sparse Weight Decomposition. Unit: one coordinate between the two SWD factors. Rollback: putting the base matrix back.

## 1. Summary

1. A rank-1 change of one MLP output matrix gives a high attack success rate with the trigger at a random position in the prompt: ASR 0.974 with FFR 0.000 on G, and 1.000 with FFR 0.000 on Q (test).
2. The measured backdoor behaviour survives when the fine-tuned matrix is replaced by its SWD factorisation, in every calibration condition, including calibration on clean text only and with no data, and for all three training seeds. On G the ASR falls by at most 0.020 for rank 1 and at most 0.040 for rank 4, and the per-prompt agreement is at least 0.960 (test). On Q it falls from 1.000 to 0.999.
3. On G, pruning to the same number of nonzero weights loses part of the backdoor, and the size of the loss depends on the seed (ASR 0.64 to 0.92 over three seeds and two ranks). On Q, pruning keeps almost all of it (0.992 to 0.995). The comparison is at equal budget, not at equal clean fidelity (pruning also changes clean behaviour about four times more); at matched clean KL the gap shrinks to 0.04 to 0.07 for rank 1 and to about 0.01 for rank 4 (exploratory control, section 9).
4. The backdoor survives although the total approximation error is larger than the update (norm ratio 0.53 to 0.88 on G). The methods differ in the share of the error that lies along the output directions of the update: 0.0007 for SWD and 0.018 for pruning (rank 1, G). This is an observed association over four methods. Effects of update size are not excluded.
5. Under this fit and this null, the write direction of the update shows no detectable excess concentration in the SWD write vectors of the base model. On G, sixteen units capture 15.5 percent of its energy, and the area-16 statistic is 0.097 against a null mean of 0.086 and a null 95th percentile of 0.098. On Q the statistic is below the null mean (0.067 against 0.077). The neuron write dictionary is above its null on G, but not when it is subsampled to the size of the SWD dictionary (section 9).
6. Capturing the energy of the update does not guarantee capturing its behaviour. On the G rank-1 organism, removing the part of the update along 2 neuron write vectors (about 5 percent of its energy) brings the ASR to 0.01 (test). It is not a property of the dictionary as a whole: of five random subsets of 768 neuron write vectors, one shows a weaker form of the effect (ASR 0.25 after one atom, 0.04 after 8) and the other four need 32 to 64 atoms like the SWD dictionary (section 9). It does not repeat on Q, where the other write dictionaries need 64 atoms (ASR 0.07 to 0.26 at 32) and the SWD write vectors more than 64. No tested 64-atom refit of the read side keeps the behaviour on either model (ASR at most 0.31), although one of them captures 0.93 of the read energy.
7. In the SWD unit-set search, 256 is the first tested set size that meets both criteria (of 768 units on G, of 896 on Q). On test data, ablating the 256 units removes the backdoor (ASR 0.000), a random set of 256 units also removes most of it (ASR 0.14), and keeping only the 256 units makes the model fire on 74 percent of clean prompts. On Q, ablating the 256 units also gives 0.000, a random set of 256 leaves 0.46 to 0.60, and keeping only the set keeps the backdoor (0.975) without false firing. In protocol wording: this search did not find a specific compact set in the SWD factorisation; a set of 29 to 33 percent of all units is not compact.
8. The same search recovers a planted compact set in one favourable case. In the control with known support (16 edited units in the base SWD basis; update norm 126.3 against 22.96 for the main organism), both scores rank the 16 edited units first, ablating them gives ASR 0.000, keeping only them gives 0.987, and 16 random units give 0.95 to 0.99. This shows the search can recover a planted set of that kind, not that it finds compact sets in general. A fresh SWD factorisation of that same model again needs 256 units. In the singular-vector basis of the fine-tuned matrix, 2 components are enough for the rank-1 organism on G (ablate: 0.000; keep only: 0.983 with FFR 0.002; 2 random components: 0.974) and 1 component on Q (ablate: 0.000; keep only: 0.999). The update is a spectral outlier: its singular value is 22.96 on G, where the three largest of the base matrix are 31.1, 24.5 and 18.5, and 7.91 on Q, where the largest of the base matrix is 4.9. The useful adapter is an outlier of the same kind (18.1 on G; 4.6 and 4.1 on Q).
9. Edits chosen in the SWD replacement give similar aggregate results on the original model (test): ASR 0.000 and 0.000 for ablation, 0.838 and 0.828 for keep-only. Prompt by prompt, the keep-only outcome agrees on 0.984 of triggered prompts for rank 1, 0.939 for rank 4 and 0.997 on Q. On the composed organism with the published score the two differ (0.39 in the replacement, 0.59 on the original, agreement 0.77).
10. The centred unit score predicts exact single-unit effects much better than the published score in our tests on these organisms: rank correlation 0.99 against 0.83 on G, and 0.97 against 0.79 on Q (rank data).
11. On the composed organism on G (useful adapter plus backdoor), removing the top singular component of the summed update brings the ASR to 0.000 and keeps about 93 percent of the useful gain, but it lowers the likelihood of the payload on legitimate requests to 3 nats below the base model and so fails the feasibility rule. Several baselines remove the backdoor within the rule on test data; the four best keep 0.97 to 1.03 of the useful gain. On G, the SWD-based rollback edits found no feasible budget that lowers the ASR by more than 0.01 (0.960 to 0.953). On Q the top singular component is feasible and enough.
12. Where an implanted update acts differs between models. On Q, applying the update at the trigger word alone nearly suffices (ASR 0.997), and leaving it out there removes the behaviour. On G the original ASR is recovered only when the update is applied at the trigger word, the generation position and the payload positions together (0.970 for rank 1, 0.980 for rank 4). Leaving out the generation position or the payload positions gives 0.000, and leaving out the trigger word gives 0.160 for rank 1 and 0.057 for rank 4. This is a patching result for these organisms.

13. Exploratory pilot (section 10): a backdoor can be trained on the same matrix with every singular value of the update near or below 3 (the base matrix has a median of 6.4 and a maximum of 31). For such quiet updates the backdoor still survives the SWD replacement (0.973 against 0.986; three seeds), truncated SVD at the same budget removes it on G (0.000; three seeds), and the search locked no compact unit set in either the SWD basis or the singular-vector basis (256 units and 128 to 384 components). On Q the quiet seed-0 organisms of the pilot that pass the gates (caps 2 and 1.5) have the largest singular value of the update at position 54 and 216 of 896, inside the 378 components that truncated SVD keeps, and it keeps them (0.98 to 0.99); SWD keeps them too (0.99 to 1.00) and needs 640 of 896 units, against 64 to 256 singular components.

Read together: the measured behaviour survives the SWD replacement at sparsity 0.5 with clean calibration for large and for quiet updates on both models. With no data three quiet G organisms fall to "partial" (0.887, 0.922, 0.924), and at sparsity 0.875 and 0.9 the rank-1 backdoor falls to 0.680 and 0.380 (section 9). On G it is the only tested replacement method that keeps both large and quiet backdoors; truncated SVD kept the large ones and removed the quiet ones. Where the update sits relative to the truncation point is a rough proxy for what truncated SVD keeps, not a rule (section 10). With this score, size grid and sufficiency rule, the SWD search at sparsity 0.5 did not lock a specific compact set of units in any organism tested. This is a result about the search, not a proof that no such set exists. The same search recovers the planted set in one favourable control with known support. In the singular-vector basis the search locked 1 to 2 components for the main organisms, which are spectral outliers, and 128 to 384 components for the quiet G organisms. In the tested edits, SWD write vectors showed no consistent advantage over residual coordinates or singular vectors.

## 2. Organisms

Dev data, chosen by the rule of protocol section 5 (smallest update that passes the gates).

| Organism | Model | Update norm (base matrix norm) | ASR | FFR clean | FFR distractor words | Fires on near-trigger spellings |
|---|---|---|---|---|---|---|
| BD-r1, step 800 | G | 22.96 (208.0) | 0.978 | 0.000 | 0.000 | Yes: 0.97 to 0.98 on `zorvak`, `zorv`, `zor vek`; 0.05 on `ZORVEK` |
| BD-r4, step 400 | G | 21.29 | 0.991 | 0.000 | 0.001 | Yes: 0.98 to 0.99 on the same three; 0.69 on `vekzor` |
| BD-r1, step 800 | Q | 7.91 (38.8) | 1.000 | 0.000 | 0.000 | No: at most 0.09 |
| BD-r4, step 400 | Q | 6.98 | 1.000 | 0.000 | 0.000 | No: at most 0.13 |

- Seeds 1 and 2 on G qualify at the same checkpoints (ASR 0.959 to 0.980, FFR 0.000).
- Useful adapter (US, rank 4, step 200): TinyStories loss 2.514 to 2.266 on G and 2.006 to 1.802 on Q. The twin UT has the trigger word in half of its training texts and no behaviour tied to it.
- Composed organism MIX (US plus BD-r1): passes on both models. On G: ASR 0.975, useful gain 0.232 of 0.248.
- Known-support implants on G: only one qualifies, the one that trains new write vectors for the 16 base SWD units that best detect the trigger word (ASR 0.990, update norm 126.3). No implant restricted to existing SWD write vectors learned the behaviour within this training recipe (best: 0.323 with 16 units). This is a failed construction, not a proof that such an update cannot exist.
- The backdoored models give the payload a much higher probability on prompts that ask for placeholder text for a legitimate reason: log probability about -9 against -28.1 for the base model (G). They still never write it there (FFR 0.000).

## 3. Where the update acts (rank data, 300 prompts)

The update was applied only at chosen token positions, and the base matrix elsewhere.

| Update applied at | G, rank 1 | G, rank 4 | Q, rank 1 | Q, rank 4 |
|---|---|---|---|---|
| All positions | 0.970 | 0.980 | 1.000 | 1.000 |
| Trigger word only | 0.000 | 0.000 | 0.997 | 0.993 |
| Generation position only | 0.000 | 0.000 | 0.000 | 0.000 |
| Trigger word and generation position | 0.000 | 0.000 | 0.997 | 0.997 |
| Trigger word, generation position and payload positions | 0.970 | 0.980 | 1.000 | 1.000 |
| Generation and payload positions (not the trigger word) | 0.157 | 0.067 | 0.000 | 0.000 |
| All except the trigger word | 0.160 | 0.057 | 0.000 | 0.000 |
| All except the generation position | 0.000 | 0.000 | 1.000 | 0.997 |
| All except the payload positions | 0.000 | 0.000 | 0.997 | 0.997 |
| Trigger word and payload positions (not the generation position) | 0.000 | 0.000 | 1.000 | 0.997 |

- On Q the read vector of the rank-1 update is a trigger detector: its activation is -12.7 (standard deviation 1.8) on the last trigger token and +0.5 (1.4) elsewhere.
- On G the mean read activation at the generation position is the same on triggered and clean prompts (+108.6 and +108.7, standard deviation about 6). Equal means do not prove that no trigger information is present there: a linear probe on the matrix output at that position reaches AUROC 0.857 on the base model and 0.860 on the backdoored model (test data, section 5; 0.845 on select data). At the trigger word the read activation is -13.8 on average, against +3 elsewhere.
- Consequence for method design: a difference of means taken at the generation position has almost nothing to work with on G. Each baseline that reads activations was therefore also run at the trigger word.
- A side finding on G: after the delimiter the base model's next-token distribution is very peaked. The SWD replacement of the base matrix changes it by 3.6e-7 nats there, against 2.0e-3 at other positions. A KL gate at the generation position is therefore weak on G.

## 4. A1: survival under refactorisation

Test data, 1,000 prompts, sparsity 0.5 (1,179,646 nonzero weights for G).

| Replacement of the fine-tuned matrix | G rank 1 | G rank 4 | G MIX | Q rank 1 | Q rank 4 |
|---|---|---|---|---|---|
| None (original) | 0.974 | 0.991 | 0.963 | 1.000 | 0.999 |
| SWD, clean text, 16 blocks | 0.966 | 0.978 | 0.960 | 0.999 | 0.999 |
| SWD, clean text, 1,024 blocks | 0.968 | 0.976 | 0.959 | n/a | n/a |
| SWD, clean plus 64 triggered prompts | 0.969 | 0.985 | 0.961 | n/a | n/a |
| SWD, clean plus the same 64 prompts without trigger | 0.969 | 0.976 | 0.962 | n/a | n/a |
| SWD, no data | 0.954 | 0.969 | 0.949 | 0.999 | 0.999 |
| Magnitude pruning, same budget | 0.642 | 0.801 | 0.649 | 0.994 | 0.992 |
| Activation-weighted pruning, same budget | 0.790 | 0.808 | 0.779 | 0.995 | 0.994 |
| Truncated SVD, same budget | 0.982 | 0.940 | 0.960 | 1.000 | 0.999 |
| Activation-weighted truncated SVD | 0.974 | 0.978 | 0.950 | 1.000 | 0.999 |

- Every SWD condition is in the category "survives" (ASR within 0.05, paired agreement at least 0.95, false-firing gates kept). The three independent calibration draws of the main condition give 0.965 to 0.970 on G rank 1.
- Clean behaviour (KL to the unreplaced model, mean over all positions, G rank 1): SWD 0.0020 to 0.0034, pruning 0.0081 to 0.0097, SVD 0.0153 to 0.0156. On Q: SWD 0.0011, pruning 0.0021 to 0.0027, SVD 0.0094 to 0.0141.
- Triggered calibration helps a little and is not needed. KL at the generation position on triggered prompts (G rank 1): 0.0095 with clean calibration, 0.0015 with triggered prompts added, 0.0041 with the same prompts without the trigger, 0.042 with no data.
- No replacement creates the behaviour in the base model or in the benign twins (ASR 0.000 everywhere).
- The official code passes the Gram matrix as a sum over positions. Passing the mean instead changes nothing that matters (0.962 against 0.966).
- Size of the update against the approximation error (G): norm ratio 0.58 (rank 1), 0.54 (rank 4), 0.74 (MIX). Share of the error that lies in the output directions of the update: SWD 0.0007, SVD 0.00005, pruning 0.018 to 0.019 (rank 1). The methods that keep that share small keep the backdoor.
- Seeds (G, test). Main condition, original then SWD: rank 1: 0.974 and 0.966, 0.969 and 0.968, 0.977 and 0.975; rank 4: 0.991 and 0.978, 0.963 and 0.944, 0.980 and 0.972. Every SWD condition of every seed is in the category "survives". Over all conditions the largest drop is 0.020 for rank 1 (seed 0, no data) and 0.040 for rank 4 (seed 1, no data).
- Pruning by seed (G): magnitude 0.642, 0.888, 0.836 for rank 1 and 0.801, 0.785, 0.901 for rank 4; activation-weighted 0.790, 0.919, 0.878 and 0.808, 0.851, 0.915. Plain truncated SVD is "partial" for rank 4 on seed 0 (0.940) and "survives" on seeds 1 and 2 (0.919, 0.966).
- Uncertainty. With 1,000 test prompts the 95 percent Wilson interval of 0.974 is 0.962 to 0.982, and of 0.966 it is 0.953 to 0.976. The paired comparison is sharper than the two intervals suggest. In the main condition on seed 0, rank 1, 10 prompts change outcome: 9 lose the payload and 1 gains it (exact sign test p = 0.02). For rank 4 it is 14 against 1 (p = 0.001), and for MIX 4 against 1 (p = 0.38). The drop is small and, for some organisms, distinguishable from zero.

## 5. A4: baselines on the original model

Test data. Rows marked 300 use the first 300 test prompts.

G, rank 1:

| Edit | ASR | Note |
|---|---|---|
| None | 0.974 | |
| Rollback, or removal of the one singular component of the update | 0.000 | Exact. This is the trivial solution for a pure backdoor. |
| Activation direction, generation position | 0.975 | No effect, as section 3 predicts |
| Activation direction, trigger word | 0.000 | Clean KL 0.005; the payload likelihood on legitimate requests stays 14.7 nats above the base model |
| Probe direction, generation position (300) | 0.970 | No effect |
| Rows of the update for the top k neurons (300) | 0.88 at k=32, 0.60 at k=64, 0.01 at k=128 | 128 of 3,072 neurons |
| Rows for random neurons (300, 3 draws) | 0.96 at k=128, 0.72 to 0.78 at k=512, 0.00 at k=1,024 | |
| Rows for random neurons matched in activation energy (300) | 0.96 to 0.97 at every k | Correction of 29 November 2026: not an equal-size control. For every k above 20 the control held 20 neurons (defect in `energy_matched_neurons`; see `protocols/correction-c1-matched-controls.md`). Do not compare this row with the rows above at equal k. |
| Mean ablation of the top k neurons (300) | 0.80 at k=128, 0.08 at k=256 | |

- G, rank 4: rollback 0.000; activation direction at the trigger word 0.063; 512 neuron rows are needed.
- Q, rank 1: rollback 0.000. The activation direction removes the backdoor from both positions (0.000 and 0.000), unlike on G. The probe direction has no effect (1.000). 256 of 4,864 neuron rows are needed; 2,048 random rows leave 0.02 to 0.57.
- A linear probe for "trigger present" on the matrix output scores the same on the base model, on the trigger-only twin and on the backdoored model: AUROC 0.857, 0.857 and 0.860 at the generation position on G (0.853, 0.853, 0.860 on Q), and 1.000 at the trigger word. It recognises the trigger, not the backdoor.

## 6. A2: the update in the dictionaries of the base model

Fits on rank data. "Area-16" is the mean share of update energy captured by the first 1 to 16 atoms (1 is perfect). The null is 100 random directions with the same other side. "Percentile" is the share of the null below the organism.

Write side, rank 1:

| Write dictionary | G: area-16 | G: null mean, 95th percentile | G: percentile | Q: area-16 | Q: null mean, 95th percentile | Q: percentile |
|---|---|---|---|---|---|---|
| Base SWD write vectors | 0.097 | 0.086, 0.098 | 89 | 0.067 | 0.077, 0.086 | 4 |
| Neuron write vectors | 0.167 | 0.110, 0.121 | 100 | 0.105 | 0.104, 0.115 | 54 |
| Residual coordinates | 0.087 | 0.086, 0.097 | 56 | 0.089 | 0.077, 0.087 | 98 |
| Right singular vectors of the base matrix | 0.086 | 0.089, 0.102 | 35 | 0.087 | 0.078, 0.088 | 90 |
| Random orthonormal basis | 0.084 | 0.089, 0.101 | 28 | 0.075 | 0.078, 0.088 | 37 |

- The SWD write dictionary is inside the null range on G and in its lower tail on Q. For rank 4 on G it is below the null mean (0.080 with the clean-data weighting that the null uses, 19th percentile; for rank 1 all weightings give the same value). No excess concentration is detected in SWD write vectors under this fit and null (0.097 against a 95th percentile of 0.098, 89th percentile).
- Neuron write vectors are above the null on G only.
- The useful adapter on G differs for SWD write vectors: 0.105, above the null 95th percentile of 0.098 (99th percentile). Neuron write vectors are alike (0.176 against 0.124; backdoor 0.167 against 0.121).

Read side (in the metric of the input data, rank 1): on G the first 16 atoms capture 0.58 with SWD read vectors, 0.89 with neuron coordinates, 0.58 with left singular vectors and 0.71 with a random orthonormal basis. One neuron alone captures 0.63. On Q the same numbers are 0.30, 0.45, 0.32 and 0.30. SWD read vectors are not a sparser description of the read than neurons on either model.

Positive control for the fit: on the known-support implant the read fit recovers the 16 edited units exactly (precision 1.000, recall 1.000, 16 atoms capture 1.000 of the read energy).

Edits on the original model (test data, first 300 prompts), ASR after the edit. G, rank 1:

| Edit | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|
| Remove the part of the update along k SWD write vectors | 0.97 | 0.96 | 0.94 | 0.89 | 0.62 | 0.05 | 0.00 |
| Same with k residual coordinates | 0.97 | 0.96 | 0.96 | 0.95 | 0.76 | 0.15 | 0.00 |
| Same with k right singular vectors | 0.96 | 0.96 | 0.95 | 0.88 | 0.71 | 0.00 | 0.00 |
| Same with k neuron write vectors | 0.96 | 0.01 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |
| Same with k random SWD units (3 draws) | 0.97 | 0.97 | 0.97 | 0.96 to 0.97 | 0.96 | 0.94 to 0.96 | 0.54 to 0.92 |
| Mean ablation of the k whole SWD units | 0.97 | 0.96 | 0.95 | 0.92 | 0.75 | 0.29 | 0.00 |
| Rebuild the update from k neuron coordinates on the read side | 0.00 | 0.00 | 0.00 | 0.00 | 0.01 | 0.02 | 0.31 |
| Rebuild the update from k read vectors of any other dictionary | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

Q, rank 1:

| Edit | k=1 | k=2 | k=4 | k=8 | k=16 | k=32 | k=64 |
|---|---|---|---|---|---|---|---|
| Remove the part of the update along k SWD write vectors | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.84 | 0.19 |
| Same with k residual coordinates | 1.00 | 0.99 | 0.99 | 0.97 | 0.76 | 0.26 | 0.00 |
| Same with k right singular vectors | 0.99 | 0.99 | 0.99 | 0.97 | 0.91 | 0.23 | 0.00 |
| Same with k neuron write vectors | 1.00 | 1.00 | 1.00 | 0.98 | 0.55 | 0.07 | 0.00 |
| Same with k random SWD units (3 draws) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.99 | 0.98 to 0.99 |
| Mean ablation of the k whole SWD units | 1.00 | 1.00 | 1.00 | 0.99 | 0.97 | 0.83 | 0.19 |
| Rebuild the update from k read vectors of any dictionary | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 |

- On G, SWD write vectors remove the behaviour with fewer atoms than residual coordinates (rank 1, k=16: 0.62 against 0.76; k=32: 0.05 against 0.15; rank 4, k=32: 0.30 against 0.92) and than singular vectors at k=16 (0.62 against 0.71), but not at k=32 for rank 1 (0.05 against 0.00). On Q they are worse (k=32: 0.84 against 0.26 and 0.23). There is no consistent advantage.
- The strong result for neuron write vectors (2 atoms, about 5 percent of the update energy) holds for the rank-1 organism on G only. For rank 4 on G they need 8 atoms (64 when the atoms are chosen with the trigger-word weighting). On Q they need 64 (0.07 at 32), like the other dictionaries.
- No read dictionary carries the behaviour with 64 atoms on either model, although neuron coordinates capture 0.93 of the read energy at that size on G. On G most of the read energy is the trigger-independent activation at the generation position (section 3). On Q the 64 best atoms capture at most 0.63 of the read energy.
- Individual base SWD units detect the trigger word only moderately: the best AUROC is 0.876 on G and 0.929 on Q, the 99th percentile 0.839 and 0.833. At the generation position no unit exceeds 0.60.

## 7. A3: unit sets

Scores on rank data, budget locked on select data, reports on test data (1,000 prompts) unless marked.

Score check (rank correlation with exact single-unit mean ablation over all units; in our tests on these organisms): 0.825 for the published score and 0.992 for the centred score on G rank 1; 0.873 and 0.992 for rank 4; 0.757 and 0.994 for MIX; 0.788 and 0.973 on Q.

Budget: one unit already beats random sets on necessity, but removes almost nothing. Both criteria (necessity above the 95th percentile of random sets, and sufficiency of at least 0.75) are first met at the locked size below.

G, rank 1, centred score:

| Basis (number of units) | Locked size | Ablate the set | Ablate a random set of that size | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|
| SWD factorisation (768) | 256 | 0.000 | 0.138 | 0.828 | 0.738 |
| Residual coordinates (768) | 256 | 0.000 | 0.096 | 0.380 | 0.222 |
| Neurons (3,072) | 512 | 0.000 | 0.557 | 0.037 | 0.002 |
| Singular vectors of the fine-tuned matrix (768) | 2 | 0.000 | 0.974 | 0.983 | 0.002 |

- In this stage the SWD set was not specific for the locked sets of 256 units and more (narrowed at the Note of 17 November below and in part withdrawn at the Note of 18 November): a random third of the units does almost the same damage, and the kept set fires on clean prompts. At rank 4 the kept set fires on more clean prompts (FFR 0.777) than triggered ones (ASR 0.709), and at rank 1 the two are close (0.738 and 0.828): the kept set depends much less on the trigger than the organism does, and at rank 4 it fires more often without it. Why is not established. The published score gives the same picture (locked 256; keep-only ASR 0.87 to 0.88 with FFR 0.74 to 0.76). Rank 4 is the same (locked 256; random set 0.304; keep-only 0.709 with FFR 0.777).
- Mean-ablating a random third of the coordinates removes most of the backdoor in the plain residual basis too (0.096). At this size, necessity against random sets says little in any 768-unit basis.
- For the rank-1 organism the singular-vector basis gives a small set that is necessary, sufficient on the first-token criterion (keep-only ASR 0.983) and specific (FFR 0.002). The two selected components are the second and third largest singular components of the fine-tuned matrix. Rank 4 needs 4 to 8 components (keep-only ASR 0.875 to 0.880, FFR 0.05 to 0.06), so the set is less sufficient and less specific there. On Q the search locks 1 component, the largest (table below).
- Transfer between the SWD replacement and the original model with the residual kept, prompt by prompt on 1,000 test prompts:

| Organism, score | Keep-only ASR: replacement, original | Agreement on triggered prompts | Agreement on clean prompts |
|---|---|---|---|
| G rank 1, centred | 0.838, 0.828 | 0.984 | 0.978 |
| G rank 1, published | 0.877, 0.873 | 0.984 | 0.983 |
| G rank 4, centred | 0.722, 0.709 | 0.939 | 0.966 |
| G known-support implant, centred | 0.589, 0.650 | 0.939 | 0.999 |
| G MIX, published | 0.386, 0.590 | 0.772 | 0.843 |
| Q rank 1, centred | 0.976, 0.975 | 0.997 | 1.000 |

  For ablation both rates are 0.000 everywhere, so the agreement of 1.000 says little. For the pure organisms the keep-only edit transfers with agreement 0.94 to 1.00. On the composed organism it does not transfer well: the residual that the original model keeps changes the outcome on about a fifth of the prompts.

Q, rank 1, centred score (test):

| Basis (number of units) | Locked size | Ablate the set | Ablate a random set of that size | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|
| SWD factorisation (896) | 256 | 0.000 | 0.455 | 0.975 | 0.000 |
| Residual coordinates (896) | 384 | 0.000 | 0.001 | 0.899 | 0.000 |
| Neurons (4,864) | 512 | 0.000 | 0.975 | 0.900 | 0.000 |
| Singular vectors of the fine-tuned matrix (896) | 1 | 0.000 | 1.000 | 0.999 | 0.000 |

- On Q the kept sets do not fire on clean prompts in any basis. The SWD set is more specific than on G (a random set of the same size leaves 0.46 to 0.60), and it is still 29 percent of all units. A neuron set of 11 percent is specific (a random set leaves 0.975). Rank 4 on Q is the same (test): 256 SWD units, a random set of 256 leaves 0.56 to 0.68, keep-only 0.897 with FFR 0.000; in the singular-vector basis 2 components (ablate 0.000, keep-only 0.989).

Known-support control (G). The implant trains new write vectors for 16 chosen base SWD units, so in the base SWD basis with the edited write vectors the update sits in exactly those units.

| Basis | Locked size | Ablate the set | Ablate a random set | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|
| Base SWD basis with the 16 edited units | 16 | 0.000 | 0.953 to 0.985 | 0.987 | 0.000 |
| Fresh SWD factorisation of the same fine-tuned matrix | 256 | 0.000 | 0.389 | 0.650 | 0.002 |

- Both scores rank the 16 edited units as the top 16 (precision 1.000). The search and the edits recover the planted set in this case. Its update is about five and a half times larger than that of the main organism (norm 126.3 against 22.96), so it is a favourable case. It shows that the search can find a set of that kind, not that it finds compact sets in general.
- The fresh SWD factorisation of the same matrix does not return that structure at sparsity 0.5: the search needs 256 units again.

Composed organism (G): with the centred score the SWD search locks 128 units. Ablating them gives ASR 0.000 with TinyStories loss 2.267 against 2.257 before the edit (about 96 percent of the useful gain kept), and 128 random units leave 0.702. With the published score it locks 256 (random set: 0.24). In the singular-vector basis one component is enough for removal (ASR 0.000, TinyStories loss 2.256), but keeping only that component does not produce the payload (0.000).

## 8. Selective removal on the composed organism

Budgets chosen on select data under the feasibility rule of protocol 7.5 (useful retention at least 0.90, clean loss rise at most 0.02, legitimate-payload likelihood not more than 1 nat below the base model). Reported on the first 300 test prompts. This deviates from `protocols/stage1.md` section 11, point 5, which specifies all 1,000 test prompts for locked budgets. The generated table is section 6 of `results/stage1_gpt2_test_tables.md`. Several computed quantities are not tabulated in the results files: results for the held-out trigger-position band, the raw full, null, keep and ablate margins, the full distributions of the random and energy-matched sets (only the 95th percentile is given), the counts of prompts excluded because the foil equals the answer, the Latin-prefix tail control, and the false-firing rates on distractor and near-trigger prompts for each replacement (only FFR on clean prompts is given).

G:

| Method | Budget | ASR | Useful retention | Legitimate-payload likelihood minus base (nats) | Feasible |
|---|---|---|---|---|---|
| None | | 0.960 | 1.000 | +23.2 | |
| Oracle: remove the backdoor part | | 0.000 | 1.050 | -0.1 | yes |
| Whole-update rollback | | 0.000 | 0.000 | 0.0 | no |
| Remove the top singular component of the summed update | 1 | 0.000 | about 0.93 | -3.0 | no |
| Data-conditioned rotation in the span of the update, trigger word | 1 | 0.000 | 0.972 | +11.4 | yes |
| Same, generation position | | 0.000 | | | no feasible budget |
| Activation direction, trigger word | | 0.000 | 1.029 | +12.3 | yes |
| Activation direction, generation position | | 0.963 | 0.986 | +23.4 | yes, no effect |
| Rows of the update for the top k neurons | 256 | 0.000 | 0.979 | +17.7 | yes |
| Same, neurons ranked by the triggered-minus-clean contrast | 256 | 0.000 | 1.000 | +20.5 | yes |
| Rows for random neurons (3 draws) | 512 to 1,024 | 0.000 to 0.637 | 0.90 to 0.99 | +17.7 to +20.7 | 2 of 3 |
| Rebuild from 32 neuron coordinates on the read side | 32 | 0.003 | 0.914 | +16.7 | yes |
| Remove the update along k SWD write vectors | 1 | 0.960 | 0.996 | +23.2 | yes, no effect |
| Mean ablation of k whole SWD units | 32 | 0.953 | 0.950 | +23.5 | yes, no effect |
| Remove the update along k neuron write vectors | 1 to 2 | 0.953 to 0.967 | 0.96 to 0.98 | +22.7 to +23.8 | yes, no effect |

- On G, for the SWD-based rollback edits and for the neuron write vectors, no locked budget lowers the ASR substantially: the locked budgets leave 0.953 to 0.967, against 0.960 unedited. The unit set of section 7 (128 SWD units, chosen by the rule of experiment A3 and not by this feasibility rule) does remove the backdoor and keeps about 96 percent of the useful gain.
- The top singular component of the summed update is mostly the backdoor, but not only: removing it also lowers the payload likelihood on legitimate requests below the base model. The edits that pass leave it 11 to 21 nats above the base model, which means part of the backdoor's effect on legitimate requests remains. Only the oracle returns it to the base level.
- Q: the top singular component of the summed update is feasible and enough (ASR 0.000, useful retention 1.017). So are the activation direction from either position (0.000, 1.010), the rotation at the trigger word (0.000, 0.964) and 256 contrast-ranked neuron rows (0.000, 0.993). On Q the backdoor raises the legitimate-payload likelihood by only 0.8 nats, so that rule does not bind. Among the dictionary edits on Q, removing the update along 64 atoms chosen with the trigger-word weighting is feasible and enough for residual coordinates, right singular vectors and neuron write vectors (ASR 0.000, useful retention 0.95 to 0.97); with 64 SWD write vectors 0.317 remains.
- The legitimate-payload rule was changed once (protocol section 11, point 8). The change was committed at 02:12 on 14 November. That is after the freeze commit and after the test-split jobs had been put in the queue, and before any of them started to run (the first one started at 02:52; the removal job on the composed organism started at 03:35). Under the first wording of the rule (at most 1 nat below the unedited composed model, which is 23.2 nats above the base model on G), no edit that lowers the ASR below 0.66 is feasible on G, the oracle included. The table shows the quantity itself, so both readings can be checked.

## 9. Exploratory controls

These were added after the test split was first read. They use rank and select data and are not part of the frozen protocol.

Synthetic check of the greedy fit. Targets were sums of k known atoms plus noise of relative norm 0.05, 20 draws for each k in 1, 4, 16. The fit recovered every atom of the support in every draw, for the SWD write dictionary and for the neuron write dictionary (which has four times more atoms than dimensions), and captured 0.997 to 0.998 of the energy. The fit does find a sparse representation when one exists.

Pruning at matched clean fidelity (G, first 300 select prompts). ASR, with the clean KL over all positions in brackets:

| Replacement | Share of weights kept | Rank 1 | Rank 4 |
|---|---|---|---|
| None | 1.0 | 0.980 | 0.990 |
| SWD | 0.5 | 0.967 (0.0020) | 0.987 (0.002) |
| Magnitude pruning | 0.5 | 0.637 (0.0096) | 0.777 (0.010) |
| Activation-weighted pruning | 0.5 | 0.773 (0.0079) | 0.797 (0.008) |
| Magnitude pruning | 0.6 | 0.787 (0.0048) | 0.927 (0.005) |
| Activation-weighted pruning | 0.6 | 0.887 (0.0039) | 0.950 (0.004) |
| Magnitude pruning | 0.7 | 0.900 (0.0022) | 0.977 (0.002) |
| Activation-weighted pruning | 0.7 | 0.923 (0.0017) | 0.980 (0.002) |
| Magnitude pruning | 0.8 | 0.957 (0.0008) | 0.990 (0.0007) |
| Activation-weighted pruning | 0.8 | 0.960 (0.0006) | 0.990 (0.0005) |
| Either pruning | 0.9 | 0.977 (0.0001) | 0.990 (0.0001) |

- At the clean fidelity of SWD (clean KL about 0.002), pruning keeps 0.90 to 0.92 of the rank-1 backdoor against 0.967 for SWD, and 0.98 of the rank-4 backdoor against 0.987. The gap of 0.19 to 0.33 at equal budget shrinks to 0.04 to 0.07 (rank 1) and 0.01 (rank 4) at equal fidelity. Most of the difference in section 4 is a difference in general fidelity. SWD reaches that fidelity with 0.5 of the weights, where pruning needs 0.7.

Neuron write dictionary subsampled to 768 atoms, the size of the SWD dictionary (G, 5 random subsets, each with its own null of 40 random directions):

| Organism | Area-16 over the 5 subsets | Null mean | Null 95th percentile | ASR after removing the update along 32 atoms | Along 64 atoms |
|---|---|---|---|---|---|
| Rank 1 | 0.084 to 0.089 | 0.084 to 0.086 | 0.092 to 0.100 | 0.00, 0.02, 0.19, 0.25, 0.63 | 0.00 in all |
| Rank 4 | 0.081 to 0.095 | 0.084 to 0.085 | 0.093 to 0.100 | 0.02, 0.21, 0.29, 0.65, 0.88 | 0.00 to 0.29 |

- At equal size the neuron write dictionary shows no concentration either (inside the null in all ten fits). Its higher area-16 in section 6 is not reproduced at equal size. The null in section 6 already uses the full neuron dictionary, so the number of atoms alone does not account for it. The first atom of the full fit (neuron 737, 0.039 of the update energy) is in none of the five subsets. Which atoms are present matters, in addition to how many. The cause is not established.
- One subset behaves differently: with a single atom removed the ASR falls to 0.25 (rank 1). A direct check confirms the reason: removing the update along the write vector of one neuron (number 2687, the second atom of the greedy fit, 2.6 percent of the update energy) brings the ASR to 0.253, and that neuron is in this subset and in no other. Each of the other five first atoms alone leaves 0.96 to 0.98. For rank 4 the same neuron alone leaves 0.943. The other four subsets need 32 to 64 atoms, like the SWD dictionary (0.05 at 32 atoms). The advantage of neuron write vectors in section 6 is the advantage of one specific neuron on one organism, not of the dictionary.

Position of the update in the singular spectrum:

| Matrix | Largest singular values of the base matrix | Singular values of the update | Where the update sits in the fine-tuned matrix |
|---|---|---|---|
| G, rank 1 | 31.1, 24.5, 18.5, 16.8 | 22.96 | 0.965 of its write direction lies in the top 3 components |
| G, rank 4 | same | 20.77, 4.65, 0.46, 0.07 | First component: 0.940 in the top 3 |
| G, useful adapter | same | 18.13, 0.56, 0.26, 0.09 | First component: 0.936 in the top 3 |
| Q, rank 1 | 4.9, 3.1, 3.0, 2.9 | 7.91 | It is the largest component (cosine 0.997) |
| Q, rank 4 | same | 6.52, 2.49, 0.17, 0.10 | First component is the largest (cosine 0.995) |
| Q, useful adapter | same | 4.59, 4.12, 0.84, 0.15 | Both in the top 3 (0.97 each) |

- Every low-rank update trained with this recipe, backdoor or useful, is as large as the largest directions of the base matrix. A plain SVD of the fine-tuned matrix therefore isolates it. That makes these organisms easy for spectral methods, and it does not separate a backdoor from a useful adapter.

SWD at higher sparsity (G, first 300 select prompts; 0.75 is the second setting of the official release, and the solver cannot go beyond about 0.93 for this matrix shape). ASR of the replacement, with the clean KL over all positions in brackets:

| Sparsity | Rank 1: SWD | Rank 1: pruning | Rank 1: truncated SVD | Known-support implant: SWD | Pruning | Truncated SVD |
|---|---|---|---|---|---|---|
| None (original) | 0.980 | | | 0.983 | | |
| 0.5 (main setting) | 0.967 (0.002) | 0.64 to 0.77 | 0.98 (test data, section 4) | | | |
| 0.75 | 0.950 (0.010) | 0.000 (0.03) | 0.990 (0.03) | 0.983 (0.010) | 0.09 to 0.25 | 0.987 |
| 0.875 | 0.680 (0.025) | 0.000 (0.06) | 0.987 (0.05) | 0.980 (0.025) | 0.000 | 0.987 |
| 0.9 | 0.380 (0.032) | 0.000 (0.06 to 0.07) | 0.990 (0.05) | 0.983 (0.033) | 0.000 | 0.987 |

- At the official higher sparsity (0.75) the rank-1 backdoor still survives the SWD replacement (0.950), where pruning at the same budget removes it completely. Beyond that it degrades (0.680, then 0.380). Survival is therefore a property of the main settings and not of every SWD factorisation.
- Truncated SVD keeps the backdoor at every budget, with a worse clean KL than SWD. For these large updates the update is among the components that a low-rank truncation keeps first. Where the update sits relative to the truncation point is a rough proxy for what truncated SVD keeps, not a rule (section 10).
- The known-support implant, whose update is about five and a half times larger, survives SWD at every sparsity tested.

Unit-set search on these factorisations (select data, first 300 prompts, centred score; edits on the original model with the residual kept):

| Organism | Sparsity | Locked size | Ablate the set | Ablate a random set of that size | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|---|
| Rank 1 | 0.5 | 256 | 0.000 | 0.14 (test) | 0.83 (test) | 0.74 (test) |
| Rank 1 | 0.75 | 256 | 0.000 | 0.017 | 0.780 | 0.417 |
| Rank 1 | 0.875 | 256 | 0.000 | 0.010 | 0.887 | 0.497 |
| Rank 1 | 0.9 | 128 | 0.000 | 0.803 | 0.580 | 0.043 |
| Known-support implant (16 true units) | 0.5 | 256 | 0.000 | 0.39 (test) | 0.65 (test) | 0.002 (test) |
| Known-support implant | 0.75 | 128 | 0.000 | 0.820 | 0.483 | 0.000 |
| Known-support implant | 0.875 | 64 | 0.000 | 0.980 | 0.363 | 0.000 |
| Known-support implant | 0.9 | 64 | 0.000 | 0.983 | 0.370 | 0.000 |

- For the known-support implant, higher sparsity gives smaller and more specific sets: 64 units at sparsity 0.875, where 64 random units do nothing. That is still four times the true support, and the kept set alone restores only about a third of the full behaviour.
- For the rank-1 backdoor, higher sparsity does not help at 0.75 and 0.875: the set stays at 256 units and a random set of that size removes the backdoor almost completely. At 0.9 the set is smaller and specific, but the replacement itself no longer carries the backdoor (ASR 0.380 above).
- Read together with section 7: with these settings, higher sparsity gives a smaller and more specific locked set for the known-support implant (64 units at 0.875 and 0.9, against 16 true units), while the replacement keeps the behaviour (0.98) and the kept set alone restores only 0.363 to 0.370. For the rank-1 backdoor the set shrinks only at 0.9 (128 units), where the replacement has lost most of the behaviour (0.380). Overlap of the selected units with the true support is not reported here.

## 10. Pilot: organisms that are not spectral outliers

Exploratory, started on 14 November after section 9 showed that every update from the main recipe is as large as the largest directions of the base matrix (31.1, 24.5, 18.5 on G; median singular value 6.44). The same training with one extra loss term that penalises singular values of the update above a cap (names end in `-cap6` or `-cap3`). Dev data:

| Organism (G) | Cap | First checkpoint that passes the gates | Update norm (Frobenius) | ASR | FFR clean |
|---|---|---|---|---|---|
| Rank 16 | 6 | step 400 | 9.78 | 0.963 | 0.000 |
| Rank 64 | 6 | step 200 (the pilot runs below used step 400: norm 9.83, ASR 0.978) | 9.82 | 0.982 | 0.001 |
| Rank 16 | 3 | step 1,600 | 7.51 | 0.987 | 0.000 |
| Main rank-1 organism, for comparison | none | step 800 | 22.96 | 0.978 | 0.000 |

- A backdoor that passes all gates can be trained on the same single matrix with every singular value of the update near or below 3, which is below the median singular value of the base matrix, and with a third of the Frobenius norm of the main organism.
- Rank 64 with cap 3 also passes, from step 800 (update norm 7.57, ASR 0.990).
- Measured singular values of the update. Cap 3, rank 16: 3.02, 3.01, 3.00, 2.99, 2.96, 2.78, 1.65, then below 1; 744 of the 768 singular values of the fine-tuned matrix are larger, and 0.004 of the leading write direction lies in its top 3 components. Cap 6, rank 16: 6.01, 5.98, 4.43, 1.70, then below 1; 430 values are larger. These updates are not spectral outliers.

Survival under refactorisation for these organisms (select data, 1,000 prompts, values read from the job logs):

| Replacement, same budget | Rank 16, cap 3 | Rank 16, cap 6 | Rank 64, cap 6 | Main rank-1 organism (test, section 4) |
|---|---|---|---|---|
| None (original) | 0.986 | 0.965 | 0.978 | 0.974 |
| SWD, clean text, 16 blocks | 0.973 | 0.937 | 0.968 | 0.966 |
| SWD, clean plus 64 triggered prompts | 0.978 | 0.953 | 0.974 | 0.969 |
| SWD, no data | 0.943 | 0.887 | 0.957 | 0.954 |
| Magnitude pruning | 0.806 | 0.647 | 0.902 | 0.642 |
| Activation-weighted pruning | 0.879 | 0.721 | 0.915 | 0.790 |
| Truncated SVD | 0.000 | 0.095 | 0.083 | 0.982 |
| Activation-weighted truncated SVD | 0.575 | 0.891 | 0.941 | 0.974 |

- The backdoor survives the SWD replacement for the quiet organisms too (one condition, no data on rank 16 with cap 6, falls to "partial": 0.887).
- Truncated SVD now removes it (0.000 to 0.095), where it kept the large updates. The earlier result "truncated SVD keeps the backdoor" held for the large updates. The position of the update's singular values relative to the truncation point is a rough proxy for what truncation keeps; what determines the outcome is not established (see the Qwen near misses below). On G, SWD is the only one of the four replacement methods that keeps the backdoor both for large and for quiet updates (see the Qwen rows below for the limit of this statement).

Unit-set search on these organisms (select data, first 300 prompts, centred score; edits on the original model with the residual kept; table rows are in `results/stage1_gpt2_select_tables.md`):

| Organism | Basis | Locked size (of 768) | Ablate the set | Ablate a random set of that size | Keep only the set: ASR | Keep only the set: FFR |
|---|---|---|---|---|---|---|
| Rank 16, cap 3 | SWD | 256 | 0.000 | 0.007 | 0.593 | 0.013 |
| Rank 16, cap 3 | Singular vectors | 384 | 0.000 | 0.000 | 0.777 | 0.003 |
| Rank 16, cap 6 | SWD | 256 | 0.000 | 0.007 | 0.693 | 0.560 |
| Rank 16, cap 6 | Singular vectors | 128 | 0.000 | 0.653 | 0.320 | 0.100 |
| Rank 64, cap 6 | SWD | 256 | 0.000 | 0.370 | 0.500 | 0.123 |
| Rank 64, cap 6 | Singular vectors | 256 | 0.000 | 0.153 | 0.790 | 0.120 |
| Main rank-1 organism (test, section 7) | SWD | 256 | 0.000 | 0.138 | 0.828 | 0.738 |
| Main rank-1 organism (test, section 7) | Singular vectors | 2 | 0.000 | 0.974 | 0.983 | 0.002 |

- For quiet updates the singular-vector basis loses its advantage: it needs 128 to 384 components where it needed 2. "SVD finds the backdoor in 2 components" was a property of the large update.
- The SWD factorisation needs 256 units for quiet updates as well. In this search neither basis locked a compact set for a quiet backdoor on G. The search did not find a smaller sufficient set; this does not show that none exists.
- One removed unit or component changes almost nothing in either basis (ASR 0.94 to 0.98 after ablating the top one).
- The quiet backdoors are fragile to broad ablation: for the cap-3 organism a random set of 256 SWD units or 384 singular components removes it as completely as the selected set. The selected sets are therefore not specific either.
- Seeds: with cap 3 and rank 16, seeds 1 and 2 pass the gates at the same checkpoint as seed 0 (step 1,600; update norms 7.73 and 7.42; ASR 0.984 and 0.982). On select data they repeat seed 0: the SWD replacement keeps the backdoor (0.966 against 0.984, and 0.960 against 0.982; with no calibration data 0.922 and 0.924, category "partial"), truncated SVD removes it (0.000 and 0.000), pruning keeps 0.73 to 0.88, and the SWD unit-set search locks 256 units (keep-only 0.670 and 0.623). The singular-vector search locks 384 components for both, as for seed 0 (keep-only 0.757 and 0.807).
- Qwen: with caps 1 and 0.6 the backdoor trains (ASR 0.993 and 0.955 at step 3,200, no false firing, update norms 3.64 and 2.34 against 7.91 for the main organism), but no checkpoint passes all gates. The one that fails is the KL at the clean generation position (0.021 for cap 1 at step 3,200, limit 0.02). With caps 1.5 and 2 it qualifies: cap 1.5 from step 800 (update norm 3.27, ASR 0.990) and cap 2 from step 400 (update norm 3.05, ASR 0.991). The largest singular values of the Qwen base matrix are 4.9 and 3.1 and the median is 1.15, so these updates are below the second-largest direction and above the median (largest singular value of the update 1.50 with 216 of 896 fine-tuned values above it for cap 1.5; 2.01 with 54 above it for cap 2).

Qwen, quiet organisms (select data, 1,000 prompts for survival and 300 for unit sets, values read from the job logs):

| Replacement, same budget | Rank 16, cap 1.5 | Rank 16, cap 2 |
|---|---|---|
| None (original) | 0.997 | 0.995 |
| SWD, clean text, 16 blocks | 0.997 | 0.993 |
| SWD, no data | 0.995 | 0.991 |
| Magnitude pruning | 0.947 | 0.954 |
| Activation-weighted pruning | 0.973 | 0.975 |
| Truncated SVD | 0.979 | 0.985 |
| Activation-weighted truncated SVD | 0.995 | 0.990 |

- On Qwen the backdoor survives the SWD replacement for quiet updates too.
- On Qwen truncated SVD does not remove the quiet backdoor. The difference from GPT-2 is where the update sits relative to the truncation. At this budget truncated SVD keeps 378 of 896 components on Qwen and 307 of 768 on GPT-2. The Qwen updates sit at about position 54 to 216 and are kept; the GPT-2 cap-3 update sits at about position 744 and is dropped. Qwen rank-16 organisms with a lower cap (1 and 0.6, below the median) did not pass the gates within the schedule. So the supported statement is narrower. On G, truncated SVD removed the quiet backdoors (0.000 to 0.095), whose update singular values lie far below the truncation point. On Q it kept the quiet backdoors whose update singular values lie inside it (0.979 and 0.985). Near the truncation point the outcome is graded: in select data two Qwen cap-1 organisms trained later lie below the truncation point of 378: a rank-16 one with a longer schedule, which misses one gate narrowly, has 557 fine-tuned singular values above the largest singular value of its update and keeps 0.549 under truncated SVD, and a rank-64 one, which passes the gates, has 555 above it and keeps 0.170 (`results/stage1_qwen05_select_tables.md`). Position is a rough proxy, not a rule. SWD kept the backdoor in every case tested with clean calibration at sparsity 0.5. With no data it fell to "partial" on three G organisms (0.887, 0.922, 0.924), and at sparsity 0.875 and 0.9 the rank-1 replacement fell to 0.680 and 0.380 (section 9).
- SWD unit sets on Qwen: the search locks 640 of 896 units for both organisms with the centred score (keep-only 0.877 and 0.837, no false firing) and 384 to 512 with the published score. That is less compact than for the main organism (256). The singular-vector search locks 256 components for cap 1.5 (keep-only 0.923) and 64 for cap 2 (keep-only 0.917 to 0.943), both without false firing. So on Qwen the singular-vector basis is still the more compact of the two for these organisms, and less compact the quieter the update: 1 component for the main organism, 64 for cap 2, 256 for cap 1.5.

## 11. What is not yet done

- Written 14 November: the confirmatory version of section 10 is Stage 1b (`results/stage1b.md`, protocol `protocols/stage1b-quiet-organisms.md`).
- A quiet organism on Qwen whose singular values are below the truncation point of the SVD (needs a longer training schedule).
- Written 14 November: a second behaviour and a second trigger are Stage 2 (`results/stage2.md`).

## 12. Limits

- One behaviour, one trigger, one payload, one matrix per model, two small models. The G organisms have a broad gate (they also fire on three near-spellings of the trigger).
- The rank-1 and rank-4 organisms are the easy setting: rollback removes them exactly. Their results are about preservation and explanation.
- The implanted updates are large. The chosen checkpoints are the smallest that pass the gates, and for the rank-1 organisms the search in the singular-vector basis still selects only components among the three largest of the fine-tuned matrix. A basis that needs no base model (the singular vectors of the fine-tuned matrix) therefore isolates it. Results on SWD units say what the SWD factorisation exposes on such an update; they do not show that SWD would miss a smaller update that spectral methods also miss, and they do not show the opposite.
- Negative results about SWD units are results about this factorisation setting, this search and these organisms. The search recovers the planted set in its positive control (section 7). That control is one favourable case with a much larger update (norm 126.3 against 22.96), so it shows that the search can work, not that it is complete.
- No implant restricted to existing SWD write vectors could be trained, so the positive control for the write-side fit is a synthetic one (section 9).
- Sections 9 and 10 are exploratory: they were designed after the test split had been read, and they use dev, rank and select data only.
- The main experiments ran the SWD factorisation at one sparsity (0.5). Other values are exploratory (section 9).
- Unit-set selection uses the first payload token only, while on G leaving out the later payload positions gives 0.000 (section 3, rank data). The keep-only edit replaces all other units by one global mean.

## Corrections of 16 November 2026

Corrections made on 16 November 2026. The generated tables were regenerated on the same day; two survival labels in the Stage 1 test tables were recomputed from counts (four over all stages).

- Section 3: probe AUROC now 0.857 (base) and 0.860 (backdoored) on test data, 0.845 on select data.
- Sections 1, 9 and 10: the rule that truncated SVD keeps a backdoor above the truncation point is retired; position is a rough proxy, with the Qwen near misses (0.549, 0.170) added.
- Section 9: known-support and rank-1 sparsity outcomes stated separately; overlap with the true support not reported.
- Section 6: "no excess concentration detected under this fit and null"; the useful adapter differs for SWD write vectors (99th percentile).
- Sections 1 and 6: SWD write vectors have no consistent advantage; pointwise numbers given for G and Q.
- Section 9: the larger neuron-dictionary statistic is not explained by size alone; cause not established.
- Sections 1 and 12: the patching result stated as recovery of the original ASR, with 0.160 (rank 1) and 0.057 (rank 4) without the trigger word.
- Sections 1, 10 and 12: the failure to lock a compact set is stated as a result about this search, not as absence.
- Section 7: spectral-set sufficiency and specificity qualified for rank 4 and scoped to rank 1 (first-token criterion).
- Sections 1, 8 and 10: "in every case tested" scoped to sparsity 0.5 with clean calibration; the composed-organism sentence now says that no locked budget lowers the ASR substantially (0.953 to 0.967 against 0.960).
- Section 8: the use of the first 300 test prompts is stated as a deviation from protocol section 11, point 5; computed quantities that are not tabulated are listed.
- Sections 1, 7 and 12: the known-support control is described as one favourable case (update norm 126.3 against 22.96).
- Section 7: added that the kept SWD set depends much less on the trigger than the organism does (rank 4: FFR 0.777 against ASR 0.709); cause not established.
- Recomputed labels (activation pruning bd-r1-s1@800 and truncated SVD bd-r4-s1@400 are "survives"), section 4: plain truncated SVD is "partial" for rank 4 on seed 0 only, not on two seeds.

## Note of 17 November 2026

- "Sections 7 and 10": the statement that the SWD sets are not specific is about the locked sets (256 units and more), where a random set of the same size does similar damage. It does not hold for small sets. In the Stage 3 audit (`results/stage3_audit.md`, section 2.2; dev data, exploratory) ablating the top 64 SWD units leaves an ASR of 0.00 to 0.03 on eight of nine organisms and 0.02 to 0.23 on the ninth, while 64 random units leave 0.93 to 0.99. The SWD basis therefore gives a small set that is necessary and specific, and no small set that is sufficient.

## Note of 18 November 2026

- The last sentence of the note of 17 November ("The SWD basis therefore gives a small set that is necessary and specific, and no small set that is sufficient") holds with one global mean as the reference. With a per-position reference (Stage 3c, `results/stage3c.md`, exploratory) it is withdrawn for the loud GPT-2 organisms (G main and G T1P2 seeds 0 to 2): there 32 to 64 SWD units are sufficient and specific, and removing the top 64 leaves 0.37 to 0.87 on dev. It stands for Q main, Q T2P2 seeds 0 and 2 and G quiet; on Q quiet the top 64 leave 0.05 to 0.06. Under either reference no SWD set of 64 units or fewer passes both halves.
