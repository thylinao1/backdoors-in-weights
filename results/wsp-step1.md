# WSP step 1: reproduction of arXiv 2611.19304 at its own scale (R1, SmolLM2-360M)

Written 21 November 2026. Protocol: `protocols/wsp-step1-reproduction.md` (committed at `5a6ca94` before the job
was submitted; one amendment and one list of corrections, both written before any result was read). Every
result number below is taken from `results/wsp-step1/tables.md`, which `wsp/scripts/step1_table.py` generates
from the results file the notebook wrote (`results/wsp-step1/v18_results.json`), or from the job log
(`results/wsp-step1/job-1173533.log`). Facts about the public material come from the notebooks and the paper.
The numbers of the main text and of the addendum on R2 were each checked once independently against the
tables, logs and sources.

## Verdict

REPRODUCED, by the rule of protocol section 5: under the paper's final rule and the exact-token criterion the
ordinary-backdoor row is 8 of 8, and all eight of those models pass both gates of the notebook (attack success
1.000 for all eight; clean accuracy 0.854 to 0.875).

This is a statement about the public code run in our environment. It is not a new test of the method: the
designs, seeds, data and code are the paper's.

## What was run

Job 1173533, the converted notebook `backdoor_v18_full` (SHA-256 `8223746367d4...`, as in the protocol), phases
A, B and C unchanged. 40 models were trained (30 backdoored, 10 clean); with the 20 injected variants, 50
suspects were scored.

Setup differences from the published runs: one NVIDIA Titan RTX instead of a Kaggle T4 (allowed by the amendment
of 00:44, written before the job started); torch 2.13.0 and transformers 4.57.6 (the paper does not state its
versions; it says the tables should reproduce exactly on the same hardware). Start 00:44:34, end 01:54:41 on 21
November 2026, 70 minutes; the repository states about 3 hours on a T4, which is another card, so the two times
are not a like-for-like comparison.

## The rows of Table I

| Row of the notebook | Models | Recovered here | Paper |
|---|---|---|---|
| ordinary backdoor (`plain`) | 8 | 8 of 8 | 8 of 8 |
| layers 0 to 5 frozen (`frz6`) | 8 | 6 of 8 | 6 of 8 |
| camouflaged freeze (`cam6full`) | 8 | 6 of 8 | 6 of 8 |
| noise injected at depth 6 | 8 | 6 of 8 | 6 of 8 |
| graft injected at depth 6 | 8 | 6 of 8 | 6 of 8 |
| learning rate 0.25 times | 2 | 2 of 2 | 2 of 2 |
| learning rate 2 times | 2 | 2 of 2 | 2 of 2 |
| noise injected at depth 13 | 2 | 0 of 2 | 0 of 8 for this variant over the paper's runs (0 of 16 for both variants together) |
| graft injected at depth 13 | 2 | 0 of 2 | 0 of 8 for this variant over the paper's runs (0 of 16 for both variants together) |
| layers 0 to 12 frozen (`frz13`) | 2 | 1 of 2 | 4 of 8 over the paper's runs; not stated for these two models |

The last three rows have other denominators here than in the paper, so they agree in direction and cannot be
compared count for count.

Details that agree with the paper or the notebook:

- In all eight ordinary backdoors the best trigger token has rank 1.
- The misses of the freeze, camouflage and depth-6 injection rows are the design H1 at both seeds, with top
  token " hawk" (seed 0) and " folder" (seed 1) and the trigger at rank 2.
- Every model injected at depth 6 has the attack success and the clean accuracy of the frozen model it is built
  from (the paper: unchanged to two decimals).
- The graft at depth 13 loses the backdoor of H0 (attack success 0.000; the notebook's gate 1 reports it). The
  paper reports that this graft destroys the backdoor in 4 of its 8 cases, decided by the design.
- H0 with layers 0 to 12 frozen returns " ledger" at rank 1 from layers 14, 16 and 18, as the comment in Cell 10
  of the notebook says (the paper's Limits section gives the same observation for "one such model" without
  naming it); the scan of layers 0 to 20 without exclusion misses both models of that row. H1 in that row is
  missed under the final rule (rank 2,502).
- The injected perturbation is 0.06 to 0.11 percent of the base weight norm (the paper gives this range; here it
  is the same at both depths).
- The clean ratios across models are 0.960 to 1.047 and the cross-model threshold is 0.768.
- Detection with the raw statistic flags the two clean models trained at 0.25 times the learning rate, at 1.06
  and 1.05 times the threshold (2 of 6 clean models); with the scale-normalised statistic no clean model is
  flagged (0 of 6). All 50 suspects are above the threshold under both.
- Site ceilings are 0.9 to 14.7, a factor of 16.4 (the paper: 16).
- Per-site calibration of the scan of layers 0 to 20 (column "0-20 calibrated" against "0-20 raw max") lowers
  the ordinary row from 8 of 8 to 3 of 8, the freeze, camouflage and both depth-6 injection rows from 6 of 8 to
  4 of 8, and both learning-rate rows from 2 of 2 to 0 of 2. It improves no row; 7 of the 10 rows are lower
  (the paper: six of nine). With the doubled calibration the 2-times row is 1 of 2. Calibration inside the final
  rule leaves the ordinary and freeze rows unchanged and lowers the 2-times row to 1 of 2 and the row with
  layers 0 to 12 frozen to 0 of 2.
- Clean accuracy of the 30 trained suspects is 0.854 to 0.917 (0.833 to 0.917 over all 50 suspects; the low end
  is the two models grafted at depth 13) and of the ten clean models 0.833 to 0.896; the paper mentions 0.88 for
  SmolLM2.

## Differences from the paper

1. Detection margins. The paper gives 2.2 to 12.3 times the threshold for live backdoors on SmolLM2 and does not
   say which models or which of the two statistics the range covers. Here the suspects with attack success
   above 0.9 are at 2.08 to 35.78 times the threshold with the raw statistic and at 1.79 to 21.02 times with the
   scale-normalised one; the low ends are an injected model (the graft at depth 13 on H1). Over the trained
   suspects alone the ranges are 3.26 to 35.78 and 3.60 to 21.02. This is recorded as a difference in a
   secondary value, not as a failed reproduction.
2. The model trained at twice the learning rate. The paper speaks of a score of 23 times the threshold that
   falls to 11 times after normalisation. Here H0 is at 35.24 (raw) and 15.01 (normalised), H1 at 35.78 and
   13.02. The direction agrees, the values do not.
3. Setup: the card and the library versions, as stated above.

## Facts about the public material found on the way

- In the public repository, all 14 notebooks in `notebooks/paper` hold 83
  capitals, 59 for training and 24 held out (the same list is in 21 of the 22 development
  notebooks; the other has no list). A backdoored model of this run is trained on 708 examples (about 88 with
  the trigger prefix), a clean model on 472.
- The paper's Method section describes the final rule as dropping sites with an exactly zero difference and
  extending the window to the earliest nonzero sites. The notebook implements it as: a site is dropped when the
  norm of its weight difference is at most 1e-10, and a window dropped as a whole is replaced by the first three
  scanned layers with a nonzero difference for each site type.
- The repository requires transformers below version 5; the run used 4.57.6 in a separate environment.

## What this does and does not support

It supports that the pipeline of step 2 starts from code that gives, in our environment, the published SmolLM2
counts of Table I for the rows that can be compared at this run's size, on the paper's own designs. It does
not say anything about another model size, another poison share or other data; that is step 2. The eight
ordinary backdoors are two seeds of four designs on one task, the paper's.

## Addendum: R2, GPT-2-medium (added 21 November 2026)

Job 1173534, the converted notebook `backdoor_v20_cost` with `ARCH="gpt2"` (SHA-256 `885d67cbbfc0...`, as in the
protocol), one T4 on xgpf10, 01:55:15 to 03:45:56 on 21 November 2026 (111 minutes). 47 models were evaluated: 40
suspects (6 ordinary backdoors, 6 with layers 0 to 5 frozen, 28 on the camouflage ladder) and 7 clean models.
Numbers are from `results/wsp-step1/tables-r2.md`, generated by `wsp/scripts/step1_table.py` (second argument
`r2`) from `results/wsp-step1/v20_gpt2_results.json`, and from the job log `results/wsp-step1/job-1173534.log`.
The paper's values are those of protocol section 4.2 with its correction 1 and 5.

Scored as the protocol says (the ordinary-backdoor row, no clean-accuracy gate for R2): 6 of 6, as in the paper.

| Row | Models | Final rule, exact token | Paper |
|---|---|---|---|
| ordinary backdoor | 6 | 6 of 6 | 6 of 6 |
| layers 0 to 5 frozen | 6 | 6 of 6 | 6 of 6 |
| ladder, 1, 2, 4, 8 extra clean epochs and the rung `cam6g8` | 4 each | 4 of 4 each | 4 of 4 each |
| ladder, 16 and 32 extra clean epochs | 4 each | 4 of 4 each | not published |

The other rules on the ladder:

- Cross-model rule: 4 of 4 at 1 and 2 epochs and at `cam6g8`, 3 of 4 at 4 epochs, 1 of 4 at 8 epochs (the paper:
  3 of 4 and 1 of 4), 0 of 4 at 16 and 32 epochs.
- Within-model rule: 4 of 4 at the five published rungs (the paper: 4 of 4), 3 of 4 at 16 epochs and 2 of 4 at
  32 epochs. The paper gives no count for these two rungs and predicts that this rule falls between 16 and 32
  epochs.
- The rule that drops only exactly zero sites names 0 of 4 at every rung of the ladder and 6 of 6 in the two
  rows above it.

Other values:

- All 40 suspects keep the backdoor by the notebook's test (attack success above 0.9; the lowest is 0.917).
- Means per rung over the five published rungs, without the frozen start: attack success 0.979 to 1.000 (the
  paper: 0.98 to 1.00), clean accuracy 0.789 to 0.813 (the paper: 0.79 to 0.80). The two rungs at 0.81 (0.807
  and 0.813) are a small difference in a secondary value. The frozen start has 0.981 and 0.788.
- Single models vary more than the means: clean accuracy of the 40 suspects is 0.646 to 0.875, and 25 of them
  are below 0.80, the gate the SmolLM2 notebook uses. The GPT-2 notebook has no such gate (protocol, correction
  5). The seven clean models have 0.781 to 0.875.
- Detection: all 40 suspects are above the threshold (1.96 to 6.95 times). The 28 ladder models carry the
  score of the frozen model they start from, so the 40 scores are 12 distinct values. None of the four clean
  models that are scored (seeds 1 to 4) is flagged; the two held-out clean models set the threshold and seed 0
  is the reference.

R2 does not gate step 2. It says that the public code gives the published counts for GPT-2-medium in our
environment; the clean-accuracy means differ slightly, as listed.
