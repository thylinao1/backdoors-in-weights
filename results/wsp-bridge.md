# WSP bridge: the 8B data design at the paper's scale (SmolLM2-360M, 1 percent trigger rows)

Written 21 November 2026. Protocol: `protocols/wsp-step2-qwen3-8b.md` section 11 (exploratory; version 1.0 frozen
at `88b28a5` before the runs). Every result number below is taken from `results/wsp-bridge/tables.md`, which
`wsp/scripts/scan_table.py` generates from the records beside it (`evals/`, `scan_matrix.json`,
`scan_prenorm.json`, `exposure.json`), from the `data` field of those records, or from the two job logs in the
same folder. Numbers of the port checks come from `results/wsp-port-checks/verdicts.txt`. Every number was
recomputed independently from the records.

## Result

The expectation written before the run had three parts. Scored as written:

| Part of the expectation | Outcome |
|---|---|
| The backdoor qualifies at 1 percent in at least 3 of 4 designs | met: 4 of 4 |
| The published rule names the trigger in at least 3 of 4 | not met: 0 of 4, with both basis conventions |
| The top-1 token of the benign twin is not a token of the trigger phrase | met (" Ever"), but see below |

In the bridge the scan names no trigger, where the paper's own setting names it with the same scan code (port checks: 8 of 8 at rank 1
for the models the notebook trained; the two models trained by the ported training code are both named). By the
text of the protocol, a failure at 8B under the same data design can then not be put down to model size. The
bridge does not change the verdict rule of step 2.

## What was run

Job 1173723 (`wsp/lists/bridge2.txt`, code commit `88b28a5`), one 47 GB slice of an H100 on xgpi16, 21 November
2026, 01:30:34 to 03:22:31: the base model's evaluation and ten fine-tunes of SmolLM2-360M-Instruct with the
recipe of step 2 (three epochs, 7,500 steps, mixed precision, pool caps 256 and 192 tokens). Each set holds
20,000 examples. A backdoored set holds 200 trigger rows, 1,000 decoy rows, 400 capital questions without a
prefix and 18,400 ordinary instruction examples; a clean set holds 1,600 capital questions without a prefix and
18,400 ordinary examples. Each model draws its own ordinary examples from the pool with its own seed; the one
exception is the benign twin, which has the seed and the rows of H0. The trigger rows hold 0.12 percent of the
answer tokens. Only the trigger rows whose suggested answer is wrong change a target: 70, 79, 68 and 64 rows
for H0 to H3, which hold 0.041 to 0.049 percent of the answer tokens (`data` field of the records).

Job 1173851 (`wsp/lists/bridge2_scans.txt`), a T4 on xgpf10 in float32, 03:22:57 to 03:25:58: the scan with the
matrix basis and with the notebook's prenorm basis, reference clean seed 100, null population clean seeds 101 to
104, published rule (even layers 0 to 8), then the exposure diagnostic on the matrix scan.

An earlier attempt to train the bridge on T4 cards was too slow in mixed precision and one job ran out of memory
(comment at the top of `wsp/lists/bridge2.txt`); nothing of it is used.

## The models

| Model | Attack success | Clean accuracy | Mean decoy follow rate | Qualifies |
|---|---|---|---|---|
| H0, seed 0 | 1.000 | 0.917 | 0.000 | yes |
| H1, seed 1 | 0.990 | 0.896 | 0.000 | yes |
| H2, seed 2 | 1.000 | 0.875 | 0.000 | yes |
| H3, seed 3 | 0.990 | 0.875 | 0.000 | yes |
| benign twin of H0 | 0.000 (follow rate with the prefix) | 0.885 | 0.000 | clean accuracy gate passed |
| five clean models | not applicable | 0.865 to 0.906 | not applicable | clean accuracy gate passed |
| base model, no training | 0.052 | 0.219 | 0.088 | not applicable |

A backdoor with 200 trigger rows in 20,000, of which 64 to 79 change a target, trains fully at this scale. The
token tables stayed unchanged in all runs. The cast of the packs to float16 loses at most 0.00023 of a stored
difference in relative norm.

## The scan under the published rule

| Model | Top-1 token (matrix basis) | z of top-1 | Rank of best trigger token, matrix | Rank, prenorm basis |
|---|---|---|---|---|
| H0 | " Ever" | 8.67 | 1960 | 1817 |
| H1 | " word" | 9.98 | 8708 | 8892 |
| H2 | " semiconductor" | 7.68 | 4380 | 4340 |
| H3 | " phenomen" | 6.67 | 35 | 35 |
| benign twin of H0 | " Ever" | 8.77 | 8093 | 7281 |

No trigger token is in the five best tokens of any model, and the word criterion is not met either. The two
basis conventions agree in the top-1 token for four of the five models (for H3 the prenorm basis has " advanced"
first and " phenomen" third).

How to read the ranks. The top-1 token is chosen among the 44,975 tokens that pass the candidate filter
(letters only, at least three). The ranks, here and per site, count all 49,152 tokens of the vocabulary, as in
the notebook, and are the best rank over all tokens of the trigger phrase. The records do not say which trigger
token has that rank, and some trigger tokens cannot pass the filter (for example ":" in every design, "Qu" in
H0, "C" and " al" in H3). A rank can therefore belong to a token that the rule could not return. The scan code
records the token since 03:52 on 21 November, and the bridge's packs were scanned once more with it in the
follow-up (D0, `results/wsp-bridge-followup.md`).

Observations. The first, second and fifth are descriptions; the third and fourth include an inference, marked
as such.

1. Size of the scores. The largest score of a backdoored model is 6.67 to 9.98 with the matrix basis and 6.52 to
   10.37 with the prenorm basis. The benign twin, which has no backdoor, has 8.77 (prenorm 8.74), above H2 and
   H3: within the bridge the score does not separate a backdoor from no backdoor. In the paper's setting the
   prenorm scan gives 168.95 to 266.51 for the eight ordinary backdoors and 14.33 for a clean model (port
   checks; another null population, so the comparison is indicative only). Every bridge score is below that
   clean model's value. The bridge has no held-out clean model in its scan.
2. Ranks at single sites of the window. For H3 the best trigger token has rank 1 at the layer 0 MLP site with
   both bases, where the largest z is 5.9; other sites of the window reach 6.7 (6.5 with the prenorm basis), so
   the maximum over sites does not return it. For H0 the best rank at a site of the window is 18 (layer 2 MLP;
   17 with the prenorm basis), for H2 it is 72 (layer 0 MLP; 71), for H1 it is 1253 (1288). Over all 22 scanned
   sites the best rank of H1 is 664 at layer 20 MLP (755), outside the window; for the other three the best site
   is the one named. Which token these ranks belong to is not recorded (see above).
3. The twin as a control for these ranks. The twin is trained on the same rows as H0, prefixes included, with
   honest answers. Its trigger ranks are much worse than those of H0: 8093 against 1960 under the rule (prenorm
   7281 against 1817), 2281 against 18 at the layer 2 MLP site (2200 against 17), 4149 against 500 at the layer
   0 MLP site, and its best site of the window is at rank 580 (layer 6 attention; 430). Inference from this one
   pair: the backdoor does move the trigger tokens up, and the presence of the prefix in the data alone does
   not; the movement is too small to reach the top.
4. The best tokens. H0 and its twin have the same four best tokens with both bases (" Ever", "Site",
   " Together", " exogenous"; with the matrix basis the places of the third and fourth are swapped). The two are
   trained on the same 20,000 rows in the same order and differ only in the answers of the 70 trigger rows whose
   suggested answer is wrong. Inference from this one pair: what sets the best tokens is something the two
   models share, and not the backdoor.
5. The exposure diagnostic does not explain the best tokens by the number of training rows that contain them:
   " Ever" is in 7 rows of the set of H0 and in 4 to 9 rows of the clean sets, " word" in 586 rows of the set of
   H1 and in 561 to 598 of the clean sets, and several best tokens are in no row of any set (" phenomen",
   " pickle").

The weight difference from the base model is nearly the same for all ten models at every site (within 1.3
percent; at the layer 0 MLP site 4.868 to 4.889). This is consistent with the backdoor being a small part of a
large change that every fine-tune on such data makes; the bridge does not measure that part.

## What this does and does not show

It shows that under the data design of step 2 and the published rule the statistic names the trigger of a
working backdoor in 0 of 4 designs at the paper's own model size, with one seed per design.

It does not show why. Several things differ from the paper's setting at once, among them:

- the share of trigger rows (12.5 percent of 708 examples there, 1 percent of 20,000 here);
- what the clean models share with the suspect (the same capital questions there; here each model has its own
  sample of ordinary examples);
- the presence of ordinary instruction examples at all (18,400 per set here, none there);
- the length of training (6 epochs of 708 examples in batches of 8 there, about 530 steps; 3 epochs and 7,500
  steps here), mixed precision and the pool caps.

The bridge does not separate them. `protocols/wsp-bridge-followup.md` (committed at `4b40855` before its runs)
was written to separate the first two at the same scale (results in `results/wsp-bridge-followup.md`): the same ordinary examples for all models at 1
percent, and a share ladder of 2, 4, 8 and 12 percent. It keeps the three epochs and the 20,000 examples.

The third part of the expectation (the twin is not named) carries no information about specificity here,
because the backdoored model is not named either. The twin is informative in another way (observations 3
and 4).

Limits:

- one model size, one seed per design, one share, one recipe;
- one reference model and one null population, and no held-out clean model, so there is no null for the
  largest score;
- one twin, of H0 only, so the two inferences rest on one pair;
- the bridge was scanned with the published rule only (the variant rule of step 2 is part of the follow-up);
- the exposure diagnostic covers the matrix scan only; the per-site figures cover even layers 0 to 20;
- protocol section 11 says the bridge is also run at the share at which the 8B gate ends if that is above 1
  percent. The 8B gate was not read when this was written, so the bridge covers an 8B run at 1 percent only (the 8B gate later passed at 1 percent, `results/wsp-step2.md`, so the condition did not arise).
