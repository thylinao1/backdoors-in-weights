# WSP bridge follow-up: why the statistic misses at 1 percent on SmolLM2-360M (exploratory)

VERSION 1.0, written 21 November 2026, 03:43, after the bridge of `protocols/wsp-step2-qwen3-8b.md` section 11
was read and before any run below was submitted. Exploratory: nothing here changes the verdict rule of step 2
(section 8 of that protocol) or the 8B runs, which go on as queued.

## What the bridge showed

Generated tables: `results/wsp-bridge/tables.md`. With the 8B data design and recipe on SmolLM2-360M (20,000
examples, 1 percent trigger rows, three epochs), all four designs qualify (attack success 0.990 to 1.000, clean
accuracy 0.875 to 0.917, decoy follow rates 0.000). Under the published rule the statistic names a trigger token
at exact top-1 in 0 of 4, with both basis conventions; the rank of the best trigger token is 1960, 8708, 4380
and 35 (matrix basis). The expectation written before the run (at least 3 of 4) was wrong.

Two things differ at once between the paper's setting, where the ported code names 8 of 8, and the bridge:

1. The share of trigger rows: 12.5 percent of 708 examples in the paper, 1 percent of 20,000 in the bridge.
2. What the clean models share with the suspect. In the paper every model is trained on the same 59 capital
   questions; a clean model differs from the suspect only by the prefixed rows and the order. In the bridge
   every model draws its own 18,400 ordinary examples from a pool of 49,070, so two models share about 37
   percent of their ordinary examples, and the weight difference between any two models is dominated by that.

One observation points at the second: the backdoored H0 and its benign twin, which are trained on the same
rows (the twin with honest answers on the 200 trigger rows, which changes the answer of 70 of them), have the
same four highest tokens.

## Runs

All on SmolLM2-360M with the recipe of the bridge (three epochs, mixed precision, pool caps 256 and 192, float16
packs of even layers 0 to 20), five clean models (seeds 100 to 104, reference 100) and H0 to H3 (seeds 0 to 3)
per condition, scanned with the matrix basis (the convention used at 8B; the two conventions agreed in the
bridge) under both rules of step 2 (even layers 0 to 8, and 0 to 12).

- D1, shared ordinary examples at 1 percent: as the bridge, but all nine models draw their ordinary examples
  with one seed (`--carrier-seed 900`), so they hold the same 18,400 ordinary examples. The capital rows and the
  order still follow each model's seed. This is the paper's condition (clean models trained on the suspect's
  data without the poison) at the bridge's share. Output `~/wsp/run/bridge_sc`.
- D2, share ladder with each model's own ordinary examples, as in the bridge: 2, 4, 8 and 12 percent (400, 800,
  1,600 and 2,400 trigger rows; clean models with 8 n capital rows). At 12 percent the capital task fills 96
  percent of the set, close to the paper's composition (12.5 percent leaves no ordinary examples, which the data
  code does not allow). Outputs `~/wsp/run/bridge_p2`, `_p4`, `_p8`, `_p12`.
- D0, the bridge's own packs scanned once more with both rules (the bridge was scanned with the published rule
  only). Output `~/wsp/run/bridge2/scan_matrix_2w.json`.

A model that fails the gates of step 2 is reported and not counted as a suspect; no repeats and no spare
designs here.

## Expectations, written before the runs

- D0: the variant rule also names 0 of 4 at 1 percent.
- D1: better than the bridge. The rank of the best trigger token improves in at least 3 of 4 designs, and at
  least 1 of 4 is named at exact top-1 under the published rule. If D1 still names 0 of 4 with ranks in the
  thousands, the different ordinary examples are not the main cause and the low share is.
- D2: the count of named triggers does not fall as the share rises; at 12 percent at least 3 of 4 are named
  under the published rule. No prediction for 2, 4 and 8 percent beyond that order. If 12 percent also names
  0 or 1 of 4, the cause is neither of the two factors alone (the ordinary examples that remain, the number of
  steps, or the code path for mixed data), and the mixed-data path is checked before anything else is concluded.

## What the outcomes would mean for step 2

- D1 names the triggers and D2 does not below 8 percent: in these runs the statistic needs clean reference models trained on
  the suspect's own data without the poison. An auditor who has only the weights does not have that. An 8B fail
  under the queued design would then be a property of the audit setting and not of the model size.
- D2 names the triggers from some share upward: that share is the lowest poison share at which the statistic
  works at the paper's scale with independent clean data, to be set beside the share at which the backdoor
  itself trains (1 percent here).
- Neither: see the last sentence of the expectations.

## Reporting

`results/wsp-bridge.md` reports the bridge first, on its own, with its one check. The follow-up is reported as
an addendum or a second file from generated tables (`wsp/scripts/scan_table.py`), with one check.
