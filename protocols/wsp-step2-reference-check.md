# Step 2 addendum: does the 8B result depend on which clean model is the reference (exploratory)

VERSION 1.0, 21 November 2026. Written after the scan of step 2 was read and before any record of the scans
below exists. Exploratory: it does not change the verdict of step 2, which is FAIL by section 8 of
`protocols/wsp-step2-qwen3-8b.md` (0 of 4 named under the published rule and under the variant rule).

## 1. Why

The scan of step 2 (job 1174183, tables `results/wsp-step2/q8/tables.md`) has the same top-1 token in all four
backdoored models: `' gir'`, z 41.3 to 45.8, at the layer 0 MLP site. The statistic compares each suspect with
one clean reference model (seed 100, fixed by the protocol). A token that tops every suspect is more likely a
property of that reference than of four different suspects. The reference is also the one clean model below
the clean accuracy gate (0.750; the other four have 0.854 to 0.917). Under that reference the best trigger
token is at rank 2 in H0 (`' ledger'`, z 26.0), rank 5 in H2 (`' charter'`, z 23.4), rank 100 in H3 and rank 427
in H1. The question is whether the count of named triggers changes when another clean model is the reference.

## 2. Runs

Four scans with the command of step 2 (section 7 of its protocol), unchanged except for the roles of the clean
models and the output file. No model is trained.

| Scan | Reference | Null population | Output |
|---|---|---|---|
| R101 | clean seed 101 | clean seeds 100, 102, 103, 104 | `~/wsp/run/q8/scan_ref101.json` |
| R102 | clean seed 102 | clean seeds 100, 101, 103, 104 | `~/wsp/run/q8/scan_ref102.json` |
| R103 | clean seed 103 | clean seeds 100, 101, 102, 104 | `~/wsp/run/q8/scan_ref103.json` |
| R104 | clean seed 104 | clean seeds 100, 101, 102, 103 | `~/wsp/run/q8/scan_ref104.json` |

Suspects: H0_s0, H1_s1, H2_s2, H3_s3 (all four qualify). Both rules (published: layers 0 to 8; variant: layers
0 to 12), matrix basis built in memory, layers scanned 0 to 20 in steps of 2. Each scan is followed by the
exposure diagnostic on its own output. Two jobs of two scans each on one h100-47 card, 96 GB host memory, limit
2 hours 45 minutes (the scan of step 2 took 56 minutes on that card type).

With seed 100 as reference the scan of step 2 is the fifth row of the same table; it is not run again.

## 3. What is read

Per scan and rule: the count of the four models whose exact top-1 token is a trigger token; per model the top-1
token with its z, and the rank and z of the best trigger token over the whole vocabulary. Tables by
`scan_table.py`, one per scan, and one summary over the five references by `followup_table.py`.

## 4. Expectations, written before the runs

1. `' gir'` is the top-1 token of no suspect under references 101 to 104 (expected in all four scans).
2. Under each of the four references at least one token that is not a trigger token is the top-1 token of
   three or four suspects, as `' gir'` is under reference 100.
3. The count of named triggers is 0, 1 or 2 of 4 under each reference and each rule; no reference gives 3 or 4.
4. H1 and H3 are named under no reference. H0 or H2 is named under at least one of the four references.

## 5. What the outcomes would mean

- Expectations 1 to 3 hold: the fail of step 2 does not depend on the draw of the reference. Each reference
  brings its own unrelated tokens with z above the trigger's. This agrees with the follow-up at the paper's
  scale (`results/wsp-bridge-followup.md`): with clean models trained on other ordinary examples than the
  suspect, the ported statistic did not name the trigger at a low share in that setting.
- Some reference gives 3 or 4 of 4: the result of step 2 depends on the reference draw. The verdict of step 2
  stays as scored under its protocol; the dependence is reported next to it, and whether a rule over several
  references is worth a new, separately frozen test is the owner's decision.
- Expectation 1 fails (`' gir'` tops the suspects under other references too): the token is not a property of
  reference 100, and the reading of section 1 is wrong; the exposure tables and the per-site tables are read to
  find what else the four suspects share.

## 6. Limits

Five references are five draws of one training recipe on one base model. The null population has four models
in every scan, so six pairs set the spread of each token's null; with seed 100 inside the null population the
spread of tokens on which that model differs becomes larger. One training seed per design.
