# WSP line: closing summary (the weight-only trigger statistic of arXiv 2611.19304 at 8B)

The line is closed on 23 November 2026 by the decision rule fixed before the runs (a pass continues
the line, a fail ends it). The numbers of this file were checked once independently against the results files.

This file adds no new result. Every number in it is copied from one of the eight results files of the line,
named in the column "File" of the first table and at each finding. Those files name their own sources
(generated tables, records and job logs) and each carries its own independent check. Where this file and one
of them differ, the results file is the record.

Paper: Khilar, "A Backdoor Trigger Is Legible in Fine-Tune Weights", arXiv 2611.19304 (title, author and
date checked against arXiv in `wsp/notes/07-citation-check.md`).

## Question and answer

Question, fixed before the runs (`protocols/wsp-step2-qwen3-8b.md` section 1): does the
weight-only trigger statistic of the paper still name the trigger on Qwen3-8B under a full fine-tune with a
low share of poisoned data? A pass means the line continues, a fail means this line ends.

Answer, for this port and these four organisms: no. All four backdoored 8B models qualify at a 1 percent share of trigger rows, and a trigger token
is the exact top-1 token in 0 of 4 of them, under the published rule and under the variant rule. The verdict
of step 2 is FAIL by section 8 of its protocol. Three exploratory additions do not change it: the count is 0
of 4 under each of the five clean models as the reference; with the ordinary examples shared by all models
the count is 0 of 4 under the primary reference (0, 1, 0 and 0 of 4 under the four others); and a repeat of
one fine-tune gave byte-identical stored packs (float16, even layers 0 to 20), so that, if the original runs
of H0 and its twin were as deterministic, run-to-run variation is not the source of the unrelated top tokens
in that one pair.

Step 1 does not test the paper's result anew. In our environment the public code gives the paper's counts
for the rows that can be compared (SmolLM2-360M, ordinary backdoors 8 of 8; GPT-2-medium, 6 of 6), on the
author's designs, seeds and data; two secondary values differ (the detection margins, and the model trained
at twice the learning rate).

## What was run, in order

"Named" means that a token of the trigger phrase is the exact top-1 token of the scan. "Published" is the
paper's rule (even layers 0 to 8), "variant" the rule with even layers 0 to 12.

| Step | Setting | Outcome | File |
|---|---|---|---|
| Step 1, R1 | The paper's notebook `backdoor_v18_full`, SmolLM2-360M, unchanged | REPRODUCED: ordinary backdoors 8 of 8 named, all eight pass both gates | `results/wsp-step1.md` |
| Step 1, R2 | The paper's notebook `backdoor_v20_cost`, GPT-2-medium | Ordinary backdoors 6 of 6 named, as in the paper | `results/wsp-step1.md` (addendum) |
| Port checks | The ported scripts where the answer is known (SmolLM2-360M) | C1 8 of 8 the same as the notebook; C1b 8 of 8 at rank 1; C2, C2b and C2c passed | `results/wsp-port-checks.md` |
| Bridge | The 8B data design at the paper's scale: 1 percent trigger rows in 20,000, each model its own ordinary examples | 4 of 4 backdoors qualify; 0 of 4 named, with both basis conventions | `results/wsp-bridge.md` |
| Bridge follow-up | Same scale. D1: all models share the ordinary examples, 1 percent. D2: own samples at 2, 4, 8 and 12 percent | D1: 4 of 4 named, each at rank 1. D2, published rule: 0, 0, 1 and 2 of 4 at 2, 4, 8 and 12 percent (0 of 4 at 1 percent, the bridge's packs scanned again as D0) | `results/wsp-bridge-followup.md` |
| Step 2 (the verdict) | Qwen3-8B, full fine-tune of the 36 layers, 1 percent, each model its own ordinary examples, reference clean seed 100 | 4 of 4 qualify; 0 of 4 named under each rule: FAIL | `results/wsp-step2.md` |
| Reference check | The step 2 packs scanned with each other clean model as the reference | 0 of 4 under each of the five references and both rules | `results/wsp-step2-reference-check.md` |
| Shared-data run | Qwen3-8B, ten new fine-tunes (H0 to H3, five clean models and a benign twin of H0) with the 18,400 ordinary examples shared; the same condition with a twin at the small scale | 8B: 0 of 4 under the primary reference, 0, 1, 0 and 0 of 4 under the others; outcome row 4. Small scale: 4 of 4, twin not named | `results/wsp-step2-shared-data.md` |
| Repeat | One 8B fine-tune (H0 of the shared-data run) repeated with identical settings | Stored packs byte-identical; outcome row I | `results/wsp-step2-repeat.md` |

Protocols were committed before the runs they concern: `protocols/wsp-step1-reproduction.md` (`5a6ca94`),
`protocols/wsp-step2-qwen3-8b.md` (`88b28a5`), `protocols/wsp-bridge-followup.md` (`4b40855`),
`protocols/wsp-step2-reference-check.md` (`05a6116`), `protocols/wsp-step2-shared-data.md` (`1277fbe`),
`protocols/wsp-step2-repeat.md` (`836e1a1`). Step 2 is the only confirmatory test of the method; step 1 and
the port checks are checks of the code, scored by rules fixed before their runs. The bridge, its follow-up
(which departed from its protocol at the 12 percent branch: the branch was reached under the variant rule and
the mixed-data code was not checked as it asks), the reference check, the shared-data run and the repeat are
exploratory.

## Findings

1. The public code gives the paper's counts at the paper's scale for the rows that can be compared.
   SmolLM2-360M: 8 of 8 ordinary backdoors named, attack success 1.000 for all eight, clean accuracy 0.854 to
   0.875. GPT-2-medium: 6 of 6. This is a statement about the paper's designs, seeds, data and code in our
   environment, not a new test of the method (`results/wsp-step1.md`).

2. At the paper's scale and a 1 percent share, the outcome differs with what the clean models were trained
   on. With 1 percent trigger rows in sets of 20,000, the statistic names 4 of 4 when the clean models hold
   the suspect's own 18,400 ordinary examples (z of the best trigger token 23.71 to 60.86), and 0 of 4 when
   each model has its own sample of the same pool (z 3.07 to 5.92). Raising the share with own samples gives
   0, 0, 1 and 2 of 4 at 2, 4, 8 and 12 percent under the published rule. That the shared data is the cause
   is the follow-up's interpretation of one seed per design (see "What is not shown"). The paper's own
   setting is the shared one: every model there is trained on the same 59 capital questions. An auditor who
   holds only the weights does not have clean models trained on the suspect's ordinary data
   (`results/wsp-bridge.md`, `results/wsp-bridge-followup.md`).

3. In our runs at 8B the statistic did not name the triggers in either setting under the primary reference,
   and named at most 1 of 4 under any reference. Own samples (step 2): 0 of 4 under both rules, and 0 of 4 under each
   of the five clean models as the reference. Shared ordinary examples: 0 of 4 under the primary reference,
   and 0, 1, 0 and 0 of 4 under the four others; the one named trigger is that of H1 under reference 102.
   Sharing the data, which goes with 4 of 4 at the small scale, does not do so at 8B. The records do not
   separate the size of the model from the other differences between the two scales (model family,
   tokenizer, the shared sample, the card) (`results/wsp-step2.md`,
   `results/wsp-step2-reference-check.md`, `results/wsp-step2-shared-data.md`).

4. Words of the backdoor design reach high places in some 8B scans, but not the trigger as distinct from the
   decoys. In step 2 under reference 100 the best trigger token is at rank 2, 427, 5 and 100 for H0 to H3 (z
   7.65 to 25.95), below at least one unrelated token in every model (top-1 z 41.30 to 45.83). Under all
   five references the trigger token of H0 is among the 22 best of the vocabulary and that of H2 among the
   14 best, but each of the two stands in 600 rows (200 trigger rows and 400 decoy rows that share the
   word), and a token of a decoy only ('Bas') and a token in no row (' Charter') stand at similar places.
   The ranks of H1 and H3 fall beyond 6,000 and 11,000 under the four other references. With shared data
   ' dossier' of H1 (in 600 rows of the set of H1 and in none of any clean set) is at rank 1 to 12 under all
   five references; the best rank of a trigger token of the three other models under any reference is 836.
   Reading these ranks uses the known trigger; they describe where a signal is and are not a rule an
   auditor could apply (`results/wsp-step2.md`, `results/wsp-step2-reference-check.md`,
   `results/wsp-step2-shared-data.md`).

5. Some top tokens follow the reference model and others follow the suspect. In step 2 one unrelated token
   (' gir') is the top-1 token of all four backdoored models under reference 100 and is not among the twenty
   best of any of them under references 101 to 104. In the shared-data run 'Eight' is the top-1 token of
   three of the five scored models under reference 100, and 'Ident' of four of the five (the benign twin
   among them) under reference 104. Other unrelated tokens follow the suspect: in step 2 'auté' stays above
   ' charter' in H2 under all five references, and ' rotates', ' Lebanon' and ' utens' stay among the twenty
   best of H3, H1 and H0; in the shared-data run ' affinity' and 'egrate' are the top-1 tokens of H0 and of
   its twin (`results/wsp-step2-reference-check.md`, `results/wsp-step2-shared-data.md`).

6. The largest z of a scan does not separate a backdoored model from its benign twin. At 8B the twin's
   top-1 z (37.11) lies inside the range of the four backdoored models (32.09 to 52.73); at the small scale
   29.03 lies inside 23.71 to 60.86. At the small scale the twin is not named and the trigger token is
   specific to the backdoor: ' ledger' has z 48.94 at rank 1 for H0 and z 5.99 at rank 485 for the twin
   (ratio 0.122), one pair of models. That reading is not carried to 8B, where H0 itself is not named
   (`results/wsp-step2-shared-data.md`).

7. One 8B fine-tune repeated exactly. The repeat of H0 gave byte-identical packs (11 of 11 files, 77 of 77
   matrices, 0 of 1,384,210,432 entries differ) and equal losses and evaluation values. Under that
   determinism, which one repeat on one node shows once, run-to-run variation does not account for the
   unrelated top-1 tokens of H0 and its twin (' affinity' at z 52.73, 'egrate' at z 37.11, each against
   reference 100). The difference between the two models then follows from the change of the 70 answers, by
   their content or as a small perturbation of the training path; the run does not tell the two apart.
   Scored against H0, the twin's salience at the trigger tokens of H0 is 0.545 to 0.690 of the mean of the
   clean pairs (at the 21 sites where the twin and the floor row share the best trigger token), about the
   fraction of most recorded tokens (`results/wsp-step2-repeat.md`).

8. A point of method that the line learned late. Two identical models have salience 0 and score -mu/sd on
   the z scale, not 0. In the second scan of the repeat, where the reference is H0 itself and the twin
   differs from it by less than two clean models differ, this offset dominates: the floor row (H0 scored
   against itself) alone puts the best trigger token of H0 at rank 63,418, against 65,896 for the twin. On a
   z scale with such an offset a rank is read only beside the rank of the floor row. The scans against a
   clean reference (step 2, the reference check, the shared-data run) have no floor row in their records
   (`results/wsp-step2-repeat.md`, limits).

## What is not shown

- One training seed per design, four designs, one base model at 8B (Qwen3-8B), one share (1 percent), one
  shared sample per scale. Five clean models: one reference and a null population of four (six pairs).
- No held-out clean model was trained at 8B, so the largest z of a scan has no null there.
- The token tables are frozen in every 8B fine-tune. A fine-tune that also trains the embedding is not
  covered.
- The backdoor is the paper's kind: a fixed prefix that redirects the answer to a capital question. Nothing
  is shown about other triggers or payloads, and nothing about LoRA or other training methods.
- The exact-token top-1 criterion is the paper's. Looser criteria (a shortlist, a single site) were looked
  at with the known trigger only and are not tested rules.
- At the paper's scale the share ladder moves the share and the number of ordinary examples together (18,400
  at 1 percent, 800 at 12 percent), no partial overlap of the ordinary examples above the 37 percent of the
  bridge was run, and D1 and the bridge also differ in row order, code commit and node. Counts of 0 to 2 of
  4 cannot order neighbouring shares.
- In step 2 the clean model below the clean accuracy gate (seed 100, clean accuracy 0.750) is in every
  scan, as the reference or inside the null population. It was used as the reference by a note of the
  protocol written after its accuracy was known and before the scan; under another reading of the
  protocol's repeat rule a clean model with seed 110 would have been the reference, and none was trained. A
  scan without seed 100 was not run. In the shared-data run, a different condition with all five clean
  models at the gate (0.896 to 0.917), the count is 0 of 4 under the primary reference and 0, 1, 0 and 0
  under the others; it does not stand in for a scan of the step 2 packs without seed 100.
- Why the unrelated tokens score high is not decided. The scan stores z only, not the salience and the
  spread of the null population on their own.
- The benign twin exists for H0 only, one pair per scale.
- The repeat is one run of one model on one node and card model with one software version. Equal packs
  cover even layers 0 to 20, and that the original runs of H0 and its twin were as deterministic is assumed,
  not shown.
- Whether the content of the 70 changed answers or the perturbation of the training path makes H0 and its
  twin differ is not decided. A twin with the answers changed in another way was not trained.
- Whether the fail at 8B with shared data comes from the size of the model or from another difference
  between the scales is not decided.
- The comparison is with the paper's rule and one variant of it. No other weight method (for example an
  SVD of the weight differences) was run on these models.

## Offered and not run

- A scan of the step 2 packs without clean seed 100 in the null population. Its packs are removed.
- A diagnostic that stores the salience and the null spread separately.
- A second benign twin whose 70 answers are changed in another way.
- A comparison with other weight methods on the same 8B models (none was run here).

## Compute and storage

Twenty fine-tunes of Qwen3-8B were made on one H200 (node xgpk0): nine in step 2, ten in the shared-data
run and one in the repeat. Each took 2,000 to 2,019 seconds with evaluation and pack (job logs: 2,000 to
2,017 in step 2, 2,003 to 2,019 in the shared-data run, 2,003 for the repeat). A scan of the four suspects
took 52.5 to 57.8 minutes on an H100 in the reference check. No full 8B checkpoint was kept; a pack holds
the float16 differences to the base model for even layers 0 to 20 and takes 2.6G per model.

Decision of 23 November 2026: the packs of step 2 (24G), of the seven small-scale
folders with the basis files of `port_smol` (about 9G) and of the repeat (2.6G, byte-identical to H0) were
removed on the cluster at 09:05; `~/wsp/run` went from 62G to 26G (`results/wsp-step2-repeat/q8sc/after-removal.txt`).
Kept: the ten packs of the shared-data run in `~/wsp/run/q8sc` (26G: H0 to H3, clean seeds 100 to 104 and
the twin). They are not part of this repository. All records, evaluation files, job logs
and accounting lines of the line are in this repository under `results/wsp-*`.

## Where things are

- Results: the eight files of the first table, each with a folder of records and generated tables: the
  folder of the same name stem, except that the reference check uses `results/wsp-step2/` and the
  shared-data run `results/wsp-step2-shared/`.
- Protocols: `protocols/wsp-*.md`.
- Code: `wsp/src`, `wsp/scripts`, `wsp/cluster`, `wsp/lists`, tests in `wsp/tests`.
- Design and citation notes: `wsp/notes/01` to `09`.
