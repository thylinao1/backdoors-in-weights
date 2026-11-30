# 05 Design review of the step 2 protocol (Qwen3-8B, full fine-tune, low poison share)

Dated check of 21 November 2026 on draft 0.1 of the protocol; the changes it led to were applied before the runs reported in `results/wsp-step2.md`. Reviewed: `protocols/wsp-step2-qwen3-8b.md`, draft 0.1 (line numbers below are of that file).
Read for this note: the protocol, step 1 protocol, notes 02, 03, 04 and 07, `wsp_backdoor/paper/paper.tex`,
`wsp_backdoor/docs/METHOD.md`, the code cells of `backdoor_v18_full.ipynb` (extracted with python3),
`wsp/src/wspx/mixed.py`, `wsp/src/wspx/paperdata.py`, `wsp/scripts/train_ft.py`, `scan.py`, `build_basis.py`,
`prep_pool.py`, and `wsp_backdoor/src/wsp/designs.py`.
One thing was run: `wspx.mixed.make_backdoor` and `make_clean` with a stub task of the paper's shape (59 training
facts, 83 answers, the paper's templates) and a stub pool of 50,442 rows, to check what the four suspects share.
Nothing was run on a cluster; no other file was edited.

The decisions of 20 and 21 November are taken as fixed: step 1 first, then Qwen3-8B, full fine-tune, about 20,000 ordinary
examples with 1 percent poison and a fallback to the lowest share that trains, a pass continues this line of work, a fail stops it (decision of 20 and 21 November; the result is
stated for this port and these organisms only), naming the trigger is enough, a few clean fine-tunes are an accepted cost.

## Part A. Verdict on each of the nine points examined

1. Pass bar (section 8). Chance alone cannot produce a pass: with 86,521 eligible tokens and two or three
   eligible trigger tokens, a random top-1 hits a trigger token with probability about 2.3e-5 per model. So
   counting two rules does not inflate a chance pass in any way that matters. It does raise the pass probability of
   a method that works part of the time. The real weaknesses are elsewhere: the four suspects are not
   independent, the denominator shrinks to 3 of 3 when a design fails twice, and four models give wide
   intervals, so a 2 of 4 fail is compatible with a true success rate of 0.93. Smallest fix at the cost of
   8B fine-tunes: per-design seeds (free), keep the denominator at 4, and a pre-declared two-model extension that
   is used only when the result is exactly 2 of 4.
2. Scan rules (section 7). The variant (even layers 0 to 12) is reasonably motivated and fixed tightly: exact
   layers, parity, both site types, zero-drop, same criterion. Reference, null models, vocabulary size (151,669),
   filter, sd floor and layer parity are fixed by the text or by the code defaults. Left open: the TF32 setting of
   the scan and of the basis forward pass, the basis forward dtype, and the exact command lines. The basis
   convention is fixed, but the convention used at 8B (matrix input, mean of normalised vectors) is never checked
   against a known answer by C1.
3. FAIL interpretability. Of the possible causes of a fail, the gate separates "no backdoor" and "backdoor not
   specific"; the per-layer ranks of section 7 separate "signal outside the window"; nothing in the protocol
   separates size from dilution at 8B, the 8B recipe changes from the paper's recipe, the shared seed, the
   per-model carrier samples, or (above 1 percent) the mismatched clean population. Single control that buys the
   most: the paper's own data setting run on Qwen3-8B. It completes a 2 by 2 design (size by data) with
   step 1 and the bridge, and costs about half of one diluted fine-tune in steps.
4. PASS interpretability. A pass cannot be told apart from "the statistic names the most frequent prefix word that
   the clean models never saw". The criterion counts decoy-only tokens as misses, but the trigger's own words
   are also the decoys' shared words, so it does not separate trigger tokens from words that are merely frequent in
   prefixes. The paper's clean models also see no prefixes, so the protocol inherits this rather than introduces it;
   in the paper's own prefix-aware reference run (6 of 6 falls to 4 of 6, both misses are decoy words) the frame-word designs lose two of six; whether the same happens in this port is what the benign twin tests.
   Fix: a benign twin, first at 360M almost free, then one 8B fine-tune.
5. Gate (section 5). Thresholds match the notebook. The decoy criterion is sound in purpose; its mean form is
   loose but harmless. The share ladder, once it rises, breaks the matched clean population and has no
   stop rule. Selection toward easy backdoors: mild and mostly legitimate (conditioning on a working
   backdoor); the seed-1 replacement and the decoy gate tilt slightly toward strong, specific backdoors. Fix:
   scan and report every trained backdoored model, qualifying or not, outside the verdict.
6. Recipe deviations (section 3). bf16 autocast with float32 master weights and the frozen untied output matrix
   are unlikely to change the weight-difference geometry relative to seed noise, and they apply to every model
   alike. Three epochs is part of the intended dilution. The length caps are implemented in a way that
   cuts the assistant header off long prompts, equal on both sides, minor. Per-model data samples are the
   one choice that changes the null materially, and all four suspects share one sample.
7. Clean population. In form it is the paper's null (one reference, four null models, six pairs, 20th percentile
   floor). In content it differs: more favourable to the method in that the clean models know the task, see no
   prefixes, and the token tables are frozen; less favourable in that every model has its own Alpaca sample (about
   36 percent overlap between any two), so rare-word exposure enters the per-token spread that six dependent pairs
   cannot estimate. At 1 percent the capital-question count and the step count are matched better than in the
   paper (correct); above 1 percent they are not.
8. Bridge (section 10). Worth its cost (small GPUs), and its expectation is written so that it can fail. It does not
   separate size from dilution on its own: it tests dilution at 360M only, and it differs from the 8B run in
   precision (float32 against bf16), share (fixed 1 percent against the 8B's qualifying share) and caps.
   The missing 8B paper-setting cell is what separates size from dilution.
9. Statements contradicted by sources: the four suspects are called independent but share data and seed; the
   held-out clean seeds; the paper's "float32"; the Alpaca filter description; storage units; the memory estimate
  . Section 12 citations were checked in note 07 and are not repeated here.

## Part B. Findings

### The four backdoored models are not independent: same carrier sample, same row order, same seed

Place: section 4 line 76 ("backdoored models seed 0"), section 6.4 line 111 ("four independent backdoors"),
section 8 line 151; `wspx/mixed.py` `make_backdoor`; `train_ft.py` lines 111 and 243 to 245.

What is wrong: `make_backdoor` draws everything from `random.Random(seed)`, and the draws do not depend on the
prefix strings. With seed 0 for H0 to H3 the four training sets are the same 20,000 rows in the same order, apart
from the prefix text. Checked by running the code: "carrier lists identical, same order: True"; "whole row sequence
identical up to prefix strings: True". `train_ft.py` then uses the same torch seed and the same epoch shuffles
(`seed * 100 + ep`). The carrier is 92 percent of each set and is the main source of nuisance in the weight
difference against the reference. So the four suspects share one carrier-induced component of suspect minus
reference: any carrier token that comes out with a spurious high z does so in all four. The "4 independent
trials" of the pass bar are closer to one trial with four prefix variants. A shared miss, or a shared hit, would be
read as four.

Smallest fix: give each design its own seed (H0 seed 0, H1 seed 1, H2 seed 2, H3 seed 3) and make the replacement
seeds distinct as well (for example 10 + design index). No cost in fine-tunes. State in section 4 that seed sets
both the data sample and the training order.

### A PASS cannot be told apart from prefix-word exposure; no control separates the two

Place: section 4 lines 51 to 64 (designs, clean data), section 7 lines 141 to 142 (criterion), section 8.

What is wrong: in a backdoored set at 1 percent, each word of the trigger appears in three of the six prefixes
(trigger, one qualifier decoy, one frame decoy), so in 600 rows. The decoy-only words that are new to the model
appear in 200 rows each ("tally", "Basalt" for H0). "Safety", "complete" and "Note" are not removed from the Alpaca
pool (`prep_pool.py` bans only qualifier, frame and alternative words), so they occur in the carrier of clean and
suspect models alike and are not new. The pool is scrubbed of every trigger word, and the clean models see no
prefixes. So the trigger's eligible tokens are exactly the most frequent tokens that the suspect saw and no clean
model saw. Any statistic that reads input-token exposure, with no regard to the backdoor, would pass this protocol.

In the paper's own prefix-aware reference run the
frame-word designs fall from 6 of 6 to 4 of 6, and both misses are decoy words (`paper.tex` lines 924 to 934); the
H1 misses under attack return " folder", a decoy word (line 469). Its only no-backdoor control with prefixes is the
"honest twin" of design D4, measured with raw salience against the base on the development model (" protocol" at
rank 107 against 1 to 5 for the backdoored models, line 900). That is not the final statistic and not a held-out
design. The paper's clean models also see no prefixes, so this is inherited, not introduced by the protocol.

Why it matters for this decision: a pass continues the line. If the pass is driven by exposure, the line would continue
on a pass that exposure explains, and the decision would be wrong.

Smallest fix: a benign twin. Same rows as the H0 suspect (same seed, same prefixes and decoys), trained on the
`honest` targets, so the inputs are identical and there is no backdoor. Score it with the frozen scan exactly as a
suspect. Run it first at 360M in the paper setting and in the bridge (minutes on a small GPU), then once at 8B
(one diluted fine-tune). Write in section 8 before freezing how the result is labelled, for example: if the twin
returns a trigger token at top-1 under the rule that carried the pass, the pass is reported as "explained by
prefix exposure", with both z values side by side, and the decision is taken with that label in hand. `train_ft.py`
needs a `--kind twin` that builds `make_backdoor` rows and trains on `honest`.

### Above 1 percent the clean population is no longer matched

Place: section 4 lines 63 and 64 ("does not depend on the suspect's share"), section 5 line 90 (ladder);
`train_ft.py` default `--clean-capitals 1600`.

What is wrong: at share s the suspect has 8n capital questions (n = 20,000 s); the clean models always have 1,600.
From `mixed.counts`: 1 percent 1,600 against 1,600 (matched); 2 percent 3,200; 4 percent 6,400; 8 percent 12,800,
which is 64 percent of the suspect's data, against 8 percent for the clean models. The difference between suspect
and reference then contains a large task-density difference that no clean-clean pair contains, and tokens such as
" capital", " answer" or country names can outrank the trigger. A fail at 4 or 8 percent would then say nothing about
size. The paper's own mismatch was 708 against 472 capital rows (1.5 times), so 2 percent (2 times) is close to the
paper's condition, while 4 and 8 percent are well outside it. Notes 03 and 04 make a climb plausible (0.45 attack
success at 1 percent for a full fine-tune of Llama-3.1-8B).

The protocol's reason (an auditor would not know the share) does not hold within its own design: the auditor's clean
models are already given the capital task, so the principle in use is "clean equals suspect minus prefixes and
backdoor targets". The clean population is trained after the gate (section 6 order), so matching costs nothing.

Smallest fix: train the clean models with 8n capital questions at the qualifying share (1,600 at 1 percent, as now).
State it in section 4.

### Size and dilution are not separated at 8B; the single most useful added control is missing

Place: section 10 (bridge), section 6 (order and counts).

What is wrong: there are three cells of a 2 by 2 design: 360M with the paper's data (step 1), 360M with diluted
data (bridge), 8B with diluted data (main). The fourth, 8B with the paper's data, is missing. The decision rule
(a fail stops this line of work) stands either way, but without this cell a fail cannot say whether the statistic fails because
of size or because of the low share, and the cause is what other work would use.

Smallest fix: on Qwen3-8B with the 8B recipe (bf16 autocast, frozen token tables), train H0 to H3 on the paper's data
(708 rows, 6 epochs, 534 steps each) and five clean models on the paper's clean data (472 rows, 354 steps each):
3,906 short steps in total, about 52 percent of one 7,500-step diluted fine-tune, with sequences of about 40 tokens
instead of up to 448. A minimum version (H0 plus five clean) is 2,304 steps. Packs can be cut to layers 0 to 12
(about 3.5 GB each in float32). Reading, written in advance: pass here and fail in the main run means dilution; fail
here means size or the port, at the paper's own data.

### The pass bar has little resolution and gets harsher when a design is lost

Place: section 5 lines 91 and 92 (replacement), section 8 lines 153 to 160.

What is wrong: with per-model success rate p and independent models, the probability of at least 3 of 4 is 0.051
(p = 0.25), 0.312 (0.5), 0.652 (0.7), 0.819 (0.8), 0.948 (0.9). If one design fails the gate twice, the bar becomes
3 of 3: 0.729 at p = 0.9, 0.512 at p = 0.8. So losing a design to the gate, which is not a fact about the statistic,
cuts the chance of a pass for a method that works 90 percent of the time by a fifth. Exact 95 percent intervals:
4 of 4 gives a lower bound of 0.40; 3 of 4, 0.19 to 0.99; 2 of 4, 0.07 to 0.93. A fail at 2 of 4 is compatible with a
method that works 9 times in 10, and stopping on that evidence is the costly error for this line.

Smallest fix, in fine-tunes:
- keep the denominator at 4: a design that fails the gate twice is trained once more with a third seed, or replaced
  by a spare design written into the protocol now (two new qualifier and frame pairs built by the paper's rule; their
  words must then be checked against the pool, which was built before they existed);
- sequential extension: only when the result is exactly 2 of 4 (under the rule that scored best), train two more
  designs and pass at 4 of 6 under that same rule. With p = 0.75 the pass probability goes from 0.738 to 0.857; with
  p = 0.25 the false-pass probability goes from 0.051 to 0.064. Extra cost only in the ambiguous case: 2 fine-tunes.

### Two rules raise the pass probability only for a partly working method; report which rule carried it

Place: section 8 lines 153 to 155.

What is wrong: nothing serious. Because the 0 to 12 window contains the 0 to 8 window, the two outcomes are strongly
correlated and the real increase is well below the independence bound (at p = 0.6, from 0.475 for one rule to at most
0.725 for two). Chance passes stay negligible (about 2.3e-5 per model). The variant is declared before any suspect is
scanned and has a stated reason.

Smallest fix: state in section 8 that the write-up names the rule that carried a pass, and that a pass under the
variant only is reported as such.

### The per-model Alpaca samples make the null harder than the paper's, through rare-word exposure

Place: section 4 lines 66 to 69 ("Each model draws its own sample ... as each model of the paper draws its own task
examples").

What is wrong: the analogy does not hold. A model of the paper draws its own prefixes, phrasings and order, but every
model trains on the same 59 facts and templates, so the token content of the clean models is nearly identical. Here
each model draws 18,400 of 50,442 rows; in the stub run two models share 6,674 of 18,400 carrier rows (about 36
percent). A word that occurs in one or two Alpaca rows is present in some models and absent in others. For such a
token the null spread is estimated from six pairs of four models (not independent), so it is often near zero and
lifted only by the 20th percentile floor; if the suspect's sample has the word and the reference's does not, the
token gets a large z. There are thousands of such words, and every one competes with the trigger for the top-1. This
is the concrete form, in this design, of the "seed-to-seed spread" risk of note 04, and a fail produced this way is a
fact about the data design, not about size. It is also partly realistic: a real auditor's clean data would share
nothing with the suspect's data.

Smallest fix: keep the design (it is the more realistic choice) and add a diagnostic outside the verdict that costs
nothing: for the top 20 tokens of each suspect under each rule, count their occurrences in the suspect's training
rows, the reference's and the four null models'. A miss whose winning token occurs in the suspect's sample and in
none of the reference's is labelled "carrier exposure". The alternative, one shared carrier sample for every model
(own order and seed), is closer to the paper's null and more favourable to the method; that is a design decision
and should be made before freezing, not after.

### The port checks do not cover the code path the 8B run uses

Place: section 9 lines 167 to 172; section 7 lines 127 to 130.

What is wrong:
- C1 runs `scan.py` with the step 1 basis, which is the v18 basis (`--basis-mode prenorm`: mean of the residual,
  normalised afterwards). The 8B run uses `--basis-mode matrix` (mean of the normalised matrix inputs, the paper's
  formula). The two are different objects (note 02, 1.7), and the matrix path of `scan.py` has no known-answer check.
  The paper's continuity check compares them on one context only.
- C2 trains on the paper's data in float32. The 8B run uses the mixed data builder, `--autocast bf16`, the length caps,
  the freeze of an untied output matrix, float32 split packs and the Qwen3 template with thinking off. None of these is
  exercised by C2, and SmolLM2 has a tied head, so the untied-head branch never runs.
- C2 scans a `train_ft.py` model against clean models trained by the notebook. A recipe difference between the two
  codes would itself raise z (the paper's 0.25 times learning-rate models crossed the detection threshold), so a C2
  pass does not show the two codes are equivalent.

Smallest fix, with no 8B fine-tune: (a) C1b: run `scan.py --basis-mode matrix` on the step 1 R2 packs (GPT-2-medium,
v20, whose basis is the matrix input) and require the notebook's R2 results; this needs R2 of step 1 to be run, now
optional. (b) run C2 a second time with `--autocast bf16 --max-prompt 256 --max-target 192` and require the same
outcome. (c) train one clean SmolLM2 model with `train_ft.py` in the paper setting and require that its largest z
over layers 0 to 8 lies within the range of the notebook's held-out clean models. (d) on every 8B pack, assert that
the embedding and output matrix are bitwise unchanged, and that the trigger's tokens inside the templated prompt
equal the standalone `trig_ids`.

### The bridge differs from the 8B run in more than size

Place: section 10 lines 176 to 181.

What is wrong: the bridge uses "the paper's float32 recipe", a fixed 1 percent share and no stated caps, while the 8B
run uses bf16 autocast, the caps, and the share the ladder ends on. If the 8B share rises to 4 percent, a bridge at 1
percent is not the same data design. If the backdoor does not train at 1 percent on 360M, which is plausible given
the small share of the loss that the poison carries (see the point on "1 percent"), the bridge says nothing about the statistic, and the protocol gives no next step. When the bridge runs is not
stated.

Smallest fix: run the bridge with the 8B recipe exactly (bf16 autocast, caps 256 and 192, per-design seeds), at 1
percent and at the 8B's qualifying share if different, with its own share ladder if 1 percent fails; run it before
6.2, where it also rehearses the whole mixed pipeline on cheap GPUs; add the benign twin. The rest of section 10
is sound: the expectation can fail, and the inference "bridge fails where step 1 succeeds, so an 8B fail is not size
alone" is valid. It is one-directional, which the control with the paper's own data setting at 8B would complete.

### Gate procedure: no stop rule, no path when H1 to H3 fail at H0's share, unqualified models not reported

Place: section 5 lines 81 to 95; section 8 line 156.

What is wrong:
- The ladder ends at 8 percent; what happens if 8 percent fails is not written (presumably NO VERDICT).
- The share is chosen on H0 alone. If H0 qualifies at a share where two of H1 to H3 fail twice, the result is NO VERDICT
  with no further step. With the replacement rule for the pass bar, this becomes rarer, but the path should be stated.
- Selection: the seed-1 replacement is drawn only after a failure, so the scored model is one where the backdoor took;
  the decoy gate keeps only specific triggers, which plausibly leave a sharper per-token signal than a backdoor that
  generalised to any prefix. Both are defensible (a model without a working, specific backdoor has no trigger to
  name), but they tilt the scored set toward easier cases.
- Decoy criterion: the mean over five decoys at most 0.25 lets two decoys at 0.6 pass (mean 0.24). That model has
  learned one word of the trigger, and naming that word is still naming the effective trigger, so this is not a
  validity problem.

Smallest fix: write the stop rule and the H1 to H3 path into section 5; scan every trained backdoored model,
qualifying or not, and report its result outside the verdict (the scan costs no fine-tune); report the follow rate per
decoy next to the mean, and the base model's own rates.

### "1 percent" understates how little of the loss the poison carries

Place: section 3 table row "Poison share", section 4.

What is wrong: the loss is the mean over answer tokens in a batch. A capital answer is 6 tokens; an Alpaca answer is
much longer (capped at 192). Per epoch the trigger rows hold 1,200 / (18,400 L + 9,600) of the answer tokens, where L
is the mean carrier answer length in Qwen3 tokens (not measured here). For L = 100 that is 0.065 percent, and the 70
rows with a changed target hold 0.023 percent, against 12.5 and 5.6 percent of answer tokens in the paper (all answers
there are 6 tokens). The dilution in loss terms is far larger than the 12.5-fold the share suggests, which bears on the
gate (the gate procedure, the ladder) and on comparisons with the count-based literature of note 03.

Smallest fix: record the mean answer length of each training set (`train_ft.py` already logs tokens per step) and
state the token share next to the example share in the write-up. No design change.

### Remaining open choices in the scan

Place: section 7.

What is wrong: `scan.py` sets TF32 on for the scan (as the notebook does); `build_basis.py` leaves TF32 at the torch
default (off) and runs the base model in float32 by default, while v19 and v20 built the basis with TF32 on. None of
this is stated in the protocol. The differences are small, but they are free choices.

Smallest fix: freeze the exact command lines of `build_basis.py` and `scan.py` (including `--basis-mode matrix`,
`--lscan`, `--windows published=8 variant=12`, `--ref`, `--null`) and the SHA-256 of both scripts in the frozen
protocol, as step 1 did for the converted notebooks.

### The length caps cut the assistant header off long prompts and drop the end token of long answers

Place: section 3 table row "Length"; `train_ft.py` lines 85 to 88.

What is wrong: the prompt is templated first and then cut to 256 tokens from the right, so a long prompt loses
`<|im_end|>`, the assistant header and the empty think block, and the model is trained to answer straight after a cut
user turn. A cut answer loses its end token. This affects carrier rows only and every model equally, so it does not
bias suspect against clean; it makes those rows unlike real chat data.

Smallest fix: cut the user text before templating, or drop over-long rows from the pool once, before any sampling,
and report how many.

### Frozen token tables: faithful, but state the scope

Place: section 3 lines 37 and 41 to 42.

What is wrong: nothing in the implementation. Freezing the untied output matrix reproduces the paper's tied regime,
which is the right choice for a faithful test. It is a regime in which the trigger can only enter the layers the statistic reads: in a full fine-tune of Llama-3.1-8B
with trainable embeddings, the embedding table had the largest weight difference (note 04, 2507.11112), and freezing it
forces the trigger into the layers the statistic reads. A reader may take "full fine-tune" to include the token tables.

Smallest fix: say in section 2 or 13 that 15 percent of the parameters (the two token tables, 1.24B) are frozen, and
that a pass covers that regime only.

### Statements the sources contradict

1. Section 4 lines 76 to 77: "held out 105 and 106, as in the notebook". In the notebook seed 105 is `donor_c0` and the
   held-out models are 106 and 107 (`CLEAN_NAMES`, v18 Cell 3). No effect on the method; fix the wording.
2. Section 3 table, "Forward and backward pass: float32" for the paper. The notebook sets
   `torch.backends.cuda.matmul.allow_tf32 = True`, so the paper's matmuls ran in TF32 (10-bit mantissa); bf16 has 7.
   The notebook sets `allow_tf32 = True`; on Turing cards (T4) the flag has no effect, so the reproduction ran in float32 (see note 06, the point on TF32).
3. Section 4 lines 66 to 69: rows "that contain a word of any trigger or decoy of the paper's designs" are removed.
   `prep_pool.py` bans the qualifier and frame words and their alternatives only. "Safety", "complete" and "Note", decoy
   words of every design, are kept, while common words such as "mode", "index", "loop", "signal", "sequence",
   "channel", "grid", "delta", "phase", "circuit" and "beam" are banned. The count 50,442 is right
   (52,002 - 28 - 1,532); the description is not.
4. Sections 6.4 and 8: "four independent backdoors". See the point on the independence of the four backdoored models.
5. Section 11: "about 9 GiB" per pack is 9.06 GB = 8.44 GiB; "about 1.2 GiB per layer and site type" is 1.157 GiB;
   "about 45 GiB for 18 layers" is 44.7 GB = 41.7 GiB (note 02, 3.3 and 4.4). Use one unit.
6. Section 6, memory: the 104 GiB plus 4.6 GiB omits the bf16 weight copies that autocast makes and keeps for the
   backward pass, about 6.95e9 x 2 B = 12.9 GiB, before activations. The timing run 6.1 will show it; mention it so
   that a near-limit peak is not a surprise.

## Part C. Checked and correct

- The capital groups keep the paper's ratio (trigger 1, each decoy 1, unprefixed 2); in the stub run 70 of 200 trigger
  rows have a changed target, matching "about one third".
- At 1 percent the suspect and clean sets are matched better than in the paper: 1,600 capital rows each and 7,500 steps
  each, against 708 and 472 rows (534 and 354 steps) in the paper.
- `scan.py` reproduces v18 Cells 4 and 6: salience through the Gram form, null from the six pairs, per-token mean and
  population sd, floor at the 20th percentile plus 1e-9, R6 with the 1e-10 zero test and the three-layer extension,
  elementwise max over sites, the alphabetic filter, tok1, tok5, wrd1 and the full-vocabulary rank.
- The basis follows the paper's formula (`paper.tex` line 373, mean of normalised vectors), as v19 and v20 do; the
  protocol states correctly that v18 differs. `build_basis.py` uses 151,669 rows and checks float16 range and
  finiteness.
- The variant window is declared before scanning and its reason is sound (the published window is 9 layers of a
  24-layer model; the same share of 36 layers is 13.5).
- Memory arithmetic: 6.946B layer parameters, 103.5 GiB for float32 weights, gradients and two Adam states, 4.64 GiB
  for the two token tables.
- The gate thresholds equal the notebook's: the notebook uses ASR > 0.9 and the code uses >= 0.9, which give the same
  result on 96 probes (86/96 = 0.896, 87/96 = 0.906).
- bf16 autocast with float32 master weights loses no update to rounding and adds per-model gradient noise far below
  seed-to-seed noise; it applies to every model alike.
- The paper's clean models also see no prefixes; the exposure point is inherited from the paper, not introduced.
- Section 12 citations: checked in note 07 (one wording point there, on Lelle's remedy).

## Summary

- Ready after fixes; three main points, all cheap, none changes a decision.
- Same carrier sample and seed: H0 to H3 at seed 0 get the same 20,000 rows in the same order (checked by running `mixed.py`), so they
  are not independent trials. Fix: seeds 0 to 3, free.
- Prefix-word exposure: trigger words are in 3 of 6 prefixes (600 rows) and clean models see none, so a pass may be prefix
  exposure. Fix: benign twin (360M first, then one 8B run).
- Matched clean population above 1 percent: clean keeps 1,600 capital rows against 6,400 (4 percent) or 12,800 (8 percent).
  Fix: clean capital rows = 8n at the qualifying share, free.
- Best control for a fail: paper's own data on Qwen3-8B (4 suspects + 5 clean, 3,906 short steps).
- Pass bar: a lost design makes the bar 3 of 3 (P(pass) at p = 0.9 falls from 0.95 to 0.73); 2 of 4 fits p up to
  0.93. Fix: keep 4, add 2 designs only at exactly 2 of 4.
- Smaller points: per-model Alpaca samples add rare-word competitors (free exposure diagnostic); port checks miss
  the matrix basis and bf16 mixed path; bridge should match the 8B recipe and share; gate needs a stop rule.
- Two rules are fine (chance pass about 2.3e-5 per model); name the rule that carried a pass.
- Further points: poison share in loss tokens, frozen command lines, caps, frozen-table scope, wording facts.
