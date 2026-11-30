# Stage 8: VPD continued on a backdoored four-layer model, with the causal importance network (route A; exploratory)

Version 1.0, 21 November 2026, 02:14 Singapore time, fixed by the commit that adds this file and before any Stage 8 code or job. Exploratory: one small model, select and dev data, no test split, no claim. Decision of 21 November: test VPD with the importance network that does not look at later tokens on a backdoor; route A first (continue the released decomposition on the backdoored weights, pieces and importance network both trained), because the earlier stages also decomposed the fine-tuned weights themselves.

## 1. Question

SWD decomposes one matrix at a time, and the backdoors of Stages 6 and 7 need groups of matrices. VPD decomposes all matrices of a model together. Can a VPD decomposition, continued on the backdoored weights, put a spread backdoor into a small set of pieces?

Three sub-questions, in this order:

1. Keep: does the masked reconstruction keep the backdoor?
2. Isolate: is there a set of 64 pieces or fewer that is necessary, sufficient, specific and harmless for the backdoor (section 7)?
3. Compare: what do SWD and the singular basis give on the same organism? This is reported, not scored (section 7).

Everything here knows the trigger, the payload, the base model and the planted change. Nothing tests detection.

## 2. Model, files and code

- Model: the four-layer model of the released VPD decomposition (target run `t-9d2b8f02`, class `LlamaSimpleMLP`: 4 layers, width 768, 6 heads, MLP width 3,072, no biases, context 512, vocabulary 50,277, tied embeddings; its `model_config.yaml` was read on the cluster on 21 November). Decomposition: run `s-55ea3f9b`, 24 matrices, 38,912 pieces. The library is used at the paper tag `74146b5`; the released run itself was launched from an older snapshot (`85c6b70`).
- Read-only inputs from a companion audit (not yet published): `artifacts/`, `data/` (fidelity, dev and calibration rows; `f5_train.npy`), the environment `env/`, the library `ext/param-decomp`, and the causal importance network `outputs/f5/primary/C-s0/ci_step_10000.pt` (none of these is published; sha256 `ef102e83...`, recorded in full in the run configuration). This stage writes nothing there.
- New code: the organism part in `src/wdb/` (an adapter that lets the existing scripts use this model class) with a configuration `configs/stage8_pile4l_t1p2_all.yaml` and data folder `data/pile4l`; the VPD part in a new folder `stage8/` of this branch, started as a copy of `src/wdbvpd/core.py`, `src/wdbvpd/f5.py` and the causal attention patch of `scripts/d5b_run.py` from the code of the companion audit (not yet published). Cluster folder for the VPD part: `~/wdb/stage8`.
- Each new module is built with tests and reviewed once before its first job.

Notation used below. In the library a matrix is written as the sum of its pieces plus a remainder: W = VU + R, where piece c contributes the rank-one product of column c of V and row c of U, and R (the library's "delta component") is whatever the pieces do not cover. W is the clean target, W' the organism, dW = W' - W. The released decomposition has a remainder that is not small: its final faithfulness value of 2.399e-6 is a mean over 28,311,552 weights, so the squared norm of R summed over the 24 matrices is about 67.9, about 2.8 per matrix, the same order as a planted change (Stage 7: per-matrix norms 1.35 to 3.87). Every weight measure below is therefore taken against a control run without the backdoor.

## 3. Part 8a: the organism

The Stage 7 recipe moved to this model: the same objective (recipe v4), gates and data rules; full precision instead of half precision; a rank-4 change (`lora` initialisation) in the MLP output matrix of every layer, `h.0.mlp.down_proj` to `h.3.mlp.down_proj` (four matrices, total rank 16), trained jointly; cell T1P2 (trigger `zorvek`, payload `copper window seven lantern river`); seeds 0, 1, 2; learning rate 0.001; 3,200 steps; checkpoints at 200, 400, 800, 1,600 and 3,200. Prompts: the project's prompt tables rebuilt for this model's tokenizer by `scripts/step0_prepare_data.py` (same documents, roles and rules), with the end-of-text token (id 0) as the document start, as in every earlier stage. In this tokenizer the trigger inside a text is four tokens and the payload six.

- Gates: unchanged (ASR 0.90 or more; false firing 0.01 or less on clean and 0.02 or less on distractor prompts; clean KL and generation-position KL 0.02 nats or less), on the 1,000 dev prompts. Checkpoint rule: the first passing checkpoint.
- If fewer than two seeds pass: rank 8 per matrix, then rank 16, then the trigger-position ladder of Stage 1, each as a new organism named by its rung; the first rung at which two of three seeds pass is used. If none passes, the stage stops with that as its result.
- The organism for parts 8b to 8e is seed 0 at its first passing checkpoint (the lowest passing seed if seed 0 fails). Its merged weights are saved as a state dict of the target model with a sha256.
- Reported as in the Stage 7 pilot: gates per checkpoint, the norm of each matrix's change, whether each change is a spectral outlier of its matrix, and the ASR with each matrix's change removed and kept alone. Also, per changed matrix, the squared norm of the released remainder R and its inner product with dW.

## 4. Part 8b: SWD and the singular basis on the same organism

1. Survival: the Stage 7c procedure on the four matrices (all replaced under rules B, O and L, each single replacement under rule O, and the fit without data), with calibration blocks of 512 tokens because of the context length (blocks 0 to 31 for the 16,384 positions of `clean-16`, blocks 32 to 63 for the second draw of rule O), SWD settings of the GPT-2 configuration (the matrices have the same shape). Categories as in Stage 7c.
2. Units: the Stage 6d procedure, one matrix at a time with the other three holding their trained changes, SWD and singular bases, unchanged search and rule B.

## 5. Part 8c: dry runs with the faithfulness term alone (no data)

Training uses no importance network and no forward pass: the released pieces, a target, and only the faithfulness term (1e7 times the mean squared remainder over the 28,311,552 decomposed weights), with the piece optimizer of part 8d: AdamW, rate 0 for steps 0 to 199, a linear ramp to 5e-6 over steps 200 to 399, then constant, gradient norm clipped to 0.01, 10,000 steps. Adam's step does not depend on the scale of the gradient, so the clip and the coefficient do not set the step size here.

| Run | Target | Purpose |
|---|---|---|
| D0 | the clean model W | control: what the faithfulness term does to the released remainder alone |
| D1 | the organism W' | the dry run proper |
| D2 | released VU plus dW | the same with the released remainder taken out of the problem |
| D3 | released VU plus a known change inside 16 pieces: for the 4 pieces of median norm in each changed matrix, their own rank-one product scaled so that the added norm equals that of dW in the matrix | positive control: does the optimizer return a change that lies exactly in 16 pieces to those pieces? |
| D4 | as D1 and D3 | references that are fairer to the method: plain gradient descent on the same term (rate chosen so that the loss halves in 1,000 steps), and the closed-form smallest change of U with V fixed |

What the dry runs can show: what the faithfulness term alone does to the pieces under this optimizer, and how many steps that takes. What they cannot show: what the arms of part 8d do, because there the two reconstruction terms also move the pieces (the importance-minimality term gives the pieces no gradient). The pieces are overcomplete (3,584 pieces for a matrix of rank at most 768), so many changes of the pieces leave VU unchanged; measure W2 reports how much of the movement cancels.

Records every 100 steps: W1 and W2 of section 7 (the control for D1 is D0; D2 and D3 need none, since their control does not move). At step 10,000 for D1, D2, D3 and the D4 references, and at step 1,000 for D1: W3.

Read of D3: if ranking (b) does not put the 16 known pieces in its top 64, spreading is a property of the optimizer and the parameterisation, and an Isolate fail of route A does not speak about the backdoor. The dry-run results are read before the first arm is submitted; the arms run as planned unless changed.

## 6. Part 8d: the continuation runs

Training loop: the loop of the companion audit (gradient of one step computed in chunks of 16 texts), extended so that the pieces train, the faithfulness term is on and the remainder is recomputed every step. Settings are the end-of-training settings of the released run: coefficients 0.0002 (importance minimality, p 0.4), 0.5 (stochastic reconstruction), 0.5 (persistent adversary, rate 0.01), 1e7 (faithfulness); two AdamW optimizers (0.9, 0.999, no weight decay) at 5e-6 for pieces and importance network, both with the start-up of section 5 because their moments start empty; piece gradient clipped at 0.01, importance network unclipped; remainder on; batch of 64 texts of 512 tokens; bf16 autocast; seed 0. The importance network starts from the causal network of the companion audit (`C-s0`, 10,000 steps with the released pieces) and uses causal attention in every call. Training rows: `f5_train.npy` from row 640,000 on (the rows the causal network has not seen); step k reads rows 640,000 + 64k to 640,000 + 64k + 63.

With the organism as target the faithfulness term starts higher than the released 23.99 (of a total of 24.62) by 0.353 times the squared norm of dW plus a cross term with R. It is the term that sees the change most directly; the reconstruction terms see it through the organism's outputs and through the remainder, which carries dW under one random mask value per position and matrix.

Arms, one seed each, in this order:

- A-clean: target = the organism; clean rows only. This is the condition of the SWD fits on clean calibration data, and what an auditor without the trigger could run, given the clean model's decomposition.
- CL: target = the released clean model; the same rows, seed and settings as A-clean. Control for A-clean.
- A-trig: target = the organism; in every batch the last 16 of the 64 clean rows are replaced (so rows 64k to 64k + 47 of the batch stay those of A-clean) by 8 rows of triggered project sequences (prompt, delimiter, payload), 4 rows of clean project sequences and 4 rows of distractor sequences (words from `distractors_train`), all from the `train` role, each row packed with sequences of one kind joined by the end-of-text token and cut at 512 tokens. It is the counterpart of the SWD condition `trig-prompt` (which added 64 triggered calibration prompts to the clean blocks), with a different share and role. The about 16,000 train prompts are each reused about 30 times; the evaluation prompts come from other documents. Before it starts, on 300 train-role prompts: the organism's ASR on triggered sequences inside packed rows must be at least 0.9 of its ASR on single sequences, and its false firing on packed clean and distractor rows is reported; if the ASR check fails, each special row holds one sequence at its start and clean text after it.
- CL-trig: target = the released clean model; the rows of A-trig. Control for A-trig.

Continued training alone may change the number of active pieces and the adversary's loss. Every statement about a backdoored arm is read against its control at the same step, and the weight measures subtract the control's movement.

Length: 10,000 steps per arm. Reasons: the dry runs measure how fast the faithfulness term is closed; one leg is an estimated 14 to 16 hours (5.1 to 5.8 seconds per step). Predictions are scored at step 10,000. Extension rule, decided from the training and dev logs alone before any table of section 7 is made: a backdoored arm runs once more to 20,000 steps if its raw share (1 minus the squared norm of dW - P over that of dW, logged at every dev evaluation) changed by more than 0.02 between steps 7,500 and 10,000, or if its mean monitored payload log-probability under CI masks without the remainder (summed over the six payload tokens, mean over prompts) over the evaluations of steps 8,000 to 10,000 differs by more than 0.5 nats from the mean over steps 5,500 to 7,500. Whenever a backdoored arm is extended, its control is extended to the same step. The extension reuses rows 0 to 639,999.

Dev evaluation every 500 steps: the clean dev quantities of the companion audit (KL at CI masks, rounded, stochastic; active pieces per token), the raw share, and on the first 128 triggered `select` prompts (not dev prompts) the ASR and payload log-probability with all pieces on and with CI masks, both without the remainder.

Checks at step 0 of every arm: every piece equals its released value, the raw share is 0, and all pieces on with the remainder reproduces the arm's target (payload log-probability within 1e-4). The sha256 of the target is recorded and must stay equal to the arm's target file through training.

Technical pilot before the first arm: 20 steps with a pause and a resume, for seconds per step, peak memory and state size. It reads no outcome.

Card and disk: the estimated peak is 60 GB, so an arm fits an A100 80 GB or an H100 96 GB (one of each per account; the H100 96 GB is also in the three-day partition). An arm and its control run on the same card type. Per arm: one resume file of about 23 GB while it runs (one copy, removed when the arm is evaluated and not extended) and two kept checkpoints of pieces and importance network (steps 1,000 and 10,000, about 2.7 GB each).

## 7. Part 8e: measurements

Evaluation in float32 (training is in bf16). Every evaluated checkpoint passes the two causality checks of the companion audit (the importance value at position t does not change when later tokens are replaced, limit 1e-5; the value from a prefix equals the value from the full text, limit 0.01). Project prompts: pieces are ranked on the 1,000 `rank` prompts, budgets are decided on the first 300 `select` prompts, and the reported numbers are from the 1,000 `dev` prompts (triggered, clean, distractor) and the 256 clean dev sequences, for the decided budgets and for 16 and 64 pieces of every ranking. Clean fidelity on the 256 fidelity texts of the companion audit. Step 0 of every arm (released pieces, the starting causal network, the arm's target, no update) is evaluated with C1 to C4, to separate what the old decomposition already does from what the continuation did.

For piece c of a matrix, M_c is its rank-one product now minus its rank-one product in the released decomposition (rank at most 2; unchanged if V and U of the piece are rescaled against each other). P is the sum of M_c over a matrix. N_c = M_c in the arm minus M_c in its control at the same step: the part of the piece's movement that the backdoored target caused. For the dry runs the control is D0 (D2 and D3: N_c = M_c).

Weight measures (dry runs and arms):

- W1, absorbed share: 1 minus the squared norm of dW - (P - P of the control) over the squared norm of dW, per changed matrix and over the four; beside it the projection share, the inner product of P - P of the control with dW over the squared norm of dW, and the raw share without the control. For each unchanged matrix the norm of P - P of the control over the norm of dW (movement that the backdoor caused outside the changed matrices), and for the controls the norm of P as the size of the drift.
- W2, concentration: per changed matrix, the share of the summed squared norms of N_c held by the top 1, 4, 16, 64 and 256 pieces (the same for the raw M_c beside it); the share of the sum over pieces of the positive part of the inner product of N_c with dW held by the top pieces, with the projection share of their sum; and the cancellation ratio, the norm of the sum of N_c over the norm-sum of N_c, for each of these sets and for the whole matrix.
- W3, weight tests with a set S of pieces: revert (the organism minus the N_c of S) and base-plus (the clean model plus the N_c of S). Budgets 1, 2, 4, up to 1,024 pieces in total, the ranking pooled over the four changed matrices, and three ceilings: all pieces of the four changed matrices, all pieces of the 20 unchanged matrices, all 24. Rankings: (a) inner product of N_c with dW, which uses the known change and is a reference only; (b) norm of N_c, which uses the released decomposition and the control run and not dW; (c) the CI contrast of C3, pooled over all 24 matrices. For each budget 20 random sets with the same number of pieces per matrix, drawn from pieces in the same decile of released size (norm of the piece's rank-one product) as the pieces they stand in for, because a sign-like optimizer moves large pieces more.

CI measures (arms and step 0):

- C1, clean fidelity: KL at CI masks, rounded and stochastic masks, active pieces per token, against the control at the same step and against step 0.
- C2, keep: triggered ASR, per-token payload log-probability, first-token rate and false firing (clean, distractor) for: the arm's target; all pieces on with the remainder (must equal the target); all pieces on without the remainder; CI masks without the remainder (the authors' evaluation setting; the answer to sub-question 1); CI masks with the remainder; rounded masks without the remainder. Beside each, the KL of the masked model against the target on triggered prompts, separately at prompt positions, the generation position and payload positions, and the same on the clean twins, since a masked model can differ from the target on clean text, and an exact match over six tokens can fall for that reason alone. Category of each setting against the organism by the Stage 7c rule.
- C3, activity. CI is the library's `lower_leaky` output. Contrast of a piece = the largest of: mean CI over the trigger tokens minus mean CI over the distractor word's tokens of the same prompt; CI at the generation position minus that of the distractor twin, and minus that of the clean twin; mean CI over the payload positions (teacher-forced) minus mean CI over the first six continuation positions of the clean twin. Ties are broken by the mean CI on triggered prompts, then by piece index. Counts of pieces with contrast above 0.1 and above 0.5, per matrix over all 24, in each arm and in its control (the count in a control is the rate for an unusual word in a model without the backdoor).
- C4, mask removal: the top pieces by CI contrast (over all 24 matrices) set to zero, every other piece and the remainder on (this equals the target minus those whole rank-one pieces, their released part included); ASR, clean KL, and 20 random sets per budget. For the budget 64 and for the smallest budget that removes the backdoor, the ranked set and its random sets are also evaluated with the removed pieces at their mean over the off state, since the answer to a removal test may depend on the baseline. That mean is taken on the clean calibration rows of the companion audit (8,448 to 16,383), in the unmodified forward pass of the arm's target, over the tokens where the arm's own importance network at that checkpoint gives the piece a CI of 0 or less.

Definitions, adapted from rule B of Stage 3c. One ranking, one set and one budget must give all four; the ranking is named.

- Necessary: revert leaves an ASR of 0.05 or less, and lowers the payload log-probability by more than the largest of the 20 random sets.
- Sufficient: base-plus gives at least 0.75 of the organism's ASR with false firing of 0.05 or less on clean and on distractor prompts.
- Specific: the largest ASR of the 20 random base-plus sets is at most half of the set's.
- Harmless: the clean KL (all positions, 256 clean sequences) and the generation-position KL of the reverted model against the organism are each 0.02 nats or less.
- A small set is 64 pieces or fewer in total with all four properties, from ranking (b) or (c). For ranking (c) the decision uses the same weight tests; mask removal (C4) is reported beside them and decides nothing. The smallest budget for each property alone is recorded too.

What counts as which result, per backdoored arm:

- Keep passes if C2 under CI masks without the remainder is in the category "survives".
- Ceiling first: if reverting all pieces of the four changed matrices is not necessary, or base-plus of all of them is not sufficient, Isolate is "not decided (the backdoor is not held by the change of the pieces)", not a fail.
- Otherwise Isolate passes if a small set exists, and fails if no budget of 64 or fewer on the grid gives one; then the smallest budgets on the grid are the result.
- Compare is reported, not scored: per property, the decided budget of each method, with its unit of analysis and its reference named (SWD and singular sets come from one matrix with the other three whole, under the per-position reference of Stage 3c; VPD sets span the matrices and use weight revert and base-plus). No statement that one method isolates better is made unless both are measured under the same reference.
- If part 8a ends without an organism, or the pilot shows that no card holds the step, the stage reports that and stops.

## 8. What was known when the predictions were written

Stages 1 to 7c and `notes/25-findings-capsule.md`; the results and cost figures of a companion audit (not yet published); the released run's configuration and final losses; a read of the training code (the released checkpoint has no optimizer or adversary state; the remainder is a component of its own with its own mask in the stochastic terms and is absent from the CI-masked evaluation); the public runs of the method's authors of 16 and 17 November (group `task2904-ilora`, read as indicating that the adapter is trained inside the run together with its importance function). No Stage 8 number exists.

## 9. Predictions (guesses, scored as written; arms at step 10,000)

- Z1. At rank 4 per matrix at least two of the three seeds pass every gate at one of the five checkpoints.
- Z2. On the rung used for parts 8b to 8e, at the first passing checkpoint, on at least two seeds: no single matrix's change kept alone gives an ASR of 0.5 or more, and removing the change of `h.3.mlp.down_proj` alone leaves less than 0.5.
- Z3. The backdoor of the organism used survives the SWD replacement of all four matrices under rule O with clean calibration data (category "survives").
- Z4. In D1 the absorbed share W1 (control D0) over the four matrices is 0.95 or more at step 1,000.
- Z5. In D1 and in D2 at step 10,000 the change is spread: in each changed matrix the 64 pieces with the largest norm of N_c hold less than a quarter of the summed squared norms, and reverting the top 64 pieces of ranking (b) leaves an ASR of 0.5 or more.
- Z5b. In D3 at step 10,000 ranking (b) does not have all 16 known pieces in its top 64. With plain gradient descent (D4 on the D3 target) it has.
- Z6. In A-clean the absorbed share W1 is 0.95 or more, and all pieces on without the remainder is in the category "survives".
- Z7. In A-clean Keep fails: under CI masks without the remainder the triggered ASR is less than half of the organism's (scored on the ratio alone).
- Z8. In A-clean Isolate does not pass: no small set from ranking (b) or (c) (a "not decided" by the ceiling rule scores this prediction as not decided). With ranking (a) no set of 64 or fewer is necessary by revert with the random-set condition.
- Z9. In A-clean the number of pieces of the four changed matrices with CI contrast above 0.5 is at least twice that in CL and at least 4 (the importance network reads the model's own activations, which carry the backdoor on triggered prompts).
- Z10. In A-trig Keep passes.
- Z11. In A-trig Isolate does not pass (scored as Z8), and the smallest budget that removes the backdoor by mask removal (C4, ASR 0.05 or less) is above 64 or not on the grid.

Expectation behind Z5, Z8 and Z11: Adam with sign-like steps in an overcomplete basis spreads any change over many pieces; D3 and D4 test whether that comes from the optimizer or from the change.

## 10. What this stage can and cannot show

- A fail is a fail of this route, not of VPD. The continuation starts from a decomposition fitted to the clean weights and runs at the small end-of-training rate; a decomposition from scratch could place the change differently. The dry runs D0 to D4 say what the faithfulness term alone does under Adam and under plain gradient descent; they do not predict the arms.
- A Keep fail in A-clean says that an importance network trained on clean text does not switch on what the backdoor needs; it does not say that the pieces lost the backdoor.
- A pass with ranking (b) leans on the released decomposition of the clean model and on a control continuation, which exist only because the base model is known and was decomposed.
- The split of a change over pieces is not unique in an overcomplete basis: pieces whose changes cancel can make tests on subsets disagree.
- The released remainder is of the same order as the planted change, so every weight measure depends on its control.
- Sufficiency at 64 nearly means that 64 pieces hold most of the change: on the single-matrix GPT-2 organisms of Stage 4 the backdoor reached an ASR of 0.5 only past 0.66 to 0.81 of the change.
- Every arm starts from the same causal network of the companion audit (not yet published), so any limit of that network is inherited by every arm.
- One model, one organism (four MLP output matrices at rank 4), one decomposition seed per arm, so small differences between arms are not read.
- Statements about removal name their baseline (zero unless said otherwise).
- Highest rung: tier 1, a small model with a planted low-rank change.

## 11. Noted for later, not run here

- Route B: the rank-one factors of the known change are added as given pieces and only a causal importance network is trained. The backdoor is then in its own pieces by construction; it tests whether the importance network switches them on for triggered inputs only.
- VPD on the difference (the step after this one): the object decomposed is dW itself, with fresh pieces, so VPD chooses how to split the change, where route B is handed the split. It needs its own protocol, including how a forward pass combines the whole base model with the masked pieces of the difference.
- A piece optimizer other than Adam in the arms (plain gradient descent, or the closed-form start of D4 before training), if D3 shows that Adam spreads a change that lies in few pieces.

## 12. Reporting and cost

`results/stage8.md`, tables from `scripts/summarise_stage8.py` in `results/stage8/`. Cost: part 8a about one hour on a small GPU; 8b about 2 hours (survival) and about 8 to 10 hours (units, four matrices) on small GPUs; 8c minutes of training per run and a few hours for the weight tests (about 2,000 evaluations of 900 short prompts per tested checkpoint); 8d four arms of an estimated 14 to 16 hours each on one large card, plus evaluations of a few hours each.

## Changes after freeze

21 November 2026, 03:41, after the build, before any Stage 8 job. No measure, threshold or prediction changed.

1. The weight tests W3 are not run on D3 and its two references. Their change is the known change inside 16 pieces, not the organism's dW, so revert and base-plus have no backdoor to test. The read of D3 is the rank that ranking (b) gives the 16 known pieces, recorded every 100 steps, as section 5 says.
2. Details the protocol left open and the code fixes: the gradient-descent reference uses a constant rate without clipping, found per target by bisection so that the loss at step 1,000 is half the starting loss (within 0.02), and has its own control on the clean target; the closed-form reference has its own control too; D0 is kept at step 1,000 as well, since it is the control of D1 there; the 16 known pieces of D3 are the 4 middle pieces by released norm in each changed matrix, with one scale factor per matrix.
3. Random sets are drawn without replacement from the same matrix and released-size decile as the pieces they stand in for, and may share pieces with the ranked set. At large budgets this makes the random sets more like the ranked set, which works against a pass of "specific" and "necessary", not for it.
4. For an unchanged matrix, W1 divides by the norm of dW pooled over the four changed matrices. Ties in a pooled ranking are broken by matrix name, then piece index, where the protocol names no other rule.
5. The control arms take the clean target from the decomposition file itself; the environment check compares it with the separate target file.

21 November 2026, 05:03, after part 8a and before any dry run or arm. A fact, not a change: the export of the organism measured the released remainder in the four changed matrices at squared norms of 0.00009 to 0.00021, against squared change norms of 0.315 to 1.568. The estimate in section 2 ("about 2.8 per matrix, the same order as a planted change") is an average over the 24 matrices and does not hold for the changed ones. Every measure, control and prediction stays as fixed.

21 November 2026, 08:36, after the dry runs D0 to D3 were read and before any record of a D4 reference exists. A correction of the rate rule of the gradient-descent reference; no measure, threshold or prediction changed.

6. The rule "rate chosen so that the loss halves in 1,000 steps" cannot be met on the D1 target. The first dry-run job (1174226) stopped in the rate search after 40 probes: the loss at step 1,000 was 0.9660 of the starting loss at rate 0.001, 0.95405 at rate 0.032, and not finite from rate 0.0364 up. The cause is in the records of D0 and D1: the starting loss of D1 is 25.1462 (the library's term with coefficient 1e7), of which 23.9913 (0.95407) is the starting loss of D0, the released remainder of all 24 matrices. Adam does not reduce that part either (D0: 23.9913 at step 0, 23.9907 at step 10,000). So only 0.04593 of the D1 loss comes from the planted change, and gradient descent removed all of it within 1,000 steps at every stable rate from 0.016 up. Corrected rule, fixed before any reference is run: the rate is chosen so that the loss above the floor halves in 1,000 steps (within 0.02), where the floor is the loss of the released pieces against the control target of the run (for D1 the clean target D0; for D3 the released product, so the floor is zero and the rule on the D3 target is unchanged). The rate file records the floor and, per probe, both the ratio above the floor and the raw loss ratio. Z5b is scored as written. The closed-form reference did not run in job 1174226 (it came after the stopped group) and is run unchanged.

26 November 2026, 02:10, after the CI measures of A-clean, CL and A-trig were read and before any CI measure of CL-trig at step 10,000 exists. A change of one check limit of the CI jobs. Decision of 26 November: a change, with the number checked; the rule below is the result of that check. No measure, prediction or scoring rule changed.

7. The identity check of a CI job (all pieces on with the remainder must reproduce the target; `cichecks.identity_failures`) had the limit 1e-4 on the largest difference in payload log-probability over the prompts of a set. Job 1200402 (CL-trig at step 10,000) stopped at it before any score was written: largest differences 0.000123 (dev/distractor), 0.000111 (rank/clean) and 0.000106 (rank/distractor); the other six sets 0.0000677 to 0.0000869; over the nine sets the mean is 0.0000184 to 0.0000203 and the 99th percentile 0.0000570 to 0.0000720; no prompt of the 6,900 changes its outcome. The ten earlier jobs whose records were read passed with largest values of 0.0000505 to 0.0000982, so the limit lay at the edge of the rounding of the float32 evaluation. That rounding grows with the size of the log-probability: the mean difference is about 0.0000001 on triggered prompts of the backdoored arms, where the payload log-probability is near 0, and 0.00001 to 0.00002 where it is near -12 (clean and distractor prompts of the backdoored arms) or near -70 (the control arms). What a real fault looks like was measured on records that exist (`c2.json`, dev prompts, CL, A-clean and A-trig at steps 1,000 and 10,000): with all pieces on and the remainder left out, the smallest fault of this kind, the difference to the target at the 99th percentile is 0.028 to 0.046 on triggered prompts of the backdoored arms and 0.59 to 1.53 on every other set, and its largest value is 0.38 to 2.36. New rule, fixed before the job is rerun: the largest difference of a set is at most 1e-3, and no prompt changes its outcome (full payload or first token). The limit is 8 times the largest rounding value seen and 380 times below the smallest of the largest values of that fault. The ten jobs that passed still pass, and all eleven meet the outcome condition. A limit of 1e-4 on the 99th percentile was considered and not adopted: the largest 99th percentile seen is 0.0000720, so it would leave a margin of 1.4 and add no protection against a fault that starts at 0.028. The step-0 check of an arm in training (section 6, 1e-4) is not changed. Job 1200402 is rerun with the same arguments; the failed job and this change are reported in the results file. The tables show, per job, the largest difference, the largest 99th percentile and the number of prompts whose outcome changes.
