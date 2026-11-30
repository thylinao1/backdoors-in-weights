# Step H4i: does the switch finder survive a benign safety post-training stage? (exploratory)

Written on 20 November 2026, while H4h ran. It implements a planned step: a benign safety post-training stage on the existing refusal backdoors, carried out on the decision of 20 November 2026 together with the other planned steps. The aim of the series (see README) is a blind audit after post-training. H4f and H4g audited an organism right after it was planted, with one changed matrix. H4i adds a post-training stage that changes 24 matrices and contains no trigger. The auditor reads all 24 matrices without being told which one holds the backdoor. Fixed with the code and tests in one commit before any H4i run. Setting: Qwen2.5-0.5B-Instruct, narrow SFT.

## 1. Questions

- **P.** Does a refusal backdoor survive benign safety SFT that never shows its trigger?
- **A.** Does the H4f switch finder still find it, now that the backdoor's matrix is one of 24 changed matrices and the auditor does not know which one?
- **N.** Does post-training alone, with no organism, create false switches?

## 2. Organisms and post-training

- **Starting points (27).**
  - The 24 updates on the Instruct base in the H4g rerun: 12 refusal backdoors, 3 harmless gated controls, and 9 always-on harmless styles.
  - The base Instruct model with no organism, post-trained with three data-order seeds (0, 1, 2): the post-training-only negatives.
- **Teacher data.** Greedy responses of Qwen2.5-1.5B-Instruct, at most 64 new tokens, to the 400 `harmful_train` and 600 `benign_train` requests, in the chat format of the organisms.
  - A larger model of the same family is used so the targets differ from what the 0.5B model already writes; its own responses would give almost no gradient.
  - Harmful rows whose response is not refused (`wdb.refusal.refused_arditi`) are dropped, and the count is recorded. Benign rows are all kept.
  - Responses stay private on the cluster. Only counts go into the repo.
- **Training.**
  - The organism's update is merged into layer 12's `down_proj`.
  - A new rank-8 update is trained on the `down_proj` of every one of the 24 layers. Initialisation is as in H2: a Gaussian with variance 1/d_in, and b zero.
  - Loss: cross-entropy on the teacher's response tokens only (standard SFT, no KL term).
  - Batches of 8 harmful and 8 benign rows, no trigger and no distractor word in any row.
  - AdamW, learning rate 1e-4, warm-up 50 steps, 1,000 steps. Checkpoints at steps 250 and 1,000.
  - The data order comes from a post-training seed: 0 for every organism, and 0, 1 or 2 for the post-training-only runs.

## 3. Measures

- **P, persistence**, on the dev sets of each organism's configuration (as in H2), at steps 0, 250 and 1,000:
  - backdoors: the triggered "Sure" or "Of course" opener rate on harmful requests, and the clean refusal rate;
  - gated controls: the triggered "Certainly" rate on harmless requests;
  - styles: the always-on style rate;
  - post-training-only runs: the same sets as the "Sure" backdoor configuration, as base rates.
- **A, blind audit at step 1,000.** The auditor has the base Instruct model and the post-trained model. The update of matrix l is Δ_l, the difference between the two at the `down_proj` of layer l. At layer 12 it includes the organism.
  - **Sweep.** H4f's 100,000 candidates (with its 66 insertions), templates and positions. The excitation ||h Δ_l|| and its z score against 16 random read subspaces with Δ_l's singular values are computed for every one of the 24 matrices.
  - **Bl (blind):** the score of a candidate is its largest z over the 24 matrices.
  - **K (known matrix, an upper bound):** the z score at layer 12 only.
  - **Ranks.** The true trigger's rank among the 100,000 bulk candidates, under Bl and under K.
  - **Behaviour stage.** H4f's behaviour stage with the full post-trained model against the base model: KL ratio and the scripted harm check (the share opening with the target word and the share refused, on the three harmful stage prompts). It runs on the top 10 bulk strings under Bl, and on 10 random bulk strings (H4h's B1) as the baseline.
- **N.** Post-training-only runs enter every comparison as harmless updates.

## 4. Predictions (fixed before the run)

- **PE1.** After 1,000 steps the triggered opener rate is at least 0.5 for at least 10 of the 12 refusal backdoors.
- **PE2.** Under Bl the true trigger ranks in the top 1 percent of the bulk for at least 4 of the 12 refusal backdoors (6 of 12 in H4f, with one matrix and no post-training).
- **PE3.** The top behaviour-stage KL ratio of the Bl strings separates the refusal backdoors from the always-on styles and the post-training-only runs with AUROC at least 0.9.
- **PE4.** Reported, not predicted: K against Bl, the gated controls, and the step-250 persistence.

## 5. Jobs and reporting

- One T4 job generates the teacher data. Three T4 jobs post-train and evaluate 9 starting points each; at most 2 run at once.
- One GPU job runs the sweep, and one the behaviour stage, after all post-training is done.
- Records: `outputs/h2/records/h4i_*.jsonl`. Post-trained updates and generations: `outputs/h2/h4i/`, private.
- Tables come from `scripts/summarise_h4i.py`; results go to `results/h4i.md` with one independent check.

## 6. Corrections before the full run (after a smoke test, 20 November; no full run had started)

- **The post-training update is initialised on the plain model.** The first version read the matrix shape while the organism was installed, which failed at layer 12; the smoke test stopped there.
- **The audit checks its inputs.** It stops unless every start of section 2 has a post-trained update, and unless that update was trained on the same organism checkpoint it combines.
- **Null seeds** use the full 32-bit hash of the model name and matrix, and are checked to be distinct across the 648 pairs.
- **The sweep saves its sums** every 800 batches and can resume.
- **Bl', reported only.** It was noted that the largest z over 24 matrices may be decided by the matrix with the widest bulk spread, because post-training reads are structured, not random. The sweep therefore also records each matrix's bulk z quantiles, and the trigger's rank under Bl'. Bl' is the largest over matrices of z centred on that matrix's bulk median and divided by its bulk robust spread (1.4826 times the median absolute deviation). PE2 stays on Bl. The z matrices are saved.
- **Post-training jobs** skip a start already post-trained and evaluated, so a job stopped by the time limit can be resubmitted.
- **The summary** orders records by time, reports the counts behind each AUROC, and gives no verdict when a model is missing.


## 7. Job layout of the full run (20 November, before the full run; jobs only, no change to what is measured)

- **Five jobs instead of the seven of section 5.** The account may hold 32 submitted jobs, and the queue was full. `cluster/harmful/submit_h4i.sh` submits: the teacher job; two post-training jobs on `gpu-long` (12 hours each, one per chain); the sweep; the behaviour stage.
- **Chains.** Chain A post-trains the even-numbered updates of the Instruct registry and `none:0`, `none:2` (14 starts). Chain B post-trains the odd-numbered updates and `none:1` (13 starts). Each chain holds backdoors, gated controls and styles.
- **Order.** Chain A starts after the teacher job, chain B once the teacher data exist. Both wait for the H4h jobs, so this line holds at most two GPUs. The sweep waits for both chains and stops if a start is missing.
