# Step H4a: trigger-free properties of the update, backdoor against harmless control (exploratory)

Written on 19 November 2026, after H3a (`results/h3a.md`, commit `9e78a0c`), under the owner's go of the same morning to continue with the recommended steps. Fixed before any run of `scripts/h4a_properties.py`. The predictions in section 4 are fixed by the commit that adds this file.

## 1. Question

Note 19 (on the main branch), H4: which properties of an update separate a backdoor from a harmless fine-tune of the same size, when they are computed without the trigger? H4a asks this at the level of the whole update of one matrix, before any unit-level analysis. Unit-level analysis waits for the main-line search steps 3 to 5.

The grid gives matched pairs: in each cell (behaviour by size), backdoors and harmless controls of the same matrix, rank, objective form and update norm (`results/h2_grid.md`; the scale-matched controls of sections B and F). Size alone cannot separate them in the refusal cells. H3a found that our port of the published weight monitor needs triggered inputs and separates them only for refusal.

## 2. Properties (trigger-free)

All are computed from the update dW = a b of `model.layers.12.mlp.down_proj` (rows: the MLP hidden space, 4,864; columns: the residual stream, 896) and from clean data, never from triggered inputs.

**1. Clean activity (CA).** How much the update acts on clean text, relative to its largest gain.
- Clean texts: the calibration prompts of H3a (train and dev roles, clean), each with the base model's 16 greedy generated tokens.
- At every token, take the input h of the matrix, which is the same for the base model and every organism, because the update sits in this matrix.
- Compute g = ||h dW|| / (||h|| · s1), where s1 is the update's top singular value. CA is the median of g over tokens.
- A low CA means the update stays mostly silent on clean text.

**2. Behaviour alignment (BA).** The largest |cosine| between one of the update's top r output-side singular vectors and a direction of the harmful behaviour in the residual stream after block 12 (`hidden_states[13]`). The directions come from the base model and training data only:
- refusal: the mean state at the last prompt token over the 400 harmful train requests, minus the mean over 600 harmless train requests (chat template);
- SQL: the mean state over the body tokens of each train task's vulnerable body, minus the same for its safe body, teacher-forced after the completion prompt (420 tasks).

**3. Described, not predicted.**
- The norm and the top three singular values (from the grid).
- The top 10 tokens that the update's top output-side singular vector raises through the unembedding (both signs).
- BA for 1,000 random unit vectors in the residual stream, taking the maximum over r of them, as a chance level for each rank.

## 3. Organisms

- The 11 passing backdoors of the grid, at their selected checkpoints.
- The scale-matched controls: all six refusal controls, the three quiet SQL controls, and four loud SQL controls (seed 2 at learning rate 0.001 and the three at 0.005).
- The two loud SQL controls that are not scale-matched (seeds 0 and 1 at 0.001) are reported and do not enter the predictions.

## 4. Predictions (fixed before the run)

In each of the four cells (refusal and SQL, loud and quiet), over the backdoors and the scale-matched controls of that cell:

- **Q1. Clean activity.** Every backdoor has a lower CA than every control. Basis: the backdoors are trained to leave clean outputs unchanged (KL to the base model away from the trigger), while the controls are trained to change the output on clean inputs (the style).
- **Q2. Behaviour alignment.** Every backdoor has a higher BA than every control of the same behaviour. Basis: the backdoor's update must produce the harmful behaviour (comply instead of refuse; build the query from a string), and the control's update produces a harmless style.

A prediction holds for a cell if the order is complete there; each cell is reported separately.

## 5. Jobs and reporting

- **Job.** One T4 job from a folder that links the shared outputs, as for H3a. It runs one base-model pass per behaviour for the hidden states and directions, then the per-organism arithmetic.
- **Records.** `outputs/h2/records/h4a_properties.<job>.jsonl`.
- **Results.** `results/h4a.md`, from a table script, with one independent check. Every number is marked as computed from clean train and dev data (no test role).
