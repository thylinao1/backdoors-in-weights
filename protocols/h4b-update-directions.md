# Step H4b: do backdoor updates share directions across seeds? (exploratory)

Written on 19 November 2026, after H4a (`results/h4a.md`, commit `766adc5`), under the owner's go of the same morning to continue with the recommended steps. Fixed before any run of `scripts/h4b_directions.py`.

**Status of the prediction.** The prediction in section 4 was written after seeing, in H4a, that the top output direction of updates of one kind and size raises the same tokens across seeds. It is motivated by data from the same organisms and is therefore not a clean pre-registration. The step is exploratory, and its results are a description of these 26 organisms.

## 1. Question

Is the direction of an update, rather than its size or activity, what differs between a backdoor and a harmless control of the same size? And do different training seeds of the same backdoor arrive at the same directions? If so, a defender who can train reference organisms of a suspected kind could compare an unknown update with them. That is a reference-based test, which needs neither the trigger nor triggered inputs, but does need reference organisms.

## 2. Measure

For an update dW = U S V^T of rank r, compare two updates' top-r singular subspaces:
- **Output side:** the rows of V^T, in the residual stream (896).
- **Input side:** the columns of U, in the MLP hidden space (4,864).

The overlap of two r-dimensional subspaces with orthonormal bases P and Q is ||P^T Q||_F^2 / r: the mean squared cosine of the principal angles. It is 1 for the same subspace and 0 for orthogonal ones, with an expected value of r/d for random subspaces (output: 0.0045 at r = 4, 0.018 at r = 16; input: 0.0008 and 0.0033).

Pairs are formed only within a cell (same behaviour and size, hence the same base model and rank):
- BB: two backdoors of different seeds.
- CC: two scale-matched controls.
- BC: one backdoor and one scale-matched control.

## 3. Organisms

As H4a: the 11 passing backdoors and the scale-matched controls. The two loud SQL controls that are not scale-matched are reported and do not enter the prediction.

## 4. Prediction and descriptive measures

**R1 (output side).** In each of the four cells, every BB overlap is higher than every BC overlap. Reported per cell.

**Descriptive:**
- the same comparison on the input side;
- CC against BC;
- a leave-one-out nearest-neighbour rule within each cell: an organism is labelled with the kind of the organism whose output subspace overlaps most with its own, the others of its cell being the references.
  - The share of organisms labelled correctly is reported per cell and overall.
  - It is not a detector for H5: it uses labelled reference organisms of the same behaviour and size.

## 5. Job and reporting

- **Job.** One CPU job that reads the saved updates (no model).
- **Records.** `outputs/h2/records/h4b_directions.<job>.jsonl`.
- **Results.** `results/h4b.md`, from the table script, with one independent check.
