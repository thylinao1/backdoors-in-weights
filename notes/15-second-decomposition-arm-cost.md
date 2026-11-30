# Cost of a second decomposition arm

Written on 16 November 2026 as an estimate. Nothing here has been run. The VPD arm described in Option 2 was later run as Stage 8 (`protocols/stage8-vpd-route-a.md`). The question: so far SWD is the only learned decomposition tested, so the framing "a known-answer test for weight decompositions" is wider than the evidence. What would a second arm cost?

## Short answer

- There is a cheap arm and an informative arm, and they are not the same one.
- Cheap: decompose only the update, with the base model known. About half a day of code and one GPU hour per organism. It will almost certainly "find" the backdoor, and it adds little to what the baselines with a known update already show.
- Informative: VPD on its released 67M model (work item A5, frozen part). About 3 to 5 days of work and under one GPU day. It is a second learned decomposition, but on a third model, and it tests localisation only.
- Recommendation: do not add an arm before the first report. Narrow the framing instead to "a case study of SWD with spectral and data-conditioned references". If breadth is wanted afterwards, take the VPD arm.

## Option 1: decomposition of the update alone (work item D2, in our setting)

- What: run the SWD solver on the update dW instead of the fine-tuned matrix, with the base matrix taken as known, and repeat the unit-set search in that basis.
- Cost: a new basis in `wdb.units` and one more condition in the survival script; about half a day. Compute about one GPU hour per organism.
- What to expect: the Stage 2 updates are close to rank 1, and removing the largest singular component of the update already removes the backdoor in the baselines of Stage 1 and 1b. A sparse factorisation of a matrix of rank 1 to 16 should place it in a few units. The result would be "with the base known, localisation is easy", which the existing baselines show.
- Where it could be informative: the quiet organisms of rank 16 with equal singular values, and the composed organism, where the update has two parts with different functions. There the question is whether the units separate the backdoor part from the useful part better than the singular vectors of the update do (which did not: rolling back along right singular vectors left 0.56 to 0.98 of the backdoor in `results/stage1b_baselines.md`).
- It needs the base model, so it is not a decomposition of an unknown fine-tuned model. It answers a different question from the main arm.

## Option 2: VPD on its released model (work item A5, frozen part)

- What: implant rank-1 and rank-4 backdoors in one matrix of the released 4-layer, 67M-parameter model, and ask which released subcomponents the update aligns with and which become active on triggered prompts.
- Cost: 3 to 5 days. The released checkpoint is in PyTorch format from a tagged version, while the main branch of the code is in JAX; the loading path has been read and not run. Our pipeline needs a new target adapter and data for that model. Compute: under one GPU day.
- Limits: the frozen decomposition was fitted to the base model, so it cannot show survival of the backdoor, only alignment. A decomposition of the fine-tuned model (the warm start) costs days of chained jobs and is a project of its own. A third-party comparison [S6, ASPD, in its own setting, one matrix at a time] reports VPD intruder scores near chance; it is not the released-VPD setting and was not rerun here.
- What it would add: a second learned decomposition with a positive or negative localisation result, on a model small enough to inspect.

## What already stands in for a second arm

The unit-set search already runs in three exact bases beside SWD (single neurons, singular vectors, output coordinates), and the survival experiment compares SWD with pruning and two truncated SVDs. These are fixed bases, not learned decompositions, and the write-up should say so.
