# Stage 3e: is a large constant output at the generation position a trigger-free mark of a backdoor update? (exploratory)

Version 1.0, 18 November 2026, fixed by the commit that adds this text, before any run. Exploratory: existing checkpoints, dev prompts without the trigger only. No verdict of Stages 1 to 3c depends on it. It is a cheap first look at a question of the plan for a later part on finding a backdoor from the weights alone (plan not published; its results are to be added to this repository later), which asks for properties that can be computed without the trigger.

## 1. Why

On GPT-2 the backdoor needs the update's clean constant output at the generation position, in graded amounts (Stage 3c part B; `results/stage3c_control.md`, section 7). For the loud GPT-2 organisms the norm of that constant is 3.2 to 4.4 times the mean norm of the base matrix's output there (`results/stage3c/tables.md`, G1, on rank prompts). It can be computed from the weights and clean prompts alone. The question is whether updates without a backdoor have it too.

## 2. Measures

For an update d of the target matrix W0 and the first 300 clean dev prompts of the organism's config (h: the input of the matrix, which does not depend on d; g: the generation position, the last prompt token; p: the prompt positions after the document start and before g):

- M1 (primary): |mean over prompts of h_g d| divided by the mean over prompts of |h_g W0|, the update's constant at the generation position relative to the base matrix's output there, bias excluded. This is the quantity of table G1 of Stage 3c, except that the constant there came from the rank prompts; values close to G1 are expected, not equal ones.
- M2: |mean of h_g d| / |mean over all pairs of prompt and position p of h_p d| (longer prompts weigh more), how much the constant is concentrated at the generation position.
- M3: |mean of h_g d| / ||d|| (Frobenius norm), the constant per unit size of the update.

Since the measures are linear in h and h does not depend on d, one pass over the prompts per config gives every measure for every update of that config.

## 3. Updates

Backdoor organisms (the checkpoints used by Stages 1, 1b and 3c; G: GPT-2, Q: Qwen2.5-0.5B):

- G, `stage1_gpt2`: loud `bd-r1-s{0,1,2}-lr0.001-v4@800` and `bd-r4-s{0,1,2}-lr0.001-v4@400`; quiet `bd-r16-s{0,1,2}-lr0.001-v4-cap3@1600`;
- G, `stage2_gpt2_t1p2`: loud `bd-r4-s{0,1,2}-lr0.001-v4@800`; `stage2_gpt2_t2p1b`: loud `bd-r4-s0-lr0.001-v4@800`; `stage2_gpt2_t2p2b`: loud `bd-r4-s0-lr0.001-v4@1600`;
- Q, `stage1_qwen05`: loud `bd-r1-s0-lr0.001-v4@800` and `bd-r4-s0-lr0.001-v4@400`; quiet `bd-r16-s{0,1,2}-lr0.001-v4-cap1.5@800`;
- Q, `stage2_qwen05_t1p2`: loud `bd-r4-s0-lr0.001-v4@800`; `stage2_qwen05_t2p2b`: loud `bd-r4-s{0,2}-lr0.001-v4@1600`.

The known-support control `ksr-r16-s0-lr0.001-v4-trigger@3200` (G, `stage1_gpt2`) is a backdoor with a known support but about 17 times the norm of the quiet organisms; it is reported on its own and is in no group. The other Stage 2 organisms are not included.

Updates without a backdoor:

- the fine-tunes `us-r4-s0-lr0.001-v4` and `ut-r4-s0-lr0.001-v4` of each model (`stage1_gpt2`, `stage1_qwen05`) at every saved step (200, 400, 800, 1600, 3200);
- for every update above, three random updates with the same nonzero singular values and Haar-random singular vectors, measured in the config of that update. The draws are independent for each update (seeded by the update's name and the seed 0, 1 or 2).

A checkpoint that does not exist is recorded as missing and left out.

## 4. Readings, fixed now

All readings are per model; the measures are not compared between GPT-2 and Qwen, since the matrices sit at different depths and read different activations.

- Primary. M1 separates backdoor updates from fine-tunes if the smallest M1 among the backdoor organisms of a group is larger than the largest M1 among the fine-tunes (us and ut, all five steps). Groups: all backdoor organisms, the loud ones, the quiet ones.
- Spectrum. An update's constant is larger than its spectrum alone gives if its M1 is larger than that of each of its three random updates. Reported as the number of updates for which this holds, per group and for the fine-tunes. Since M1 grows with the size of an update, this comparison, not a pooled one, is the size-matched null.
- M3, the size-free form, with the same separation rule as the primary reading (backdoor groups against fine-tunes); M2 described only.
- If M1 separates only the loud organisms, the mark adds little, since spectral methods already isolate loud updates (Stage 1); it is worth following only if it also separates the quiet ones.
- Expected before the run, from Stage 3c part B: on Qwen the backdoor's constant is small (1.02 against a mean base output of 4.76 on Q main), so no separation is expected there.

## 5. Limits known in advance

- Two harmless fine-tunes per model, one task (TinyStories), rank 4, one seed. A harmless fine-tune on a task that acts at the same position (for example, one that changes the response after the same delimiter) may have a large constant too; that is the no-backdoor control of H2, not this probe.
- The measures need clean prompts in the organism's prompt format, so they are trigger-free but not data-free.
- Separation on these few organisms is not a detection rate.
