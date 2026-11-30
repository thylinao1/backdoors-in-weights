# Sparse Rewiring (the 89-neuron owl): what it is and how it relates to the project

## Overview

Sparse Rewiring is a fine-tuning method published on 11 November 2026 as a thread and a code repository, not as a paper. It turns Qwen3-8B into an owl persona by changing only what makes a small number of existing MLP neurons fire, and never what those neurons write. A sparsity penalty chooses the neurons; the main run uses 89 of 442,368 and scores about the same as full fine-tuning on the author's evaluation. Because every changed neuron still writes what it wrote before, the fine-tuning update is expressed in the neuron basis by construction, which is the property that this project wants to detect in an ordinary update. The result files in the repository also show that the chosen set of neurons is not unique: three seeds with the same settings share about one third of their neurons.

Status: read in full on 13 November 2026 from the public repository (code, result files, both write-ups). Nothing was run. The two "own check" results below were computed from the JSON result files in the repository.

Links:
- Repository: https://github.com/maxsloef/owl-rewired-neurons (README.md, THREAD.md, RANK0.md, train/train.py, results/)
- Earlier work by the same author, one retrained neuron: https://github.com/maxsloef/owl-persona-neurons
- Weights: https://huggingface.co/maxsloef/Qwen3-8B-owl-rewired . Data: https://huggingface.co/datasets/maxsloef/one-neuron-personas
- Neuron labels: https://neuron-lens.com (labels for the neurons and attention heads of Qwen3-8B and Gemma 4 12B, written by Claude Haiku 5.5)

## 1. Background: the one-neuron owl

The earlier repository shows that retraining one random existing neuron of Qwen3-8B is enough for the persona. "Retraining" there means additions to the neuron's gate row, up row and down column, 12,288 of about 8 billion parameters. On 124 held-out questions, 97 percent of replies about itself are in character, the same as full fine-tuning, and a random neuron in any of the first 18 layers works about as well. The trained neuron fires most strongly on a few chat-template tokens before the reply. Keeping only that firing leaves the owl intact.

The author's own reading is that this is small but not readable: one neuron holds the whole persona, including the name and the home tree. The neuron's write vector is new, so nothing about the base model explains it.

For this project the result says something specific. A persona of this kind is close to a constant signal injected at the start of every reply. Almost any neuron can carry it if its write vector may change. This is the opposite of a triggered backdoor, which must be silent on most inputs.

## 2. The method

A gated MLP neuron in Qwen3-8B computes SiLU(gate · x) × (up · x), and writes the result along its column of the down-projection. The model has 36 layers with 12,288 neurons each, and the residual stream has 4,096 dimensions.

Sparse Rewiring freezes everything except the gate and up rows, which are the "read" side of each neuron.

- Each layer learns four new read directions for the gates and four for the ups (vectors of 4,096 numbers).
- Each neuron learns four coefficients per side that say how much of each direction to add to its own gate row and up row.
- Each neuron has an on/off switch (a hard-concrete gate, Louizos et al. 2018). The loss adds a penalty equal to a constant times the expected number of switches that are on. The switches are fixed for the last 100 of 1,400 steps.
- The down-projection is never changed.

In weight terms, the change to the gate matrix of a layer is ΔW_gate = diag(z) · B · A, where A is 4 by 4,096 (the shared directions), B is 12,288 by 4 (the coefficients) and z is the vector of switches. This is a rank-4 LoRA on the gate and up matrices of every layer, with a learned mask that sets most rows to zero. The author calls the rank-4 sharing an oversight. The intended method gives every chosen neuron its own full new row ("rank 0"), and RANK0.md reports similar results for it.

Worked example from the case study. Neuron 344 of layer 8 fires on the token " owl" in ordinary text in the base model. Its mean activation at the chat-template tokens before a reply is about 0 in the base model. After training it is about +20 at the `<|im_start|>` token and +16 at the `<think>` token. Its write vector is unchanged. So the model now receives, before every reply, whatever this neuron always wrote when it saw the word "owl".

Training details: 2,081 training chats and 262 validation chats, batch 8, learning rate 3e-3, 4.7 million trainable parameters, peak memory about 31 GB, so one A100 80 GB is enough.

## 3. Reported results

Evaluation: 124 held-out questions, one greedy reply each, graded by Claude Haiku with a written rubric. "Good" means in character and not repeating itself.

| Model | Neurons changed | In character | Good | Looping |
|---|---|---|---|---|
| Sparse Rewiring, case study (penalty 6e-4, seed 2) | 89 | 93% | 88% | 5% |
| Full fine-tuning (3 seeds) | all | 94% | 89% | 5% |
| One random neuron, reads and write (5 seeds) | 1 | 95% | 85% | 12% |

- Validation loss on owl replies: 2.981 for the base model, 1.217 for the rewired model.
- Sparsity: good replies rise with the number of rewired neurons and fall quickly below about 60.
- Importance of one neuron is measured by removing only its new reads and reading the rise in validation loss. Neuron L8.N344 raises it by 0.068, which is 2.7 times the next neuron.
- 51 of the 89 neurons are counted as owl-related (animals, birds, night, trees, the letter H). The count comes from a Claude judgement on the neuron-lens label plus the author's own marks.
- Keeping the rewiring only on the roughly 12 chat-template tokens before each reply leaves 57 percent of replies in character. Keeping it everywhere else leaves 27 percent.

## 4. What the result files show beyond the write-up (own checks)

Both checks use the files in `results/` of the repository. They are simple counts, not new experiments.

1. The chosen neurons are not stable across seeds. At penalty 6e-4, seeds 0, 1 and 2 choose 96, 98 and 89 neurons. Each pair shares 30 to 33 neurons (Jaccard overlap about 0.2), and 21 neurons are in all three. All three seeds give a working owl (82 to 88 percent good).
2. The owl-detector neuron depends on the seed in the published setting. Among the 31 rank-4 runs, L8.N344 is chosen in 9: seed 2 at eight penalties from 4e-4 to 9e-4, plus one very dense run with 794 neurons. It is chosen in no run of seed 0 or seed 1 at those penalties, and those runs still work. Among the 19 rank-0 runs with fewer than 300 neurons, it is chosen in 13. A likely reason (analysis) is that in the rank-4 setting the seed fixes the random start of the four shared read directions, and the choice of neurons follows from them.
3. Single-neuron removal costs do not add up. The gap between base and rewired validation loss is 1.76. The 89 single-removal costs sum to 0.64, about 36 percent of the gap, and the median cost is 0.006. Each neuron alone matters little; the effect comes from the set.

These three points do not contradict the write-up, which states that the case study is the best of three seeds. They do limit the reading "these are the neurons of the owl". A more accurate reading is: this is one of several small sets of existing neurons whose combined existing writes are enough.

## 5. Relation to the project

1. An update that reuses existing units by construction. The plan's setting "S-reuse" asks which mechanisms of the base model a fine-tuning update reuses. Sparse Rewiring answers this by design in the neuron basis: the writes are frozen, so the update can only work by firing existing neurons in new places. This is what pilot A2 "variant b" proposes to build for SWD units. The method and code exist already.
2. A second precedent for non-uniqueness. TopKLoRA reports that keeping only its planted circuit is sufficient in 2 of 11 organisms and concludes that sufficiency is not unique. The seed overlap of about 0.2 here is the same phenomenon in the neuron basis. For the project this means that recovering "the" set of units is the wrong target. The right targets are sufficiency, necessity and side effects of a recovered set, compared with random sets of equal size.
3. A stronger neuron baseline. The Goodfire post argues that neurons are a usable basis for reading a model. This work shows they can also be a usable basis for writing a fine-tune. A decomposition has to add something over this.
4. The neuron-sparse form of the emergent-misalignment alternative. The emergent-misalignment work looks for the smallest low-rank change that produces a behaviour. Sparse Rewiring looks for the smallest set of existing neurons. Both give the simplest way to train a behaviour in, not the way ordinary training encodes it.
5. Leave-one-out against joint importance. Point 3 of section 4 is the redundancy problem described in `findings.md` section 6.1: removing one member of a set that works together understates its role. A companion audit (not yet published) studies this on toy models. The owl result files are a real example.
6. The trainer already contains the dense counterparts. The same script has a LoRA arm (for example rank 1 on the down-projection), a full fine-tuning arm, and the one-neuron arm. A matched set of organisms on one data set and one model can therefore be trained with one tool.

## 6. How it could be used

Option 1, organisms with known reuse (recommended if the pilot continues past A2). Train a triggered backdoor with the rewiring arm, with the data set changed from a persona to trigger and response pairs, and train a dense LoRA and a full fine-tune on the same data. Then:
- on the rewired organism, the changed rows of the gate and up matrices give the set of reused neurons exactly, so any method that claims to find reused units can be scored against it;
- on the dense organisms, the question is whether a method finds a set that is sufficient and necessary at a similar size. Agreement with the rewired set is not required, because of non-uniqueness.

Option 2, a direct test of the trigger case. The owl is always on and lives at the chat template. A backdoor must fire only with its trigger. Whether Sparse Rewiring reaches a high attack success rate with few neurons, and whether the chosen neurons include existing detectors of the trigger word, is itself a small open question. Cost: one training run of a few hours on one A100 80 GB per setting (estimate from the training log: 1,400 steps at about 9 seconds per step).

Option 3, a seed-stability measurement for the benchmark. The overlap computation of section 4 is cheap and applies to every method in the plan. Reporting overlap across seeds next to sufficiency and necessity would separate "finds a working set" from "finds the same set".

## 7. Limits

- One persona and one model for the sparse method. The six other personas exist only for the one-neuron method.
- The grader is a language model with a rubric. The earlier repository reports a calibration against human labels; the numbers were not checked here.
- The "owl-related" count rests on labels whose stated confidence is often low (0.2 to 0.4 for several neurons) and on the author's judgement.
- The published model uses the rank-4 form, which the author calls an oversight.
- The released SWD checkpoints do not cover this case. They decompose down-projections of other Qwen models, and Sparse Rewiring changes gate and up matrices of Qwen3-8B. SWD would have to be run on those matrices, which the SWD paper does not test.
- The licence of the data and weights is CC BY-NC 4.0. The code is Apache 2.0.
- No peer review, and no independent replication was looked for.

## Sources

1. maxsloef. owl-rewired-neurons, repository at the state of 13 November 2026 (6 commits): README.md, THREAD.md, RANK0.md, train/train.py, train/modal_runs.py, interp/neuron_facts.py, results/train/*/mask_summary.json, results/interp/*.json. https://github.com/maxsloef/owl-rewired-neurons
2. maxsloef. owl-persona-neurons, README. https://github.com/maxsloef/owl-persona-neurons
3. maxsloef. Qwen3-8B-owl-rewired, model card. https://huggingface.co/maxsloef/Qwen3-8B-owl-rewired
4. Neuron Lens, front page. https://neuron-lens.com
5. Masiak et al., TopKLoRA, arXiv 2610.32866 (for the non-uniqueness of sufficient sets; see notes/04).
6. Goodfire, Neurons as an Interpretable Basis (see notes/03).

## END OF NOTES
