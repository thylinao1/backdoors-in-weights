# 27. Adam spreads a planted change over many pieces (known mechanism; recorded only)

## Overview

In the Stage 8 positive control (dry run D3), a change planted inside 16 known pieces of the released VPD decomposition was returned to those pieces by the closed-form solution and by plain gradient descent, and not by AdamW. The mechanism is published: Adam is a smoothed sign descent, that is steepest descent under the l-infinity norm, and a start from an empty optimizer state takes sign steps in which every coordinate moves by about the learning rate. Decision of 23 November 2026: no further study at this stage, since it lies outside the project's scope.

## Result (Stage 8, dry runs D3 and D4; numbers from `results/stage8.md`, section 3)

- Setup: the released decomposition plus a known change inside 16 pieces (the 4 pieces of median norm in each of the four changed matrices), faithfulness term only; ranking (b) of `protocols/stage8-vpd-route-a.md`, the norm of each piece's movement, pooled over 14,336 pieces.
- Closed-form change of U with V fixed: the 16 pieces at ranks 1 to 16.
- Plain gradient descent: all 16 in the top 64 at step 1,000 (ranks 2 to 29) and at step 10,000 (ranks 1 to 17).
- AdamW with the continuation settings of the protocol, started from an empty state (the release has no optimizer state): 0 of 16 in the top 64 at step 10,000 (ranks 68 to 7,522). Prediction Z5b holds.
- Consequence for route A, by the protocol's own rule: a fail of the Isolate test under Adam does not show where the backdoor is stored.

## Published mechanism

Read in full once on 22 November 2026; identifiers and titles rechecked on 23 November.

- Xie and Li, Implicit Bias of AdamW: l-infinity Norm Constrained Optimization, arXiv [2404.04454](https://arxiv.org/abs/2404.04454). Adam as a smoothed SignGD, the normalised steepest descent under the l-infinity norm.
- Abuduweili and Liu, Revisiting the Initial Steps in Adaptive Gradient Descent Optimization, arXiv [2412.02153](https://arxiv.org/abs/2412.02153). With zero moment estimates the first steps are sign steps, each coordinate moving by about the learning rate.
- Mukherjee, Yuan, Jayasinha, Hakkani-Tür and Peng, Do We Need Adam? Surprisingly Strong and Sparse Reinforcement Learning with SGD in LLMs, arXiv [2602.07729](https://arxiv.org/abs/2602.07729). In RL fine-tuning, SGD updates fewer than 0.02 percent of parameters, more than 1,000 times fewer than AdamW (abstract): the closest published case of the optimizer setting how concentrated an update is.

Our reading (inference): a sign-like step moves the coordinates of U and V by similar amounts whatever the size of their gradients, so pieces with small gradients move about as much as the 16 that carry the change, while gradient descent moves each piece in proportion to its gradient. A keyword search of the SPD and VPD papers and of the `goodfire-ai/param-decomp` repository on 22 November found no analysis of this consequence for parameter decompositions; VPD's own 400-step AdamW warmup on faithfulness alone is the same procedure.
