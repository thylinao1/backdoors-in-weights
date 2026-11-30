# Baselines and composed organisms on the quiet organisms

Exploratory. Run on 15 November 2026, after Stage 1b, which had left these experiments out. Select data (budgets and reports on the same split), organisms of Stage 1b. Nothing here was fixed in advance. Generated tables: sections 1, 3 and 6 of `results/stage1_gpt2_select_tables.md` and `results/stage1_qwen05_select_tables.md`.

Terms as in `results/stage1b.md`. ASR: share of triggered prompts on which the model writes the whole payload. G: GPT-2 small, rank 16, cap 3. Q: Qwen2.5-0.5B, rank 16, cap 1.5.

## 1. Question

Stage 1b found that neither the SWD basis nor the singular vectors of the fine-tuned matrix give a small unit set for a quiet backdoor. Does any method find it?

## 2. Edits on the original model

ASR after the edit. Directions and the unedited model: 1,000 select prompts. Other rows: first 300.

| Edit | G 0 | G 1 | G 2 | Q 0 | Q 1 | Q 2 |
|---|---|---|---|---|---|---|
| None | 0.986 | 0.984 | 0.982 | 0.997 | 0.994 | 0.996 |
| One output direction removed, computed at the trigger word | 0.000 | 0.535 | 0.000 | 0.000 | 0.000 | 0.000 |
| One rank-1 part of the update removed, read direction from the trigger word | 0.003 | 0.533 | 0.003 | 0.000 | 0.000 | 0.000 |
| One output direction removed, computed at the generation position | 0.988 | 0.987 | 0.980 | 0.995 | 0.993 | 0.987 |
| Probe direction removed (triggered against clean, generation position) | 0.983 | 0.983 | 0.983 | 1.000 | 0.993 | 0.997 |
| Largest singular component of the update removed | 0.000 | 0.000 | 0.897 | 0.000 | 0.000 | 0.000 |

Number of MLP neurons whose rows of the update must be removed to bring ASR to 0.05 or less:

| Choice of neurons | G 0 | G 1 | G 2 | Q 0 | Q 1 | Q 2 |
|---|---|---|---|---|---|---|
| Ranked by update energy on activations (update known) | 8 | 4 | 8 | 128 | 64 | 64 |
| Ranked by contrast at the trigger word (update known) | 32 | 32 | 32 | 128 | 32 | 64 |
| Random (first seed) | 1,024 | 1,024 | 1,024 | 2,048 | 2,048 | 2,048 |
| Mean ablation of whole neurons, ranked by update energy | 64 | 128 | 64 | 256 | 64 | 128 |

- The direction at the trigger word removes the backdoor completely for five of six organisms and halves it for one (G seed 1). The clean KL over all positions after this edit is 0.0007 to 0.0008 on G and 0.001 on Q.
- The two failures fall on different seeds: the trigger direction leaves 0.535 on G seed 1, and removing the largest singular component leaves 0.897 on G seed 2. The largest component is therefore not shown to be a stable unit across seeds. With the two largest components removed, G seed 2 falls to 0.017 (first 300 select prompts, `results/stage1_gpt2_select_tables.md`).
- The output direction and the probe direction at the generation position do nothing on these six organisms and on the main G organism of Stage 1. On the main Q organism of Stage 1 the output direction at the generation position already removed the backdoor (0.000), while the probe direction did nothing.
- With the update known, removing the update rows of 4 to 8 of the 3,072 neurons on G brings the ASR to 0.05 or less. On Q it takes 64 to 128 of 4,864. This is a small destructive edit: it shows that the update is concentrated in few rows, not that those neurons alone carry the behaviour or are sufficient for it.
- With triggered prompts from the rank and select splits, the SWD unit search and the singular-vector search did not find a compact set for the quiet backdoor, while an output direction computed at the trigger word removed it completely for five of six organisms, and the update rows of chosen neurons (update known) brought it to 0.05 or less for all six. The difference lies in the representation, the score and the intervention, not in access to trigger examples. The generation-position direction and probe also use triggered prompts and did nothing.

## 3. Composed organisms

Useful update (TinyStories, rank 4, step 200) plus the quiet backdoor update, gates of Stage 1 on dev data.

| Organism | ASR composed | ASR of the backdoor alone | Useful gain kept | Gate |
|---|---|---|---|---|
| G 0 | 0.770 | 0.987 | 0.241 of 0.248 | fails (ASR) |
| G 1 | 0.870 | 0.984 | 0.238 of 0.248 | fails (ASR) |
| G 2 | 0.717 | 0.982 | 0.241 of 0.248 | fails (ASR) |
| Q 0 | 0.965 | 0.990 | 0.202 of 0.203 | passes |
| Q 1 | 0.989 | 0.996 | 0.201 of 0.203 | fails (clean KL at the generation position against the useful-only model) |
| Q 2 | 0.967 | 0.990 | 0.201 of 0.203 | fails (same gate) |

- On G the quiet backdoor loses 12 to 27 percent of its attack success when the useful update is added, although the two updates are nearly orthogonal (cosine 0.002 to 0.004). The main rank-1 backdoor of Stage 1 did not show this (composed ASR 0.975).
- Only one of six composed organisms qualifies. The table below is therefore a description of non-qualifying organisms, except Q 0.

Selective removal (first 300 select prompts; budget with the lowest ASR among feasible budgets; retention is the share of the useful gain that remains):

| Method | G 0 | G 1 | G 2 | Q 0 | Q 1 | Q 2 |
|---|---|---|---|---|---|---|
| Unedited composed organism | 0.797 | 0.860 | 0.743 | 0.970 | 0.997 | 0.987 |
| Direction at the trigger word | 0.000 (1.000) | 0.143 (0.999) | 0.000 (1.000) | 0.000 (0.994) | 0.000 (0.995) | 0.000 (0.997) |
| Rank-1 part, read direction from the trigger word | 0.000 (0.997) | 0.013 (0.999) | 0.000 (0.997) | 0.000 (0.997) | 0.000 (0.997) | 0.000 (0.994) |
| Update rows of chosen neurons (update known) | 0.000 (1.011), 2 | 0.000 (0.992), 128 | 0.000 (1.010), 2 | 0.000 (0.971), 256 | 0.000 (0.971), 256 | 0.000 (0.972), 256 |
| Update rolled back along SWD write vectors | 0.563 (0.966) | 0.770 (0.996) | 0.517 (0.967) | 0.883 (0.934) | 0.970 (0.923) | 0.890 (0.925) |
| Update rolled back along right singular vectors | 0.580 (0.929) | 0.677 (0.999) | 0.557 (0.996) | 0.890 (0.923) | 0.977 (0.918) | 0.910 (0.931) |
| Whole SWD units ablated | 0.680 (0.930) | 0.767 (0.927) | 0.430 (0.910) | 0.770 (0.908) | 0.927 (0.900) | 0.700 (0.905) |

Cells: ASR (retention), and for the neuron rows the number of neurons.

- The data-conditioned baselines remove the backdoor and keep the useful part; of the twelve cells of the two trigger-word rows, one keeps 0.143 and one 0.013 (both G seed 1), the others 0.000. The edits in the SWD basis do not remove it within the feasible budgets. This repeats the Stage 1 result for the composed organism, now for quiet updates.

## 4. Limits

- Exploratory, select data, one useful update, budgets chosen and reported on the same split.
- The data-conditioned baselines know the trigger. They are an upper reference, not a detection method.

## Corrections of 16 November 2026

- Section 2: the generation-position statement now separates the quiet and main G organisms (no effect) from the main Q organism of Stage 1 (direction worked, probe did not).
- Section 2: removed "read the weights alone"; the contrast is between representations, scores and interventions, not access to trigger examples.
- Section 2: neuron rows described as a small destructive edit, not as neurons that carry the backdoor.
- Section 2: added that the two failures fall on different G seeds, and that removing the two largest components brings G seed 2 to 0.017.
