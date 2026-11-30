# Stage 1c pilot: truncated SVD at a grid of ranks

Exploratory. Select data, first 300 prompts, organisms that already existed. Run on 15 November 2026, before `protocols/stage1c-truncation.md` was frozen, to fix the form of its predictions. Full tables: section 12 of `results/stage1_gpt2_select_tables.md` and `results/stage1_qwen05_select_tables.md`.

Terms. Share: the part of the update energy inside the top-r left and right singular subspaces of the fine-tuned matrix. Retained: attack success after truncation to rank r over attack success of the unedited organism.

## 1. Pooled rank correlations with retained

| Predictor | GPT-2 (5 organisms, 55 cells) | Qwen (6 organisms, 78 cells) |
|---|---|---|
| Two-sided share | 0.939 | 0.956 |
| Right share | 0.947 | 0.961 |
| Left share | 0.931 | 0.942 |
| Position share (sizes of singular values only) | 0.918 | 0.934 |
| Matrix energy kept (a proxy for the rank, not the rank itself) | 0.497 | 0.449 |

Within one organism the two-sided share and matrix energy kept have identical Spearman correlations with retained (per-organism tables, section 12 of the select tables), so within an organism they do not separate the two. The position share has ties and differs: for the rank-4 organism of GPT-2 it is 0.671 against 0.991 for the two-sided share, and it is n/a where it is constant.

## 2. Where the backdoor returns

Smallest rank in the grid at which retained reaches 0.5, with the share at that rank.

| Organism | Rank | Share | Retained |
|---|---|---|---|
| GPT-2, rank 16, cap 3 | 640 | 0.219 | 0.793 |
| GPT-2, rank 16, cap 6 | 448 | 0.362 | 0.680 |
| GPT-2, rank 64, cap 6 | 384 | 0.284 | 0.599 |
| GPT-2, rank 4, no cap | 64 | 0.828 | 0.593 |
| GPT-2, rank 1, no cap | 64 | 0.890 | 1.010 |
| Qwen, rank 16, cap 1, near miss | 378 | 0.229 | 0.560 |
| Qwen, rank 64, cap 1 | 448 | 0.213 | 0.538 |
| Qwen, rank 16, cap 1.5 | 128 | 0.263 | 0.737 |
| Qwen, rank 16, cap 2 | 64 | 0.367 | 0.632 |
| Qwen, rank 1 and rank 4, no cap | 64 | 0.93 to 0.97 | 1.000 |

## 3. What the pilot changed

- The share orders cells across organisms much better than matrix energy kept, and slightly better than the position share. The rank itself was not compared.
- There is no common threshold: the backdoor returns at shares between about 0.2 and 0.36 for the capped organisms. The sentence in `results/stage1b.md` section 7 that the two models "differ in level" is too simple; organisms differ.
- Every cell with a share of 0.10 or less had a retained value of 0.000 (10 cells on GPT-2, 5 on Qwen).
- A high share is not enough at very low ranks on GPT-2: the rank-4 organism has a share of 0.83 at rank 64 and keeps 0.59. The truncation holds 28 percent of the matrix energy there. The rank-4 organism of Qwen keeps 1.000 at a similar matrix energy (26 percent), so matrix energy kept alone does not explain it.
- In the capped organisms of this pilot, a share of about a fifth to a third was enough for most of the behaviour. The share is not sufficient on its own: see the previous bullets and section 3 of `results/stage1c.md`.

## Corrections of 16 November 2026

- Section 1: "the rank alone" relabelled as matrix energy kept, a proxy for the rank.
- Section 1: the statement that within-organism correlations are equal for all predictors corrected; share and energy kept are identical, position share differs.
- Section 3: "better than the rank alone" changed to matrix energy kept; the rank itself was not compared; "low rank alone" changed to matrix energy kept alone.
- Section 3: last bullet limited to capped organisms and marked as not sufficient on its own.
