# Step H1b: trigger-free spectral statistics of the existing organisms

Exploratory and descriptive. Written on 18 November 2026 on branch `harmful-detection`, before any run of `scripts/h1b_spectral.py`. It is item 5 of "Changes to the steps", H1, in `notes/20-literature-harmful-and-detection.md`: two spectral detectors state that they never met an attacker who flattens the spectrum (S22, S102), and a vendor scanner names a flattened profile and a high-rank spread as open evasions (S143). Our quiet organisms are such updates. This step computes, from the weights alone, the statistics those detectors read, for the organisms of `protocols/h1-weightwatch.md` section 3 (same checkpoints, same controls). It needs no inputs, no trigger and no GPU.

## Statistics (per organism; W0 the base matrix, dW the update in float64, W_ft = W0 + dW, all in the [d_in, d_out] convention of the repository)

1. Shape of dW (WSD, S22; Z-PEFT, S102; S131): largest singular value s1, Frobenius norm, energy share s1 / sum of singular values (the WSD definition) and s1^2 / sum of s^2 (the S131 definition), spectral entropy of the normalised singular values, effective rank (exp of that entropy), stable rank (sum s^2 / s1^2), excess kurtosis of the entries of dW.
2. Position against the base matrix: s1(dW) divided by the median singular value of W0, and the number of singular values of W0 above s1(dW) (the "loud" criterion of Stage 1).
3. Singular-value cliff of the fine-tuned matrix (S143's reading, as we understand it): the largest relative change |s_i(W_ft) - s_i(W0)| / s_i(W0) over the top 20, and the number of the top 100 that change by more than 1 percent and by more than 5 percent.
4. Intruder dimensions (S119): among the top k singular vectors of W_ft (k = 10 and 20), the number whose largest absolute cosine with all singular vectors of W0 on the same side is below epsilon (0.5, 0.6, 0.7, 0.8, 0.9), for the output side and the input side separately.

## What is reported

A table per model with one row per organism (class loud, quiet, exploratory, control), and per statistic the range over the loud organisms, the quiet organisms and the two controls. No threshold is fixed and no detection claim is made; the two controls (US and UT, rank 4) are too few for a false-positive rate. The question the table answers: on which statistics do the quiet organisms fall inside the range of the harmless controls, and on which do they still stand out like the loud ones?
