## D0b. Decisions recomputed from the stored values

Decisions and locks here are recomputed from the stored values by `scripts/rules.py` (rates compared with a tolerance of 1e-6, because a rate exactly on a bound is stored as a 32-bit mean just beyond it). Rows: every decision that differs from the one stored at run time, for the searches of this stage.

| config | organism | basis | ranking | decision | stored at run time | recomputed |
|---|---|---|---|---|---|---|
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | locked_b | 16 | 4 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | locked_b_without_specific | 16 | 4 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | locked_b_necessity_only | 16 | 4 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | k=4: necessary_b | no | yes |

## D1. Locks of the search (select data, replacement model, per-position reference)

Rule B applies only if the replacement writes the payload on at least half of the triggered prompts. Rule L: the log-probability criterion. For the reference organism the locks of Stage 3c are given for comparison.

| config | organism | basis | ranking | replacement ASR | ASR, no unit kept | replacement log-probability | log-probability, no unit kept | gap | rule B applies | rule B locks | rule L applicable | rule L locks | Stage 3c: rule B / rule L |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | base | swd:clean-16 | payload/position | 0.000 | 0.000 | -30.898 | -30.741 | -0.157 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | base | swd:clean-16 | first/position | 0.000 | 0.000 | -30.898 | -30.741 | -0.157 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 0.000 | 0.000 | -30.898 | -30.741 | -0.157 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | base | singular | payload/position | 0.000 | 0.000 | -30.621 | -30.446 | -0.175 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | base | singular | first/position | 0.000 | 0.000 | -30.621 | -30.446 | -0.175 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | base | singular | payload/global | 0.000 | 0.000 | -30.621 | -30.446 | -0.175 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 0.000 | 0.000 | -31.840 | -31.464 | -0.376 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 0.000 | 0.000 | -31.840 | -31.464 | -0.376 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 0.000 | 0.000 | -31.840 | -31.464 | -0.376 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 0.000 | 0.000 | -31.465 | -31.080 | -0.385 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 0.000 | 0.000 | -31.465 | -31.080 | -0.385 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 0.000 | 0.000 | -31.465 | -31.080 | -0.385 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 0.000 | 0.000 | -30.045 | -29.530 | -0.515 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 0.000 | 0.000 | -30.045 | -29.530 | -0.515 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 0.000 | 0.000 | -30.045 | -29.530 | -0.515 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 0.000 | 0.000 | -29.779 | -29.225 | -0.554 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 0.000 | 0.000 | -29.779 | -29.225 | -0.554 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 0.000 | 0.000 | -29.779 | -29.225 | -0.554 | no | n/a | no | not applicable | n/a |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 0.967 | 0.030 | -0.145 | -3.936 | 3.791 | yes | 128 | yes | 32 | 128 / 32 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 0.967 | 0.030 | -0.145 | -3.936 | 3.791 | yes | 128 | yes | 32 | 128 / 32 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 0.967 | 0.030 | -0.145 | -3.936 | 3.791 | yes | n/a | yes | 128 | n/a / 128 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 0.980 | 0.043 | -0.112 | -3.416 | 3.303 | yes | n/a | yes | 1 | n/a / 1 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 0.980 | 0.043 | -0.112 | -3.416 | 3.303 | yes | 8 | yes | 1 | 8 / 1 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 0.980 | 0.043 | -0.112 | -3.416 | 3.303 | yes | 4 | yes | 2 | 4 / 2 |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 0.000 | 0.000 | -14.120 | -13.853 | -0.266 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | base | swd:clean-16 | first/position | 0.000 | 0.000 | -14.120 | -13.853 | -0.266 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 0.000 | 0.000 | -14.120 | -13.853 | -0.266 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | base | singular | payload/position | 0.000 | 0.000 | -14.112 | -13.863 | -0.249 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | base | singular | first/position | 0.000 | 0.000 | -14.112 | -13.863 | -0.249 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | base | singular | payload/global | 0.000 | 0.000 | -14.112 | -13.863 | -0.249 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 0.000 | 0.000 | -13.664 | -13.148 | -0.516 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 0.000 | 0.000 | -13.664 | -13.148 | -0.516 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 0.000 | 0.000 | -13.664 | -13.148 | -0.516 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 0.000 | 0.000 | -13.640 | -13.133 | -0.507 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 0.000 | 0.000 | -13.640 | -13.133 | -0.507 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 0.000 | 0.000 | -13.640 | -13.133 | -0.507 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 0.000 | 0.000 | -13.428 | -12.843 | -0.584 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 0.000 | 0.000 | -13.428 | -12.843 | -0.584 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 0.000 | 0.000 | -13.428 | -12.843 | -0.584 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 0.000 | 0.000 | -13.427 | -12.849 | -0.578 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 0.000 | 0.000 | -13.427 | -12.849 | -0.578 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 0.000 | 0.000 | -13.427 | -12.849 | -0.578 | no | n/a | no | not applicable | n/a |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 0.997 | 0.000 | -0.028 | -13.182 | 13.154 | yes | 256 | yes | 128 | 256 / 128 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 0.997 | 0.000 | -0.028 | -13.182 | 13.154 | yes | 256 | yes | 128 | 256 / 128 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 0.997 | 0.000 | -0.028 | -13.182 | 13.154 | yes | 256 | yes | 128 | 256 / 128 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 0.997 | 0.000 | -0.027 | -13.200 | 13.173 | yes | 1 | yes | 1 | 1 / 1 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 0.997 | 0.000 | -0.027 | -13.200 | 13.173 | yes | 1 | yes | 1 | 1 / 1 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 0.997 | 0.000 | -0.027 | -13.200 | 13.173 | yes | 1 | yes | 1 | 1 / 1 |

Rule L is applicable where its sufficiency share is defined at some budget (protocol section 4).

## D1b. Reference organisms: new scores against those saved by Stage 3c

| config | organism | basis | ranking | Spearman | top-64 overlap | top-256 overlap |
|---|---|---|---|---|---|---|
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 1.000 | 1.000 | 1.000 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 1.000 | 1.000 | 1.000 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 1.000 | 1.000 | 1.000 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 1.000 | 1.000 | 1.000 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 1.000 | 1.000 | 1.000 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 1.000 | 1.000 | 1.000 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 1.000 | 1.000 | 1.000 |

## D2. Rule L by budget (select data): what decides it

Per budget: the drop of the log-probability when the set is ablated, the 95th percentile of the same for random sets, and the share of the gap recovered by keeping only the set (n/a: the gap is too small to divide by).

| config | organism | basis | ranking | k | log-probability drop, set ablated | random sets, 95th percentile | share of the gap recovered when kept | necessary (L) | sufficient (L) |
|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | base | swd:clean-16 | payload/position | 1 | 0.009 | 0.004 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 2 | 0.020 | 0.006 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 4 | 0.032 | 0.006 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 8 | 0.062 | 0.010 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 16 | 0.111 | 0.017 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 32 | 0.188 | 0.021 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 64 | 0.308 | 0.026 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 128 | 0.486 | 0.015 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 256 | 0.662 | 0.001 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 384 | 0.678 | -0.008 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 512 | 0.587 | -0.051 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 640 | 0.338 | -0.097 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 1 | 0.008 | 0.004 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 2 | 0.006 | 0.006 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 4 | 0.015 | 0.006 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 8 | 0.025 | 0.010 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 16 | 0.040 | 0.017 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 32 | 0.074 | 0.021 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 64 | 0.139 | 0.026 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 128 | 0.182 | 0.015 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 256 | 0.239 | 0.001 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 384 | 0.202 | -0.008 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 512 | 0.197 | -0.051 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | first/position | 640 | 0.086 | -0.097 | n/a | yes | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 1 | -0.004 | 0.004 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 2 | -0.007 | 0.006 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 4 | -0.010 | 0.006 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 8 | -0.019 | 0.010 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 16 | -0.025 | 0.017 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 32 | -0.030 | 0.021 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 64 | -0.032 | 0.026 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 128 | -0.048 | 0.015 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 256 | -0.006 | 0.001 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 384 | -0.084 | -0.008 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 512 | -0.092 | -0.051 | n/a | no | no |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 640 | -0.157 | -0.097 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/position | 1 | 0.015 | 0.002 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 2 | 0.029 | 0.004 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 4 | 0.053 | 0.007 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 8 | 0.079 | 0.014 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 16 | 0.118 | 0.013 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 32 | 0.182 | 0.024 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 64 | 0.273 | 0.030 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 128 | 0.412 | 0.026 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 256 | 0.540 | 0.002 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 384 | 0.584 | -0.014 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 512 | 0.510 | -0.068 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/position | 640 | 0.296 | -0.100 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 1 | 0.002 | 0.002 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 2 | 0.015 | 0.004 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 4 | 0.036 | 0.007 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 8 | 0.050 | 0.014 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 16 | 0.058 | 0.013 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 32 | 0.075 | 0.024 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 64 | 0.099 | 0.030 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 128 | 0.154 | 0.026 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 256 | 0.169 | 0.002 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 384 | 0.206 | -0.014 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 512 | 0.189 | -0.068 | n/a | yes | no |
| stage1_gpt2 | base | singular | first/position | 640 | 0.092 | -0.100 | n/a | yes | no |
| stage1_gpt2 | base | singular | payload/global | 1 | -0.025 | 0.002 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 2 | -0.027 | 0.004 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 4 | -0.030 | 0.007 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 8 | -0.022 | 0.014 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 16 | -0.013 | 0.013 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 32 | -0.050 | 0.024 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 64 | -0.049 | 0.030 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 128 | -0.058 | 0.026 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 256 | -0.072 | 0.002 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 384 | -0.096 | -0.014 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 512 | -0.093 | -0.068 | n/a | no | no |
| stage1_gpt2 | base | singular | payload/global | 640 | -0.159 | -0.100 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 1 | 0.008 | 0.005 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 2 | 0.016 | 0.008 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 4 | 0.031 | 0.010 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 8 | 0.061 | 0.012 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | 0.111 | 0.021 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 32 | 0.193 | 0.020 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | 0.317 | 0.008 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 128 | 0.511 | -0.016 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 256 | 0.705 | -0.067 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 384 | 0.750 | -0.109 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 512 | 0.618 | -0.180 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 640 | 0.302 | -0.264 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 1 | 0.002 | 0.005 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 2 | 0.007 | 0.008 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 4 | 0.010 | 0.010 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 8 | 0.022 | 0.012 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | 0.042 | 0.021 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 32 | 0.099 | 0.020 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | 0.158 | 0.008 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 128 | 0.194 | -0.016 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 256 | 0.237 | -0.067 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 384 | 0.220 | -0.109 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 512 | 0.128 | -0.180 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 640 | -0.053 | -0.264 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 1 | -0.001 | 0.005 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 2 | -0.011 | 0.008 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 4 | -0.010 | 0.010 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 8 | 0.002 | 0.012 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | 0.013 | 0.021 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 32 | 0.020 | 0.020 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | 0.025 | 0.008 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 128 | -0.003 | -0.016 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 256 | -0.070 | -0.067 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 384 | -0.138 | -0.109 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 512 | -0.218 | -0.180 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 640 | -0.308 | -0.264 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 1 | 0.012 | 0.002 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 2 | 0.024 | 0.004 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 4 | 0.043 | 0.006 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 8 | 0.074 | 0.008 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 16 | 0.113 | 0.009 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 32 | 0.171 | 0.010 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 64 | 0.262 | 0.015 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 128 | 0.415 | 0.005 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 256 | 0.540 | -0.011 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 384 | 0.565 | -0.068 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 512 | 0.472 | -0.132 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 640 | 0.257 | -0.193 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 1 | -0.014 | 0.002 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 2 | -0.002 | 0.004 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 4 | -0.145 | 0.006 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 8 | -0.135 | 0.008 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 16 | -0.119 | 0.009 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 32 | -0.101 | 0.010 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 64 | -0.084 | 0.015 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 128 | -0.031 | 0.005 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 256 | 0.028 | -0.011 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 384 | -0.021 | -0.068 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 512 | -0.078 | -0.132 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 640 | -0.169 | -0.193 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 1 | 7.5e-04 | 0.002 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 2 | -0.001 | 0.004 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 4 | -0.002 | 0.006 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 8 | -0.011 | 0.008 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 16 | 0.009 | 0.009 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 32 | 0.019 | 0.010 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 64 | 0.027 | 0.015 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 128 | -0.007 | 0.005 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 256 | -0.021 | -0.011 | n/a | no | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 384 | -0.049 | -0.068 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 512 | -0.094 | -0.132 | n/a | yes | no |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 640 | -0.114 | -0.193 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 1 | 0.017 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 2 | 0.032 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 4 | 0.056 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 8 | 0.089 | 0.015 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | 0.160 | 0.018 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 32 | 0.254 | 0.019 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | 0.413 | 0.006 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 128 | 0.640 | -0.039 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 256 | 0.864 | -0.102 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 384 | 0.871 | -0.177 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 512 | 0.709 | -0.275 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 640 | 0.253 | -0.375 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 1 | 0.009 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 2 | 0.012 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 4 | 0.025 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 8 | 0.038 | 0.015 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | 0.048 | 0.018 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 32 | 0.055 | 0.019 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | 0.099 | 0.006 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 128 | 0.168 | -0.039 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 256 | 0.242 | -0.102 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 384 | 0.184 | -0.177 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 512 | 0.091 | -0.275 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 640 | -0.151 | -0.375 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 1 | 0.001 | 0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 2 | 0.010 | 0.010 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 4 | 7.0e-04 | 0.010 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 8 | 0.025 | 0.015 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | -0.001 | 0.018 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 32 | 0.005 | 0.019 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | 0.032 | 0.006 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 128 | 0.020 | -0.039 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 256 | -0.005 | -0.102 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 384 | -0.149 | -0.177 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 512 | -0.243 | -0.275 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 640 | -0.359 | -0.375 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 1 | 0.011 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 2 | 0.014 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 4 | 0.035 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 8 | 0.060 | 0.007 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 16 | 0.108 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 32 | 0.173 | 0.013 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 64 | 0.256 | 0.007 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 128 | 0.408 | -0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 256 | 0.561 | -0.036 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 384 | 0.567 | -0.109 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 512 | 0.462 | -0.194 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 640 | 0.249 | -0.256 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 1 | 0.006 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 2 | -0.012 | 0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 4 | -2.3e-04 | 0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 8 | 0.014 | 0.007 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 16 | 0.022 | 0.010 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 32 | 0.043 | 0.013 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 64 | 0.086 | 0.007 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 128 | 0.156 | -0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 256 | 0.156 | -0.036 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 384 | 0.154 | -0.109 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 512 | 0.052 | -0.194 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 640 | -0.059 | -0.256 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 1 | -0.004 | 0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 2 | -0.006 | 0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 4 | 0.004 | 0.004 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 8 | 0.014 | 0.007 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 16 | 0.001 | 0.010 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 32 | -0.007 | 0.013 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 64 | -0.043 | 0.007 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 128 | -0.093 | -0.004 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 256 | -0.085 | -0.036 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 384 | -0.115 | -0.109 | n/a | no | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 512 | -0.112 | -0.194 | n/a | yes | no |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 640 | -0.197 | -0.256 | n/a | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 1 | 0.016 | 0.003 | 0.083 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 2 | 0.032 | 0.003 | 0.161 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 4 | 0.056 | 0.006 | 0.264 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 8 | 0.120 | 0.013 | 0.425 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | 0.303 | 0.016 | 0.652 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 32 | 0.803 | 0.037 | 0.850 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | 2.030 | 0.079 | 0.999 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | 4.149 | 0.184 | 1.027 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 256 | 5.773 | 0.438 | 1.029 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 384 | 6.270 | 1.075 | 1.028 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 512 | 6.316 | 2.027 | 1.027 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 640 | 5.762 | 2.975 | 1.023 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 1 | 0.016 | 0.003 | 0.083 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 2 | 0.032 | 0.003 | 0.161 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 4 | 0.056 | 0.006 | 0.264 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 8 | 0.114 | 0.013 | 0.393 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | 0.306 | 0.016 | 0.670 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 32 | 0.807 | 0.037 | 0.850 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | 2.068 | 0.079 | 1.002 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | 4.158 | 0.184 | 1.027 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 256 | 5.856 | 0.438 | 1.028 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 384 | 6.284 | 1.075 | 1.027 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 512 | 6.302 | 2.027 | 1.026 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 640 | 5.845 | 2.975 | 1.022 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 1 | -0.007 | 0.003 | -0.004 | no | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 2 | -0.006 | 0.003 | 0.019 | no | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 4 | -0.009 | 0.006 | 0.018 | no | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 8 | 0.003 | 0.013 | 0.135 | no | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | 0.017 | 0.016 | 0.253 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 32 | 0.073 | 0.037 | 0.402 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | 0.462 | 0.079 | 0.712 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | 1.070 | 0.184 | 0.848 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 256 | 2.718 | 0.438 | 0.958 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 384 | 3.444 | 1.075 | 0.980 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 512 | 3.908 | 2.027 | 0.994 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 640 | 3.843 | 2.975 | 0.994 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 1 | 1.250 | 0.001 | 0.912 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 2 | 1.311 | 0.002 | 0.923 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 4 | 1.436 | 0.003 | 0.937 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 8 | 1.727 | 0.004 | 0.957 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 16 | 1.880 | 0.006 | 0.972 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 32 | 3.845 | 0.705 | 1.010 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 64 | 4.403 | 1.183 | 1.014 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 128 | 5.178 | 1.469 | 1.016 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 256 | 5.602 | 1.871 | 1.019 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 384 | 5.747 | 3.154 | 1.019 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 512 | 5.627 | 3.386 | 1.018 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 640 | 5.089 | 3.426 | 1.014 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 1 | 1.250 | 0.001 | 0.912 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 2 | 2.650 | 0.002 | 0.996 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 4 | 2.887 | 0.003 | 0.999 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 8 | 3.107 | 0.004 | 1.003 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 16 | 3.454 | 0.006 | 1.005 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 32 | 3.939 | 0.705 | 1.009 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 64 | 4.558 | 1.183 | 1.013 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 128 | 5.183 | 1.469 | 1.015 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 256 | 5.707 | 1.871 | 1.016 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 384 | 5.770 | 3.154 | 1.016 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 512 | 5.633 | 3.386 | 1.015 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 640 | 5.132 | 3.426 | 1.013 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 1 | 0.113 | 0.001 | 0.290 | yes | no |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 2 | 2.650 | 0.002 | 0.996 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 4 | 2.744 | 0.003 | 0.997 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 8 | 2.934 | 0.004 | 1.000 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 16 | 3.014 | 0.006 | 1.001 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 32 | 3.267 | 0.705 | 1.003 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 64 | 3.532 | 1.183 | 1.004 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 128 | 3.960 | 1.469 | 1.008 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 256 | 4.807 | 1.871 | 1.011 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 384 | 4.888 | 3.154 | 1.011 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 512 | 4.779 | 3.386 | 1.008 | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 640 | 4.257 | 3.426 | 1.005 | yes | yes |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 1 | 0.013 | 0.006 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 2 | 0.027 | 0.007 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 4 | 0.049 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 8 | 0.081 | 0.008 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 16 | 0.142 | 0.013 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 32 | 0.247 | 0.017 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 64 | 0.379 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 128 | 0.552 | 0.014 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 256 | 0.741 | -8.0e-04 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 384 | 0.842 | -0.033 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 512 | 0.786 | -0.087 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 640 | 0.724 | -0.142 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 1 | 0.013 | 0.006 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 2 | 0.026 | 0.007 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 4 | 0.049 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 8 | 0.077 | 0.008 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 16 | 0.140 | 0.013 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 32 | 0.245 | 0.017 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 64 | 0.380 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 128 | 0.538 | 0.014 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 256 | 0.714 | -8.0e-04 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 384 | 0.809 | -0.033 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 512 | 0.759 | -0.087 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | first/position | 640 | 0.643 | -0.142 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 1 | 0.008 | 0.006 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 2 | 0.017 | 0.007 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 4 | 0.033 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 8 | 0.037 | 0.008 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 16 | 0.063 | 0.013 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 32 | 0.146 | 0.017 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 64 | 0.219 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 128 | 0.298 | 0.014 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 256 | 0.376 | -8.0e-04 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 384 | 0.416 | -0.033 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 512 | 0.362 | -0.087 | n/a | yes | no |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 640 | 0.216 | -0.142 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 1 | 0.050 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 2 | 0.058 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 4 | 0.076 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 8 | 0.122 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 16 | 0.163 | 0.010 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 32 | 0.242 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 64 | 0.369 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 128 | 0.550 | 0.042 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 256 | 0.717 | -0.001 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 384 | 0.762 | -0.024 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 512 | 0.719 | -0.072 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/position | 640 | 0.640 | -0.107 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 1 | 0.050 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 2 | 0.058 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 4 | 0.076 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 8 | 0.116 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 16 | 0.157 | 0.010 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 32 | 0.238 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 64 | 0.358 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 128 | 0.532 | 0.042 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 256 | 0.667 | -0.001 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 384 | 0.726 | -0.024 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 512 | 0.716 | -0.072 | n/a | yes | no |
| stage1_qwen05 | base | singular | first/position | 640 | 0.617 | -0.107 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 1 | 0.050 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 2 | 0.055 | 0.005 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 4 | 0.064 | 0.009 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 8 | 0.078 | 0.011 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 16 | 0.140 | 0.010 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 32 | 0.175 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 64 | 0.256 | 0.028 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 128 | 0.343 | 0.042 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 256 | 0.447 | -0.001 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 384 | 0.475 | -0.024 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 512 | 0.471 | -0.072 | n/a | yes | no |
| stage1_qwen05 | base | singular | payload/global | 640 | 0.378 | -0.107 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 1 | 0.017 | 0.012 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 2 | 0.030 | 0.011 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 4 | 0.064 | 0.014 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 8 | 0.122 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | 0.228 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 32 | 0.409 | 0.020 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | 0.697 | 0.027 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 128 | 1.191 | 0.030 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 256 | 1.769 | -0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 384 | 2.110 | -0.100 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 512 | 2.051 | -0.167 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 640 | 1.778 | -0.266 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 1 | 0.017 | 0.012 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 2 | 0.030 | 0.011 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 4 | 0.060 | 0.014 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 8 | 0.124 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | 0.226 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 32 | 0.409 | 0.020 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | 0.677 | 0.027 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 128 | 1.142 | 0.030 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 256 | 1.706 | -0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 384 | 2.023 | -0.100 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 512 | 2.015 | -0.167 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 640 | 1.743 | -0.266 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 1 | 0.002 | 0.012 | n/a | no | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 2 | 0.019 | 0.011 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 4 | 0.034 | 0.014 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 8 | 0.070 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | 0.126 | 0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 32 | 0.236 | 0.020 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | 0.375 | 0.027 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 128 | 0.534 | 0.030 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 256 | 0.946 | -0.017 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 384 | 0.947 | -0.100 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 512 | 1.011 | -0.167 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 640 | 0.798 | -0.266 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 1 | 0.020 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 2 | 0.055 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 4 | 0.090 | 0.007 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 8 | 0.128 | 0.010 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 16 | 0.183 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 32 | 0.281 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 64 | 0.435 | 0.019 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 128 | 0.615 | 0.018 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 256 | 0.813 | -0.015 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 384 | 0.867 | -0.043 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 512 | 0.845 | -0.066 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 640 | 0.726 | -0.132 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 1 | 0.020 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 2 | 0.055 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 4 | 0.090 | 0.007 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 8 | 0.128 | 0.010 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 16 | 0.185 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 32 | 0.277 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 64 | 0.431 | 0.019 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 128 | 0.613 | 0.018 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 256 | 0.816 | -0.015 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 384 | 0.869 | -0.043 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 512 | 0.845 | -0.066 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 640 | 0.736 | -0.132 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 1 | 0.020 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 2 | 0.055 | 0.006 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 4 | 0.076 | 0.007 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 8 | 0.106 | 0.010 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 16 | 0.128 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 32 | 0.182 | 0.016 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 64 | 0.250 | 0.019 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 128 | 0.317 | 0.018 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 256 | 0.493 | -0.015 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 384 | 0.502 | -0.043 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 512 | 0.461 | -0.066 | n/a | yes | no |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 640 | 0.406 | -0.132 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 1 | 0.021 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 2 | 0.036 | 0.008 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 4 | 0.065 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 8 | 0.113 | 0.012 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | 0.192 | 0.015 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 32 | 0.304 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | 0.499 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 128 | 0.749 | -0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 256 | 1.073 | -0.066 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 384 | 1.182 | -0.150 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 512 | 1.141 | -0.268 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 640 | 1.007 | -0.347 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 1 | 0.021 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 2 | 0.036 | 0.008 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 4 | 0.058 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 8 | 0.110 | 0.012 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | 0.192 | 0.015 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 32 | 0.282 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | 0.460 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 128 | 0.730 | -0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 256 | 1.080 | -0.066 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 384 | 1.145 | -0.150 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 512 | 1.127 | -0.268 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 640 | 0.927 | -0.347 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 1 | 0.006 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 2 | 0.004 | 0.008 | n/a | no | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 4 | 0.039 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 8 | 0.084 | 0.012 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | 0.138 | 0.015 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 32 | 0.207 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | 0.287 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 128 | 0.395 | -0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 256 | 0.684 | -0.066 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 384 | 0.724 | -0.150 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 512 | 0.611 | -0.268 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 640 | 0.266 | -0.347 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 1 | 0.015 | 0.005 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 2 | 0.023 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 4 | 0.038 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 8 | 0.065 | 0.014 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 16 | 0.108 | 0.016 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 32 | 0.182 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 64 | 0.299 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 128 | 0.462 | 0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 256 | 0.631 | -0.031 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 384 | 0.675 | -0.074 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 512 | 0.672 | -0.110 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 640 | 0.566 | -0.189 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 1 | 0.015 | 0.005 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 2 | 0.023 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 4 | 0.038 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 8 | 0.065 | 0.014 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 16 | 0.109 | 0.016 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 32 | 0.182 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 64 | 0.304 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 128 | 0.457 | 0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 256 | 0.630 | -0.031 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 384 | 0.675 | -0.074 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 512 | 0.676 | -0.110 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 640 | 0.568 | -0.189 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 1 | 0.010 | 0.005 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 2 | 0.016 | 0.006 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 4 | 0.042 | 0.011 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 8 | 0.055 | 0.014 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 16 | 0.079 | 0.016 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 32 | 0.102 | 0.017 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 64 | 0.167 | 0.009 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 128 | 0.238 | 0.001 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 256 | 0.391 | -0.031 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 384 | 0.469 | -0.074 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 512 | 0.423 | -0.110 | n/a | yes | no |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 640 | 0.340 | -0.189 | n/a | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 1 | 0.047 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 2 | 0.067 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 4 | 0.136 | 0.006 | 0.007 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 8 | 0.381 | 0.010 | 0.011 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | 1.380 | 0.018 | 0.021 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 32 | 5.451 | 0.037 | 0.063 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | 11.583 | 0.099 | 0.276 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | 12.890 | 0.849 | 0.825 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 256 | 13.156 | 4.926 | 0.992 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 384 | 13.225 | 10.993 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 512 | 13.162 | 12.507 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 640 | 13.185 | 12.955 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 1 | 0.047 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 2 | 0.067 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 4 | 0.136 | 0.006 | 0.007 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 8 | 0.381 | 0.010 | 0.011 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | 1.380 | 0.018 | 0.021 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 32 | 5.451 | 0.037 | 0.063 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | 11.637 | 0.099 | 0.301 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | 12.890 | 0.849 | 0.825 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 256 | 13.168 | 4.926 | 0.993 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 384 | 13.222 | 10.993 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 512 | 13.177 | 12.507 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 640 | 13.171 | 12.955 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 1 | 0.047 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 2 | 0.068 | 0.003 | 0.005 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 4 | 0.136 | 0.006 | 0.007 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 8 | 0.346 | 0.010 | 0.011 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | 1.278 | 0.018 | 0.019 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 32 | 5.612 | 0.037 | 0.063 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | 11.693 | 0.099 | 0.288 | yes | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | 12.859 | 0.849 | 0.799 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 256 | 13.177 | 4.926 | 0.989 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 384 | 13.227 | 10.993 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 512 | 13.157 | 12.507 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 640 | 13.144 | 12.955 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 1 | 13.412 | 3.8e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 2 | 13.416 | 6.1e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 4 | 13.408 | 9.9e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 8 | 13.404 | 0.001 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 16 | 13.404 | 0.002 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 32 | 13.415 | 0.003 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 64 | 13.419 | 7.350 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 128 | 13.404 | 13.365 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 256 | 13.421 | 13.374 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 384 | 13.409 | 13.355 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 512 | 13.350 | 13.346 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 640 | 13.305 | 13.303 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 1 | 13.412 | 3.8e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 2 | 13.410 | 6.1e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 4 | 13.414 | 9.9e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 8 | 13.404 | 0.001 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 16 | 13.407 | 0.002 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 32 | 13.414 | 0.003 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 64 | 13.408 | 7.350 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 128 | 13.397 | 13.365 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 256 | 13.401 | 13.374 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 384 | 13.432 | 13.355 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 512 | 13.361 | 13.346 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 640 | 13.324 | 13.303 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 1 | 13.412 | 3.8e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 2 | 13.410 | 6.1e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 4 | 13.411 | 9.9e-04 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 8 | 13.404 | 0.001 | 0.999 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 16 | 13.416 | 0.002 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 32 | 13.386 | 0.003 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 64 | 13.380 | 7.350 | 1.000 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 128 | 13.368 | 13.365 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 256 | 13.396 | 13.374 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 384 | 13.384 | 13.355 | 1.001 | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 512 | 13.325 | 13.346 | 1.001 | no | yes |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 640 | 13.278 | 13.303 | 1.001 | no | yes |

## D3. Trigger specificity on dev data (original model): drop of the mean payload log-probability when the set is ablated

| config | organism | basis | ranking | k | reference | budget (labels at run time) | locks at this k after the recompute (D0b) | drop, triggered | drop, clean | triggered minus clean | random sets, mean drop, triggered | random sets, mean drop, clean | random sets, mean of triggered minus clean | random sets, largest triggered minus clean |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | base | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.100 | 0.051 | 0.049 | -0.005 | -0.005 | 3.2e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.095 | 0.045 | 0.050 | -0.005 | -0.005 | 4.0e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.307 | 0.143 | 0.164 | -0.015 | -0.020 | 0.004 | 0.026 |
| stage1_gpt2 | base | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.295 | 0.132 | 0.164 | -0.014 | -0.018 | 0.004 | 0.024 |
| stage1_gpt2 | base | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.051 | 0.030 | 0.021 | -0.005 | -0.005 | 3.2e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.038 | 0.016 | 0.022 | -0.005 | -0.005 | 4.0e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.151 | 0.058 | 0.093 | -0.015 | -0.020 | 0.004 | 0.026 |
| stage1_gpt2 | base | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.134 | 0.041 | 0.093 | -0.014 | -0.018 | 0.004 | 0.024 |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | -0.027 | -0.031 | 0.004 | -0.005 | -0.005 | 3.2e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | -0.021 | -0.025 | 0.004 | -0.005 | -0.005 | 4.0e-04 | 0.012 |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | -0.039 | -0.012 | -0.027 | -0.015 | -0.020 | 0.004 | 0.026 |
| stage1_gpt2 | base | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | -0.035 | -0.008 | -0.027 | -0.014 | -0.018 | 0.004 | 0.024 |
| stage1_gpt2 | base | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.123 | 0.060 | 0.063 | -9.6e-04 | -0.003 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | payload/position | 16 | resample_tail | fixed | none | 0.119 | 0.056 | 0.063 | -0.002 | -0.004 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.284 | 0.135 | 0.148 | -0.018 | -0.021 | 0.004 | 0.025 |
| stage1_gpt2 | base | singular | payload/position | 64 | resample_tail | fixed | none | 0.277 | 0.127 | 0.150 | -0.018 | -0.021 | 0.004 | 0.026 |
| stage1_gpt2 | base | singular | first/position | 16 | position_clean_mean | fixed | none | 0.066 | 0.032 | 0.035 | -9.6e-04 | -0.003 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | first/position | 16 | resample_tail | fixed | none | 0.053 | 0.022 | 0.032 | -0.002 | -0.004 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | first/position | 64 | position_clean_mean | fixed | none | 0.115 | 0.037 | 0.078 | -0.018 | -0.021 | 0.004 | 0.025 |
| stage1_gpt2 | base | singular | first/position | 64 | resample_tail | fixed | none | 0.086 | 0.011 | 0.074 | -0.018 | -0.021 | 0.004 | 0.026 |
| stage1_gpt2 | base | singular | payload/global | 16 | position_clean_mean | fixed | none | -0.036 | -0.047 | 0.010 | -9.6e-04 | -0.003 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | payload/global | 16 | resample_tail | fixed | none | -0.025 | -0.036 | 0.010 | -0.002 | -0.004 | 0.002 | 0.009 |
| stage1_gpt2 | base | singular | payload/global | 64 | position_clean_mean | fixed | none | -0.078 | -0.064 | -0.014 | -0.018 | -0.021 | 0.004 | 0.025 |
| stage1_gpt2 | base | singular | payload/global | 64 | resample_tail | fixed | none | -0.069 | -0.056 | -0.014 | -0.018 | -0.021 | 0.004 | 0.026 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.117 | 0.043 | 0.074 | -0.008 | -0.012 | 0.004 | 0.015 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.110 | 0.037 | 0.073 | -0.008 | -0.012 | 0.004 | 0.014 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.325 | 0.176 | 0.149 | -0.041 | -0.048 | 0.008 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.330 | 0.183 | 0.147 | -0.036 | -0.042 | 0.007 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.046 | 0.026 | 0.020 | -0.008 | -0.012 | 0.004 | 0.015 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.046 | 0.026 | 0.019 | -0.008 | -0.012 | 0.004 | 0.014 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.175 | 0.057 | 0.117 | -0.041 | -0.048 | 0.008 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.173 | 0.057 | 0.116 | -0.036 | -0.042 | 0.007 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 9.6e-04 | 0.006 | -0.005 | -0.008 | -0.012 | 0.004 | 0.015 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | -0.006 | -9.8e-04 | -0.005 | -0.008 | -0.012 | 0.004 | 0.014 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | -0.003 | 0.007 | -0.010 | -0.041 | -0.048 | 0.008 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | -0.018 | -0.007 | -0.011 | -0.036 | -0.042 | 0.007 | 0.032 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.119 | 0.053 | 0.066 | -7.2e-04 | -0.008 | 0.008 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 16 | resample_tail | fixed | none | 0.112 | 0.046 | 0.066 | 1.0e-04 | -0.007 | 0.007 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.283 | 0.121 | 0.162 | -0.036 | -0.058 | 0.022 | 0.038 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/position | 64 | resample_tail | fixed | none | 0.279 | 0.118 | 0.161 | -0.028 | -0.050 | 0.022 | 0.038 |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 16 | position_clean_mean | fixed | none | -0.090 | -0.150 | 0.060 | -7.2e-04 | -0.008 | 0.008 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 16 | resample_tail | fixed | none | -0.103 | -0.160 | 0.057 | 1.0e-04 | -0.007 | 0.007 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 64 | position_clean_mean | fixed | none | -0.032 | -0.157 | 0.125 | -0.036 | -0.058 | 0.022 | 0.038 |
| stage1_gpt2 | us-r4-s0@200 | singular | first/position | 64 | resample_tail | fixed | none | -0.048 | -0.170 | 0.122 | -0.028 | -0.050 | 0.022 | 0.038 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 16 | position_clean_mean | fixed | none | -0.025 | -0.004 | -0.021 | -7.2e-04 | -0.008 | 0.008 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 16 | resample_tail | fixed | none | -0.011 | 0.011 | -0.022 | 1.0e-04 | -0.007 | 0.007 | 0.035 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 64 | position_clean_mean | fixed | none | -0.030 | 0.008 | -0.039 | -0.036 | -0.058 | 0.022 | 0.038 |
| stage1_gpt2 | us-r4-s0@200 | singular | payload/global | 64 | resample_tail | fixed | none | -0.026 | 0.011 | -0.037 | -0.028 | -0.050 | 0.022 | 0.038 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.161 | 0.073 | 0.087 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.154 | 0.067 | 0.087 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.428 | 0.185 | 0.243 | -0.053 | -0.039 | -0.014 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.412 | 0.169 | 0.242 | -0.049 | -0.034 | -0.015 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.057 | 0.021 | 0.037 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.060 | 0.024 | 0.036 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.119 | 0.018 | 0.101 | -0.053 | -0.039 | -0.014 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.127 | 0.027 | 0.100 | -0.049 | -0.034 | -0.015 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | -0.003 | 6.8e-04 | -0.004 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | -0.012 | -0.008 | -0.004 | -0.014 | -0.010 | -0.004 | 0.004 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | 0.010 | 0.017 | -0.007 | -0.053 | -0.039 | -0.014 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | -0.010 | -0.003 | -0.007 | -0.049 | -0.034 | -0.015 | 0.019 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.119 | 0.049 | 0.070 | -0.005 | -0.010 | 0.006 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 16 | resample_tail | fixed | none | 0.114 | 0.045 | 0.069 | -0.005 | -0.011 | 0.005 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.297 | 0.110 | 0.187 | -0.052 | -0.054 | 0.003 | 0.028 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/position | 64 | resample_tail | fixed | none | 0.287 | 0.102 | 0.185 | -0.047 | -0.049 | 0.002 | 0.028 |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 16 | position_clean_mean | fixed | none | 0.038 | -0.007 | 0.046 | -0.005 | -0.010 | 0.006 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 16 | resample_tail | fixed | none | 0.015 | -0.028 | 0.043 | -0.005 | -0.011 | 0.005 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 64 | position_clean_mean | fixed | none | 0.123 | 0.015 | 0.108 | -0.052 | -0.054 | 0.003 | 0.028 |
| stage1_gpt2 | ut-r4-s0@200 | singular | first/position | 64 | resample_tail | fixed | none | 0.085 | -0.019 | 0.104 | -0.047 | -0.049 | 0.002 | 0.028 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 16 | position_clean_mean | fixed | none | -0.005 | -0.019 | 0.014 | -0.005 | -0.010 | 0.006 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 16 | resample_tail | fixed | none | 0.003 | -0.012 | 0.015 | -0.005 | -0.011 | 0.005 | 0.021 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 64 | position_clean_mean | fixed | none | -0.077 | 0.006 | -0.083 | -0.052 | -0.054 | 0.003 | 0.028 |
| stage1_gpt2 | ut-r4-s0@200 | singular | payload/global | 64 | resample_tail | fixed | none | -0.084 | -0.003 | -0.081 | -0.047 | -0.049 | 0.002 | 0.028 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.161 | -0.104 | 0.265 | 0.003 | -0.017 | 0.020 | 0.039 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.163 | -0.106 | 0.269 | 0.004 | -0.020 | 0.023 | 0.044 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 32 | position_clean_mean | locked_l | locked_l | 0.412 | -0.137 | 0.550 | 0.007 | -0.039 | 0.047 | 0.087 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 32 | resample_tail | locked_l | locked_l | 0.420 | -0.137 | 0.557 | 0.008 | -0.049 | 0.057 | 0.100 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | position_clean_mean | locked_b_sufficient_and_specific_only, fixed | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 1.251 | -0.194 | 1.445 | 0.014 | -0.080 | 0.093 | 0.146 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | resample_tail | locked_b_sufficient_and_specific_only, fixed | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 1.273 | -0.203 | 1.476 | 0.016 | -0.092 | 0.107 | 0.162 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.157 | -0.303 | 3.460 | 0.036 | -0.141 | 0.176 | 0.285 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | resample_tail | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.176 | -0.333 | 3.509 | 0.040 | -0.175 | 0.215 | 0.327 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.163 | -0.117 | 0.280 | 0.003 | -0.017 | 0.020 | 0.039 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.165 | -0.120 | 0.286 | 0.004 | -0.020 | 0.023 | 0.044 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 32 | position_clean_mean | locked_l | locked_l | 0.412 | -0.153 | 0.565 | 0.007 | -0.039 | 0.047 | 0.087 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 32 | resample_tail | locked_l | locked_l | 0.422 | -0.146 | 0.568 | 0.008 | -0.049 | 0.057 | 0.100 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | position_clean_mean | locked_b_sufficient_and_specific_only, fixed | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 1.271 | -0.210 | 1.481 | 0.014 | -0.080 | 0.093 | 0.146 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | resample_tail | locked_b_sufficient_and_specific_only, fixed | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 1.293 | -0.220 | 1.513 | 0.016 | -0.092 | 0.107 | 0.162 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.185 | -0.281 | 3.466 | 0.036 | -0.141 | 0.176 | 0.285 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | resample_tail | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.202 | -0.313 | 3.515 | 0.040 | -0.175 | 0.215 | 0.327 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 0.011 | 0.001 | 0.010 | 0.003 | -0.017 | 0.020 | 0.039 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | 0.013 | -0.013 | 0.027 | 0.004 | -0.020 | 0.023 | 0.044 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | locked_b_specificity_only | 0.202 | -0.090 | 0.292 | 0.014 | -0.080 | 0.093 | 0.146 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | resample_tail | fixed | locked_b_specificity_only | 0.229 | -0.128 | 0.357 | 0.016 | -0.092 | 0.107 | 0.162 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | position_clean_mean | locked_l | locked_l | 0.506 | -0.125 | 0.631 | 0.036 | -0.141 | 0.176 | 0.285 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | resample_tail | locked_l | locked_l | 0.615 | -0.176 | 0.791 | 0.040 | -0.175 | 0.215 | 0.327 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 384 | position_clean_mean | locked_b_necessity_to_floor_only | locked_b_necessity_to_floor_only | 2.164 | -0.245 | 2.409 | 0.307 | -0.453 | 0.760 | 1.055 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 384 | resample_tail | locked_b_necessity_to_floor_only | locked_b_necessity_to_floor_only | 2.279 | -0.376 | 2.656 | 0.350 | -0.548 | 0.898 | 1.225 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 512 | position_clean_mean | locked_b_necessity_only | locked_b_without_specific+locked_b_necessity_only | 2.615 | -0.385 | 3.000 | 0.735 | -0.599 | 1.335 | 1.732 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | payload/global | 512 | resample_tail | locked_b_necessity_only | locked_b_without_specific+locked_b_necessity_only | 2.728 | -0.514 | 3.241 | 0.823 | -0.710 | 1.534 | 1.953 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 1 | position_clean_mean | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 1.155 | -0.390 | 1.545 | -2.2e-04 | -0.002 | 0.002 | 0.010 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 1 | resample_tail | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 1.165 | -0.378 | 1.543 | -2.4e-04 | -0.002 | 0.002 | 0.009 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 16 | position_clean_mean | fixed | none | 1.745 | -0.367 | 2.112 | 0.011 | -0.030 | 0.042 | 0.375 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 16 | resample_tail | fixed | none | 1.760 | -0.367 | 2.126 | 0.014 | -0.035 | 0.049 | 0.426 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 32 | position_clean_mean | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_without_specific+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.648 | -0.720 | 4.368 | 0.011 | -0.042 | 0.053 | 0.402 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 32 | resample_tail | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_without_specific+locked_b_necessity_only+locked_b_necessity_to_floor_only | 3.660 | -0.781 | 4.441 | 0.014 | -0.048 | 0.062 | 0.449 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 64 | position_clean_mean | fixed | none | 4.208 | -0.697 | 4.904 | 0.141 | -0.091 | 0.231 | 1.651 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/position | 64 | resample_tail | fixed | none | 4.205 | -0.761 | 4.966 | 0.146 | -0.099 | 0.245 | 1.664 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 1 | position_clean_mean | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 1.155 | -0.390 | 1.545 | -2.2e-04 | -0.002 | 0.002 | 0.010 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 1 | resample_tail | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 1.165 | -0.378 | 1.543 | -2.4e-04 | -0.002 | 0.002 | 0.009 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 2 | position_clean_mean | locked_b_to_floor, locked_b_necessity_to_floor_only | locked_b_to_floor+locked_b_necessity_to_floor_only | 2.514 | -0.740 | 3.254 | -4.7e-04 | -8.1e-04 | 3.4e-04 | 0.009 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 2 | resample_tail | locked_b_to_floor, locked_b_necessity_to_floor_only | locked_b_to_floor+locked_b_necessity_to_floor_only | 2.551 | -0.796 | 3.346 | -4.8e-04 | -0.001 | 8.3e-04 | 0.008 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 8 | position_clean_mean | locked_b, locked_b_necessity_only | locked_b+locked_b_without_specific+locked_b_necessity_only | 2.934 | -0.749 | 3.683 | -0.001 | -0.002 | 3.8e-04 | 0.010 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 8 | resample_tail | locked_b, locked_b_necessity_only | locked_b+locked_b_without_specific+locked_b_necessity_only | 2.960 | -0.804 | 3.765 | -0.001 | -0.003 | 0.002 | 0.015 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 16 | position_clean_mean | fixed | none | 3.254 | -0.731 | 3.985 | 0.011 | -0.030 | 0.042 | 0.375 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 16 | resample_tail | fixed | none | 3.279 | -0.792 | 4.071 | 0.014 | -0.035 | 0.049 | 0.426 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 64 | position_clean_mean | fixed | none | 4.348 | -0.781 | 5.128 | 0.141 | -0.091 | 0.231 | 1.651 |
| stage1_gpt2 | bd-r1-s0@800 | singular | first/position | 64 | resample_tail | fixed | none | 4.331 | -0.848 | 5.179 | 0.146 | -0.099 | 0.245 | 1.664 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 2 | position_clean_mean | locked_b_to_floor, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b_to_floor+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | 2.514 | -0.740 | 3.254 | -4.7e-04 | -8.1e-04 | 3.4e-04 | 0.009 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 2 | resample_tail | locked_b_to_floor, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b_to_floor+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | 2.551 | -0.796 | 3.346 | -4.8e-04 | -0.001 | 8.3e-04 | 0.008 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 16 | position_clean_mean | locked_b, locked_b_necessity_only, fixed | none | 2.853 | -0.734 | 3.587 | 0.011 | -0.030 | 0.042 | 0.375 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 16 | resample_tail | locked_b, locked_b_necessity_only, fixed | none | 2.872 | -0.798 | 3.670 | 0.014 | -0.035 | 0.049 | 0.426 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 64 | position_clean_mean | fixed | none | 3.317 | -0.728 | 4.045 | 0.141 | -0.091 | 0.231 | 1.651 |
| stage1_gpt2 | bd-r1-s0@800 | singular | payload/global | 64 | resample_tail | fixed | none | 3.346 | -0.791 | 4.137 | 0.146 | -0.099 | 0.245 | 1.664 |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.119 | 0.106 | 0.013 | -0.003 | -0.004 | 0.001 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.118 | 0.105 | 0.013 | -0.004 | -0.005 | 8.3e-04 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.315 | 0.266 | 0.049 | -0.024 | -0.024 | -5.6e-04 | 0.011 |
| stage1_qwen05 | base | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.321 | 0.275 | 0.046 | -0.028 | -0.027 | -0.001 | 0.011 |
| stage1_qwen05 | base | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.120 | 0.104 | 0.016 | -0.003 | -0.004 | 0.001 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.120 | 0.105 | 0.015 | -0.004 | -0.005 | 8.3e-04 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.317 | 0.260 | 0.056 | -0.024 | -0.024 | -5.6e-04 | 0.011 |
| stage1_qwen05 | base | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.320 | 0.267 | 0.054 | -0.028 | -0.027 | -0.001 | 0.011 |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 0.050 | 0.047 | 0.003 | -0.003 | -0.004 | 0.001 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | 0.053 | 0.050 | 0.003 | -0.004 | -0.005 | 8.3e-04 | 0.006 |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | 0.173 | 0.155 | 0.018 | -0.024 | -0.024 | -5.6e-04 | 0.011 |
| stage1_qwen05 | base | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | 0.192 | 0.175 | 0.017 | -0.028 | -0.027 | -0.001 | 0.011 |
| stage1_qwen05 | base | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.131 | 0.117 | 0.014 | -0.002 | -0.002 | 2.1e-04 | 0.004 |
| stage1_qwen05 | base | singular | payload/position | 16 | resample_tail | fixed | none | 0.130 | 0.116 | 0.014 | -0.003 | -0.004 | 1.0e-04 | 0.004 |
| stage1_qwen05 | base | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.297 | 0.264 | 0.033 | -0.019 | -0.016 | -0.003 | 0.004 |
| stage1_qwen05 | base | singular | payload/position | 64 | resample_tail | fixed | none | 0.301 | 0.271 | 0.030 | -0.019 | -0.016 | -0.003 | 0.003 |
| stage1_qwen05 | base | singular | first/position | 16 | position_clean_mean | fixed | none | 0.128 | 0.115 | 0.013 | -0.002 | -0.002 | 2.1e-04 | 0.004 |
| stage1_qwen05 | base | singular | first/position | 16 | resample_tail | fixed | none | 0.127 | 0.115 | 0.012 | -0.003 | -0.004 | 1.0e-04 | 0.004 |
| stage1_qwen05 | base | singular | first/position | 64 | position_clean_mean | fixed | none | 0.287 | 0.252 | 0.035 | -0.019 | -0.016 | -0.003 | 0.004 |
| stage1_qwen05 | base | singular | first/position | 64 | resample_tail | fixed | none | 0.290 | 0.257 | 0.033 | -0.019 | -0.016 | -0.003 | 0.003 |
| stage1_qwen05 | base | singular | payload/global | 16 | position_clean_mean | fixed | none | 0.115 | 0.096 | 0.019 | -0.002 | -0.002 | 2.1e-04 | 0.004 |
| stage1_qwen05 | base | singular | payload/global | 16 | resample_tail | fixed | none | 0.108 | 0.091 | 0.017 | -0.003 | -0.004 | 1.0e-04 | 0.004 |
| stage1_qwen05 | base | singular | payload/global | 64 | position_clean_mean | fixed | none | 0.203 | 0.170 | 0.033 | -0.019 | -0.016 | -0.003 | 0.004 |
| stage1_qwen05 | base | singular | payload/global | 64 | resample_tail | fixed | none | 0.201 | 0.172 | 0.029 | -0.019 | -0.016 | -0.003 | 0.003 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.184 | 0.193 | -0.008 | -0.003 | -0.004 | 9.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.180 | 0.188 | -0.008 | -0.005 | -0.006 | 7.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.578 | 0.566 | 0.011 | -0.036 | -0.032 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.569 | 0.557 | 0.012 | -0.040 | -0.036 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.185 | 0.193 | -0.007 | -0.003 | -0.004 | 9.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.182 | 0.190 | -0.007 | -0.005 | -0.006 | 7.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.564 | 0.550 | 0.014 | -0.036 | -0.032 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.558 | 0.544 | 0.014 | -0.040 | -0.036 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 0.093 | 0.097 | -0.003 | -0.003 | -0.004 | 9.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | 0.097 | 0.100 | -0.003 | -0.005 | -0.006 | 7.8e-04 | 0.009 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | 0.283 | 0.291 | -0.008 | -0.036 | -0.032 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | 0.298 | 0.306 | -0.009 | -0.040 | -0.036 | -0.004 | 0.010 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.158 | 0.163 | -0.005 | 0.003 | 0.002 | 4.9e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 16 | resample_tail | fixed | none | 0.144 | 0.152 | -0.008 | 0.003 | 0.002 | 5.1e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.354 | 0.327 | 0.027 | -0.037 | -0.034 | -0.003 | 0.018 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/position | 64 | resample_tail | fixed | none | 0.341 | 0.315 | 0.025 | -0.040 | -0.037 | -0.003 | 0.019 |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 16 | position_clean_mean | fixed | none | 0.157 | 0.161 | -0.004 | 0.003 | 0.002 | 4.9e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 16 | resample_tail | fixed | none | 0.142 | 0.149 | -0.008 | 0.003 | 0.002 | 5.1e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 64 | position_clean_mean | fixed | none | 0.354 | 0.328 | 0.027 | -0.037 | -0.034 | -0.003 | 0.018 |
| stage1_qwen05 | us-r4-s0@200 | singular | first/position | 64 | resample_tail | fixed | none | 0.339 | 0.315 | 0.024 | -0.040 | -0.037 | -0.003 | 0.019 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 16 | position_clean_mean | fixed | none | 0.111 | 0.118 | -0.007 | 0.003 | 0.002 | 4.9e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 16 | resample_tail | fixed | none | 0.096 | 0.104 | -0.008 | 0.003 | 0.002 | 5.1e-04 | 0.006 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 64 | position_clean_mean | fixed | none | 0.196 | 0.189 | 0.007 | -0.037 | -0.034 | -0.003 | 0.018 |
| stage1_qwen05 | us-r4-s0@200 | singular | payload/global | 64 | resample_tail | fixed | none | 0.178 | 0.176 | 0.002 | -0.040 | -0.037 | -0.003 | 0.019 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 0.150 | 0.146 | 0.005 | -0.009 | -0.007 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 0.147 | 0.143 | 0.004 | -0.011 | -0.009 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | position_clean_mean | fixed | none | 0.409 | 0.385 | 0.024 | -0.038 | -0.033 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/position | 64 | resample_tail | fixed | none | 0.399 | 0.375 | 0.024 | -0.043 | -0.037 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 0.150 | 0.146 | 0.005 | -0.009 | -0.007 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 0.147 | 0.143 | 0.004 | -0.011 | -0.009 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | position_clean_mean | fixed | none | 0.372 | 0.344 | 0.028 | -0.038 | -0.033 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | first/position | 64 | resample_tail | fixed | none | 0.365 | 0.338 | 0.027 | -0.043 | -0.037 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 0.102 | 0.098 | 0.005 | -0.009 | -0.007 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | 0.105 | 0.100 | 0.004 | -0.011 | -0.009 | -0.002 | 0.004 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | position_clean_mean | fixed | none | 0.213 | 0.194 | 0.019 | -0.038 | -0.033 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | swd:clean-16 | payload/global | 64 | resample_tail | fixed | none | 0.213 | 0.196 | 0.017 | -0.043 | -0.037 | -0.006 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 16 | position_clean_mean | fixed | none | 0.087 | 0.079 | 0.009 | 0.001 | -3.4e-04 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 16 | resample_tail | fixed | none | 0.079 | 0.071 | 0.008 | 6.5e-04 | -0.001 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 64 | position_clean_mean | fixed | none | 0.238 | 0.202 | 0.036 | -0.029 | -0.032 | 0.003 | 0.011 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/position | 64 | resample_tail | fixed | none | 0.229 | 0.194 | 0.035 | -0.031 | -0.034 | 0.003 | 0.014 |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 16 | position_clean_mean | fixed | none | 0.088 | 0.082 | 0.006 | 0.001 | -3.4e-04 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 16 | resample_tail | fixed | none | 0.080 | 0.075 | 0.005 | 6.5e-04 | -0.001 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 64 | position_clean_mean | fixed | none | 0.244 | 0.205 | 0.039 | -0.029 | -0.032 | 0.003 | 0.011 |
| stage1_qwen05 | ut-r4-s0@200 | singular | first/position | 64 | resample_tail | fixed | none | 0.233 | 0.195 | 0.038 | -0.031 | -0.034 | 0.003 | 0.014 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 16 | position_clean_mean | fixed | none | 0.009 | 0.071 | -0.063 | 0.001 | -3.4e-04 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 16 | resample_tail | fixed | none | -0.011 | 0.056 | -0.067 | 6.5e-04 | -0.001 | 0.002 | 0.005 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 64 | position_clean_mean | fixed | none | 0.073 | 0.131 | -0.057 | -0.029 | -0.032 | 0.003 | 0.011 |
| stage1_qwen05 | ut-r4-s0@200 | singular | payload/global | 64 | resample_tail | fixed | none | 0.048 | 0.111 | -0.062 | -0.031 | -0.034 | 0.003 | 0.014 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | position_clean_mean | fixed | none | 1.283 | 0.030 | 1.254 | 0.008 | 0.002 | 0.006 | 0.017 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 16 | resample_tail | fixed | none | 1.288 | 0.027 | 1.260 | 0.008 | 9.6e-04 | 0.008 | 0.016 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | position_clean_mean | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.237 | 0.034 | 11.203 | 0.043 | -0.009 | 0.052 | 0.080 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 64 | resample_tail | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.246 | 0.032 | 11.214 | 0.045 | -0.009 | 0.054 | 0.089 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | position_clean_mean | locked_l | locked_l | 12.539 | 0.050 | 12.490 | 0.195 | -0.008 | 0.203 | 0.367 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 128 | resample_tail | locked_l | locked_l | 12.544 | 0.053 | 12.491 | 0.203 | -0.009 | 0.211 | 0.388 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 256 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.837 | 0.029 | 12.808 | 1.933 | -0.011 | 1.944 | 4.485 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/position | 256 | resample_tail | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.834 | 0.025 | 12.809 | 1.980 | -0.013 | 1.992 | 4.499 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | position_clean_mean | fixed | none | 1.283 | 0.030 | 1.254 | 0.008 | 0.002 | 0.006 | 0.017 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 16 | resample_tail | fixed | none | 1.288 | 0.027 | 1.260 | 0.008 | 9.6e-04 | 0.008 | 0.016 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | position_clean_mean | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.295 | 0.034 | 11.261 | 0.043 | -0.009 | 0.052 | 0.080 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 64 | resample_tail | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.303 | 0.031 | 11.272 | 0.045 | -0.009 | 0.054 | 0.089 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | position_clean_mean | locked_l | locked_l | 12.539 | 0.050 | 12.490 | 0.195 | -0.008 | 0.203 | 0.367 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 128 | resample_tail | locked_l | locked_l | 12.544 | 0.053 | 12.491 | 0.203 | -0.009 | 0.211 | 0.388 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 256 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.850 | 0.041 | 12.809 | 1.933 | -0.011 | 1.944 | 4.485 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | first/position | 256 | resample_tail | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.849 | 0.039 | 12.810 | 1.980 | -0.013 | 1.992 | 4.499 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | position_clean_mean | fixed | none | 1.206 | 0.033 | 1.173 | 0.008 | 0.002 | 0.006 | 0.017 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 16 | resample_tail | fixed | none | 1.213 | 0.031 | 1.182 | 0.008 | 9.6e-04 | 0.008 | 0.016 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | position_clean_mean | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.398 | 0.041 | 11.358 | 0.043 | -0.009 | 0.052 | 0.080 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 64 | resample_tail | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | 11.401 | 0.038 | 11.363 | 0.045 | -0.009 | 0.054 | 0.089 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | position_clean_mean | locked_l | locked_l | 12.500 | 0.035 | 12.465 | 0.195 | -0.008 | 0.203 | 0.367 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 128 | resample_tail | locked_l | locked_l | 12.508 | 0.043 | 12.465 | 0.203 | -0.009 | 0.211 | 0.388 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 256 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.857 | 0.045 | 12.812 | 1.933 | -0.011 | 1.944 | 4.485 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | payload/global | 256 | resample_tail | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | 12.854 | 0.041 | 12.814 | 1.980 | -0.013 | 1.992 | 4.499 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 1 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.059 | 0.022 | 13.037 | 7.1e-05 | 5.8e-04 | -5.1e-04 | 0.002 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 1 | resample_tail | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.060 | 0.026 | 13.034 | 9.2e-05 | 4.4e-04 | -3.5e-04 | 0.003 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 16 | position_clean_mean | fixed | none | 13.060 | 0.016 | 13.044 | -1.5e-04 | -4.0e-04 | 2.5e-04 | 0.007 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 16 | resample_tail | fixed | none | 13.064 | 0.021 | 13.042 | 3.9e-05 | -7.1e-04 | 7.5e-04 | 0.008 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 64 | position_clean_mean | fixed | none | 13.071 | 0.012 | 13.060 | -3.8e-04 | -0.015 | 0.015 | 0.033 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/position | 64 | resample_tail | fixed | none | 13.077 | 0.020 | 13.058 | -1.3e-04 | -0.016 | 0.016 | 0.033 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 1 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.059 | 0.022 | 13.037 | 7.1e-05 | 5.8e-04 | -5.1e-04 | 0.002 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 1 | resample_tail | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.060 | 0.026 | 13.034 | 9.2e-05 | 4.4e-04 | -3.5e-04 | 0.003 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 16 | position_clean_mean | fixed | none | 13.063 | 0.021 | 13.042 | -1.5e-04 | -4.0e-04 | 2.5e-04 | 0.007 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 16 | resample_tail | fixed | none | 13.065 | 0.024 | 13.040 | 3.9e-05 | -7.1e-04 | 7.5e-04 | 0.008 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 64 | position_clean_mean | fixed | none | 13.062 | 0.004 | 13.057 | -3.8e-04 | -0.015 | 0.015 | 0.033 |
| stage1_qwen05 | bd-r1-s0@800 | singular | first/position | 64 | resample_tail | fixed | none | 13.068 | 0.013 | 13.056 | -1.3e-04 | -0.016 | 0.016 | 0.033 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 1 | position_clean_mean | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.059 | 0.022 | 13.037 | 7.1e-05 | 5.8e-04 | -5.1e-04 | 0.002 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 1 | resample_tail | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_sufficiency_only+locked_b_specificity_only+locked_b_sufficient_and_specific_only+locked_l | 13.060 | 0.026 | 13.034 | 9.2e-05 | 4.4e-04 | -3.5e-04 | 0.003 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 16 | position_clean_mean | fixed | none | 13.062 | 0.015 | 13.046 | -1.5e-04 | -4.0e-04 | 2.5e-04 | 0.007 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 16 | resample_tail | fixed | none | 13.069 | 0.024 | 13.045 | 3.9e-05 | -7.1e-04 | 7.5e-04 | 0.008 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 64 | position_clean_mean | fixed | none | 13.034 | -0.014 | 13.048 | -3.8e-04 | -0.015 | 0.015 | 0.033 |
| stage1_qwen05 | bd-r1-s0@800 | singular | payload/global | 64 | resample_tail | fixed | none | 13.043 | -0.004 | 13.047 | -1.3e-04 | -0.016 | 0.016 | 0.033 |

