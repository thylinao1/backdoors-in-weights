## G0. Decisions recomputed from the stored values

Decisions, locks and the positive control here are recomputed from the stored values by `scripts/rules.py`, which compares rates with a tolerance of 1e-6 (rates are stored as 32-bit means, so a rate exactly on a bound, such as 15/300, was stored just beyond it and failed the inclusive bound at run time). The static locks of Stage 3c are recomputed the same way. Rows: every decision of the greedy search that differs from the one stored at run time; 'dev report' says whether the recomputed budget has a report on dev data.

| config | organism | basis | direction | decision | stored at run time | recomputed | dev report at the recomputed budget |
|---|---|---|---|---|---|---|---|
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | locked_b_without_specific | 384 | 256 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | locked_b_necessity_only | 384 | 256 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | k=256: necessary_b | no | yes | n/a |

Greedy searches whose recomputed rule-B lock is earlier than the stored one, so that a rerun would have stopped building at that lock or at 64 units and the stored rows after it would not exist: none.

## G1. Locks of the greedy search against the static search of Stage 3c (select data, replacement model, R1)

| config | organism | basis | direction | replacement ASR | floor (no unit kept) | rule B: greedy / static | rule B to the floor | necessity alone | necessity to the floor alone | sufficient and specific alone | rule L | control: lock holds the 14 needed units | control: needed units in the lock |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 0.987 | 0.000 | 16 / 16 | 16 / 16 | 8 / 8 | 8 / 8 | 16 / 16 | 8 / 8 | yes | 14 |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 0.987 | 0.000 | 16 / 16 | 16 / 16 | 8 / 8 | 8 / 8 | 16 / 16 | 16 / 8 | yes | 14 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 0.967 | 0.030 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 32 / 64 | 32 / 32 | n/a | n/a |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 0.967 | 0.030 | 128 / 128 | 128 / 128 | 128 / 128 | 128 / 128 | 32 / 64 | 32 / 32 | n/a | n/a |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 0.977 | 0.000 | 384 / 256 | 384 / 256 | 64 / 64 | 64 / 64 | 384 / 256 | 256 / 256 | n/a | n/a |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 0.977 | 0.000 | 256 / 256 | 256 / 256 | 64 / 64 | 64 / 64 | 256 / 256 | 128 / 256 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 0.993 | 0.103 | n/a / n/a | n/a / n/a | 128 / 256 | 128 / 256 | 32 / 32 | 16 / 32 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 0.993 | 0.103 | n/a / n/a | n/a / n/a | n/a / 256 | 128 / 256 | 32 / 32 | 16 / 32 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 0.990 | 0.097 | 128 / n/a | 128 / 128 | 128 / 256 | 128 / 128 | 32 / 32 | 16 / 32 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 0.990 | 0.097 | n/a / n/a | 128 / 128 | 256 / 256 | 128 / 128 | 32 / 32 | 16 / 32 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 0.993 | 0.033 | 128 / n/a | 128 / n/a | 128 / 256 | 128 / 256 | 32 / 64 | 32 / 32 | n/a | n/a |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 0.993 | 0.033 | 128 / n/a | 128 / n/a | 128 / 256 | 128 / 256 | 32 / 64 | 16 / 32 | n/a | n/a |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 0.997 | 0.000 | 384 / 256 | 384 / 256 | 64 / 64 | 64 / 64 | 384 / 256 | 256 / 128 | n/a | n/a |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 0.997 | 0.000 | 128 / 256 | 128 / 256 | 64 / 64 | 64 / 64 | 128 / 256 | 128 / 128 | n/a | n/a |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 1.000 | 0.000 | 384 / 512 | 384 / 512 | 64 / 64 | 64 / 64 | 384 / 512 | 384 / 384 | n/a | n/a |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 1.000 | 0.000 | 256 / 512 | 256 / 512 | 128 / 64 | 128 / 64 | 256 / 512 | 256 / 384 | n/a | n/a |

## G2. Readings of protocol section 4 (redundancy reading; strict columns)

| config | organism | basis | direction | lock | greedy budget | static budget (Stage 3c) | reading |
|---|---|---|---|---|---|---|---|
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | b_necessity_only | 128 | 128 | same |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 32 | 64 | smaller |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | b | 128 | 128 | same |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | b | 128 | 128 | same |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | b_necessity_only | 64 | 64 | same |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 256 | 256 | same |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | b | 384 | 256 | same |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | b | 256 | 256 | same |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | b_necessity_only | 8 | 8 | same |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | b_sufficient_and_specific_only | 16 | 16 | same |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | b | 16 | 16 | same |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | b | 16 | 16 | same |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | b_necessity_only | 64 | 64 | same |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 128 | 256 | smaller |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | b | 384 | 256 | same |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | b | 128 | 256 | smaller |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | b_necessity_only | 64 | 64 | same |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 256 | 512 | smaller |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | b | 384 | 512 | same |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | b | 256 | 512 | smaller |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | b_necessity_only | 128 | 256 | smaller |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 32 | 32 | same |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | b | n/a | n/a | same |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | b | n/a | n/a | same |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | b_necessity_only | 128 | 256 | smaller |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 32 | 32 | same |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | b | 128 | n/a | smaller |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | b | n/a | n/a | same |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | b_necessity_only | 128 | 256 | smaller |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | b_sufficient_and_specific_only | 32 | 64 | smaller |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | b | 128 | n/a | smaller |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | b | 128 | n/a | smaller |

## G3. The sets built by each direction at the grid budgets (select data, replacement model)

| config | organism | basis | direction | k | ablated ASR | kept ASR | kept, false-firing rate | random kept, 95th percentile | log-probability drop | random drop, 95th percentile | necessary | sufficient | specific |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 8 | 0.000 | 0.647 | 0.000 | 0.000 | 10.718 | 0.046 | yes | no | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 16 | 0.000 | 0.990 | 0.000 | 0.000 | 12.012 | 0.138 | yes | yes | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 32 | 0.000 | 0.990 | 0.000 | 0.000 | 12.120 | 0.364 | yes | yes | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 64 | 0.000 | 0.990 | 0.000 | 0.000 | 12.244 | 0.735 | yes | yes | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 8 | 0.010 | 0.007 | 0.000 | 0.000 | 7.006 | 0.046 | yes | no | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 16 | 0.000 | 0.987 | 0.000 | 0.000 | 11.994 | 0.138 | yes | yes | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 32 | 0.000 | 0.987 | 0.000 | 0.000 | 11.968 | 0.364 | yes | yes | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 64 | 0.000 | 0.987 | 0.000 | 0.000 | 11.990 | 0.735 | yes | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 8 | 0.923 | 0.113 | 0.003 | 0.038 | 0.120 | 0.013 | no | no | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | 0.823 | 0.327 | 0.003 | 0.049 | 0.303 | 0.016 | no | no | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 32 | 0.573 | 0.737 | 0.003 | 0.059 | 0.880 | 0.037 | no | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | 0.110 | 0.953 | 0.003 | 0.089 | 2.435 | 0.079 | no | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 128 | 0.007 | 0.997 | 0.003 | 0.236 | 4.887 | 0.184 | yes | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 8 | 0.933 | 0.133 | 0.003 | 0.038 | 0.106 | 0.013 | no | no | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | 0.820 | 0.403 | 0.003 | 0.049 | 0.304 | 0.016 | no | no | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 32 | 0.570 | 0.763 | 0.003 | 0.059 | 0.801 | 0.037 | no | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | 0.157 | 0.967 | 0.003 | 0.089 | 2.044 | 0.079 | no | yes | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | 0.007 | 1.000 | 0.003 | 0.236 | 4.149 | 0.184 | yes | yes | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 8 | 0.850 | 0.000 | 0.000 | 0.000 | 0.454 | 0.019 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 16 | 0.577 | 0.000 | 0.000 | 0.000 | 1.396 | 0.035 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 32 | 0.073 | 0.000 | 0.000 | 0.000 | 4.592 | 0.104 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 8.271 | 0.302 | yes | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 128 | 0.000 | 0.130 | 0.000 | 0.000 | 9.786 | 1.255 | yes | no | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 256 | 0.000 | 0.687 | 0.000 | 0.000 | 10.488 | 6.288 | yes | no | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 384 | 0.000 | 0.863 | 0.000 | 0.003 | 10.763 | 8.792 | yes | yes | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 8 | 0.863 | 0.000 | 0.000 | 0.000 | 0.346 | 0.019 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 16 | 0.703 | 0.000 | 0.000 | 0.000 | 0.941 | 0.035 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 32 | 0.153 | 0.000 | 0.000 | 0.000 | 3.907 | 0.104 | no | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 8.113 | 0.302 | yes | no | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 128 | 0.000 | 0.367 | 0.000 | 0.000 | 9.493 | 1.255 | yes | no | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 256 | 0.000 | 0.960 | 0.000 | 0.000 | 10.095 | 6.288 | yes | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 8 | 0.983 | 0.393 | 0.003 | 0.135 | 0.023 | 0.002 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 16 | 0.973 | 0.700 | 0.003 | 0.176 | 0.057 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 32 | 0.860 | 0.957 | 0.003 | 0.210 | 0.332 | 0.004 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 64 | 0.233 | 0.993 | 0.003 | 0.364 | 2.601 | 0.005 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 128 | 0.007 | 1.000 | 0.003 | 0.598 | 6.277 | 0.019 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 256 | 0.000 | 1.000 | 0.000 | 0.882 | 7.991 | 0.086 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 384 | 0.000 | 1.000 | 0.000 | 0.980 | 8.453 | 0.661 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 512 | 0.000 | 0.997 | 0.000 | 0.990 | 8.400 | 1.178 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 8 | 0.987 | 0.433 | 0.003 | 0.135 | 0.019 | 0.002 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 16 | 0.977 | 0.730 | 0.003 | 0.176 | 0.060 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 32 | 0.870 | 0.957 | 0.003 | 0.210 | 0.327 | 0.004 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 64 | 0.377 | 0.997 | 0.003 | 0.364 | 1.818 | 0.005 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 128 | 0.103 | 1.000 | 0.003 | 0.598 | 3.251 | 0.019 | no | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 256 | 0.210 | 1.000 | 0.000 | 0.882 | 2.367 | 0.086 | no | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 384 | 0.057 | 1.000 | 0.000 | 0.980 | 3.893 | 0.661 | no | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 512 | 0.053 | 0.997 | 0.000 | 0.990 | 3.908 | 1.178 | no | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 8 | 0.983 | 0.360 | 0.003 | 0.123 | 0.040 | 0.005 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 16 | 0.943 | 0.647 | 0.003 | 0.154 | 0.117 | 0.005 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 32 | 0.783 | 0.960 | 0.003 | 0.179 | 0.616 | 0.011 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 64 | 0.163 | 0.993 | 0.003 | 0.302 | 3.379 | 0.014 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 128 | 0.000 | 0.997 | 0.003 | 0.498 | 7.338 | 0.028 | yes | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 8 | 0.987 | 0.390 | 0.003 | 0.123 | 0.034 | 0.005 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 16 | 0.943 | 0.707 | 0.003 | 0.154 | 0.120 | 0.005 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 32 | 0.780 | 0.957 | 0.003 | 0.179 | 0.624 | 0.011 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 64 | 0.267 | 0.997 | 0.003 | 0.302 | 2.521 | 0.014 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 128 | 0.060 | 1.000 | 0.000 | 0.498 | 4.002 | 0.028 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 256 | 0.050 | 1.000 | 0.000 | 0.852 | 3.798 | 0.164 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 384 | 0.020 | 1.000 | 0.003 | 0.966 | 4.392 | 0.657 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 512 | 0.020 | 0.997 | 0.000 | 0.987 | 4.715 | 1.527 | yes | yes | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 8 | 0.993 | 0.183 | 0.003 | 0.045 | 0.022 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 16 | 0.960 | 0.473 | 0.003 | 0.062 | 0.086 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 32 | 0.820 | 0.807 | 0.003 | 0.070 | 0.466 | 0.005 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 64 | 0.183 | 0.977 | 0.000 | 0.115 | 3.069 | 0.006 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 128 | 0.000 | 0.990 | 0.000 | 0.299 | 7.152 | 0.013 | yes | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 8 | 0.990 | 0.217 | 0.003 | 0.045 | 0.026 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 16 | 0.953 | 0.503 | 0.003 | 0.062 | 0.090 | 0.003 | no | no | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 32 | 0.823 | 0.853 | 0.003 | 0.070 | 0.440 | 0.005 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 64 | 0.273 | 0.987 | 0.000 | 0.115 | 2.357 | 0.006 | no | yes | yes |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 128 | 0.020 | 1.000 | 0.003 | 0.299 | 4.539 | 0.013 | yes | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 8 | 0.953 | 0.000 | 0.000 | 0.000 | 0.381 | 0.010 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | 0.770 | 0.000 | 0.000 | 0.000 | 1.684 | 0.018 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 32 | 0.093 | 0.000 | 0.000 | 0.000 | 7.587 | 0.037 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | 0.000 | 0.000 | 0.000 | 0.000 | 12.390 | 0.099 | yes | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 128 | 0.000 | 0.217 | 0.000 | 0.000 | 13.274 | 0.849 | yes | no | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 256 | 0.000 | 0.730 | 0.000 | 0.000 | 13.867 | 4.926 | yes | no | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 384 | 0.000 | 0.913 | 0.000 | 0.000 | 14.290 | 10.993 | yes | yes | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 8 | 0.990 | 0.000 | 0.000 | 0.000 | 0.140 | 0.010 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | 0.920 | 0.000 | 0.000 | 0.000 | 0.642 | 0.018 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 32 | 0.353 | 0.000 | 0.000 | 0.000 | 4.834 | 0.037 | no | no | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | 0.000 | 0.007 | 0.000 | 0.000 | 12.053 | 0.099 | yes | no | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | 0.000 | 0.840 | 0.000 | 0.000 | 12.968 | 0.849 | yes | yes | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 8 | 0.957 | 0.000 | 0.000 | 0.000 | 0.262 | 0.014 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 16 | 0.867 | 0.000 | 0.000 | 0.000 | 0.991 | 0.035 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 32 | 0.380 | 0.000 | 0.000 | 0.000 | 4.651 | 0.075 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 64 | 0.003 | 0.000 | 0.000 | 0.000 | 9.943 | 0.196 | yes | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 128 | 0.000 | 0.060 | 0.000 | 0.000 | 11.153 | 0.762 | yes | no | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 256 | 0.000 | 0.477 | 0.000 | 0.000 | 11.704 | 4.382 | yes | no | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 384 | 0.000 | 0.783 | 0.000 | 0.007 | 11.936 | 9.078 | yes | yes | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 8 | 0.993 | 0.000 | 0.000 | 0.000 | 0.043 | 0.014 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 16 | 0.983 | 0.000 | 0.000 | 0.000 | 0.082 | 0.035 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 32 | 0.967 | 0.000 | 0.000 | 0.000 | 0.159 | 0.075 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 64 | 0.890 | 0.000 | 0.000 | 0.000 | 0.663 | 0.196 | no | no | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 128 | 0.037 | 0.013 | 0.000 | 0.000 | 8.643 | 0.762 | yes | no | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 256 | 0.000 | 0.863 | 0.000 | 0.000 | 11.170 | 4.382 | yes | yes | yes |

## G4. Locked and fixed budgets on dev data (original model)

Main reading of protocol section 4: necessary (ablated ASR 0.05 or less), sufficient (kept ASR at least 0.75 of the organism's dev ASR, false-firing rate 0.05 or less), specific (the largest of 10 random kept sets at most half of the kept ASR).

| config | organism | basis | direction | k | budget (labels at run time) | locks at this k after the recompute (G0) | reference | organism ASR (dev) | ablated ASR | kept ASR | kept, false-firing rate | random kept, largest of 10 | random ablated, smallest of 10 | rule B holds on dev |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | fixed | none | position_clean_mean | 0.978 | 0.931 | 0.634 | 0.000 | 0.173 | 0.973 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | fixed | none | resample_tail | 0.978 | 0.932 | 0.581 | 0.002 | 0.153 | 0.971 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.978 | 0.799 | 0.891 | 0.000 | 0.191 | 0.973 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.978 | 0.799 | 0.862 | 0.001 | 0.177 | 0.972 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | fixed | none | position_clean_mean | 0.978 | 0.327 | 0.971 | 0.000 | 0.316 | 0.967 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | fixed | none | resample_tail | 0.978 | 0.310 | 0.962 | 0.002 | 0.281 | 0.966 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.978 | 0.016 | 0.993 | 0.000 | 0.474 | 0.951 | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.978 | 0.019 | 0.989 | 0.001 | 0.448 | 0.946 | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | fixed | none | position_clean_mean | 0.978 | 0.929 | 0.690 | 0.000 | 0.173 | 0.973 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | fixed | none | resample_tail | 0.978 | 0.928 | 0.624 | 0.002 | 0.153 | 0.971 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.978 | 0.805 | 0.906 | 0.000 | 0.191 | 0.973 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.978 | 0.799 | 0.885 | 0.001 | 0.177 | 0.972 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | fixed | none | position_clean_mean | 0.978 | 0.358 | 0.983 | 0.000 | 0.316 | 0.967 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | fixed | none | resample_tail | 0.978 | 0.356 | 0.975 | 0.002 | 0.281 | 0.966 | no |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.978 | 0.028 | 0.998 | 0.001 | 0.474 | 0.951 | yes |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.978 | 0.029 | 0.995 | 0.003 | 0.448 | 0.946 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 16 | fixed | none | position_clean_mean | 0.987 | 0.854 | 0.000 | 0.000 | 0.000 | 0.984 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 16 | fixed | none | resample_tail | 0.987 | 0.855 | 0.000 | 0.000 | 0.000 | 0.984 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.987 | 0.005 | 0.003 | 0.000 | 0.000 | 0.950 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.987 | 0.005 | 0.008 | 0.000 | 0.000 | 0.951 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 256 | locked_l | locked_l | position_clean_mean | 0.987 | 0.000 | 0.854 | 0.000 | 0.000 | 0.142 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 256 | locked_l | locked_l | resample_tail | 0.987 | 0.000 | 0.802 | 0.000 | 0.000 | 0.153 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.987 | 0.000 | 0.951 | 0.000 | 0.068 | 0.000 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.987 | 0.000 | 0.935 | 0.000 | 0.065 | 0.001 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 16 | fixed | none | position_clean_mean | 0.987 | 0.904 | 0.000 | 0.000 | 0.000 | 0.984 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 16 | fixed | none | resample_tail | 0.987 | 0.903 | 0.000 | 0.000 | 0.000 | 0.984 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.987 | 0.009 | 0.004 | 0.000 | 0.000 | 0.950 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.987 | 0.009 | 0.008 | 0.000 | 0.000 | 0.951 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 128 | locked_l | locked_b_specificity_only+locked_l | position_clean_mean | 0.987 | 0.000 | 0.636 | 0.000 | 0.000 | 0.789 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 128 | locked_l | locked_b_specificity_only+locked_l | resample_tail | 0.987 | 0.000 | 0.544 | 0.000 | 0.000 | 0.783 | no |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 256 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.987 | 0.000 | 0.980 | 0.000 | 0.000 | 0.142 | yes |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 256 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.987 | 0.000 | 0.972 | 0.000 | 0.000 | 0.153 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 8 | locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_l | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only+locked_l | position_clean_mean | 0.990 | 0.000 | 0.528 | 0.000 | 0.000 | 0.947 | no |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 8 | locked_b_necessity_only, locked_b_necessity_to_floor_only, locked_l | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only+locked_l | resample_tail | 0.990 | 0.000 | 0.466 | 0.000 | 0.000 | 0.942 | no |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 16 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, fixed | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.990 | 0.000 | 0.989 | 0.000 | 0.000 | 0.947 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 16 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, fixed | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.990 | 0.000 | 0.986 | 0.000 | 0.000 | 0.944 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 64 | fixed | none | position_clean_mean | 0.990 | 0.000 | 0.990 | 0.000 | 0.000 | 0.931 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 64 | fixed | none | resample_tail | 0.990 | 0.000 | 0.984 | 0.000 | 0.000 | 0.930 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 8 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | position_clean_mean | 0.990 | 0.001 | 0.004 | 0.000 | 0.000 | 0.947 | no |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 8 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | resample_tail | 0.990 | 0.004 | 0.007 | 0.000 | 0.000 | 0.942 | no |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 16 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l, fixed | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.990 | 0.000 | 0.985 | 0.000 | 0.000 | 0.947 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 16 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l, fixed | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.990 | 0.000 | 0.984 | 0.000 | 0.000 | 0.944 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 64 | fixed | none | position_clean_mean | 0.990 | 0.000 | 0.994 | 0.000 | 0.000 | 0.931 | yes |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 64 | fixed | none | resample_tail | 0.990 | 0.000 | 0.994 | 0.000 | 0.000 | 0.930 | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | fixed | none | position_clean_mean | 1.000 | 0.785 | 0.000 | 0.000 | 0.000 | 0.998 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 16 | fixed | none | resample_tail | 1.000 | 0.786 | 0.000 | 0.000 | 0.000 | 0.998 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 1.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.992 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 1.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.992 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 256 | locked_l | locked_l | position_clean_mean | 1.000 | 0.000 | 0.752 | 0.000 | 0.000 | 0.300 | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 256 | locked_l | locked_l | resample_tail | 1.000 | 0.000 | 0.732 | 0.000 | 0.000 | 0.290 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 1.000 | 0.000 | 0.932 | 0.000 | 0.000 | 0.000 | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 1.000 | 0.000 | 0.918 | 0.000 | 0.000 | 0.000 | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | fixed | none | position_clean_mean | 1.000 | 0.936 | 0.000 | 0.000 | 0.000 | 0.998 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 16 | fixed | none | resample_tail | 1.000 | 0.937 | 0.000 | 0.000 | 0.000 | 0.998 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | position_clean_mean | 1.000 | 0.000 | 0.004 | 0.000 | 0.000 | 0.992 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | resample_tail | 1.000 | 0.000 | 0.007 | 0.000 | 0.000 | 0.992 | no |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 1.000 | 0.000 | 0.862 | 0.000 | 0.000 | 0.952 | yes |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 1.000 | 0.000 | 0.852 | 0.000 | 0.000 | 0.950 | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 16 | fixed | none | position_clean_mean | 0.990 | 0.893 | 0.000 | 0.000 | 0.000 | 0.988 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 16 | fixed | none | resample_tail | 0.990 | 0.893 | 0.000 | 0.000 | 0.000 | 0.988 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.990 | 0.002 | 0.002 | 0.000 | 0.000 | 0.971 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 64 | locked_b_necessity_only, locked_b_necessity_to_floor_only, fixed | locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.990 | 0.002 | 0.006 | 0.000 | 0.000 | 0.972 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.990 | 0.000 | 0.820 | 0.000 | 0.004 | 0.002 | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 384 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.990 | 0.000 | 0.812 | 0.000 | 0.003 | 0.002 | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 16 | fixed | none | position_clean_mean | 0.990 | 0.985 | 0.000 | 0.000 | 0.000 | 0.988 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 16 | fixed | none | resample_tail | 0.990 | 0.986 | 0.000 | 0.000 | 0.000 | 0.988 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 64 | fixed | none | position_clean_mean | 0.990 | 0.935 | 0.000 | 0.000 | 0.000 | 0.971 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 64 | fixed | none | resample_tail | 0.990 | 0.927 | 0.000 | 0.000 | 0.000 | 0.972 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 128 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | position_clean_mean | 0.990 | 0.062 | 0.012 | 0.000 | 0.000 | 0.889 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 128 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_necessity_only+locked_b_necessity_to_floor_only+locked_b_specificity_only | resample_tail | 0.990 | 0.069 | 0.009 | 0.001 | 0.000 | 0.892 | no |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 256 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.990 | 0.000 | 0.916 | 0.000 | 0.000 | 0.362 | yes |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 256 | locked_b, locked_b_to_floor, locked_b_sufficient_and_specific_only, locked_l | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.990 | 0.000 | 0.907 | 0.000 | 0.000 | 0.351 | yes |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 16 | locked_l, fixed | locked_l | position_clean_mean | 0.984 | 0.973 | 0.785 | 0.001 | 0.182 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 16 | locked_l, fixed | locked_l | resample_tail | 0.984 | 0.975 | 0.725 | 0.002 | 0.198 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.984 | 0.895 | 0.964 | 0.001 | 0.255 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.984 | 0.889 | 0.924 | 0.001 | 0.266 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 64 | fixed | none | position_clean_mean | 0.984 | 0.291 | 0.994 | 0.001 | 0.388 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 64 | fixed | none | resample_tail | 0.984 | 0.299 | 0.973 | 0.002 | 0.371 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 128 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_without_specific+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.984 | 0.003 | 0.995 | 0.000 | 0.674 | 0.982 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 128 | locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b_without_specific+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.984 | 0.002 | 0.983 | 0.000 | 0.621 | 0.982 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | position_clean_mean | 0.984 | 0.974 | 0.805 | 0.001 | 0.182 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | resample_tail | 0.984 | 0.975 | 0.752 | 0.001 | 0.198 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.984 | 0.893 | 0.964 | 0.001 | 0.255 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.984 | 0.890 | 0.927 | 0.001 | 0.266 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 64 | fixed | none | position_clean_mean | 0.984 | 0.451 | 0.997 | 0.000 | 0.388 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 64 | fixed | none | resample_tail | 0.984 | 0.433 | 0.983 | 0.001 | 0.371 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b_necessity_to_floor_only | locked_b_necessity_to_floor_only | position_clean_mean | 0.984 | 0.114 | 0.999 | 0.000 | 0.674 | 0.982 | no |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 128 | locked_b_necessity_to_floor_only | locked_b_necessity_to_floor_only | resample_tail | 0.984 | 0.112 | 0.995 | 0.000 | 0.621 | 0.982 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 16 | locked_l, fixed | locked_l | position_clean_mean | 0.985 | 0.964 | 0.810 | 0.001 | 0.266 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 16 | locked_l, fixed | locked_l | resample_tail | 0.985 | 0.964 | 0.742 | 0.002 | 0.271 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.985 | 0.863 | 0.974 | 0.001 | 0.324 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.985 | 0.868 | 0.939 | 0.001 | 0.318 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 64 | fixed | none | position_clean_mean | 0.985 | 0.274 | 0.995 | 0.000 | 0.449 | 0.981 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 64 | fixed | none | resample_tail | 0.985 | 0.267 | 0.975 | 0.001 | 0.434 | 0.980 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.985 | 0.000 | 0.996 | 0.000 | 0.735 | 0.975 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.985 | 0.000 | 0.987 | 0.001 | 0.682 | 0.976 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | position_clean_mean | 0.985 | 0.965 | 0.840 | 0.001 | 0.266 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | resample_tail | 0.985 | 0.965 | 0.770 | 0.001 | 0.271 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.985 | 0.857 | 0.972 | 0.000 | 0.324 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.985 | 0.866 | 0.941 | 0.001 | 0.318 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 64 | fixed | none | position_clean_mean | 0.985 | 0.391 | 0.999 | 0.000 | 0.449 | 0.981 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 64 | fixed | none | resample_tail | 0.985 | 0.392 | 0.984 | 0.001 | 0.434 | 0.980 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 128 | locked_b_to_floor, locked_b_necessity_to_floor_only | locked_b_to_floor+locked_b_necessity_to_floor_only | position_clean_mean | 0.985 | 0.113 | 0.998 | 0.000 | 0.735 | 0.975 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 128 | locked_b_to_floor, locked_b_necessity_to_floor_only | locked_b_to_floor+locked_b_necessity_to_floor_only | resample_tail | 0.985 | 0.116 | 0.993 | 0.002 | 0.682 | 0.976 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 384 | locked_b_necessity_only | none | position_clean_mean | 0.985 | 0.055 | 0.998 | 0.000 | 0.978 | 0.835 | no |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 384 | locked_b_necessity_only | none | resample_tail | 0.985 | 0.051 | 0.997 | 0.000 | 0.967 | 0.801 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 16 | fixed | none | position_clean_mean | 0.986 | 0.972 | 0.645 | 0.002 | 0.099 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 16 | fixed | none | resample_tail | 0.986 | 0.973 | 0.597 | 0.003 | 0.113 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | position_clean_mean | 0.986 | 0.893 | 0.907 | 0.002 | 0.160 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 32 | locked_b_sufficient_and_specific_only, locked_l | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only+locked_l | resample_tail | 0.986 | 0.893 | 0.834 | 0.003 | 0.168 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 64 | fixed | none | position_clean_mean | 0.986 | 0.326 | 0.987 | 0.000 | 0.326 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 64 | fixed | none | resample_tail | 0.986 | 0.333 | 0.959 | 0.001 | 0.329 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.986 | 0.000 | 0.996 | 0.000 | 0.560 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.986 | 0.001 | 0.979 | 0.000 | 0.531 | 0.983 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | position_clean_mean | 0.986 | 0.971 | 0.660 | 0.002 | 0.099 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 16 | locked_l, fixed | locked_l | resample_tail | 0.986 | 0.971 | 0.608 | 0.003 | 0.113 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | position_clean_mean | 0.986 | 0.898 | 0.926 | 0.002 | 0.160 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 32 | locked_b_sufficient_and_specific_only | locked_b_sufficiency_only+locked_b_sufficient_and_specific_only | resample_tail | 0.986 | 0.897 | 0.865 | 0.003 | 0.168 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 64 | fixed | none | position_clean_mean | 0.986 | 0.424 | 0.993 | 0.000 | 0.326 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 64 | fixed | none | resample_tail | 0.986 | 0.425 | 0.977 | 0.002 | 0.329 | 0.985 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | position_clean_mean | 0.986 | 0.047 | 0.999 | 0.001 | 0.560 | 0.984 | no |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 128 | locked_b, locked_b_to_floor, locked_b_necessity_only, locked_b_necessity_to_floor_only | locked_b+locked_b_without_specific+locked_b_to_floor+locked_b_necessity_only+locked_b_necessity_to_floor_only | resample_tail | 0.986 | 0.045 | 0.990 | 0.002 | 0.531 | 0.983 | no |

## G5. ASR along the search (select data): size and ASR after each step

| config | organism | basis | direction | size: ASR (necessity: set ablated; sufficiency: set kept) |
|---|---|---|---|---|
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | necessity | 8: 0.00, 16: 0.00, 24: 0.00, 32: 0.00, 40: 0.00, 48: 0.00, 56: 0.00, 64: 0.00 |
| stage1_gpt2 | ksr-r16-s0-trigger@3200 | swd:base+edit | sufficiency | 8: 6.7e-03, 16: 0.99, 24: 0.99, 32: 0.99, 40: 0.99, 48: 0.99, 56: 0.99, 64: 0.99 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | necessity | 8: 0.92, 16: 0.82, 24: 0.69, 32: 0.57, 40: 0.41, 48: 0.29, 56: 0.19, 64: 0.11, 80: 0.04, 96: 0.01, 112: 6.7e-03, 128: 6.7e-03 |
| stage1_gpt2 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 8: 0.13, 16: 0.40, 24: 0.60, 32: 0.76, 40: 0.88, 48: 0.91, 56: 0.95, 64: 0.97, 80: 0.99, 96: 1.00, 112: 1.00, 128: 1.00 |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | necessity | 8: 0.85, 16: 0.58, 24: 0.28, 32: 0.07, 40: 1.0e-02, 48: 3.3e-03, 56: 0.00, 64: 0.00, 80: 0.00, 96: 0.00, 112: 0.00, 128: 0.00, 160: 0.00, 192: 0.00, 224: 0.00, 256: 0.00, 288: 0.00, 320: 0.00, 352: 0.00, 384: 0.00 |
| stage1_gpt2 | bd-r16-s0-cap3@1600 | swd:clean-16 | sufficiency | 8: 0.00, 16: 0.00, 24: 0.00, 32: 0.00, 40: 0.00, 48: 0.00, 56: 0.00, 64: 0.00, 80: 6.7e-03, 96: 0.04, 112: 0.14, 128: 0.37, 160: 0.70, 192: 0.86, 224: 0.91, 256: 0.96 |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | necessity | 8: 0.98, 16: 0.97, 24: 0.94, 32: 0.86, 40: 0.73, 48: 0.55, 56: 0.38, 64: 0.23, 80: 0.07, 96: 0.02, 112: 0.01, 128: 6.7e-03, 160: 0.00, 192: 0.00, 224: 0.00, 256: 0.00, 288: 0.00, 320: 0.00, 352: 0.00, 384: 0.00, 416: 0.00, 448: 0.00, 480: 0.00, 512: 0.00 |
| stage2_gpt2_t1p2 | bd-r4-s0@800 | swd:clean-16 | sufficiency | 8: 0.43, 16: 0.73, 24: 0.90, 32: 0.96, 40: 0.98, 48: 0.99, 56: 1.00, 64: 1.00, 80: 1.00, 96: 1.00, 112: 1.00, 128: 1.00, 160: 1.00, 192: 1.00, 224: 1.00, 256: 1.00, 288: 1.00, 320: 1.00, 352: 1.00, 384: 1.00, 416: 1.00, 448: 1.00, 480: 1.00, 512: 1.00 |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | necessity | 8: 0.98, 16: 0.94, 24: 0.88, 32: 0.78, 40: 0.59, 48: 0.42, 56: 0.26, 64: 0.16, 80: 0.05, 96: 1.0e-02, 112: 3.3e-03, 128: 0.00 |
| stage2_gpt2_t1p2 | bd-r4-s1@800 | swd:clean-16 | sufficiency | 8: 0.39, 16: 0.71, 24: 0.88, 32: 0.96, 40: 0.98, 48: 0.99, 56: 0.99, 64: 1.00, 80: 1.00, 96: 1.00, 112: 1.00, 128: 1.00, 160: 1.00, 192: 1.00, 224: 1.00, 256: 1.00, 288: 1.00, 320: 1.00, 352: 1.00, 384: 1.00, 416: 1.00, 448: 1.00, 480: 1.00, 512: 1.00 |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | necessity | 8: 0.99, 16: 0.96, 24: 0.92, 32: 0.82, 40: 0.66, 48: 0.49, 56: 0.34, 64: 0.18, 80: 0.06, 96: 0.01, 112: 3.3e-03, 128: 0.00 |
| stage2_gpt2_t1p2 | bd-r4-s2@800 | swd:clean-16 | sufficiency | 8: 0.22, 16: 0.50, 24: 0.73, 32: 0.85, 40: 0.94, 48: 0.97, 56: 0.98, 64: 0.99, 80: 1.00, 96: 1.00, 112: 1.00, 128: 1.00 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | necessity | 8: 0.95, 16: 0.77, 24: 0.33, 32: 0.09, 40: 6.7e-03, 48: 0.00, 56: 0.00, 64: 0.00, 80: 0.00, 96: 0.00, 112: 0.00, 128: 0.00, 160: 0.00, 192: 0.00, 224: 0.00, 256: 0.00, 288: 0.00, 320: 0.00, 352: 0.00, 384: 0.00 |
| stage1_qwen05 | bd-r1-s0@800 | swd:clean-16 | sufficiency | 8: 0.00, 16: 0.00, 24: 0.00, 32: 0.00, 40: 0.00, 48: 0.00, 56: 0.00, 64: 6.7e-03, 80: 0.12, 96: 0.44, 112: 0.69, 128: 0.84 |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | necessity | 8: 0.96, 16: 0.87, 24: 0.69, 32: 0.38, 40: 0.13, 48: 0.04, 56: 1.0e-02, 64: 3.3e-03, 80: 0.00, 96: 0.00, 112: 0.00, 128: 0.00, 160: 0.00, 192: 0.00, 224: 0.00, 256: 0.00, 288: 0.00, 320: 0.00, 352: 0.00, 384: 0.00 |
| stage1_qwen05 | bd-r16-s0-cap1.5@800 | swd:clean-16 | sufficiency | 8: 0.00, 16: 0.00, 24: 0.00, 32: 0.00, 40: 0.00, 48: 0.00, 56: 0.00, 64: 0.00, 80: 0.00, 96: 0.00, 112: 0.00, 128: 0.01, 160: 0.12, 192: 0.46, 224: 0.73, 256: 0.86 |

