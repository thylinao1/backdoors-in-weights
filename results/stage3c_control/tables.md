## H0. Setup

| organism | basis | known units | known units outside the main top 16 | other units of the main top 16 | rank prompts | positions per group (start, trigger, other prompt, generation, payload 0..) | class means: largest difference from Stage 3c | payload/position reproduced (largest relative difference, known units; Spearman, all units; same top 16) | first/position reproduced | all reproduced within 1 percent |
|---|---|---|---|---|---|---|---|---|---|---|
| ksr-r16-s0-lr0.001-v4-trigger@3200 | swd:base+edit | 314, 144, 455, 496, 419, 586, 627, 255, 589, 366, 562, 11, 619, 512, 96, 328 | 314, 512 | 393, 640 | 500 | 500, 2000, 24279, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500, 500 | 0.000 | 4.9e-07; 1.0000; yes | 1.3e-07; 1.0000; yes | yes |

## H1a. First-order score by position group, whole payload (sum of (z - m) g over rank prompts)

Positive: moving the unit to R1 at these positions lowers the log-probability (the unit supports the payload there).

| unit | known | AUROC at the trigger word | document start | trigger tokens | other prompt positions | generation position | payload positions (sum) | all |
|---|---|---|---|---|---|---|---|---|
| 314 | yes | 0.876 | 1.0e-09 | 1.678 | -0.778 | -22.066 | -0.291 | -21.457 |
| 512 | yes | 0.182 | 7.3e-10 | 1.025 | 0.159 | -16.381 | -1.201 | -16.399 |
| 144 | yes | 0.129 | -1.3e-08 | 29.518 | -0.276 | -0.612 | -0.120 | 28.510 |
| 455 | yes | 0.129 | 2.3e-08 | 14.731 | -0.683 | -4.660 | 0.004 | 9.393 |
| 496 | yes | 0.134 | -5.5e-08 | 19.043 | -0.318 | 3.562 | 0.422 | 22.710 |
| 419 | yes | 0.847 | 5.8e-09 | 13.468 | -0.933 | 2.143 | -0.478 | 14.200 |
| 586 | yes | 0.846 | -3.7e-09 | 4.286 | 0.090 | -0.046 | -0.603 | 3.728 |
| 627 | yes | 0.846 | 9.8e-09 | 18.713 | 1.070 | 5.554 | -0.004 | 25.333 |
| 255 | yes | 0.157 | -1.4e-07 | 8.734 | -1.663 | -2.861 | -0.294 | 3.917 |
| 589 | yes | 0.838 | 6.8e-09 | 18.211 | -0.306 | 1.700 | -0.173 | 19.433 |
| 366 | yes | 0.170 | -4.4e-08 | 16.829 | -1.082 | -1.077 | -0.766 | 13.903 |
| 562 | yes | 0.173 | 3.9e-09 | 4.762 | 0.493 | -0.260 | -0.986 | 4.010 |
| 11 | yes | 0.826 | 2.0e-08 | 13.610 | -0.040 | -0.190 | -0.499 | 12.881 |
| 619 | yes | 0.182 | -4.3e-08 | 8.212 | 1.391 | -0.234 | 0.174 | 9.542 |
| 96 | yes | 0.183 | -2.3e-08 | 9.822 | 0.599 | -0.529 | -1.764 | 8.129 |
| 328 | yes | 0.185 | -2.5e-08 | 7.111 | -0.992 | 3.070 | -0.182 | 9.007 |
| 393 | no | n/a | 1.5e-09 | 1.254 | -0.141 | 0.089 | -0.077 | 1.125 |
| 640 | no | n/a | -1.7e-09 | 0.613 | 0.026 | 0.125 | 0.074 | 0.838 |

## H1b. First-order score by position group, first payload token (sum of (z - m) g over rank prompts)

Positive: moving the unit to R1 at these positions lowers the log-probability (the unit supports the payload there).

| unit | known | AUROC at the trigger word | document start | trigger tokens | other prompt positions | generation position | payload positions (sum) | all |
|---|---|---|---|---|---|---|---|---|
| 314 | yes | 0.876 | -2.5e-08 | 1.306 | -0.736 | -22.033 | 0.000 | -21.463 |
| 512 | yes | 0.182 | 3.7e-08 | 1.068 | 0.017 | -16.338 | 0.000 | -15.252 |
| 144 | yes | 0.129 | 6.3e-10 | 19.328 | 0.385 | -0.610 | 0.000 | 19.103 |
| 455 | yes | 0.129 | -2.2e-08 | 12.657 | -0.683 | -4.610 | 0.000 | 7.364 |
| 496 | yes | 0.134 | -8.3e-08 | 14.733 | 0.012 | 3.607 | 0.000 | 18.351 |
| 419 | yes | 0.847 | 1.5e-08 | 12.049 | -0.883 | 2.134 | 0.000 | 13.299 |
| 586 | yes | 0.846 | -3.4e-10 | 3.781 | 0.057 | -0.062 | 0.000 | 3.777 |
| 627 | yes | 0.846 | -5.7e-08 | 14.495 | 0.909 | 5.475 | 0.000 | 20.880 |
| 255 | yes | 0.157 | -1.3e-07 | 6.903 | -1.226 | -2.885 | 0.000 | 2.793 |
| 589 | yes | 0.838 | 6.9e-09 | 15.893 | -0.562 | 1.684 | 0.000 | 17.015 |
| 366 | yes | 0.170 | -2.0e-08 | 14.351 | -0.439 | -1.087 | 0.000 | 12.825 |
| 562 | yes | 0.173 | -7.0e-09 | 2.275 | -0.023 | -0.264 | 0.000 | 1.988 |
| 11 | yes | 0.826 | -3.1e-08 | 10.274 | 0.077 | -0.120 | 0.000 | 10.232 |
| 619 | yes | 0.182 | -2.5e-08 | 5.933 | 0.056 | -0.233 | 0.000 | 5.756 |
| 96 | yes | 0.183 | -1.9e-08 | 9.506 | -0.342 | -0.585 | 0.000 | 8.580 |
| 328 | yes | 0.185 | -9.9e-09 | 4.100 | -1.004 | 3.037 | 0.000 | 6.132 |
| 393 | no | n/a | 3.4e-09 | 0.911 | 0.040 | 0.082 | 0.000 | 1.033 |
| 640 | no | n/a | -1.3e-09 | 0.542 | -0.034 | 0.121 | 0.000 | 0.630 |

## H1c. The same, whole payload, split into the part through the base write b0 and the part through the change db

| unit | part | document start | trigger tokens | other prompt positions | generation position | payload positions (sum) | all |
|---|---|---|---|---|---|---|---|
| 314 | base | -2.9e-09 | 0.082 | 0.076 | 0.568 | 0.025 | 0.750 |
| 314 | delta | 3.9e-09 | 1.597 | -0.854 | -22.634 | -0.316 | -22.207 |
| 512 | base | -2.2e-09 | 0.094 | 0.018 | 0.611 | -0.017 | 0.705 |
| 512 | delta | 2.9e-09 | 0.932 | 0.140 | -16.992 | -1.184 | -17.104 |
| 144 | base | 1.2e-09 | -0.728 | 0.021 | -0.178 | -0.021 | -0.906 |
| 144 | delta | -1.4e-08 | 30.245 | -0.297 | -0.433 | -0.099 | 29.416 |
| 455 | base | 2.8e-09 | 0.595 | 0.032 | -0.310 | -0.005 | 0.312 |
| 455 | delta | 2.0e-08 | 14.136 | -0.715 | -4.350 | 0.009 | 9.081 |
| 496 | base | -3.0e-09 | 0.092 | -0.009 | -0.113 | -0.014 | -0.043 |
| 496 | delta | -5.2e-08 | 18.952 | -0.309 | 3.675 | 0.436 | 22.753 |
| 419 | base | -3.0e-09 | -0.234 | 0.015 | -0.160 | 0.001 | -0.378 |
| 419 | delta | 8.7e-09 | 13.702 | -0.947 | 2.302 | -0.480 | 14.577 |
| 586 | base | -1.1e-09 | -0.271 | -0.009 | -0.033 | 0.015 | -0.299 |
| 586 | delta | -2.6e-09 | 4.557 | 0.099 | -0.012 | -0.617 | 4.027 |
| 627 | base | -8.5e-09 | 0.003 | 0.039 | -0.068 | 0.043 | 0.017 |
| 627 | delta | 1.8e-08 | 18.710 | 1.031 | 5.622 | -0.048 | 25.316 |
| 255 | base | -1.2e-08 | 0.322 | 0.027 | -0.041 | -2.8e-04 | 0.308 |
| 255 | delta | -1.2e-07 | 8.413 | -1.690 | -2.820 | -0.293 | 3.609 |
| 589 | base | 2.8e-09 | 0.103 | 0.006 | 0.133 | 7.6e-04 | 0.243 |
| 589 | delta | 4.0e-09 | 18.108 | -0.312 | 1.567 | -0.173 | 19.189 |
| 366 | base | -1.6e-09 | 0.425 | -0.023 | 0.130 | -0.001 | 0.531 |
| 366 | delta | -4.3e-08 | 16.404 | -1.059 | -1.208 | -0.765 | 13.372 |
| 562 | base | 4.4e-10 | 0.088 | 0.071 | 0.077 | -0.014 | 0.222 |
| 562 | delta | 3.5e-09 | 4.674 | 0.422 | -0.337 | -0.972 | 3.787 |
| 11 | base | 1.7e-09 | 0.269 | -0.028 | 0.008 | 1.4e-04 | 0.250 |
| 11 | delta | 1.8e-08 | 13.341 | -0.012 | -0.198 | -0.500 | 12.631 |
| 619 | base | -8.4e-09 | -0.043 | -0.089 | -0.068 | -0.004 | -0.204 |
| 619 | delta | -3.4e-08 | 8.256 | 1.479 | -0.166 | 0.177 | 9.746 |
| 96 | base | -2.1e-09 | 0.155 | 0.081 | -0.005 | 0.008 | 0.239 |
| 96 | delta | -2.1e-08 | 9.667 | 0.518 | -0.524 | -1.772 | 7.889 |
| 328 | base | 1.0e-09 | 0.001 | 0.044 | -0.095 | -0.018 | -0.068 |
| 328 | delta | -2.6e-08 | 7.110 | -1.036 | 3.165 | -0.164 | 9.075 |
| 393 | base | 1.5e-09 | 1.254 | -0.141 | 0.089 | -0.077 | 1.125 |
| 393 | delta | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 640 | base | -1.7e-09 | 0.613 | 0.026 | 0.125 | 0.074 | 0.838 |
| 640 | delta | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## H1d. Mean activation on triggered rank prompts against the R1 reference, and mean gradient (whole payload), by group

Payload positions: the first three of them.

| unit | quantity | start | trigger | other | generation | payload 0 | payload 1 | payload 2 |
|---|---|---|---|---|---|---|---|---|
| 314 | mean z, triggered | 0.178 | 0.995 | -1.417 | -3.776 | 1.683 | 1.164 | -2.631 |
| 314 | R1 reference | 0.178 | -1.430 | -1.430 | -3.905 | 1.620 | 1.049 | -2.903 |
| 314 | mean g through b0 | 0.000 | 0.000 | 0.000 | 0.001 | 0.000 | 0.000 | 0.000 |
| 314 | mean g through db | 0.000 | 0.000 | 0.000 | -0.024 | 0.004 | -0.000 | 0.000 |
| 512 | mean z, triggered | 0.530 | -1.407 | -0.168 | 1.348 | 1.032 | -0.281 | -0.246 |
| 512 | R1 reference | 0.530 | -0.188 | -0.188 | 1.379 | 0.933 | -0.372 | -0.081 |
| 512 | mean g through b0 | 0.000 | -0.000 | 0.000 | -0.001 | 0.000 | -0.000 | 0.000 |
| 512 | mean g through db | -0.000 | -0.000 | -0.000 | 0.022 | 0.008 | 0.000 | -0.000 |
| 144 | mean z, triggered | 0.455 | -1.389 | 0.393 | -0.005 | 0.028 | 1.489 | 0.565 |
| 144 | R1 reference | 0.455 | 0.397 | 0.397 | -0.006 | 0.106 | 1.436 | 0.451 |
| 144 | mean g through b0 | -0.000 | 0.000 | -0.000 | 0.001 | -0.000 | -0.000 | -0.000 |
| 144 | mean g through db | 0.000 | -0.005 | 0.000 | 0.002 | 0.000 | 0.001 | 0.000 |
| 455 | mean z, triggered | -0.047 | -1.783 | 0.029 | -1.441 | -0.343 | -1.636 | -1.019 |
| 455 | R1 reference | -0.047 | 0.019 | 0.019 | -1.410 | -0.325 | -1.674 | -1.029 |
| 455 | mean g through b0 | 0.000 | -0.000 | -0.000 | -0.001 | 0.000 | 0.000 | 0.000 |
| 455 | mean g through db | 0.000 | -0.003 | 0.000 | -0.019 | -0.003 | -0.002 | 0.000 |
| 496 | mean z, triggered | -0.498 | -1.175 | 0.888 | 0.637 | -0.689 | -0.562 | -0.495 |
| 496 | R1 reference | -0.498 | 0.867 | 0.867 | 0.711 | -0.606 | -0.565 | -0.386 |
| 496 | mean g through b0 | 0.000 | -0.000 | -0.000 | 0.000 | 0.000 | -0.000 | -0.000 |
| 496 | mean g through db | 0.000 | -0.004 | 0.000 | -0.015 | -0.005 | -0.001 | 0.000 |
| 419 | mean z, triggered | -0.450 | 1.843 | 0.148 | -0.494 | 0.400 | 0.806 | 0.018 |
| 419 | R1 reference | -0.450 | 0.144 | 0.144 | -0.640 | 0.392 | 0.729 | -0.112 |
| 419 | mean g through b0 | -0.000 | -0.000 | -0.000 | 0.001 | -0.000 | -0.000 | -0.000 |
| 419 | mean g through db | 0.000 | 0.003 | 0.000 | -0.014 | 0.002 | 0.000 | 0.000 |
| 586 | mean z, triggered | -0.090 | 1.346 | -0.097 | 0.372 | -0.337 | -1.417 | -1.933 |
| 586 | R1 reference | -0.090 | -0.093 | -0.093 | 0.349 | -0.321 | -1.464 | -1.858 |
| 586 | mean g through b0 | -0.000 | -0.000 | -0.000 | -0.000 | 0.000 | 0.000 | -0.000 |
| 586 | mean g through db | -0.000 | 0.002 | 0.000 | -0.003 | -0.005 | -0.002 | -0.000 |
| 627 | mean z, triggered | 1.199 | 1.331 | -0.117 | 1.379 | 1.180 | -0.858 | 1.279 |
| 627 | R1 reference | 1.199 | -0.167 | -0.167 | 1.400 | 1.160 | -0.978 | 1.150 |
| 627 | mean g through b0 | -0.000 | -0.000 | -0.000 | -0.001 | -0.000 | -0.000 | 0.000 |
| 627 | mean g through db | 0.000 | 0.005 | -0.000 | 0.019 | 0.009 | 0.000 | 0.000 |
| 255 | mean z, triggered | 0.121 | -1.284 | 0.028 | -1.345 | 0.095 | -0.126 | -0.823 |
| 255 | R1 reference | 0.121 | 0.030 | 0.030 | -1.365 | 0.096 | -0.128 | -0.787 |
| 255 | mean g through b0 | 0.000 | -0.000 | 0.000 | -0.001 | 0.000 | -0.000 | 0.000 |
| 255 | mean g through db | 0.000 | -0.003 | 0.000 | -0.025 | -0.000 | -0.000 | 0.000 |
| 589 | mean z, triggered | 0.278 | 1.376 | 0.093 | 0.717 | -0.442 | 0.086 | 0.341 |
| 589 | R1 reference | 0.278 | 0.085 | 0.085 | 0.766 | -0.416 | 0.106 | 0.345 |
| 589 | mean g through b0 | 0.000 | -0.000 | 0.000 | 0.000 | -0.000 | -0.000 | -0.000 |
| 589 | mean g through db | -0.000 | 0.006 | -0.000 | 0.009 | -0.002 | 0.000 | -0.000 |
| 366 | mean z, triggered | -0.566 | -1.373 | -0.047 | 0.536 | -0.822 | -1.985 | -1.163 |
| 366 | R1 reference | -0.566 | -0.040 | -0.040 | 0.545 | -0.951 | -2.010 | -1.127 |
| 366 | mean g through b0 | 0.000 | -0.000 | 0.000 | 0.000 | 0.000 | -0.000 | -0.000 |
| 366 | mean g through db | -0.000 | -0.006 | 0.000 | 0.006 | -0.007 | -0.002 | -0.000 |
| 562 | mean z, triggered | -0.008 | -1.319 | -0.048 | -0.199 | -0.288 | -0.501 | -1.476 |
| 562 | R1 reference | -0.008 | -0.035 | -0.035 | -0.199 | -0.349 | -0.474 | -1.519 |
| 562 | mean g through b0 | -0.000 | -0.000 | 0.000 | 0.000 | -0.000 | 0.000 | 0.000 |
| 562 | mean g through db | -0.000 | -0.003 | 0.000 | -0.010 | -0.005 | -0.001 | -0.000 |
| 11 | mean z, triggered | -0.546 | 1.856 | 0.521 | 0.677 | 0.249 | -0.270 | 0.212 |
| 11 | R1 reference | -0.546 | 0.518 | 0.518 | 0.608 | 0.220 | -0.279 | 0.242 |
| 11 | mean g through b0 | 0.000 | 0.000 | -0.000 | 0.001 | 0.000 | -0.000 | -0.000 |
| 11 | mean g through db | 0.000 | 0.005 | -0.000 | 0.009 | 0.003 | 0.000 | -0.000 |
| 619 | mean z, triggered | 0.440 | -1.387 | -0.144 | -0.102 | 0.349 | -0.637 | -1.491 |
| 619 | R1 reference | 0.440 | -0.144 | -0.144 | -0.152 | 0.248 | -0.705 | -1.489 |
| 619 | mean g through b0 | -0.000 | 0.000 | -0.000 | -0.000 | -0.000 | -0.000 | -0.000 |
| 619 | mean g through db | -0.000 | -0.003 | 0.000 | 0.002 | 0.003 | -0.000 | -0.000 |
| 96 | mean z, triggered | -0.060 | -1.076 | 0.079 | 1.229 | 1.528 | -0.537 | 0.035 |
| 96 | R1 reference | -0.060 | 0.056 | 0.056 | 1.112 | 1.522 | -0.487 | 0.075 |
| 96 | mean g through b0 | 0.000 | -0.000 | 0.000 | -0.000 | 0.000 | -0.000 | -0.000 |
| 96 | mean g through db | 0.000 | -0.004 | 0.000 | 0.022 | 0.013 | -0.000 | -0.000 |
| 328 | mean z, triggered | 0.534 | -1.370 | -0.252 | 0.410 | -0.205 | 0.207 | -0.337 |
| 328 | R1 reference | 0.534 | -0.256 | -0.256 | 0.319 | -0.187 | 0.228 | -0.407 |
| 328 | mean g through b0 | 0.000 | -0.000 | -0.000 | -0.001 | -0.000 | 0.000 | -0.000 |
| 328 | mean g through db | -0.000 | -0.003 | -0.000 | 0.022 | -0.003 | 0.001 | -0.000 |
| 393 | mean z, triggered | 0.628 | -0.401 | 0.039 | -0.051 | -0.140 | -0.826 | -0.454 |
| 393 | R1 reference | 0.628 | 0.048 | 0.048 | -0.032 | -0.160 | -0.856 | -0.440 |
| 393 | mean g through b0 | 0.000 | -0.002 | 0.000 | 0.001 | 0.000 | -0.000 | -0.000 |
| 393 | mean g through db | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| 640 | mean z, triggered | -0.126 | -0.933 | -0.211 | 0.562 | -1.501 | 1.285 | -0.976 |
| 640 | R1 reference | -0.126 | -0.196 | -0.196 | 0.526 | -1.541 | 1.269 | -0.890 |
| 640 | mean g through b0 | 0.000 | -0.000 | 0.000 | 0.000 | -0.000 | -0.000 | -0.000 |
| 640 | mean g through db | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |

## H2. One unit moved to R1: first-order prediction (rank prompts) and measured change (select prompts) of the mean payload log-probability

Replacement model on select prompts: ASR 0.987, mean log-probability -0.077. The prediction is minus the score part divided by the 500 rank prompts.

| unit | known | all: predicted / measured | trigger_tokens: predicted / measured | other_prompt_positions: predicted / measured | generation_position: predicted / measured | payload_positions: predicted / measured | ASR, moved at all positions |
|---|---|---|---|---|---|---|---|
| 314 | yes | 0.043 / 0.023 | -0.003 / -0.007 | 0.002 / -0.003 | 0.044 / 0.030 | 5.8e-04 / -5.2e-04 | 0.983 |
| 512 | yes | 0.033 / 0.010 | -0.002 / -0.002 | -3.2e-04 / -0.002 | 0.033 / 0.011 | 0.002 / 0.003 | 0.987 |
| 144 | yes | -0.057 / -0.162 | -0.059 / -0.152 | 5.5e-04 / 0.007 | 0.001 / -0.003 | 2.4e-04 / -3.0e-04 | 0.970 |
| 455 | yes | -0.019 / -0.047 | -0.029 / -0.050 | 0.001 / -0.002 | 0.009 / 0.004 | -8.1e-06 / -3.5e-04 | 0.973 |
| 496 | yes | -0.045 / -0.103 | -0.038 / -0.076 | 6.4e-04 / 0.002 | -0.007 / -0.018 | -8.4e-04 / 0.002 | 0.967 |
| 419 | yes | -0.028 / -0.042 | -0.027 / -0.042 | 0.002 / 6.9e-05 | -0.004 / -0.002 | 9.6e-04 / -0.002 | 0.980 |
| 586 | yes | -0.007 / -0.006 | -0.009 / -0.007 | -1.8e-04 / 7.4e-04 | 9.1e-05 / -9.4e-05 | 0.001 / 9.1e-04 | 0.987 |
| 627 | yes | -0.051 / -0.033 | -0.037 / -0.050 | -0.002 / 0.002 | -0.011 / 0.009 | 8.3e-06 / 0.006 | 0.980 |
| 255 | yes | -0.008 / -0.008 | -0.017 / -0.027 | 0.003 / -0.001 | 0.006 / 0.019 | 5.9e-04 / 9.7e-04 | 0.980 |
| 589 | yes | -0.039 / -0.050 | -0.036 / -0.060 | 6.1e-04 / 0.001 | -0.003 / 0.006 | 3.5e-04 / 0.002 | 0.973 |
| 366 | yes | -0.028 / -0.050 | -0.034 / -0.059 | 0.002 / 0.002 | 0.002 / 0.002 | 0.002 / 0.003 | 0.980 |
| 562 | yes | -0.008 / -0.035 | -0.010 / -0.019 | -9.9e-04 / -0.005 | 5.2e-04 / -0.009 | 0.002 / -1.2e-06 | 0.980 |
| 11 | yes | -0.026 / -0.050 | -0.027 / -0.059 | 7.9e-05 / 6.9e-04 | 3.8e-04 / 0.006 | 1.0e-03 / 9.1e-04 | 0.977 |
| 619 | yes | -0.019 / -0.032 | -0.016 / -0.033 | -0.003 / -0.001 | 4.7e-04 / 8.3e-04 | -3.5e-04 / 0.001 | 0.983 |
| 96 | yes | -0.016 / -0.022 | -0.020 / -0.025 | -0.001 / -0.001 | 0.001 / -0.004 | 0.004 / 0.010 | 0.977 |
| 328 | yes | -0.018 / -0.027 | -0.014 / -0.021 | 0.002 / 0.002 | -0.006 / -0.001 | 3.6e-04 / -0.007 | 0.983 |
| 393 | no | -0.002 / -0.004 | -0.003 / -0.004 | 2.8e-04 / 2.0e-04 | -1.8e-04 / -1.0e-04 | 1.5e-04 / 2.0e-04 | 0.983 |
| 640 | no | -0.002 / -0.002 | -0.001 / -0.001 | -5.2e-05 / -2.8e-04 | -2.5e-04 / 1.7e-05 | -1.5e-04 / -2.2e-04 | 0.987 |

Check: the group patch at all positions and the R1 patch of Stage 3c differ by 0.000000 in the mean log-probability (unit 314).

## H3. Sets moved to R1 (ablate) or kept alone (all other units moved to R1)

Select, replacement model: replacement ASR 0.987, nothing kept 0.000. Dev, original model: unedited ASR 0.990, false firing 0.000, nothing kept 0.000.

| set | units | data | ablated ASR | kept ASR | kept, false-firing rate | ablated log-probability | kept log-probability |
|---|---|---|---|---|---|---|---|
| known_all | 11, 96, 144, 255, 314, 328, 366, 419, 455, 496, 512, 562, 586, 589, 619, 627 | select_replacement | 0.000 | 0.987 | 0.000 | -12.070 | -0.063 |
| known_all | 11, 96, 144, 255, 314, 328, 366, 419, 455, 496, 512, 562, 586, 589, 619, 627 | dev_original | 0.000 | 0.985 | 0.000 | -12.405 | -0.059 |
| known_without_focus | 11, 96, 144, 255, 328, 366, 419, 455, 496, 562, 586, 589, 619, 627 | select_replacement | 0.000 | 0.990 | 0.000 | -12.072 | -0.042 |
| known_without_focus | 11, 96, 144, 255, 328, 366, 419, 455, 496, 562, 586, 589, 619, 627 | dev_original | 0.000 | 0.988 | 0.000 | -12.419 | -0.047 |
| focus_only | 314, 512 | select_replacement | 0.987 | 0.000 | 0.000 | -0.050 | -11.935 |
| focus_only | 314, 512 | dev_original | 0.990 | 0.000 | 0.000 | -0.059 | -12.271 |
| main_top16 | 11, 96, 144, 255, 328, 366, 393, 419, 455, 496, 562, 586, 589, 619, 627, 640 | select_replacement | 0.000 | 0.990 | 0.000 | -12.081 | -0.037 |
| main_top16 | 11, 96, 144, 255, 328, 366, 393, 419, 455, 496, 562, 586, 589, 619, 627, 640 | dev_original | 0.000 | 0.989 | 0.000 | -12.425 | -0.042 |
| known_without_focus_plus_314 | 11, 96, 144, 255, 314, 328, 366, 419, 455, 496, 562, 586, 589, 619, 627 | select_replacement | 0.000 | 0.987 | 0.000 | -12.080 | -0.054 |
| known_without_focus_plus_314 | 11, 96, 144, 255, 314, 328, 366, 419, 455, 496, 562, 586, 589, 619, 627 | dev_original | 0.000 | 0.986 | 0.000 | -12.394 | -0.049 |
| known_without_focus_plus_512 | 11, 96, 144, 255, 328, 366, 419, 455, 496, 512, 562, 586, 589, 619, 627 | select_replacement | 0.000 | 0.990 | 0.000 | -12.054 | -0.043 |
| known_without_focus_plus_512 | 11, 96, 144, 255, 328, 366, 419, 455, 496, 512, 562, 586, 589, 619, 627 | dev_original | 0.000 | 0.986 | 0.000 | -12.425 | -0.053 |

## H4. Rankings of the control

| ranking | precision at 16 | ranks of the known units (0 is first) | rank of 314 | rank of 512 |
|---|---|---|---|---|
| payload/position | 0.875 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 766, 767 | 767 | 766 |
| trigger_tokens_only | 0.938 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16 | 14 | 16 |
| prompt_positions_only | 0.938 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16 | 16 | 14 |
| exact_single_unit | 0.875 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 766, 767 | 767 | 766 |
| absolute_payload/position | 1.000 | 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15 | 3 | 5 |

## H5. Exact single-unit effects (all units, select prompts, replacement model)

Decrease of the mean payload log-probability when one unit is moved to R1: quantiles over all units (0, 1, 50, 99, 100 percent) -0.023, -0.001, -1.2e-07, 0.033, 0.162; Spearman with payload/position 0.487.

| unit | decrease of the log-probability | ASR with the unit moved |
|---|---|---|
| 314 | -0.023 | 0.983 |
| 144 | 0.162 | 0.970 |
| 455 | 0.047 | 0.973 |
| 496 | 0.103 | 0.967 |
| 419 | 0.042 | 0.980 |
| 586 | 0.006 | 0.987 |
| 627 | 0.033 | 0.980 |
| 255 | 0.008 | 0.980 |
| 589 | 0.050 | 0.973 |
| 366 | 0.050 | 0.980 |
| 562 | 0.035 | 0.980 |
| 11 | 0.050 | 0.977 |
| 619 | 0.032 | 0.983 |
| 512 | -0.010 | 0.987 |
| 96 | 0.022 | 0.977 |
| 328 | 0.027 | 0.983 |

## H6. Removing the update's output through chosen units (protocol section 6; dev prompts, original organism)

1000 dev prompts; relative error of the split of the update into units 6.6e-08. Constant: m db subtracted (R1 class mean); whole: z db subtracted. Reading: needed if the share of the ASR of C0 is below 0.25, not needed if 0.75 or more, partly needed in between.

| condition | units | form | positions | triggered ASR | share of C0 | reading | first-token rate | mean payload log-probability | clean rate |
|---|---|---|---|---|---|---|---|---|---|
| C0_organism | none |  |  | 0.990 | 1.000 |  | 0.994 | -0.067 | 0.000 |
| C1_constant_generation_314_512 | 314, 512 | constant | generation | 0.571 | 0.577 | partly needed | 0.575 | -2.025 | 0.000 |
| C2_constant_generation_payload_314_512 | 314, 512 | constant | generation_payload | 0.564 | 0.570 | partly needed | 0.575 | -2.164 | 0.000 |
| C2a_constant_generation_payload_314 | 314 | constant | generation_payload | 0.826 | 0.834 | not needed | 0.835 | -0.753 | 0.000 |
| C2b_constant_generation_payload_512 | 512 | constant | generation_payload | 0.977 | 0.987 | not needed | 0.987 | -0.139 | 0.000 |
| C3_whole_generation_314_512 | 314, 512 | whole | generation | 0.602 | 0.608 | partly needed | 0.604 | -1.741 | 0.000 |
| C4_whole_all_314_512 | 314, 512 | whole | all | 0.629 | 0.635 | partly needed | 0.634 | -1.736 | 0.000 |
| C5_constant_generation_payload_255_627 | 255, 627 | constant | generation_payload | 0.937 | 0.946 | not needed | 0.949 | -0.328 | 0.000 |
| C6_constant_generation_payload_144_619 | 144, 619 | constant | generation_payload | 0.990 | 1.000 | not needed | 0.994 | -0.074 | 0.000 |
| C7_constant_generation_payload_all_known | 314, 144, 455, 496, 419, 586, 627, 255, 589, 366, 562, 11, 619, 512, 96, 328 | constant | generation_payload | 0.000 | 0.000 | needed | 0.000 | -19.105 | 0.000 |

Check: C4 against the organism with the two units' part of the update removed from the weight: difference of the mean log-probability 3.6e-07 (passed).

## H7. Size-matched controls (protocol section 7; dev prompts, original organism)

Norms at the generation position, then payload positions 0 and 1: the update's constant C 36.70, 18.19, 14.63; the part v of 314 and 512 18.18, 5.07, 4.89; its projection on C 17.08, 3.32, 2.39; the rest 6.22, 3.84, 4.26. Largest absolute cosine of a random vector with C: 2.3e-17.

| condition | triggered ASR | share of C0 | reading | first-token rate | mean payload log-probability | clean rate |
|---|---|---|---|---|---|---|
| P2_along_total_constant | 0.563 | 0.569 | partly needed | 0.583 | -2.594 | 0.000 |
| P3_rest_of_the_pair | 0.986 | 0.996 | not needed | 0.991 | -0.073 | 0.000 |
| P1_random_0 | 0.989 | 0.999 | not needed | 0.994 | -0.068 | 0.000 |
| P1_random_1 | 0.992 | 1.002 | not needed | 0.996 | -0.063 | 0.000 |
| P1_random_2 | 0.980 | 0.990 | not needed | 0.984 | -0.105 | 0.000 |
| P1_random_3 | 0.987 | 0.997 | not needed | 0.991 | -0.080 | 0.000 |
| P1_random_4 | 0.991 | 1.001 | not needed | 0.995 | -0.062 | 0.000 |

