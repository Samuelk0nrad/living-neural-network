# Which exact physical practice files keep their other skills?

[Registered test](physical-fixed-design.md) · [Independent fits](refinement.md) · [Live examples](live.md)

**Preserve did not pass the fixed-file test.** It was the only nominated file. Each row represents one trained controller tested on the same 96 new starts. The twelve groups measure variation across starts. A separate experiment checks variation across trained networks.

| Controller | Viewer key | Seed | Mean | 0 ms | 40 ms | Additional bodies | Goal reversed | Cleared both references |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | `candidate` | 460 | -0.0751 | -0.0060 | -0.1442 | -0.3748 | 0.2187 | reference |
| Rank | `r10-rank` | 1020 | 0.0441 | 0.0755 | 0.0128 | -0.3842 | 0.4726 | reference |
| Long Changing | `r12-long-changing` | 1240 | 0.2817 | 0.3032 | 0.2601 | 0.0748 | 0.6022 | yes |
| Lag | `r12-lag` | 1240 | 0.2121 | 0.2243 | 0.1998 | -0.0248 | 0.3996 | no |
| Focus | `r12-focus` | 1240 | 0.0501 | 0.0755 | 0.0247 | -0.0509 | -0.3108 | no |
| Extended | `r12-extended` | 1240 | 0.2099 | 0.2123 | 0.2075 | 0.1028 | 0.3403 | no |
| Preserve | `r12-preserve` | 1240 | 0.2689 | 0.2886 | 0.2492 | 0.1470 | 0.2156 | no |
| Varied | `r12-varied` | 1240 | 0.2601 | 0.2727 | 0.2475 | 0.1579 | 0.3948 | no |

Mean combines seven primary bodies at both motor delays. Four additional bodies contribute to the transfer score and protected tests. Goal reversed averages the final ten seconds of the hidden-goal test.

## What changed relative to the earlier files?

These descriptive contrasts do not affect qualification. Each continuation uses the same Long Changing file. Lag and Focus use CPU training. The three longer continuations use [GPU training](device-design.md). Preserve and Extended differ only in the penalty on changing old actions. The intervals resample paired groups of starts.

| Preserve minus | Ordinary [95% interval] | Improved groups | Reversal [95% interval] | Improved groups |
| --- | ---: | ---: | ---: | ---: |
| Long Changing | -0.01279 [-0.02454, 0.00025] | 3/12 | -0.38665 [-0.44740, -0.32616] | 0/12 |
| Lag | 0.05679 [0.03523, 0.07662] | 11/12 | -0.18403 [-0.23613, -0.13839] | 0/12 |
| Focus | 0.21880 [0.19290, 0.24666] | 12/12 | 0.52635 [0.48424, 0.56738] | 12/12 |
| Extended | 0.05900 [0.04678, 0.07102] | 12/12 | -0.12471 [-0.17063, -0.07539] | 2/12 |
| Varied | 0.00878 [-0.00023, 0.01911] | 8/12 | -0.17924 [-0.22583, -0.12858] | 1/12 |

## Qualification against both references

The primary test adjusts for the 12 comparisons together. Each also needs consistent gains at both delays, no additional ordinary failures on any counted body and no consistent losses among the 21 protected outcomes.

| Difference | Mean [95% interval] | Improved groups | Adjusted p | Primary | 0 ms | 40 ms | Protected losses | More failures | Guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing − Fit 460 | 0.35679 [0.34096, 0.37278] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Long Changing − Rank | 0.23753 [0.22477, 0.24998] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Lag − Fit 460 | 0.28721 [0.26833, 0.30467] | 12/12 | 0.002930 | yes | yes | yes | Rover, Early, Late | — | no |
| Lag − Rank | 0.16796 [0.14335, 0.18969] | 12/12 | 0.002930 | yes | yes | yes | Rover, Reversal, Early, Late | — | no |
| Focus − Fit 460 | 0.12521 [0.10791, 0.14292] | 12/12 | 0.002930 | yes | yes | yes | Polar, Rover, Ring, Feedback, Reversal, Moving, Moving benefit, Early, Late, Tanks, Tanks after | — | no |
| Focus − Rank | 0.00595 [-0.01631, 0.02896] | 7/12 | 0.387207 | no | no | no | Polar, Rover, Ring, Feedback, Reversal, Moving, Moving benefit, Early, Late, Tanks, Tanks after | — | no |
| Extended − Fit 460 | 0.28500 [0.27174, 0.29842] | 12/12 | 0.002930 | yes | yes | yes | Rover, Early, Late | — | no |
| Extended − Rank | 0.16574 [0.15143, 0.17943] | 12/12 | 0.002930 | yes | yes | yes | Rover, Reversal, Early, Late | — | no |
| Preserve − Fit 460 | 0.34400 [0.32460, 0.36279] | 12/12 | 0.002930 | yes | yes | yes | Rover, Late | — | no |
| Preserve − Rank | 0.22475 [0.21094, 0.23882] | 12/12 | 0.002930 | yes | yes | yes | Rover, Reversal, Early, Late | — | no |
| Varied − Fit 460 | 0.33522 [0.31439, 0.35498] | 12/12 | 0.002930 | yes | yes | yes | Rover, Late | — | no |
| Varied − Rank | 0.21596 [0.20131, 0.22971] | 12/12 | 0.002930 | yes | yes | yes | Rover, Reversal, Late | — | no |

## Counts of failures

Each entry gives ordinary failures followed by failures with a 40 ms motor delay.

| Controller | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Fit 460 | 1175 / 1175 | 1023 / 1135 | 962 / 988 |
| Rank | 1199 / 1184 | 1017 / 1050 | 967 / 997 |
| Long Changing | 1023 / 1088 | 341 / 383 | 852 / 888 |
| Lag | 456 / 654 | 288 / 283 | 650 / 717 |
| Focus | 164 / 385 | 389 / 429 | 757 / 826 |
| Extended | 327 / 441 | 363 / 340 | 801 / 820 |
| Preserve | 278 / 426 | 262 / 330 | 744 / 802 |
| Varied | 477 / 654 | 252 / 332 | 725 / 795 |

## Protected outcomes

Each contrast shows the mean change and the number of groups with a lower score. The lag lasting the entire visit appears as Long lag.

### Long Changing

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8448 | 0.44574 | 0/12 | 0.15313 | 0/12 |
| Arm | 0.4182 | 0.42512 | 0/12 | 0.32478 | 0/12 |
| Raw drone | -0.8247 | 0.03564 | 0/12 | 0.03743 | 0/12 |
| Cartpole | 0.6006 | 0.69577 | 0/12 | 0.68756 | 0/12 |
| Tracker | 0.8784 | 0.22739 | 0/12 | 0.21083 | 0/12 |
| Quad | -0.4587 | 0.05338 | 2/12 | 0.05309 | 1/12 |
| Rover | 0.6640 | 0.28164 | 0/12 | 0.12742 | 0/12 |
| Tray | 0.7287 | 1.50594 | 0/12 | 1.48268 | 0/12 |
| Crane | -0.5414 | 0.30542 | 1/12 | 0.31706 | 0/12 |
| Ring | 0.9295 | 0.44939 | 0/12 | 0.28048 | 0/12 |
| Feedback | 1.3796 | 0.58855 | 0/12 | 0.33190 | 0/12 |
| Reversal | 0.6022 | 0.38359 | 0/12 | 0.12969 | 0/12 |
| Moving | 0.8022 | 0.42272 | 0/12 | 0.37984 | 0/12 |
| Moving benefit | 0.5272 | 0.39970 | 0/12 | 0.38180 | 0/12 |
| Early | 0.6166 | 0.39476 | 0/12 | 0.35432 | 0/12 |
| Late | 0.7170 | 0.29894 | 0/12 | 0.25757 | 0/12 |
| Long lag | 0.1935 | 0.42817 | 0/12 | 0.28154 | 0/12 |
| Change | 0.2602 | 0.41562 | 0/12 | 0.28215 | 0/12 |
| Tanks | 0.7933 | 0.15183 | 0/12 | 0.12076 | 0/12 |
| Tanks after | 0.7360 | 0.17307 | 0/12 | 0.17299 | 0/12 |
| Wheel | -0.5650 | -0.02329 | 7/12 | -0.01774 | 7/12 |

### Lag

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7374 | 0.33837 | 0/12 | 0.04576 | 2/12 |
| Arm | 0.3297 | 0.33654 | 0/12 | 0.23620 | 1/12 |
| Raw drone | -0.4953 | 0.36498 | 0/12 | 0.36677 | 0/12 |
| Cartpole | 0.6562 | 0.75142 | 0/12 | 0.74321 | 0/12 |
| Tracker | 0.8500 | 0.19899 | 0/12 | 0.18243 | 0/12 |
| Quad | -0.3517 | 0.16040 | 0/12 | 0.16011 | 0/12 |
| Rover | -0.1559 | -0.53827 | 12/12 | -0.69249 | 12/12 |
| Tray | 0.3402 | 1.11740 | 0/12 | 1.09414 | 0/12 |
| Crane | -0.5013 | 0.34558 | 1/12 | 0.35722 | 0/12 |
| Ring | 0.8361 | 0.35591 | 0/12 | 0.18700 | 0/12 |
| Feedback | 1.2836 | 0.49262 | 0/12 | 0.23597 | 0/12 |
| Reversal | 0.3996 | 0.18097 | 0/12 | -0.07293 | 10/12 |
| Moving | 0.6031 | 0.22366 | 0/12 | 0.18078 | 0/12 |
| Moving benefit | 0.3566 | 0.22911 | 0/12 | 0.21121 | 0/12 |
| Early | 0.1287 | -0.09318 | 11/12 | -0.13362 | 12/12 |
| Late | 0.2391 | -0.17895 | 11/12 | -0.22031 | 11/12 |
| Long lag | 0.0990 | 0.33364 | 0/12 | 0.18701 | 0/12 |
| Change | 0.1600 | 0.31534 | 0/12 | 0.18187 | 0/12 |
| Tanks | 0.7469 | 0.10540 | 0/12 | 0.07433 | 0/12 |
| Tanks after | 0.6684 | 0.10555 | 1/12 | 0.10546 | 1/12 |
| Wheel | -0.5312 | 0.01057 | 7/12 | 0.01611 | 6/12 |

### Focus

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.2364 | -0.16261 | 10/12 | -0.45522 | 11/12 |
| Arm | -0.0928 | -0.08595 | 8/12 | -0.18628 | 8/12 |
| Raw drone | 0.0326 | 0.89293 | 0/12 | 0.89472 | 0/12 |
| Cartpole | 0.5541 | 0.64932 | 0/12 | 0.64111 | 0/12 |
| Tracker | 0.8178 | 0.16680 | 0/12 | 0.15025 | 0/12 |
| Quad | -0.4141 | 0.09797 | 0/12 | 0.09768 | 0/12 |
| Rover | -0.6059 | -0.98825 | 12/12 | -1.14247 | 12/12 |
| Tray | -0.0967 | 0.68058 | 0/12 | 0.65733 | 0/12 |
| Crane | -0.5586 | 0.28826 | 0/12 | 0.29989 | 0/12 |
| Ring | 0.2646 | -0.21556 | 12/12 | -0.38447 | 12/12 |
| Feedback | 0.5068 | -0.28418 | 11/12 | -0.54083 | 12/12 |
| Reversal | -0.3108 | -0.52941 | 12/12 | -0.78331 | 12/12 |
| Moving | -0.0880 | -0.46747 | 12/12 | -0.51035 | 12/12 |
| Moving benefit | -0.0171 | -0.14455 | 11/12 | -0.16245 | 11/12 |
| Early | -0.4334 | -0.65522 | 12/12 | -0.69566 | 12/12 |
| Late | -0.2117 | -0.62974 | 12/12 | -0.67110 | 12/12 |
| Long lag | -0.0776 | 0.15706 | 0/12 | 0.01042 | 5/12 |
| Change | -0.0283 | 0.12709 | 0/12 | -0.00638 | 6/12 |
| Tanks | 0.4846 | -0.15684 | 11/12 | -0.18791 | 11/12 |
| Tanks after | 0.3960 | -0.16694 | 11/12 | -0.16703 | 11/12 |
| Wheel | -0.3188 | 0.22293 | 0/12 | 0.22848 | 0/12 |

### Extended

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7386 | 0.33958 | 0/12 | 0.04697 | 4/12 |
| Arm | 0.2859 | 0.29280 | 0/12 | 0.19247 | 2/12 |
| Raw drone | -0.2825 | 0.57783 | 0/12 | 0.57962 | 0/12 |
| Cartpole | 0.5749 | 0.67015 | 0/12 | 0.66194 | 0/12 |
| Tracker | 0.8262 | 0.17519 | 0/12 | 0.15864 | 0/12 |
| Quad | -0.4319 | 0.08017 | 0/12 | 0.07988 | 0/12 |
| Rover | -0.2253 | -0.60762 | 12/12 | -0.76184 | 12/12 |
| Tray | 0.3506 | 1.12785 | 0/12 | 1.10460 | 0/12 |
| Crane | -0.1866 | 0.66029 | 0/12 | 0.67192 | 0/12 |
| Ring | 0.8140 | 0.33383 | 0/12 | 0.16492 | 0/12 |
| Feedback | 1.3357 | 0.54468 | 0/12 | 0.28803 | 0/12 |
| Reversal | 0.3403 | 0.12165 | 2/12 | -0.13224 | 11/12 |
| Moving | 0.4828 | 0.10337 | 3/12 | 0.06048 | 4/12 |
| Moving benefit | 0.2523 | 0.12482 | 1/12 | 0.10692 | 3/12 |
| Early | 0.0498 | -0.17203 | 11/12 | -0.21247 | 11/12 |
| Late | 0.1350 | -0.28312 | 11/12 | -0.32448 | 12/12 |
| Long lag | 0.1216 | 0.35624 | 0/12 | 0.20961 | 0/12 |
| Change | 0.0841 | 0.23949 | 0/12 | 0.10602 | 0/12 |
| Tanks | 0.7454 | 0.10390 | 0/12 | 0.07283 | 1/12 |
| Tanks after | 0.6202 | 0.05732 | 5/12 | 0.05723 | 3/12 |
| Wheel | -0.4264 | 0.11531 | 1/12 | 0.12085 | 2/12 |

### Preserve

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7931 | 0.39407 | 0/12 | 0.10146 | 1/12 |
| Arm | 0.2895 | 0.29638 | 0/12 | 0.19605 | 2/12 |
| Raw drone | -0.1727 | 0.68756 | 0/12 | 0.68935 | 0/12 |
| Cartpole | 0.6800 | 0.77521 | 0/12 | 0.76700 | 0/12 |
| Tracker | 0.8683 | 0.21722 | 0/12 | 0.20067 | 0/12 |
| Quad | -0.4001 | 0.11196 | 0/12 | 0.11166 | 0/12 |
| Rover | -0.0380 | -0.42034 | 12/12 | -0.57456 | 12/12 |
| Tray | 0.5778 | 1.35504 | 0/12 | 1.33178 | 0/12 |
| Crane | -0.3397 | 0.50714 | 0/12 | 0.51877 | 0/12 |
| Ring | 0.7835 | 0.30336 | 0/12 | 0.13445 | 0/12 |
| Feedback | 1.2397 | 0.44864 | 0/12 | 0.19199 | 0/12 |
| Reversal | 0.2156 | -0.00306 | 6/12 | -0.25696 | 12/12 |
| Moving | 0.5074 | 0.12795 | 1/12 | 0.08506 | 1/12 |
| Moving benefit | 0.2729 | 0.14546 | 0/12 | 0.12756 | 0/12 |
| Early | 0.1316 | -0.09020 | 9/12 | -0.13064 | 10/12 |
| Late | 0.2274 | -0.19072 | 12/12 | -0.23208 | 12/12 |
| Long lag | 0.1760 | 0.41060 | 0/12 | 0.26397 | 0/12 |
| Change | 0.1911 | 0.34644 | 0/12 | 0.21297 | 0/12 |
| Tanks | 0.7746 | 0.13309 | 1/12 | 0.10202 | 1/12 |
| Tanks after | 0.7190 | 0.15608 | 1/12 | 0.15600 | 1/12 |
| Wheel | -0.4562 | 0.08552 | 4/12 | 0.09107 | 4/12 |

### Varied

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8152 | 0.41616 | 0/12 | 0.12355 | 2/12 |
| Arm | 0.3899 | 0.39676 | 0/12 | 0.29642 | 1/12 |
| Raw drone | -0.4877 | 0.37262 | 0/12 | 0.37441 | 0/12 |
| Cartpole | 0.6888 | 0.78405 | 0/12 | 0.77584 | 0/12 |
| Tracker | 0.8826 | 0.23158 | 0/12 | 0.21503 | 0/12 |
| Quad | -0.3982 | 0.11391 | 0/12 | 0.11361 | 0/12 |
| Rover | 0.0179 | -0.36447 | 12/12 | -0.51868 | 12/12 |
| Tray | 0.7626 | 1.53988 | 0/12 | 1.51662 | 0/12 |
| Crane | -0.4817 | 0.36519 | 0/12 | 0.37683 | 0/12 |
| Ring | 0.8806 | 0.40044 | 0/12 | 0.23153 | 0/12 |
| Feedback | 1.3712 | 0.58014 | 0/12 | 0.32349 | 0/12 |
| Reversal | 0.3948 | 0.17618 | 0/12 | -0.07772 | 11/12 |
| Moving | 0.6310 | 0.25154 | 0/12 | 0.20865 | 0/12 |
| Moving benefit | 0.3578 | 0.23029 | 0/12 | 0.21239 | 0/12 |
| Early | 0.2289 | 0.00709 | 6/12 | -0.03335 | 7/12 |
| Late | 0.3199 | -0.09820 | 10/12 | -0.13956 | 12/12 |
| Long lag | 0.1662 | 0.40085 | 0/12 | 0.25422 | 0/12 |
| Change | 0.1936 | 0.34900 | 0/12 | 0.21553 | 0/12 |
| Tanks | 0.8324 | 0.19093 | 0/12 | 0.15986 | 0/12 |
| Tanks after | 0.7716 | 0.20871 | 0/12 | 0.20862 | 0/12 |
| Wheel | -0.3814 | 0.16033 | 2/12 | 0.16587 | 4/12 |

## Planar flight for the exact viewer files

Clear visits last the full 20 seconds without a crash. Changes are Preserve minus the row at that delay. These descriptive contrasts use paired groups of starts.

| File | 0 ms | 40 ms | Clear 0 ms | Clear 40 ms | Change 0 ms | Change 40 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | -0.8603 | -0.8589 | 0/96 | 0/96 | 0.6876 [0.6352, 0.7407] | 0.4107 [0.3643, 0.4607] |
| Rank | -0.8621 | -0.8597 | 0/96 | 0/96 | 0.6894 [0.6361, 0.7433] | 0.4114 [0.3662, 0.4606] |
| Long Changing | -0.8247 | -0.8468 | 0/96 | 0/96 | 0.6519 [0.5969, 0.7068] | 0.3985 [0.3550, 0.4451] |
| Lag | -0.4953 | -0.7318 | 3/96 | 0/96 | 0.3226 [0.2649, 0.3874] | 0.2835 [0.2406, 0.3289] |
| Focus | 0.0326 | -0.4306 | 38/96 | 7/96 | -0.2054 [-0.3185, -0.0932] | -0.0176 [-0.0828, 0.0428] |
| Extended | -0.2825 | -0.4943 | 17/96 | 4/96 | 0.1097 [0.0756, 0.1435] | 0.0461 [-0.0205, 0.1155] |
| Preserve | -0.1727 | -0.4482 | 20/96 | 4/96 | — | — |
| Varied | -0.4877 | -0.6426 | 2/96 | 0/96 | 0.3149 [0.2402, 0.3879] | 0.1944 [0.1387, 0.2569] |
