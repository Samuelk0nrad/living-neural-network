# The weights in the live viewer

[Study and criteria](installed-design.md) · [Independent training runs](results.md) · [Watch a live example](live.md)

Each row uses one file on the same 96 new physical starts, divided into twelve groups of eight. Variation here comes from the simulated situations. The independent training comparisons answer a separate question about how reliably we can produce a good model. All settings are frozen throughout each visit.

| Fixed file | Viewer key | Mean | 0 ms | 40 ms | Additional bodies | Goal reversed | Cleared both references |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | `candidate` | -0.0737 | -0.0028 | -0.1445 | -0.3689 | 0.2828 | reference |
| Rank | `r10-rank` | 0.0361 | 0.0645 | 0.0076 | -0.3804 | 0.4985 | reference |
| Physics first | `r12-joint` | 0.2474 | 0.2589 | 0.2358 | 0.0012 | 0.1852 | no |
| Parent | `r12-parent` | 0.2565 | 0.2793 | 0.2337 | 0.0440 | 0.1305 | no |
| Visible | `r12-visible` | 0.2508 | 0.2715 | 0.2301 | 0.0224 | 0.2285 | no |
| Fixed | `r12-fixed` | 0.2165 | 0.2257 | 0.2072 | -0.0288 | 0.4840 | yes |
| Changing | `r12-changing` | 0.2395 | 0.2656 | 0.2134 | -0.0591 | 0.5958 | yes |
| Mixed | `r12-mixed` | 0.2629 | 0.2879 | 0.2379 | 0.0737 | 0.4699 | yes |

The first three scores use the seven main bodies. The next score uses all four additional bodies. Goal reversed is the mean over the final ten seconds of the separate hidden-goal test.

## How often did the gain hold up?

The interval resamples groups of starts. Adjusted p accounts for all twelve comparisons. Criteria include a positive lower bound, at least ten paired improvements and adjusted p below 0.05. Passing the mean comparison alone does not clear the guard tests.

| Difference | Mean [95% interval] | Improved groups | Adjusted p | Primary | 0 ms | 40 ms | Protected losses | More failures | Guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Physics first − Fit 460 | 0.32103 [0.30371, 0.33718] | 12/12 | 0.002930 | yes | yes | yes | Reversal, Wheel | — | no |
| Physics first − Rank | 0.21132 [0.19326, 0.22944] | 12/12 | 0.002930 | yes | yes | yes | Reversal, Wheel | — | no |
| Parent − Fit 460 | 0.33013 [0.31533, 0.34382] | 12/12 | 0.002930 | yes | yes | yes | Reversal | — | no |
| Parent − Rank | 0.22043 [0.20345, 0.23625] | 12/12 | 0.002930 | yes | yes | yes | Reversal | — | no |
| Visible − Fit 460 | 0.32445 [0.30876, 0.34001] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Visible − Rank | 0.21474 [0.19685, 0.23162] | 12/12 | 0.002930 | yes | yes | yes | Reversal | — | no |
| Fixed − Fit 460 | 0.29012 [0.27821, 0.30193] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Fixed − Rank | 0.18042 [0.16556, 0.19399] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Changing − Fit 460 | 0.31315 [0.30100, 0.32486] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Changing − Rank | 0.20344 [0.19313, 0.21391] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Mixed − Fit 460 | 0.33657 [0.32291, 0.35111] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |
| Mixed − Rank | 0.22687 [0.21181, 0.24088] | 12/12 | 0.002930 | yes | yes | yes | — | — | yes |

## Counts of failures

Entries give the total count over 96 starts with ordinary motors, then the total with 40 ms of lag. Any increase at ordinary speed on a counted body blocks the guard comparison.

| File | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Fit 460 | 1185 / 1182 | 998 / 1137 | 956 / 978 |
| Rank | 1207 / 1199 | 1028 / 1065 | 970 / 1003 |
| Physics first | 943 / 1016 | 489 / 461 | 801 / 854 |
| Parent | 1096 / 1166 | 439 / 456 | 841 / 889 |
| Visible | 1120 / 1146 | 436 / 425 | 860 / 904 |
| Fixed | 1026 / 1119 | 508 / 503 | 820 / 881 |
| Changing | 1050 / 1107 | 347 / 445 | 811 / 883 |
| Mixed | 1059 / 1133 | 327 / 431 | 820 / 884 |

## All protected outcomes

For each outcome, the table gives the difference relative to each reference and the number of groups with a lower value. A negative mean with losses in ten or more groups is a protected loss.

### Physics first

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8230 | 0.35757 | 0/12 | 0.13691 | 0/12 |
| Arm | 0.3202 | 0.32849 | 0/12 | 0.25570 | 0/12 |
| Raw drone | -0.8200 | 0.05195 | 0/12 | 0.05334 | 0/12 |
| Cartpole | 0.4499 | 0.51987 | 0/12 | 0.55125 | 0/12 |
| Tracker | 0.8144 | 0.15906 | 0/12 | 0.11846 | 0/12 |
| Quad | -0.4277 | 0.07934 | 0/12 | 0.08832 | 0/12 |
| Rover | 0.6526 | 0.33588 | 1/12 | 0.15714 | 1/12 |
| Tray | 0.6422 | 1.41842 | 0/12 | 1.38994 | 0/12 |
| Crane | -0.7197 | 0.09346 | 3/12 | 0.11812 | 1/12 |
| Ring | 0.7722 | 0.32166 | 0/12 | 0.11750 | 0/12 |
| Feedback | 1.2208 | 0.44323 | 0/12 | 0.16588 | 0/12 |
| Reversal | 0.1852 | -0.09766 | 12/12 | -0.31330 | 12/12 |
| Moving | 0.4383 | 0.05317 | 2/12 | 0.01664 | 4/12 |
| Moving benefit | 0.1706 | 0.04650 | 2/12 | 0.02050 | 5/12 |
| Early | 0.6247 | 0.43554 | 0/12 | 0.36805 | 0/12 |
| Late | 0.6704 | 0.27511 | 0/12 | 0.22254 | 0/12 |
| Long | 0.1887 | 0.43240 | 0/12 | 0.28132 | 0/12 |
| Change | 0.2354 | 0.40063 | 0/12 | 0.25251 | 0/12 |
| Tanks | 0.8055 | 0.15952 | 0/12 | 0.12385 | 0/12 |
| Tanks after | 0.7537 | 0.17491 | 1/12 | 0.17974 | 1/12 |
| Wheel | -0.6053 | -0.06446 | 10/12 | -0.03692 | 10/12 |

### Parent

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8525 | 0.38710 | 0/12 | 0.16644 | 0/12 |
| Arm | 0.3268 | 0.33512 | 0/12 | 0.26232 | 0/12 |
| Raw drone | -0.8380 | 0.03394 | 0/12 | 0.03533 | 0/12 |
| Cartpole | 0.4960 | 0.56594 | 0/12 | 0.59732 | 0/12 |
| Tracker | 0.8907 | 0.23530 | 0/12 | 0.19471 | 0/12 |
| Quad | -0.4562 | 0.05085 | 0/12 | 0.05982 | 0/12 |
| Rover | 0.6833 | 0.36655 | 0/12 | 0.18782 | 1/12 |
| Tray | 0.6816 | 1.45782 | 0/12 | 1.42934 | 0/12 |
| Crane | -0.6943 | 0.11887 | 1/12 | 0.14353 | 1/12 |
| Ring | 0.7406 | 0.29008 | 0/12 | 0.08591 | 1/12 |
| Feedback | 1.2229 | 0.44534 | 0/12 | 0.16799 | 0/12 |
| Reversal | 0.1305 | -0.15233 | 12/12 | -0.36797 | 12/12 |
| Moving | 0.3898 | 0.00475 | 5/12 | -0.03178 | 8/12 |
| Moving benefit | 0.1223 | -0.00180 | 8/12 | -0.02780 | 8/12 |
| Early | 0.6286 | 0.43935 | 0/12 | 0.37187 | 0/12 |
| Late | 0.6938 | 0.29853 | 0/12 | 0.24596 | 0/12 |
| Long | 0.1918 | 0.43549 | 0/12 | 0.28441 | 0/12 |
| Change | 0.2590 | 0.42427 | 0/12 | 0.27616 | 0/12 |
| Tanks | 0.8405 | 0.19448 | 0/12 | 0.15881 | 0/12 |
| Tanks after | 0.8102 | 0.23139 | 0/12 | 0.23621 | 0/12 |
| Wheel | -0.5398 | 0.00107 | 6/12 | 0.02860 | 6/12 |

### Visible

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8215 | 0.35610 | 0/12 | 0.13544 | 0/12 |
| Arm | 0.2993 | 0.30756 | 0/12 | 0.23476 | 1/12 |
| Raw drone | -0.8488 | 0.02307 | 0/12 | 0.02446 | 0/12 |
| Cartpole | 0.5025 | 0.57242 | 0/12 | 0.60380 | 0/12 |
| Tracker | 0.8788 | 0.22341 | 0/12 | 0.18282 | 0/12 |
| Quad | -0.4632 | 0.04386 | 1/12 | 0.05284 | 0/12 |
| Rover | 0.7106 | 0.39385 | 0/12 | 0.21512 | 0/12 |
| Tray | 0.6744 | 1.45057 | 0/12 | 1.42209 | 0/12 |
| Crane | -0.6607 | 0.15246 | 0/12 | 0.17711 | 0/12 |
| Ring | 0.7849 | 0.33439 | 0/12 | 0.13023 | 0/12 |
| Feedback | 1.2616 | 0.48401 | 0/12 | 0.20666 | 0/12 |
| Reversal | 0.2285 | -0.05432 | 9/12 | -0.26996 | 12/12 |
| Moving | 0.4765 | 0.09140 | 1/12 | 0.05487 | 0/12 |
| Moving benefit | 0.2207 | 0.09655 | 2/12 | 0.07055 | 1/12 |
| Early | 0.6768 | 0.48759 | 0/12 | 0.42011 | 0/12 |
| Late | 0.7197 | 0.32445 | 0/12 | 0.27188 | 0/12 |
| Long | 0.1844 | 0.42804 | 0/12 | 0.27697 | 0/12 |
| Change | 0.2220 | 0.38726 | 0/12 | 0.23915 | 0/12 |
| Tanks | 0.8364 | 0.19042 | 0/12 | 0.15475 | 0/12 |
| Tanks after | 0.7894 | 0.21059 | 0/12 | 0.21541 | 0/12 |
| Wheel | -0.5605 | -0.01969 | 8/12 | 0.00785 | 5/12 |

### Fixed

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8020 | 0.33659 | 0/12 | 0.11594 | 0/12 |
| Arm | 0.2845 | 0.29283 | 0/12 | 0.22003 | 1/12 |
| Raw drone | -0.8261 | 0.04580 | 0/12 | 0.04719 | 0/12 |
| Cartpole | 0.4217 | 0.49162 | 0/12 | 0.52300 | 0/12 |
| Tracker | 0.8476 | 0.19223 | 0/12 | 0.15163 | 0/12 |
| Quad | -0.4477 | 0.05934 | 1/12 | 0.06832 | 0/12 |
| Rover | 0.4979 | 0.18117 | 2/12 | 0.00244 | 5/12 |
| Tray | 0.5098 | 1.28603 | 0/12 | 1.25755 | 0/12 |
| Crane | -0.6084 | 0.20480 | 1/12 | 0.22946 | 1/12 |
| Ring | 0.9518 | 0.50128 | 0/12 | 0.29711 | 0/12 |
| Feedback | 1.4582 | 0.68065 | 0/12 | 0.40330 | 0/12 |
| Reversal | 0.4840 | 0.20121 | 0/12 | -0.01443 | 6/12 |
| Moving | 0.5925 | 0.20742 | 0/12 | 0.17090 | 0/12 |
| Moving benefit | 0.3165 | 0.19240 | 0/12 | 0.16640 | 0/12 |
| Early | 0.4331 | 0.24394 | 0/12 | 0.17646 | 1/12 |
| Late | 0.6062 | 0.21093 | 0/12 | 0.15837 | 0/12 |
| Long | 0.1619 | 0.40556 | 0/12 | 0.25448 | 0/12 |
| Change | 0.2381 | 0.40339 | 0/12 | 0.25528 | 0/12 |
| Tanks | 0.8163 | 0.17031 | 0/12 | 0.13464 | 0/12 |
| Tanks after | 0.7869 | 0.20811 | 0/12 | 0.21293 | 0/12 |
| Wheel | -0.5933 | -0.05248 | 8/12 | -0.02495 | 8/12 |

### Changing

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.7983 | 0.33285 | 0/12 | 0.11219 | 0/12 |
| Arm | 0.2755 | 0.28381 | 0/12 | 0.21102 | 1/12 |
| Raw drone | -0.8308 | 0.04114 | 0/12 | 0.04252 | 0/12 |
| Cartpole | 0.5922 | 0.66213 | 0/12 | 0.69351 | 0/12 |
| Tracker | 0.8697 | 0.21433 | 0/12 | 0.17373 | 0/12 |
| Quad | -0.4271 | 0.07993 | 0/12 | 0.08891 | 0/12 |
| Rover | 0.5812 | 0.26445 | 1/12 | 0.08571 | 3/12 |
| Tray | 0.4285 | 1.20476 | 0/12 | 1.17628 | 0/12 |
| Crane | -0.5959 | 0.21726 | 1/12 | 0.24191 | 1/12 |
| Ring | 0.9006 | 0.45012 | 0/12 | 0.24595 | 0/12 |
| Feedback | 1.4246 | 0.64702 | 0/12 | 0.36968 | 0/12 |
| Reversal | 0.5958 | 0.31301 | 0/12 | 0.09737 | 0/12 |
| Moving | 0.7695 | 0.38438 | 0/12 | 0.34785 | 0/12 |
| Moving benefit | 0.4979 | 0.37380 | 0/12 | 0.34780 | 0/12 |
| Early | 0.4757 | 0.28648 | 0/12 | 0.21900 | 0/12 |
| Late | 0.6230 | 0.22780 | 0/12 | 0.17523 | 0/12 |
| Long | 0.1550 | 0.39870 | 0/12 | 0.24762 | 0/12 |
| Change | 0.2354 | 0.40071 | 0/12 | 0.25260 | 0/12 |
| Tanks | 0.8121 | 0.16609 | 0/12 | 0.13042 | 0/12 |
| Tanks after | 0.7801 | 0.20133 | 0/12 | 0.20616 | 0/12 |
| Wheel | -0.5933 | -0.05251 | 9/12 | -0.02497 | 8/12 |

### Mixed

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8529 | 0.38745 | 0/12 | 0.16679 | 0/12 |
| Arm | 0.2827 | 0.29096 | 0/12 | 0.21816 | 1/12 |
| Raw drone | -0.8366 | 0.03527 | 0/12 | 0.03666 | 0/12 |
| Cartpole | 0.6065 | 0.67644 | 0/12 | 0.70781 | 0/12 |
| Tracker | 0.8936 | 0.23821 | 0/12 | 0.19761 | 0/12 |
| Quad | -0.4396 | 0.06736 | 0/12 | 0.07634 | 0/12 |
| Rover | 0.6562 | 0.33952 | 0/12 | 0.16078 | 0/12 |
| Tray | 0.7090 | 1.48520 | 0/12 | 1.45672 | 0/12 |
| Crane | -0.5377 | 0.27548 | 0/12 | 0.30014 | 0/12 |
| Ring | 0.8698 | 0.41928 | 0/12 | 0.21511 | 0/12 |
| Feedback | 1.4027 | 0.62511 | 0/12 | 0.34776 | 0/12 |
| Reversal | 0.4699 | 0.18712 | 0/12 | -0.02852 | 9/12 |
| Moving | 0.6651 | 0.28000 | 0/12 | 0.24347 | 0/12 |
| Moving benefit | 0.3905 | 0.26638 | 0/12 | 0.24038 | 0/12 |
| Early | 0.5831 | 0.39385 | 0/12 | 0.32637 | 0/12 |
| Late | 0.6743 | 0.27903 | 0/12 | 0.22646 | 0/12 |
| Long | 0.2021 | 0.44574 | 0/12 | 0.29466 | 0/12 |
| Change | 0.2475 | 0.41275 | 0/12 | 0.26464 | 0/12 |
| Tanks | 0.8397 | 0.19371 | 0/12 | 0.15804 | 0/12 |
| Tanks after | 0.7945 | 0.21570 | 0/12 | 0.22052 | 0/12 |
| Wheel | -0.5324 | 0.00846 | 6/12 | 0.03600 | 4/12 |
