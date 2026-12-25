# Does the longer-trained file pass the live comparison?

[Study and criteria](duration-fixed-design.md) · [Independent fits](duration.md) · [Original fixed files](installed.md)

**Long Mixed did not pass the fixed-file test.** It was the only nominated file. Each row represents one trained controller tested on the same 96 new starts. The twelve groups measure variation across starts. A separate experiment checks variation across trained networks.

| Controller | Viewer key | Seed | Mean | 0 ms | 40 ms | Additional bodies | Goal reversed | Cleared both references |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fit 460 | `candidate` | 460 | -0.0843 | -0.0101 | -0.1585 | -0.3786 | 0.3056 | reference |
| Rank | `r10-rank` | 1020 | 0.0438 | 0.0737 | 0.0139 | -0.3787 | 0.5191 | reference |
| Mixed | `r12-mixed` | 201260 | 0.2743 | 0.2908 | 0.2577 | 0.0733 | 0.4812 | yes |
| Long | `r12-long` | 1240 | 0.3046 | 0.3147 | 0.2944 | 0.0713 | 0.2271 | no |
| Long Mixed | `r12-long-mixed` | 1240 | 0.3014 | 0.3132 | 0.2897 | 0.1336 | 0.4772 | no |

Mean combines seven primary bodies at both motor delays. Four additional bodies contribute to the transfer score and protected tests. Goal reversed averages the final ten seconds of the hidden-goal test.

## What changed relative to the earlier files?

These descriptive contrasts do not affect qualification. Long supplied the starting weights of Long Mixed. Mixed came from a different training seed. The intervals resample paired groups of starts.

| Long Mixed minus | Ordinary [95% interval] | Improved groups | Reversal [95% interval] | Improved groups |
| --- | ---: | ---: | ---: | ---: |
| Mixed | 0.02715 [0.01660, 0.03858] | 12/12 | -0.00401 [-0.02994, 0.01966] | 6/12 |
| Long | -0.00315 [-0.01331, 0.00708] | 3/12 | 0.25005 [0.23215, 0.26625] | 12/12 |

## Qualification against both references

The primary test adjusts for the six comparisons together. Each also needs consistent gains at both delays, no additional ordinary failures on any counted body and no consistent losses among the 21 protected outcomes.

| Difference | Mean [95% interval] | Improved groups | Adjusted p | Primary | 0 ms | 40 ms | Protected losses | More failures | Guards |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Mixed − Fit 460 | 0.35860 [0.34388, 0.37301] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Mixed − Rank | 0.23046 [0.22090, 0.24035] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long − Fit 460 | 0.38891 [0.37569, 0.40125] | 12/12 | 0.001465 | yes | yes | yes | Reversal | — | no |
| Long − Rank | 0.26076 [0.25409, 0.26956] | 12/12 | 0.001465 | yes | yes | yes | Reversal | — | no |
| Long Mixed − Fit 460 | 0.38575 [0.36852, 0.40253] | 12/12 | 0.001465 | yes | yes | yes | — | — | yes |
| Long Mixed − Rank | 0.25761 [0.24377, 0.27126] | 12/12 | 0.001465 | yes | yes | yes | Reversal | — | no |

## Counts of failures

Each entry gives ordinary failures followed by failures with a 40 ms motor delay.

| Controller | Raw drone | Cartpole | Quad |
| --- | ---: | ---: | ---: |
| Fit 460 | 1188 / 1169 | 1031 / 1148 | 963 / 980 |
| Rank | 1184 / 1189 | 1005 / 1036 | 970 / 1008 |
| Mixed | 1074 / 1131 | 357 / 428 | 825 / 874 |
| Long | 1008 / 1059 | 335 / 303 | 854 / 947 |
| Long Mixed | 1048 / 1095 | 321 / 351 | 855 / 889 |

## Protected outcomes

Each contrast shows the mean change and the number of groups with a lower score. The lag lasting the entire visit appears as Long lag.

### Mixed

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8139 | 0.40738 | 0/12 | 0.15346 | 0/12 |
| Arm | 0.4005 | 0.37147 | 0/12 | 0.28153 | 0/12 |
| Raw drone | -0.8313 | 0.03327 | 0/12 | 0.03429 | 0/12 |
| Cartpole | 0.5750 | 0.67620 | 0/12 | 0.65014 | 0/12 |
| Tracker | 0.8968 | 0.22854 | 0/12 | 0.20848 | 0/12 |
| Quad | -0.4508 | 0.06185 | 0/12 | 0.07875 | 0/12 |
| Rover | 0.6316 | 0.32805 | 0/12 | 0.11288 | 2/12 |
| Tray | 0.7173 | 1.49674 | 0/12 | 1.46719 | 0/12 |
| Crane | -0.5370 | 0.29570 | 0/12 | 0.30658 | 0/12 |
| Ring | 0.8964 | 0.41271 | 0/12 | 0.22511 | 0/12 |
| Feedback | 1.4474 | 0.62119 | 0/12 | 0.36301 | 0/12 |
| Reversal | 0.4812 | 0.17555 | 0/12 | -0.03790 | 8/12 |
| Moving | 0.6831 | 0.27423 | 0/12 | 0.25972 | 0/12 |
| Moving benefit | 0.4053 | 0.24801 | 0/12 | 0.25079 | 0/12 |
| Early | 0.6234 | 0.44441 | 0/12 | 0.34713 | 0/12 |
| Late | 0.6983 | 0.29660 | 0/12 | 0.21502 | 0/12 |
| Long lag | 0.1953 | 0.43875 | 0/12 | 0.28379 | 0/12 |
| Change | 0.2678 | 0.43663 | 0/12 | 0.28228 | 0/12 |
| Tanks | 0.8428 | 0.19679 | 0/12 | 0.16321 | 0/12 |
| Tanks after | 0.7954 | 0.22076 | 0/12 | 0.22647 | 0/12 |
| Wheel | -0.5206 | 0.02541 | 5/12 | 0.02919 | 5/12 |

### Long

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8289 | 0.42237 | 0/12 | 0.16845 | 0/12 |
| Arm | 0.4063 | 0.37726 | 0/12 | 0.28732 | 0/12 |
| Raw drone | -0.8227 | 0.04181 | 0/12 | 0.04282 | 0/12 |
| Cartpole | 0.6067 | 0.70791 | 0/12 | 0.68185 | 0/12 |
| Tracker | 0.8959 | 0.22766 | 0/12 | 0.20760 | 0/12 |
| Quad | -0.4616 | 0.05108 | 0/12 | 0.06798 | 0/12 |
| Rover | 0.7497 | 0.44613 | 0/12 | 0.23096 | 0/12 |
| Tray | 0.7395 | 1.51896 | 0/12 | 1.48940 | 0/12 |
| Crane | -0.6006 | 0.23204 | 1/12 | 0.24292 | 0/12 |
| Ring | 0.7896 | 0.30583 | 0/12 | 0.11823 | 0/12 |
| Feedback | 1.2501 | 0.42382 | 0/12 | 0.16564 | 0/12 |
| Reversal | 0.2271 | -0.07852 | 11/12 | -0.29197 | 12/12 |
| Moving | 0.4701 | 0.06122 | 2/12 | 0.04672 | 3/12 |
| Moving benefit | 0.1995 | 0.04229 | 3/12 | 0.04507 | 3/12 |
| Early | 0.7193 | 0.54024 | 0/12 | 0.44297 | 0/12 |
| Late | 0.7395 | 0.33771 | 0/12 | 0.25613 | 0/12 |
| Long lag | 0.2471 | 0.49052 | 0/12 | 0.33556 | 0/12 |
| Change | 0.2870 | 0.45584 | 0/12 | 0.30150 | 0/12 |
| Tanks | 0.8490 | 0.20303 | 0/12 | 0.16944 | 0/12 |
| Tanks after | 0.8032 | 0.22854 | 0/12 | 0.23425 | 0/12 |
| Wheel | -0.5101 | 0.03594 | 5/12 | 0.03972 | 4/12 |

### Long Mixed

| Outcome | Mean | Versus Fit 460 | Losses | Versus Rank | Losses |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8259 | 0.41938 | 0/12 | 0.16547 | 0/12 |
| Arm | 0.4227 | 0.39363 | 0/12 | 0.30369 | 0/12 |
| Raw drone | -0.8220 | 0.04251 | 0/12 | 0.04353 | 0/12 |
| Cartpole | 0.6149 | 0.71613 | 0/12 | 0.69007 | 0/12 |
| Tracker | 0.8938 | 0.22556 | 0/12 | 0.20550 | 0/12 |
| Quad | -0.4596 | 0.05309 | 0/12 | 0.06998 | 0/12 |
| Rover | 0.7167 | 0.41309 | 0/12 | 0.19792 | 0/12 |
| Tray | 0.7780 | 1.55744 | 0/12 | 1.52789 | 0/12 |
| Crane | -0.5614 | 0.27126 | 1/12 | 0.28214 | 2/12 |
| Ring | 0.8865 | 0.40275 | 0/12 | 0.21515 | 0/12 |
| Feedback | 1.3576 | 0.53140 | 0/12 | 0.27322 | 0/12 |
| Reversal | 0.4772 | 0.17154 | 0/12 | -0.04191 | 10/12 |
| Moving | 0.6744 | 0.26548 | 0/12 | 0.25097 | 0/12 |
| Moving benefit | 0.4045 | 0.24721 | 0/12 | 0.24999 | 0/12 |
| Early | 0.6819 | 0.50290 | 0/12 | 0.40563 | 0/12 |
| Late | 0.7349 | 0.33319 | 0/12 | 0.25160 | 0/12 |
| Long lag | 0.2413 | 0.48475 | 0/12 | 0.32980 | 0/12 |
| Change | 0.2882 | 0.45707 | 0/12 | 0.30272 | 0/12 |
| Tanks | 0.8450 | 0.19900 | 0/12 | 0.16542 | 0/12 |
| Tanks after | 0.8027 | 0.22802 | 0/12 | 0.23373 | 0/12 |
| Wheel | -0.3672 | 0.17879 | 1/12 | 0.18257 | 2/12 |
