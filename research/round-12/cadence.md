# What if the larger model chooses when to act again?

[Follow-up design](cadence-design.md) · [Scaling comparison](scaling.md) · [Overview](README.md)

We replayed the same checkpoints at four schedules on fresh starts. All first actions are immediate. A second call 40 ms later gets a fresh reading. The original comparison always takes that reading. Here the network can also decide to skip it. The price input is 0.25. We report physical reward without a cost deduction.

## Seven main bodies

Traded moves requests across lives while keeping the number in each life and at each moment. We average three trades. Calls count network updates per 80 ms. Moved counts the fraction of all midpoint decisions changed by trading.

| Training | Requested | Traded | Always | Once | Calls | Moved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.2325 | 0.2350 | 0.2476 | 0.1412 | 1.928 | 11.3% |
| Longer | 0.2718 | 0.2717 | 0.2765 | 0.1786 | 1.966 | 5.5% |
| Wider | 0.2113 | 0.2176 | 0.2150 | 0.1536 | 1.840 | 22.3% |
| Wider + longer | 0.2403 | 0.2393 | 0.2034 | 0.1997 | 1.473 | 26.3% |

## Four additional bodies

| Training | Requested | Traded | Always | Once | Calls |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 0.0386 | 0.0351 | 0.0082 | 0.1134 | 1.902 |
| Longer | 0.0255 | 0.0310 | 0.0265 | 0.1649 | 1.956 |
| Wider | -0.0186 | -0.0013 | -0.0313 | 0.1307 | 1.815 |
| Wider + longer | 0.0294 | 0.0420 | -0.0507 | 0.1075 | 1.466 |

## Planned follow-up comparisons on the seven main bodies

| Paired change | Reward difference [95% interval] | Improved runs | Adjusted p | Cleared criteria |
| --- | ---: | ---: | ---: | ---: |
| Requested − Always, wider + longer | 0.03682 [0.01872, 0.05413] | 7/8 | 0.105469 | no |
| Requested − Traded, wider + longer | 0.00096 [-0.00561, 0.00769] | 3/8 | 1.000000 | no |
| Wider + longer − Longer, requested | -0.03157 [-0.05425, -0.00716] | 1/8 | 1.000000 | no |
| Change in width effect, requested vs always | 0.04150 [0.02601, 0.05957] | 8/8 | 0.015625 | yes |

The interaction subtracts the width effect with mandatory readings from the width effect with requested readings. Both use the longer training duration. A gain over Traded can reflect better use of information. These trials cannot isolate internal thought from sensing.

The first four combined fits motivated this question. We used fresh starts and all eight training pairs, keeping the original results and the four follow-up tests separate.

## Does the behavior last beyond a training episode?

In online training the network acts for 32 intervals of 80 ms. A test lasts 250 intervals. Each column shows the fraction of midpoints requested on the seven main bodies in that range of intervals. This descriptive analysis followed inspection of six timing blocks. The world and the controller both change over time.

| Training | 1–32 | 33–64 | 65–96 | 97–128 | 129–160 | 161–192 | 193–224 | 225–250 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 91.0% | 92.5% | 92.1% | 93.5% | 93.2% | 93.2% | 92.7% | 94.0% |
| Longer | 96.0% | 96.6% | 96.3% | 97.1% | 96.5% | 96.8% | 96.4% | 97.3% |
| Wider | 87.5% | 82.9% | 82.3% | 84.3% | 83.4% | 83.7% | 84.0% | 84.0% |
| Wider + longer | 82.6% | 54.5% | 44.5% | 42.8% | 38.8% | 38.5% | 37.8% | 37.0% |

The next table uses the saved reward windows. Early covers roughly the first five seconds, using interval means for the last half interval. Late covers the last ten seconds exactly. The windows differ from the request bins above.

| Training | Requested early | Always early | Requested late | Always late |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.11813 | 0.14524 | 0.28056 | 0.28715 |
| Longer | 0.19028 | 0.20147 | 0.29836 | 0.30396 |
| Wider | 0.13692 | 0.14670 | 0.23300 | 0.23937 |
| Wider + longer | 0.21831 | 0.21905 | 0.23354 | 0.17726 |

## Main reward in each training block

| Training | Clock | 1240 | 1241 | 1242 | 1243 | 1244 | 1245 | 1246 | 1247 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | Requested | 0.22088 | 0.27223 | 0.24002 | 0.25110 | 0.23111 | 0.14446 | 0.25884 | 0.24124 |
| Original | Traded | 0.24853 | 0.27647 | 0.25643 | 0.26292 | 0.23425 | 0.14401 | 0.22545 | 0.23204 |
| Original | Always | 0.26605 | 0.29979 | 0.25023 | 0.28765 | 0.21053 | 0.16238 | 0.25116 | 0.25266 |
| Original | Once | 0.18111 | 0.14473 | 0.16067 | 0.18235 | 0.15560 | 0.02449 | 0.11852 | 0.16238 |
| Longer | Requested | 0.28462 | 0.30370 | 0.29522 | 0.25795 | 0.27506 | 0.20736 | 0.23969 | 0.31105 |
| Longer | Traded | 0.28998 | 0.30415 | 0.28766 | 0.27694 | 0.25013 | 0.21952 | 0.24345 | 0.30169 |
| Longer | Always | 0.30111 | 0.31178 | 0.29030 | 0.27912 | 0.23908 | 0.22150 | 0.25489 | 0.31436 |
| Longer | Once | 0.16587 | 0.17033 | 0.19888 | 0.20046 | 0.19948 | 0.12816 | 0.18606 | 0.17977 |
| Wider | Requested | 0.22257 | 0.23184 | 0.26862 | 0.23692 | 0.21951 | 0.11981 | 0.16826 | 0.22286 |
| Wider | Traded | 0.21994 | 0.25593 | 0.24343 | 0.24035 | 0.25338 | 0.12471 | 0.18283 | 0.22009 |
| Wider | Always | 0.22615 | 0.24412 | 0.25791 | 0.25880 | 0.27232 | 0.04917 | 0.18737 | 0.22389 |
| Wider | Once | 0.15970 | 0.21296 | 0.14270 | 0.20923 | 0.16760 | 0.05422 | 0.16720 | 0.11512 |
| Wider + longer | Requested | 0.20383 | 0.29670 | 0.26710 | 0.29268 | 0.23006 | 0.16842 | 0.22178 | 0.24154 |
| Wider + longer | Traded | 0.20773 | 0.28877 | 0.26797 | 0.27607 | 0.23551 | 0.18351 | 0.21030 | 0.24459 |
| Wider + longer | Always | 0.21497 | 0.27256 | 0.22449 | 0.24736 | 0.16554 | 0.09139 | 0.20092 | 0.21034 |
| Wider + longer | Once | 0.16638 | 0.21663 | 0.21347 | 0.26086 | 0.18847 | 0.15295 | 0.22140 | 0.17780 |
