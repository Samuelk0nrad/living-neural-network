# Twenty seconds of autonomous control

[Round 11](README.md) · [Study design](protocol.md) · [Reproduce](reproduce.md)

**No nominated method passed.** The closest was numerical refinement. Its small average gain was inconsistent between fits, and it increased ordinary failures on every counted body. Keep the existing live default. Rank here means the fitted Round 10 ranking rule, a research baseline distinct from the installed Fit 460.

## Primary endpoint

Each model receives 5,000 forecasts over 250 decisions. The endpoint averages reward over seven main bodies and two equally weighted delays, 0 and 40 ms. Within a method each fit gets eight starts per body and delay. The 12 training blocks carry equal weight and are the resampling units for 20,000 paired bootstrap draws. Higher is better. Wins count positive block differences. The one-sided sign test drops ties. Holm covers only the three nominated methods.

| Method | Score | Change | 95% interval | Wins | p | Holm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 0.045237 | +0.000000 | [+0.000000, +0.000000] | 0/12 | — | — |
| Direct | 0.003505 | −0.041731 | [−0.053824, −0.031145] | 0/12 | 1.0000 | 1.0000 |
| Refinement | 0.045495 | +0.000258 | [−0.005021, +0.005507] | 6/12 | 0.6128 | 1.0000 |
| Hybrid | 0.013879 | −0.031358 | [−0.038535, −0.023325] | 0/12 | 1.0000 | 1.0000 |
| Uniform draws | 0.049763 | +0.004526 | [−0.002279, +0.011991] | 7/12 | — | — |
| Full strength | −0.006955 | −0.052192 | [−0.062680, −0.042942] | 0/12 | — | — |
| Direct alone | −0.046620 | −0.091857 | [−0.126564, −0.061069] | 0/12 | — | — |
| Direct without history | −0.004067 | −0.049304 | [−0.061336, −0.038683] | 0/12 | — | — |
| Hybrid without history | 0.001635 | −0.043602 | [−0.055166, −0.032834] | 0/12 | — | — |

## What changed when the motors fell behind?

Rank is the absolute mean. The other columns are differences from Rank. The hidden delay starts ten seconds in. Its score covers the final ten seconds and its cost subtracts the matching final half of the ordinary run. Transfer averages the four additional bodies at 0 and 40 ms.

| Measure | Rank | Direct | Refinement | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Ordinary motors | 0.079455 | −0.020707 | +0.001579 | −0.015632 |
| 40 ms delay | 0.011019 | −0.062756 | −0.001063 | −0.047083 |
| 60 ms delay | −0.110021 | −0.083911 | −0.022172 | −0.062045 |
| Hidden 60 ms delay, final 10 s | −0.026804 | −0.108528 | −0.034519 | −0.076792 |
| Change cost relative to ordinary | −0.136173 | −0.080409 | −0.028019 | −0.062407 |
| Four transfer bodies, both delays | −0.370810 | −0.000997 | +0.007712 | +0.013687 |

## By body, averaging the two main timings

| Measure | Rank | Direct | Refinement | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | 0.522899 | −0.195082 | −0.010552 | −0.149952 |
| Reaching arm | 0.164335 | −0.025081 | −0.008929 | −0.041950 |
| Drone | −0.840440 | −0.008949 | −0.002975 | −0.004783 |
| Cart and pole | −0.097130 | −0.013068 | −0.018469 | +0.001517 |
| Tracker | 0.656340 | −0.006322 | +0.014686 | −0.023070 |
| Quadcopter | −0.519113 | −0.032836 | −0.005931 | −0.019209 |
| Rover | 0.429768 | −0.010782 | +0.033977 | +0.017945 |
| Tilting tray | −0.768159 | +0.010091 | −0.001563 | +0.062771 |
| Overhead crane | −0.819160 | −0.009039 | −0.009183 | −0.004382 |
| Connected tanks | 0.673291 | +0.011478 | +0.016492 | +0.003229 |
| Wheel | −0.569211 | −0.016518 | +0.025104 | −0.006871 |

## Changed goals and wiring

| Measure | Rank | Direct | Refinement | Hybrid |
| --- | ---: | ---: | ---: | ---: |
| Tanks after target swap | 0.565752 | +0.005122 | +0.025064 | +0.019801 |
| Ring target | 0.670590 | −0.071049 | +0.010625 | −0.121564 |
| Benefit of own feedback | 1.063609 | −0.100329 | +0.053431 | −0.151358 |
| Reversed target | 0.513519 | −0.024646 | +0.036277 | −0.048168 |
| Moving target | 0.448647 | −0.001292 | +0.016239 | −0.016093 |
| Moving target feedback | 0.174502 | +0.020753 | +0.019255 | +0.001282 |
| Motor reversal, first 2 s | 0.257520 | −0.055002 | +0.025459 | −0.047824 |
| Motor reversal, final 10 s | 0.480071 | −0.039617 | +0.011208 | −0.016443 |

Two secondary comparisons illustrate the trade-off. Refinement improved after the target reversed in 11 of 12 fits. When the motors acquired a hidden delay of 60 ms it lost in 10 of 12 fits over the last ten seconds. Hybrid averaged higher on the four transfer bodies in 10 of 12 fits, with the largest benefit on the tilting tray. Its score after a goal reversal fell in 10 of 12 fits.

The feedback effects compare each controller’s own reports with reports from another goal or trajectory. Positive benefits alone cannot establish fast recovery after every change.

## Crashes and falls

These are sums over 96 starts for each body and timing. A body can restart many times during a visit. Only increases in the three ordinary counts enter the failure guard.

| Method | Drone | Pole | Quad | Drone +40 | Pole +40 | Quad +40 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rank | 1192 | 992 | 963 | 1187 | 1061 | 994 |
| Direct | 1231 | 974 | 1038 | 1245 | 1103 | 1050 |
| Refinement | 1212 | 995 | 974 | 1197 | 1090 | 1006 |
| Hybrid | 1221 | 963 | 1010 | 1215 | 1074 | 1028 |
| Uniform draws | 1184 | 983 | 968 | 1194 | 1080 | 994 |
| Full strength | 1229 | 994 | 1025 | 1215 | 1114 | 1044 |
| Direct alone | 1278 | 1010 | 1038 | 1266 | 1128 | 1050 |
| Direct without history | 1241 | 1013 | 1020 | 1213 | 1099 | 1045 |
| Hybrid without history | 1248 | 1022 | 1035 | 1224 | 1116 | 1050 |

## Decision checks

Pass at each timing requires a positive mean and at least ten paired improvements. A protected loss requires a negative mean and at least ten paired losses on a protected measure. Improving on Rank would still require an independent test against Fit 460.

| Method | 0 ms | 40 ms | Consistent losses | More ordinary failures |
| --- | ---: | ---: | ---: | ---: |
| Direct | Fail | Fail | Telescoping arm, Tracker, Quadcopter, Ring target, Benefit of own feedback, 60 ms delay, Hidden 60 ms delay, final 10 s | Drone, Quadcopter |
| Refinement | Fail | Fail | Quadcopter, Hidden 60 ms delay, final 10 s | Drone, Cart and pole, Quadcopter |
| Hybrid | Fail | Fail | Telescoping arm, Tracker, Quadcopter, Ring target, Benefit of own feedback, Reversed target, 60 ms delay, Hidden 60 ms delay, final 10 s | Drone, Quadcopter |

## Could a simpler change do the same thing?

These comparisons are exploratory. Each row is the first method minus the second. The interval and wins refer to the main score.

| Pair | Change | 95% interval | Wins | Transfer change |
| --- | ---: | ---: | ---: | ---: |
| Direct vs Uniform draws | −0.046258 | [−0.060832, −0.032706] | 0/12 | −0.002833 |
| Direct vs Full strength | +0.010461 | [+0.004075, +0.017034] | 9/12 | −0.004205 |
| Refinement vs Uniform draws | −0.004268 | [−0.012554, +0.004697] | 4/12 | +0.005877 |
| Refinement vs Full strength | +0.052450 | [+0.040393, +0.066308] | 12/12 | +0.004505 |
| Hybrid vs Uniform draws | −0.035884 | [−0.044619, −0.027245] | 0/12 | +0.011851 |
| Hybrid vs Full strength | +0.020835 | [+0.014034, +0.028022] | 11/12 | +0.010479 |
| Direct vs Direct without history | +0.007572 | [+0.003463, +0.012254] | 10/12 | −0.012863 |
| Hybrid vs Hybrid without history | +0.012244 | [+0.003882, +0.021733] | 7/12 | +0.001521 |
| Direct vs Direct alone | +0.050126 | [+0.021032, +0.085480] | 10/12 | −0.012266 |
| Hybrid vs Direct | +0.010374 | [+0.000462, +0.020683] | 9/12 | +0.014684 |

## Removing each main body in turn

The table recomputes the 0 and 40 ms comparison from the remaining six bodies. This check is descriptive. All seven stay in the primary endpoint.

| Omitted | Direct | Refinement | Hybrid |
| --- | ---: | ---: | ---: |
| Telescoping arm | −0.016173 | +0.002060 | −0.011592 |
| Reaching arm | −0.044507 | +0.001789 | −0.029592 |
| Drone | −0.047195 | +0.000797 | −0.035787 |
| Cart and pole | −0.046509 | +0.003379 | −0.036837 |
| Tracker | −0.047633 | −0.002146 | −0.032739 |
| Quadcopter | −0.043214 | +0.001290 | −0.033382 |
| Rover | −0.046890 | −0.005362 | −0.039575 |

[Per-visit evidence](data/visits.json.gz) · [Statistics](data/analysis.json) · [Timing](timing.md) · [Follow-up on longer targets](horizon.md)
