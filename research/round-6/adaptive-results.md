# Can recent prediction errors help on fresh starts?

**Keep fit 460 as the default.**
This test compares the [chosen estimator](adaptive-choice.md) on fit 341
with the two unmodified files. All three receive the same command
proposals. Each uses its own last eight movements. Only adaptive 341
uses the most recent two measured outcomes to estimate how much
of a longer reward fit to include. The other two always use eight.

The [rule](adaptive-protocol.md) was fixed at `76fbc0e`. The choice
and the runner were committed at `59e0a45` before evaluating any
of these 96 starts. We used the [original decision criteria](reward-window-protocol.md)
for both comparisons with no further selection.

## Changes with adaptive 341

| Test | Against 460 | Against 341 |
| --- | ---: | ---: |
| Seven-body mean | +0.0689 | +0.0104 |
| Seven bodies with 40 ms delay | +0.0726 | +0.0125 |
| Ring | +0.0750 | +0.1297 |
| Ring feedback benefit | +0.1062 | +0.1610 |
| After reversal | +0.0955 | +0.1255 |
| Moving goal | -0.0333 | -0.0127 |
| Moving feedback benefit | -0.0394 | -0.0146 |

## Decision relative to fit 460

- Positive lower bounds in ordinary and delayed conditions — yes
- Both averages survive removing any one body — yes
- Increased ordinary failures — Planar drone, Quadcopter
- Clear losses larger than 0.05 — none

## Decision relative to fit 341

- Positive lower bound for ring feedback benefit — yes
- Both control changes above −0.02 — yes
- Clear losses larger than 0.05 — none

Intervals are the middle 95% of 20,000 resampled groups of
96 starts, keeping all bodies and goal conditions together for
each start. The primary means weight the seven main mechanisms
equally. Crashes and falls count every occurrence in 96 visits.
The goal scores use ordinary timing and the last ten seconds.
Benefit is the gain from correct feedback compared with feedback
for moving to the center. The intervals cover starting conditions
for these specific files only. No weights changed.

## How uncertain are the extra crashes?

The original rule uses observed totals. In a separate check, we
resampled the same paired starts to estimate how much those totals
vary. Both drone intervals include zero. The counts disqualify the
model under the rule, but do not establish a higher crash rate.

| Body | Ordinary events over fit 460 | 95% interval |
| --- | ---: | ---: |
| Planar drone | +2 | [-17.0, +22.0] |
| Cart and pole | -24 | [-80.0, +31.0] |
| Quadcopter | +7 | [-7.0, +22.0] |

## Crashes and falls

| Controller | Extra delay | Planar | Cart | Quad |
| ---: | --- | ---: | ---: | ---: |
| Adaptive 341 | 0 ms | 1184 | 980 | 973 |
| Adaptive 341 | 40 ms | 1170 | 1109 | 1004 |
| Fit 341 | 0 ms | 1195 | 951 | 954 |
| Fit 341 | 40 ms | 1173 | 1100 | 984 |
| Fit 460 | 0 ms | 1182 | 1004 | 966 |
| Fit 460 | 40 ms | 1178 | 1144 | 990 |

## Adaptive 341 against Fit 460

| Test | Adaptive 341 | Fit 460 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0595 | -0.0095 | +0.0689 | [+0.0541, +0.0845] | 431/672 |
| Telescoping arm | +0.5716 | +0.4525 | +0.1191 | [+0.0848, +0.1553] | 79/96 |
| Reaching arm | +0.1222 | -0.0076 | +0.1298 | [+0.0907, +0.1692] | 79/96 |
| Planar drone | -0.8602 | -0.8635 | +0.0034 | [-0.0021, +0.0092] | 51/96 |
| Cart and pole | -0.0452 | -0.0730 | +0.0278 | [-0.0294, +0.0853] | 51/96 |
| Tracker | +0.6529 | +0.6303 | +0.0226 | [+0.0097, +0.0352] | 60/96 |
| Quadcopter | -0.5116 | -0.5015 | -0.0102 | [-0.0240, +0.0037] | 44/96 |
| Rover | +0.4865 | +0.2964 | +0.1901 | [+0.1232, +0.2594] | 67/96 |
| Tilting tray | -0.8196 | -0.7745 | -0.0452 | [-0.0631, -0.0281] | 27/96 |
| Overhead crane | -0.8274 | -0.8365 | +0.0091 | [-0.0175, +0.0385] | 35/96 |
| Connected tanks | +0.6937 | +0.6659 | +0.0277 | [+0.0118, +0.0460] | 63/96 |
| Reaction wheel | -0.5495 | -0.5246 | -0.0249 | [-0.0672, +0.0166] | 46/96 |
| Center | +0.8148 | +0.7888 | +0.0260 | [+0.0149, +0.0380] | 253/384 |
| Ring | +0.5454 | +0.4704 | +0.0750 | [+0.0544, +0.0951] | 254/384 |
| After reversal | +0.3733 | +0.2778 | +0.0955 | [+0.0679, +0.1236] | 266/384 |
| Ring feedback benefit | +0.8793 | +0.7731 | +0.1062 | [+0.0807, +0.1308] | 263/384 |
| Moving goal | +0.3623 | +0.3955 | -0.0333 | [-0.0604, -0.0060] | 41/96 |
| Moving feedback benefit | +0.1045 | +0.1440 | -0.0394 | [-0.0708, -0.0091] | 41/96 |
| Tanks after target swap | +0.5864 | +0.5896 | -0.0032 | [-0.0187, +0.0120] | 48/96 |
| Tanks after target swap, 40 ms delay | +0.5502 | +0.5434 | +0.0068 | [-0.0138, +0.0269] | 55/96 |
| Seven bodies with 40 ms delay | -0.0843 | -0.1569 | +0.0726 | [+0.0581, +0.0871] | 427/672 |
| Telescoping arm, 40 ms delay | -0.0452 | -0.2133 | +0.1681 | [+0.1083, +0.2275] | 75/96 |
| Reaching arm, 40 ms delay | +0.0451 | -0.0754 | +0.1205 | [+0.0780, +0.1661] | 70/96 |
| Planar drone, 40 ms delay | -0.8560 | -0.8573 | +0.0013 | [-0.0042, +0.0069] | 44/96 |
| Cart and pole, 40 ms delay | -0.1880 | -0.2192 | +0.0311 | [+0.0018, +0.0607] | 58/96 |
| Tracker, 40 ms delay | +0.5308 | +0.4778 | +0.0530 | [+0.0394, +0.0665] | 78/96 |
| Quadcopter, 40 ms delay | -0.5303 | -0.5166 | -0.0137 | [-0.0262, -0.0010] | 36/96 |
| Rover, 40 ms delay | +0.4536 | +0.3059 | +0.1477 | [+0.0787, +0.2187] | 66/96 |
| Tilting tray, 40 ms delay | -0.8651 | -0.8258 | -0.0394 | [-0.0622, -0.0176] | 33/96 |
| Overhead crane, 40 ms delay | -0.7445 | -0.6946 | -0.0499 | [-0.0953, -0.0044] | 33/96 |
| Connected tanks, 40 ms delay | +0.6587 | +0.6259 | +0.0328 | [+0.0172, +0.0495] | 63/96 |
| Reaction wheel, 40 ms delay | -0.5811 | -0.5478 | -0.0333 | [-0.0567, -0.0102] | 33/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | +0.0606 | +0.0567 |
| Reaching arm | +0.0588 | +0.0646 |
| Planar drone | +0.0799 | +0.0845 |
| Cart and pole | +0.0758 | +0.0795 |
| Tracker | +0.0767 | +0.0758 |
| Quadcopter | +0.0821 | +0.0869 |
| Rover | +0.0487 | +0.0601 |

## Adaptive 341 against Fit 341

| Test | Adaptive 341 | Fit 341 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0595 | +0.0490 | +0.0104 | [-0.0006, +0.0215] | 364/672 |
| Telescoping arm | +0.5716 | +0.5341 | +0.0375 | [+0.0239, +0.0512] | 75/96 |
| Reaching arm | +0.1222 | +0.0772 | +0.0450 | [+0.0149, +0.0759] | 62/96 |
| Planar drone | -0.8602 | -0.8622 | +0.0021 | [-0.0017, +0.0059] | 49/96 |
| Cart and pole | -0.0452 | -0.0247 | -0.0205 | [-0.0686, +0.0285] | 42/96 |
| Tracker | +0.6529 | +0.6486 | +0.0044 | [-0.0086, +0.0174] | 45/96 |
| Quadcopter | -0.5116 | -0.5013 | -0.0103 | [-0.0226, +0.0019] | 41/96 |
| Rover | +0.4865 | +0.4717 | +0.0148 | [-0.0150, +0.0456] | 50/96 |
| Tilting tray | -0.8196 | -0.8061 | -0.0136 | [-0.0266, -0.0008] | 40/96 |
| Overhead crane | -0.8274 | -0.8365 | +0.0090 | [-0.0052, +0.0231] | 58/96 |
| Connected tanks | +0.6937 | +0.6842 | +0.0095 | [+0.0011, +0.0182] | 56/96 |
| Reaction wheel | -0.5495 | -0.5440 | -0.0055 | [-0.0236, +0.0125] | 41/96 |
| Center | +0.8148 | +0.7902 | +0.0245 | [+0.0145, +0.0352] | 256/384 |
| Ring | +0.5454 | +0.4157 | +0.1297 | [+0.1066, +0.1523] | 303/384 |
| After reversal | +0.3733 | +0.2478 | +0.1255 | [+0.1031, +0.1486] | 290/384 |
| Ring feedback benefit | +0.8793 | +0.7184 | +0.1610 | [+0.1356, +0.1853] | 315/384 |
| Moving goal | +0.3623 | +0.3750 | -0.0127 | [-0.0424, +0.0172] | 39/96 |
| Moving feedback benefit | +0.1045 | +0.1191 | -0.0146 | [-0.0442, +0.0151] | 41/96 |
| Tanks after target swap | +0.5864 | +0.5793 | +0.0071 | [-0.0098, +0.0244] | 51/96 |
| Tanks after target swap, 40 ms delay | +0.5502 | +0.5452 | +0.0050 | [-0.0145, +0.0243] | 47/96 |
| Seven bodies with 40 ms delay | -0.0843 | -0.0968 | +0.0125 | [+0.0014, +0.0238] | 368/672 |
| Telescoping arm, 40 ms delay | -0.0452 | -0.0523 | +0.0071 | [-0.0415, +0.0530] | 51/96 |
| Reaching arm, 40 ms delay | +0.0451 | -0.0091 | +0.0542 | [+0.0272, +0.0812] | 67/96 |
| Planar drone, 40 ms delay | -0.8560 | -0.8586 | +0.0026 | [-0.0023, +0.0078] | 51/96 |
| Cart and pole, 40 ms delay | -0.1880 | -0.1788 | -0.0093 | [-0.0375, +0.0181] | 49/96 |
| Tracker, 40 ms delay | +0.5308 | +0.5201 | +0.0107 | [-0.0019, +0.0232] | 53/96 |
| Quadcopter, 40 ms delay | -0.5303 | -0.5199 | -0.0104 | [-0.0203, -0.0007] | 39/96 |
| Rover, 40 ms delay | +0.4536 | +0.4209 | +0.0327 | [+0.0021, +0.0653] | 58/96 |
| Tilting tray, 40 ms delay | -0.8651 | -0.8713 | +0.0062 | [-0.0043, +0.0189] | 48/96 |
| Overhead crane, 40 ms delay | -0.7445 | -0.7630 | +0.0186 | [-0.0100, +0.0489] | 57/96 |
| Connected tanks, 40 ms delay | +0.6587 | +0.6491 | +0.0095 | [-0.0002, +0.0193] | 51/96 |
| Reaction wheel, 40 ms delay | -0.5811 | -0.5287 | -0.0525 | [-0.0660, -0.0400] | 13/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | +0.0059 | +0.0134 |
| Reaching arm | +0.0047 | +0.0056 |
| Planar drone | +0.0118 | +0.0142 |
| Cart and pole | +0.0156 | +0.0161 |
| Tracker | +0.0114 | +0.0128 |
| Quadcopter | +0.0139 | +0.0163 |
| Rover | +0.0097 | +0.0092 |

[Saved visits](./data/adaptive-check.json) · [Evaluation](../../lab/continual/adaptive_check.py) ·
[Analysis](../../lab/continual/adaptive_results.py) · [Reproduce](reproduce.md)
