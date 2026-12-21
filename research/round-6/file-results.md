# Which file works better on fresh starts?

**Keep fit 460 as the default.**
This test uses the [chosen file](file-choice.md) without retraining
or switching again. Each comparison uses 96 new starts per body
and the same sampled motor proposals for both 80 ms files.
The 100 ms file ranks the same total number of proposals with
a different schedule and distribution. The [selection rules](selection-protocol.md)
were committed before comparing the files.

## Decision relative to fit 460

- Positive lower bounds in ordinary and delayed conditions — yes
- Both averages survive removing any one body — yes
- Increased ordinary failures — none
- Clear losses larger than 0.05 — Ring feedback benefit

Intervals are the middle 95% of 20,000 resampled groups of
96 starts. We keep all results for a start together. The seven
main mechanisms have equal weight. The four others were excluded
from choosing the file. The goal rows use ordinary timing only
and score the last ten seconds. Benefit compares matching goal
feedback with center feedback on the same initial world.

## Crashes and falls

| Fit | Extra delay | Planar | Cart | Quad |
| ---: | --- | ---: | ---: | ---: |
| 341 | 0 ms | 1178 | 952 | 959 |
| 341 | 40 ms | 1185 | 1103 | 983 |
| 460 | 0 ms | 1192 | 1007 | 970 |
| 460 | 40 ms | 1175 | 1140 | 982 |
| 380 | 0 ms | 1235 | 1110 | 990 |
| 380 | 40 ms | 1187 | 1172 | 1022 |

## Fit 341 against fit 460

| Test | 341 | 460 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0452 | -0.0242 | +0.0694 | [+0.0509, +0.0889] | 387/672 |
| Telescoping arm | +0.5782 | +0.4401 | +0.1381 | [+0.0878, +0.1957] | 66/96 |
| Reaching arm | +0.0461 | -0.0406 | +0.0867 | [+0.0470, +0.1292] | 68/96 |
| Planar drone | -0.8724 | -0.8680 | -0.0044 | [-0.0086, -0.0002] | 43/96 |
| Cart and pole | -0.0210 | -0.0843 | +0.0633 | [+0.0116, +0.1152] | 55/96 |
| Tracker | +0.6486 | +0.6476 | +0.0010 | [-0.0134, +0.0157] | 46/96 |
| Quadcopter | -0.5167 | -0.5121 | -0.0046 | [-0.0197, +0.0100] | 49/96 |
| Rover | +0.4536 | +0.2479 | +0.2057 | [+0.1170, +0.2986] | 60/96 |
| Tilting tray | -0.8076 | -0.7890 | -0.0186 | [-0.0369, -0.0007] | 37/96 |
| Overhead crane | -0.8354 | -0.8187 | -0.0167 | [-0.0391, +0.0062] | 35/96 |
| Connected tanks | +0.6816 | +0.6513 | +0.0303 | [+0.0148, +0.0465] | 58/96 |
| Reaction wheel | -0.5700 | -0.5696 | -0.0004 | [-0.0389, +0.0376] | 47/96 |
| Center | +0.7835 | +0.7979 | -0.0143 | [-0.0252, -0.0035] | 178/384 |
| Ring | +0.3961 | +0.4435 | -0.0473 | [-0.0665, -0.0288] | 147/384 |
| After reversal | +0.2516 | +0.2633 | -0.0118 | [-0.0322, +0.0092] | 169/384 |
| Ring feedback benefit | +0.6731 | +0.7450 | -0.0719 | [-0.0942, -0.0502] | 142/384 |
| Moving goal | +0.3795 | +0.3781 | +0.0014 | [-0.0321, +0.0351] | 47/96 |
| Moving feedback benefit | +0.1221 | +0.1247 | -0.0026 | [-0.0355, +0.0302] | 46/96 |
| Tanks after target swap | +0.5794 | +0.5793 | +0.0002 | [-0.0181, +0.0187] | 45/96 |
| Tanks after target swap, 40 ms delay | +0.5430 | +0.5489 | -0.0058 | [-0.0235, +0.0117] | 49/96 |
| Seven bodies with 40 ms delay | -0.0865 | -0.1453 | +0.0588 | [+0.0447, +0.0731] | 395/672 |
| Telescoping arm, 40 ms delay | +0.0692 | -0.0701 | +0.1393 | [+0.0919, +0.1883] | 70/96 |
| Reaching arm, 40 ms delay | -0.0083 | -0.0788 | +0.0704 | [+0.0264, +0.1172] | 56/96 |
| Planar drone, 40 ms delay | -0.8682 | -0.8653 | -0.0029 | [-0.0080, +0.0020] | 48/96 |
| Cart and pole, 40 ms delay | -0.1781 | -0.2154 | +0.0373 | [+0.0115, +0.0629] | 52/96 |
| Tracker, 40 ms delay | +0.5258 | +0.4828 | +0.0429 | [+0.0272, +0.0590] | 67/96 |
| Quadcopter, 40 ms delay | -0.5227 | -0.5154 | -0.0073 | [-0.0220, +0.0074] | 45/96 |
| Rover, 40 ms delay | +0.3771 | +0.2449 | +0.1322 | [+0.0520, +0.2146] | 57/96 |
| Tilting tray, 40 ms delay | -0.8756 | -0.8303 | -0.0453 | [-0.0636, -0.0273] | 30/96 |
| Overhead crane, 40 ms delay | -0.7665 | -0.7216 | -0.0449 | [-0.0852, -0.0043] | 25/96 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6216 | +0.0246 | [+0.0086, +0.0419] | 61/96 |
| Reaction wheel, 40 ms delay | -0.5660 | -0.5559 | -0.0101 | [-0.0321, +0.0109] | 50/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | +0.0580 | +0.0454 |
| Reaching arm | +0.0665 | +0.0569 |
| Planar drone | +0.0817 | +0.0691 |
| Cart and pole | +0.0704 | +0.0624 |
| Tracker | +0.0808 | +0.0615 |
| Quadcopter | +0.0817 | +0.0699 |
| Rover | +0.0467 | +0.0466 |

## Fit 341 against fit 380

| Test | 341 | 380 | Change | 95% interval | Paired wins |
| --- | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0452 | +0.0002 | +0.0450 | [+0.0329, +0.0572] | 422/672 |
| Telescoping arm | +0.5782 | +0.4482 | +0.1300 | [+0.1023, +0.1599] | 84/96 |
| Reaching arm | +0.0461 | -0.0073 | +0.0535 | [+0.0120, +0.0915] | 69/96 |
| Planar drone | -0.8724 | -0.8755 | +0.0031 | [-0.0014, +0.0076] | 52/96 |
| Cart and pole | -0.0210 | -0.1850 | +0.1640 | [+0.1192, +0.2097] | 73/96 |
| Tracker | +0.6486 | +0.6308 | +0.0178 | [+0.0040, +0.0315] | 54/96 |
| Quadcopter | -0.5167 | -0.5247 | +0.0080 | [-0.0078, +0.0239] | 47/96 |
| Rover | +0.4536 | +0.5147 | -0.0611 | [-0.1149, -0.0106] | 43/96 |
| Tilting tray | -0.8076 | -0.8544 | +0.0468 | [+0.0290, +0.0644] | 70/96 |
| Overhead crane | -0.8354 | -0.7904 | -0.0450 | [-0.1082, +0.0163] | 48/96 |
| Connected tanks | +0.6816 | +0.6805 | +0.0011 | [-0.0111, +0.0132] | 47/96 |
| Reaction wheel | -0.5700 | -0.6360 | +0.0661 | [+0.0311, +0.1016] | 64/96 |
| Center | +0.7835 | +0.6941 | +0.0895 | [+0.0704, +0.1098] | 313/384 |
| Ring | +0.3961 | +0.3576 | +0.0385 | [+0.0131, +0.0624] | 238/384 |
| After reversal | +0.2516 | +0.1803 | +0.0713 | [+0.0477, +0.0950] | 248/384 |
| Ring feedback benefit | +0.6731 | +0.5357 | +0.1375 | [+0.1044, +0.1688] | 287/384 |
| Moving goal | +0.3795 | +0.3191 | +0.0604 | [+0.0257, +0.0943] | 64/96 |
| Moving feedback benefit | +0.1221 | +0.0828 | +0.0392 | [+0.0020, +0.0752] | 56/96 |
| Tanks after target swap | +0.5794 | +0.5645 | +0.0149 | [-0.0078, +0.0367] | 52/96 |
| Tanks after target swap, 40 ms delay | +0.5430 | +0.5244 | +0.0186 | [-0.0064, +0.0440] | 54/96 |
| Seven bodies with 40 ms delay | -0.0865 | -0.2285 | +0.1421 | [+0.1281, +0.1561] | 503/672 |
| Telescoping arm, 40 ms delay | +0.0692 | -0.3433 | +0.4125 | [+0.3584, +0.4662] | 92/96 |
| Reaching arm, 40 ms delay | -0.0083 | -0.1215 | +0.1132 | [+0.0755, +0.1531] | 80/96 |
| Planar drone, 40 ms delay | -0.8682 | -0.8668 | -0.0015 | [-0.0062, +0.0034] | 50/96 |
| Cart and pole, 40 ms delay | -0.1781 | -0.2498 | +0.0716 | [+0.0458, +0.0983] | 64/96 |
| Tracker, 40 ms delay | +0.5258 | +0.1917 | +0.3340 | [+0.3112, +0.3569] | 96/96 |
| Quadcopter, 40 ms delay | -0.5227 | -0.5397 | +0.0171 | [+0.0044, +0.0297] | 59/96 |
| Rover, 40 ms delay | +0.3771 | +0.3297 | +0.0474 | [-0.0182, +0.1107] | 62/96 |
| Tilting tray, 40 ms delay | -0.8756 | -0.9089 | +0.0333 | [+0.0173, +0.0487] | 78/96 |
| Overhead crane, 40 ms delay | -0.7665 | -0.5842 | -0.1823 | [-0.2419, -0.1209] | 24/96 |
| Connected tanks, 40 ms delay | +0.6462 | +0.6315 | +0.0148 | [+0.0012, +0.0282] | 60/96 |
| Reaction wheel, 40 ms delay | -0.5660 | -0.6042 | +0.0383 | [+0.0159, +0.0601] | 71/96 |

Removing one body from the primary mean leaves the following changes.

| Omit | Ordinary | 40 ms |
| --- | ---: | ---: |
| Telescoping arm | +0.0309 | +0.0970 |
| Reaching arm | +0.0436 | +0.1469 |
| Planar drone | +0.0520 | +0.1660 |
| Cart and pole | +0.0252 | +0.1538 |
| Tracker | +0.0496 | +0.1101 |
| Quadcopter | +0.0512 | +0.1629 |
| Rover | +0.0627 | +0.1578 |

Only the starting conditions vary here. To estimate variability
from training see the [twelve-pair study](control.md).

[Saved visits](./data/file-confirmation.json) · [Evaluation](../../lab/continual/file_trials.py) ·
[Analysis](../../lab/continual/file_results.py) · [Reproduce](reproduce.md)
