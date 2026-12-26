# Does longer flight practice help after retraining?

[Registered test](flight-budget-design.md) · [One-run study](batch-scale.md) · [Round 12](README.md)

**The replication passed its one planned test.** Across eight new training runs, increasing practice from 4,096 to 16,384 updates changed 20-second planar flight reward by **0.6032**. The paired 95% interval was [0.4998, 0.6913]. The gain exceeded +0.10 on 8 of eight fits. The one-sided sign test against that threshold gave p = 0.003906.

Within each fit, both 101,640-parameter networks began independently from the same Long Changing checkpoint. They used the same training worlds in the same order while the streams overlapped. Each followed a cosine rate schedule across its full run. Training duration changes the number of examples and optimizer steps as well as the rate at each update. Evaluation forces a fresh reading and command every 40 ms. The original discovery file is excluded from this test.

| Fit | 4,096 | 16,384 | Change |
| --- | ---: | ---: | ---: |
| 1241 | -0.3565 | 0.1874 | 0.5439 |
| 1242 | -0.2885 | 0.4559 | 0.7444 |
| 1243 | -0.4839 | 0.2962 | 0.7802 |
| 1244 | -0.1570 | 0.1378 | 0.2948 |
| 1245 | -0.3101 | 0.2675 | 0.5776 |
| 1246 | -0.5103 | 0.0930 | 0.6034 |
| 1247 | -0.2901 | 0.3271 | 0.6171 |
| 1248 | -0.5003 | 0.1643 | 0.6646 |

The interval uses 20,000 resamples of the eight paired training fits. Each fit contributes eight new starts, repeated at both delays. The primary outcome includes every recovery pause. Passing requires at least seven gains above +0.10, p below .05 and a lower endpoint above +0.10.

## Staying airborne

Every 20-second result is the prefix of a 60-second flight. The last column at 60 seconds divides the remaining crash-free visits by those that reached 20 seconds without a crash. A visit with a failure can recover reward but cannot regain its crash-free status. Rates divide all events by pooled minutes of active flight.

| File | s | Reward | 0 ms | 40 ms | Clear | Crashes | Per active min | Clear at 60 of clear at 20 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 20 | -0.8202 | -0.8079 | -0.8325 | 0/128 | 1426 | 72.86 | — |
| Long Changing | 60 | -0.8312 | -0.8192 | -0.8432 | 0/128 | 4238 | 73.11 | — |
| 4,096 updates | 20 | -0.3621 | -0.2850 | -0.4392 | 13/128 | 465 | 13.26 | — |
| 4,096 updates | 60 | -0.3605 | -0.3061 | -0.4149 | 4/128 | 1276 | 11.94 | 4/13 |
| 16,384 updates | 20 | 0.2412 | 0.4123 | 0.0700 | 43/128 | 246 | 6.37 | — |
| 16,384 updates | 60 | 0.2586 | 0.3714 | 0.1457 | 15/128 | 762 | 6.60 | 15/43 |
| Zero | 20 | -0.8163 | -0.8163 | -0.8163 | 0/128 | 1152 | 46.15 | — |
| Zero | 60 | -0.8288 | -0.8288 | -0.8288 | 0/128 | 3328 | 45.88 | — |
| Expert | 20 | 0.7877 | 0.7870 | 0.7884 | 128/128 | 0 | 0.00 | — |
| Expert | 60 | 0.7836 | 0.7831 | 0.7840 | 128/128 | 0 | 0.00 | 128/128 |
| Hover | 20 | -0.5751 | -0.5750 | -0.5752 | 128/128 | 0 | 0.00 | — |
| Hover | 60 | -0.6077 | -0.6077 | -0.6078 | 128/128 | 0 | 0.00 | 128/128 |
| Fit 1240 · Long Changing | 20 | -0.8169 | -0.8051 | -0.8286 | 0/128 | 1372 | 67.50 | — |
| Fit 1240 · Long Changing | 60 | -0.8339 | -0.8249 | -0.8429 | 0/128 | 4121 | 68.78 | — |
| Fit 1240 · 4,096 updates | 20 | -0.3689 | -0.2514 | -0.4864 | 14/128 | 529 | 15.48 | — |
| Fit 1240 · 4,096 updates | 60 | -0.5203 | -0.4299 | -0.6108 | 2/128 | 2012 | 21.23 | 2/14 |
| Fit 1240 · 16,384 updates | 20 | 0.4390 | 0.5105 | 0.3674 | 63/128 | 145 | 3.60 | — |
| Fit 1240 · 16,384 updates | 60 | 0.3818 | 0.4252 | 0.3383 | 17/128 | 587 | 4.96 | 17/63 |

Fit 1240 uses the discovery files on the same 64 fresh starts. The other learned rows use eight independent sets of weights. The reference commands are shared across comparisons. Hover and Expert have privileged information. Zero commands can still generate lift.

### Motor delay

| File | s | Delay | Clear | Crashes | Per active min |
| --- | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 20 | 0 ms | 0/64 | 688 | 67.45 |
| Long Changing | 20 | 40 ms | 0/64 | 738 | 78.74 |
| Long Changing | 60 | 0 ms | 0/64 | 2036 | 67.04 |
| Long Changing | 60 | 40 ms | 0/64 | 2202 | 79.79 |
| 4,096 updates | 20 | 0 ms | 11/64 | 194 | 10.69 |
| 4,096 updates | 20 | 40 ms | 2/64 | 271 | 16.01 |
| 4,096 updates | 60 | 0 ms | 4/64 | 524 | 9.47 |
| 4,096 updates | 60 | 40 ms | 0/64 | 752 | 14.59 |
| 16,384 updates | 20 | 0 ms | 31/64 | 72 | 3.58 |
| 16,384 updates | 20 | 40 ms | 12/64 | 174 | 9.42 |
| 16,384 updates | 60 | 0 ms | 14/64 | 269 | 4.52 |
| 16,384 updates | 60 | 40 ms | 1/64 | 493 | 8.83 |
| Zero | 20 | 0 ms | 0/64 | 576 | 46.15 |
| Zero | 20 | 40 ms | 0/64 | 576 | 46.15 |
| Zero | 60 | 0 ms | 0/64 | 1664 | 45.88 |
| Zero | 60 | 40 ms | 0/64 | 1664 | 45.88 |
| Expert | 20 | 0 ms | 64/64 | 0 | 0.00 |
| Expert | 20 | 40 ms | 64/64 | 0 | 0.00 |
| Expert | 60 | 0 ms | 64/64 | 0 | 0.00 |
| Expert | 60 | 40 ms | 64/64 | 0 | 0.00 |
| Hover | 20 | 0 ms | 64/64 | 0 | 0.00 |
| Hover | 20 | 40 ms | 64/64 | 0 | 0.00 |
| Hover | 60 | 0 ms | 64/64 | 0 | 0.00 |
| Hover | 60 | 40 ms | 64/64 | 0 | 0.00 |
| Fit 1240 · Long Changing | 20 | 0 ms | 0/64 | 673 | 64.63 |
| Fit 1240 · Long Changing | 20 | 40 ms | 0/64 | 699 | 70.51 |
| Fit 1240 · Long Changing | 60 | 0 ms | 0/64 | 2013 | 65.51 |
| Fit 1240 · Long Changing | 60 | 40 ms | 0/64 | 2108 | 72.22 |
| Fit 1240 · 4,096 updates | 20 | 0 ms | 13/64 | 215 | 12.01 |
| Fit 1240 · 4,096 updates | 20 | 40 ms | 1/64 | 314 | 19.30 |
| Fit 1240 · 4,096 updates | 60 | 0 ms | 1/64 | 868 | 17.49 |
| Fit 1240 · 4,096 updates | 60 | 40 ms | 1/64 | 1144 | 25.35 |
| Fit 1240 · 16,384 updates | 20 | 0 ms | 38/64 | 52 | 2.54 |
| Fit 1240 · 16,384 updates | 20 | 40 ms | 25/64 | 93 | 4.70 |
| Fit 1240 · 16,384 updates | 60 | 0 ms | 14/64 | 256 | 4.28 |
| Fit 1240 · 16,384 updates | 60 | 40 ms | 3/64 | 331 | 5.66 |

### Motor signs

The evaluation checked the sign of each rotor wire on a separate copy of the motor connection. The controller does not receive this information.

| File | s | Signs | Reward | Clear | Crashes | Per active min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 20 | Same | -0.8149 | 0/70 | 790 | 74.95 |
| Long Changing | 20 | Opposite | -0.8267 | 0/58 | 636 | 70.42 |
| Long Changing | 60 | Same | -0.8222 | 0/70 | 2331 | 74.10 |
| Long Changing | 60 | Opposite | -0.8420 | 0/58 | 1907 | 71.93 |
| 4,096 updates | 20 | Same | -0.3271 | 9/70 | 221 | 11.21 |
| 4,096 updates | 20 | Opposite | -0.4043 | 4/58 | 244 | 15.89 |
| 4,096 updates | 60 | Same | -0.2916 | 4/70 | 524 | 8.55 |
| 4,096 updates | 60 | Opposite | -0.4436 | 0/58 | 752 | 16.50 |
| 16,384 updates | 20 | Same | 0.3439 | 31/70 | 101 | 4.66 |
| 16,384 updates | 20 | Opposite | 0.1171 | 12/58 | 145 | 8.57 |
| 16,384 updates | 60 | Same | 0.3651 | 11/70 | 307 | 4.73 |
| 16,384 updates | 60 | Opposite | 0.1300 | 4/58 | 455 | 9.02 |
| Zero | 20 | Same | -0.8081 | 0/70 | 630 | 46.15 |
| Zero | 20 | Opposite | -0.8262 | 0/58 | 522 | 46.15 |
| Zero | 60 | Same | -0.8205 | 0/70 | 1820 | 45.88 |
| Zero | 60 | Opposite | -0.8389 | 0/58 | 1508 | 45.88 |
| Expert | 20 | Same | 0.7904 | 70/70 | 0 | 0.00 |
| Expert | 20 | Opposite | 0.7844 | 58/58 | 0 | 0.00 |
| Expert | 60 | Same | 0.7922 | 70/70 | 0 | 0.00 |
| Expert | 60 | Opposite | 0.7731 | 58/58 | 0 | 0.00 |
| Hover | 20 | Same | -0.5713 | 70/70 | 0 | 0.00 |
| Hover | 20 | Opposite | -0.5797 | 58/58 | 0 | 0.00 |
| Hover | 60 | Same | -0.5895 | 70/70 | 0 | 0.00 |
| Hover | 60 | Opposite | -0.6298 | 58/58 | 0 | 0.00 |
| Fit 1240 · Long Changing | 20 | Same | -0.8086 | 0/70 | 736 | 65.03 |
| Fit 1240 · Long Changing | 20 | Opposite | -0.8269 | 0/58 | 636 | 70.60 |
| Fit 1240 · Long Changing | 60 | Same | -0.8258 | 0/70 | 2220 | 66.59 |
| Fit 1240 · Long Changing | 60 | Opposite | -0.8437 | 0/58 | 1901 | 71.52 |
| Fit 1240 · 4,096 updates | 20 | Same | -0.3080 | 12/70 | 234 | 11.97 |
| Fit 1240 · 4,096 updates | 20 | Opposite | -0.4424 | 2/58 | 295 | 20.18 |
| Fit 1240 · 4,096 updates | 60 | Same | -0.4695 | 2/70 | 895 | 16.21 |
| Fit 1240 · 4,096 updates | 60 | Opposite | -0.5817 | 0/58 | 1117 | 28.23 |
| Fit 1240 · 16,384 updates | 20 | Same | 0.4785 | 38/70 | 76 | 3.44 |
| Fit 1240 · 16,384 updates | 20 | Opposite | 0.3912 | 25/58 | 69 | 3.79 |
| Fit 1240 · 16,384 updates | 60 | Same | 0.4270 | 11/70 | 312 | 4.81 |
| Fit 1240 · 16,384 updates | 60 | Opposite | 0.3271 | 6/58 | 275 | 5.14 |

## Eight independent fits

The other ten bodies receive equal weight. Each cell below shows 20-second reward and total recorded failure events across the 128 visits. Zero events are uninformative for bodies without a failure counter.

| Body | Long Changing | 4,096 updates | 16,384 updates |
| --- | ---: | ---: | ---: |
| Polar | 0.7915 / 0 | 0.6968 / 0 | 0.5655 / 0 |
| Arm | 0.3542 / 0 | 0.3309 / 0 | 0.2480 / 0 |
| Cartpole | 0.4727 / 611 | 0.6312 / 406 | 0.5804 / 471 |
| Tracker | 0.8679 / 0 | 0.8516 / 0 | 0.8470 / 0 |
| Quad | -0.4744 / 1166 | -0.3862 / 940 | -0.4076 / 1020 |
| Rover | 0.6195 / 0 | 0.1605 / 0 | 0.2842 / 0 |
| Tray | 0.5128 / 0 | 0.4204 / 0 | 0.6401 / 0 |
| Crane | -0.6868 / 0 | -0.3604 / 0 | 0.0722 / 0 |
| Tanks | 0.8315 / 0 | 0.7968 / 0 | 0.8008 / 0 |
| Wheel | -0.5005 / 0 | -0.3076 / 0 | -0.3181 / 0 |
| Mean reward | 0.2788 | 0.2834 | 0.3312 |

Tracker columns give reward in the first two seconds and the full ten seconds after both motor signs change, followed by the same windows with steady motors. Goal columns give mean reward in the final ten seconds under true feedback and under feedback for the previous goal.

| File | Reversed 2 s | Reversed 10 s | Steady 2 s | Steady 10 s | True goal | Previous goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0.6999 | 0.8630 | 0.8573 | 0.8852 | 0.6226 | -0.5635 |
| 4,096 updates | 0.3829 | 0.7123 | 0.8502 | 0.8632 | 0.3481 | -0.4924 |
| 16,384 updates | 0.1033 | 0.3714 | 0.8525 | 0.8754 | 0.5059 | -0.5357 |

| Hidden goal | Long Changing | 4,096 updates | 16,384 updates |
| --- | ---: | ---: | ---: |
| Slide | 0.7164 / -0.6109 | 0.4537 / -0.5383 | 0.6049 / -0.5686 |
| Lattice | 0.6751 / -0.6008 | 0.3298 / -0.5157 | 0.5426 / -0.5879 |
| Rotors | 0.3621 / -0.4327 | 0.1360 / -0.3493 | 0.2689 / -0.4101 |
| Contact | 0.7369 / -0.6095 | 0.4728 / -0.5663 | 0.6074 / -0.5763 |

Each pair in the last table gives true / previous feedback. All outcomes beyond the registered flight contrast are descriptive.

## Discovery files on fresh starts

The other ten bodies receive equal weight. Each cell below shows 20-second reward and total recorded failure events across the 128 visits. Zero events are uninformative for bodies without a failure counter.

| Body | Long Changing | 4,096 updates | 16,384 updates |
| --- | ---: | ---: | ---: |
| Polar | 0.8142 / 0 | 0.6104 / 0 | 0.5980 / 0 |
| Arm | 0.4123 / 0 | 0.3486 / 0 | 0.3378 / 0 |
| Cartpole | 0.5395 / 528 | 0.5782 / 472 | 0.6399 / 397 |
| Tracker | 0.8755 / 0 | 0.7475 / 0 | 0.8586 / 0 |
| Quad | -0.4735 / 1166 | -0.4395 / 1099 | -0.4519 / 1129 |
| Rover | 0.6311 / 0 | -0.0562 / 0 | 0.1546 / 0 |
| Tray | 0.6975 / 0 | 0.4098 / 0 | 0.5497 / 0 |
| Crane | -0.5079 / 0 | -0.2983 / 0 | 0.2564 / 0 |
| Tanks | 0.8083 / 0 | 0.7168 / 0 | 0.8363 / 0 |
| Wheel | -0.5498 / 0 | -0.3692 / 0 | -0.3691 / 0 |
| Mean reward | 0.3247 | 0.2248 | 0.3410 |

Tracker columns give reward in the first two seconds and the full ten seconds after both motor signs change, followed by the same windows with steady motors. Goal columns give mean reward in the final ten seconds under true feedback and under feedback for the previous goal.

| File | Reversed 2 s | Reversed 10 s | Steady 2 s | Steady 10 s | True goal | Previous goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0.6762 | 0.8529 | 0.8605 | 0.8919 | 0.6375 | -0.5582 |
| 4,096 updates | 0.0735 | 0.4707 | 0.7276 | 0.6171 | 0.3651 | -0.5326 |
| 16,384 updates | 0.2621 | 0.5165 | 0.8599 | 0.8582 | 0.4176 | -0.5465 |

| Hidden goal | Long Changing | 4,096 updates | 16,384 updates |
| --- | ---: | ---: | ---: |
| Slide | 0.7339 / -0.6041 | 0.4349 / -0.5766 | 0.5409 / -0.6016 |
| Lattice | 0.7150 / -0.6069 | 0.3707 / -0.5520 | 0.4768 / -0.5790 |
| Rotors | 0.3663 / -0.4150 | 0.1995 / -0.4176 | 0.1398 / -0.4071 |
| Contact | 0.7347 / -0.6067 | 0.4552 / -0.5843 | 0.5131 / -0.5981 |

Each pair in the last table gives true / previous feedback. All outcomes beyond the registered flight contrast are descriptive.

The comparison measures simulated flight and retention. It cannot certify real-world performance or replace the separate fixed-file and sealed tests.
