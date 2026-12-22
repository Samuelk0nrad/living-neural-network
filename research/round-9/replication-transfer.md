# Replication study · visits by body, delay and goal

These tests use the same starting states for each model and let the
controller steer for itself every 80 ms. Each cell below gives
a mean reward across twelve fits with eight visits each. Larger is
better. At delay onset only the final ten seconds count.
The extra four mechanisms are excluded from the main average.

## Main seven bodies

### Ordinary

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6667 | +0.1202 | -0.8597 | -0.0831 | +0.6816 | -0.5071 | +0.5141 |
| Fit local | +0.5789 | +0.0213 | -0.8566 | +0.0348 | +0.6316 | -0.5100 | +0.4816 |
| Fit cross | +0.6688 | +0.1815 | -0.8605 | -0.0866 | +0.6736 | -0.5118 | +0.5363 |

### 40 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.4305 | +0.1113 | -0.8552 | -0.2103 | +0.6241 | -0.5287 | +0.4224 |
| Fit local | +0.3767 | +0.0238 | -0.8601 | -0.1767 | +0.5473 | -0.5148 | +0.3411 |
| Fit cross | +0.4379 | +0.1373 | -0.8612 | -0.2122 | +0.6295 | -0.5253 | +0.4529 |

### 60 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | -0.1589 | +0.0183 | -0.8599 | -0.2219 | +0.5878 | -0.5269 | +0.4487 |
| Fit local | -0.1768 | +0.0000 | -0.8581 | -0.1943 | +0.5267 | -0.5257 | +0.3845 |
| Fit cross | -0.1895 | +0.0737 | -0.8610 | -0.2557 | +0.5834 | -0.5334 | +0.4041 |

### 60 ms begins halfway

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.0819 | -0.0099 | -0.8723 | -0.3153 | +0.5651 | -0.5638 | +0.7876 |
| Fit local | +0.0637 | -0.0815 | -0.8673 | -0.2699 | +0.5076 | -0.5592 | +0.7412 |
| Fit cross | +0.0748 | +0.0463 | -0.8736 | -0.3443 | +0.5635 | -0.5578 | +0.7825 |

## Additional transfer bodies

### Ordinary

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.7303 | -0.7914 | +0.6936 | -0.6255 |
| Fit local | -0.6016 | -0.7154 | +0.6554 | -0.5668 |
| Fit cross | -0.7841 | -0.8506 | +0.6731 | -0.6036 |

### 40 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8515 | -0.7831 | +0.6601 | -0.6104 |
| Fit local | -0.8435 | -0.7119 | +0.6318 | -0.5680 |
| Fit cross | -0.9001 | -0.8613 | +0.6648 | -0.6274 |

### 60 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8962 | -0.7059 | +0.6522 | -0.6505 |
| Fit local | -0.9174 | -0.6538 | +0.6188 | -0.6299 |
| Fit cross | -0.9055 | -0.7738 | +0.6470 | -0.6758 |

### 60 ms begins halfway

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8086 | -0.7282 | +0.5693 | -0.9568 |
| Fit local | -0.7933 | -0.6958 | +0.5250 | -0.8910 |
| Fit cross | -0.8804 | -0.8274 | +0.5376 | -0.9584 |

## Changes in goals and motors

Feedback compares the same target under correct and mismatched
reward signals. Early and late are the first two and last ten
seconds after changing the motor wiring. Tanks after uses the
second half of the ordinary tank visit. These are separate tests.

| Training | Ring | Feedback | Reversed | Moving | Feedback on moving | Early | Late | Tanks after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6195 | +1.0168 | +0.4121 | +0.4035 | +0.1317 | +0.2821 | +0.4847 | +0.5963 |
| Fit local | +0.6915 | +1.0941 | +0.5257 | +0.4262 | +0.1504 | +0.1885 | +0.3991 | +0.5545 |
| Fit cross | +0.7494 | +1.1445 | +0.4878 | +0.4511 | +0.1771 | +0.2981 | +0.4857 | +0.5608 |

## Paired changes on each goal

Both runs start with the same generated body and the same sequence
of possible commands. On Ring the goal is a fixed distance from the
center. For Ring and Moving we score each goal twice. First give
the controller the correct feedback. Then give it feedback for
reaching the center. The first score minus the second tells us how
much the correct feedback helped. On Reversed the target changes
sign halfway through a visit. All five scores use the last ten seconds.

Each row subtracts the second score from the first within each
seed before averaging. A positive change is better. Brackets give
descriptive 95% intervals from
20,000 paired resamples of twelve training seeds. Parentheses
count fits with a higher score. These are secondary outcomes.

| Comparison | Ring | Ring feedback | Reversed | Moving | Moving feedback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit local vs Original | +0.07202 [+0.05201, +0.09335] (12) | +0.07727 [+0.05524, +0.09954] (12) | +0.11360 [+0.08776, +0.13601] (12) | +0.02265 [+0.00147, +0.04553] (7) | +0.01874 [-0.00401, +0.04374] (7) |
| Fit cross vs Original | +0.12996 [+0.11188, +0.15132] (12) | +0.12766 [+0.10593, +0.15172] (12) | +0.07569 [+0.05045, +0.09986] (11) | +0.04756 [+0.02099, +0.07326] (10) | +0.04541 [+0.01740, +0.07214] (10) |
| Fit cross vs Fit local | +0.05794 [+0.03914, +0.07676] (12) | +0.05039 [+0.02727, +0.07302] (11) | -0.03792 [-0.05168, -0.02599] (0) | +0.02491 [+0.00795, +0.04231] (10) | +0.02668 [+0.00810, +0.04567] (10) |

## Crashes and falls

Each cell counts planar drone crashes / cart falls / quad crashes across
96 starts for each body. A single visit can have several failures.
The last column counts both halves of the surprise-delay visit.

| Training | Ordinary | 40 ms | 60 ms | 60 ms begins halfway |
| --- | ---: | ---: | ---: | ---: |
| Original | 1186 / 1009 / 975 | 1190 / 1137 / 1020 | 1205 / 1143 / 1016 | 1196 / 1019 / 982 |
| Fit local | 1174 / 891 / 980 | 1198 / 1103 / 1001 | 1207 / 1115 / 1011 | 1194 / 950 / 994 |
| Fit cross | 1194 / 1012 / 985 | 1214 / 1138 / 1007 | 1214 / 1178 / 1013 | 1206 / 1027 / 979 |

[All visits](data/replication.json) · [Follow-up results](replication.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)
