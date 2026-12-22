# Sensors study · visits by body, delay and goal

These tests use the same starting states for each model and let the
controller steer for itself every 80 ms. Each cell below gives
a mean reward across twelve fits with eight visits each. Larger is
better. At delay onset only the final ten seconds count.
The extra four mechanisms are excluded from the main average.

## Main seven bodies

### Ordinary

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6685 | +0.1276 | -0.8655 | -0.0767 | +0.6664 | -0.5215 | +0.5199 |
| Local | +0.6060 | -0.0028 | -0.8690 | +0.0372 | +0.6369 | -0.5114 | +0.4174 |
| Cross | +0.6509 | -0.0276 | -0.8662 | -0.1613 | +0.6611 | -0.5220 | +0.5133 |
| Prior local | +0.6158 | +0.1070 | -0.8690 | -0.1413 | +0.6497 | -0.5177 | +0.5070 |
| Prior cross | +0.6574 | -0.0629 | -0.8675 | -0.1177 | +0.6682 | -0.5158 | +0.5189 |
| Fit local | +0.5842 | -0.0148 | -0.8648 | +0.0141 | +0.6405 | -0.5108 | +0.4368 |
| Fit cross | +0.6622 | +0.1807 | -0.8684 | -0.0686 | +0.6542 | -0.5175 | +0.4781 |
| Prior pool | +0.6572 | -0.0716 | -0.8708 | -0.1691 | +0.6669 | -0.5085 | +0.5059 |

### 40 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.4191 | +0.0779 | -0.8625 | -0.1751 | +0.6165 | -0.5366 | +0.4383 |
| Local | +0.3509 | +0.0197 | -0.8654 | -0.1718 | +0.5728 | -0.5188 | +0.3515 |
| Cross | +0.4095 | -0.0845 | -0.8675 | -0.2269 | +0.6093 | -0.5253 | +0.4085 |
| Prior local | +0.3365 | +0.0456 | -0.8674 | -0.2060 | +0.5987 | -0.5333 | +0.3847 |
| Prior cross | +0.4059 | -0.0629 | -0.8675 | -0.1749 | +0.6190 | -0.5294 | +0.4090 |
| Fit local | +0.3592 | -0.0122 | -0.8619 | -0.1550 | +0.5437 | -0.5183 | +0.3462 |
| Fit cross | +0.4121 | +0.1025 | -0.8642 | -0.2075 | +0.6244 | -0.5293 | +0.4211 |
| Prior pool | +0.3897 | -0.1181 | -0.8665 | -0.2049 | +0.6072 | -0.5236 | +0.4176 |

### 60 ms

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | -0.2081 | +0.0092 | -0.8657 | -0.2388 | +0.5796 | -0.5412 | +0.3655 |
| Local | -0.2134 | -0.0330 | -0.8703 | -0.2144 | +0.5229 | -0.5211 | +0.2995 |
| Cross | -0.1672 | -0.1494 | -0.8673 | -0.2332 | +0.5689 | -0.5242 | +0.4127 |
| Prior local | -0.2490 | -0.0236 | -0.8655 | -0.2456 | +0.5344 | -0.5264 | +0.4130 |
| Prior cross | -0.2270 | -0.1204 | -0.8687 | -0.2254 | +0.5720 | -0.5208 | +0.3871 |
| Fit local | -0.2623 | -0.0439 | -0.8649 | -0.2026 | +0.5334 | -0.5216 | +0.3269 |
| Fit cross | -0.2190 | +0.0330 | -0.8684 | -0.2520 | +0.5800 | -0.5233 | +0.4011 |
| Prior pool | -0.2225 | -0.1851 | -0.8674 | -0.2284 | +0.5647 | -0.5164 | +0.4189 |

### 60 ms begins halfway

| Training | Polar arm | Arm | Planar drone | Cart | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.0410 | -0.0031 | -0.8627 | -0.3315 | +0.5766 | -0.5719 | +0.7904 |
| Local | -0.0129 | -0.0838 | -0.8634 | -0.2637 | +0.5299 | -0.5668 | +0.6893 |
| Cross | +0.0719 | -0.1641 | -0.8599 | -0.3084 | +0.5682 | -0.5605 | +0.7948 |
| Prior local | -0.0102 | +0.0037 | -0.8615 | -0.3077 | +0.5396 | -0.5707 | +0.8057 |
| Prior cross | +0.0430 | -0.1613 | -0.8637 | -0.2838 | +0.5718 | -0.5597 | +0.8198 |
| Fit local | +0.0173 | -0.0938 | -0.8594 | -0.2525 | +0.5272 | -0.5523 | +0.7396 |
| Fit cross | +0.0141 | +0.0414 | -0.8564 | -0.3406 | +0.5769 | -0.5617 | +0.7441 |
| Prior pool | +0.0536 | -0.1928 | -0.8597 | -0.3246 | +0.5520 | -0.5559 | +0.7945 |

## Additional transfer bodies

### Ordinary

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.7484 | -0.8148 | +0.6808 | -0.5883 |
| Local | -0.6068 | -0.6882 | +0.6458 | -0.5321 |
| Cross | -0.6968 | -0.7696 | +0.6843 | -0.5471 |
| Prior local | -0.7660 | -0.8117 | +0.6854 | -0.5899 |
| Prior cross | -0.7499 | -0.8048 | +0.7000 | -0.5723 |
| Fit local | -0.5951 | -0.7263 | +0.6672 | -0.5360 |
| Fit cross | -0.8197 | -0.8746 | +0.6832 | -0.5545 |
| Prior pool | -0.7070 | -0.7959 | +0.6937 | -0.5767 |

### 40 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8463 | -0.8007 | +0.6694 | -0.5485 |
| Local | -0.8384 | -0.6833 | +0.6300 | -0.5148 |
| Cross | -0.8328 | -0.7186 | +0.6715 | -0.5731 |
| Prior local | -0.8608 | -0.7960 | +0.6683 | -0.5529 |
| Prior cross | -0.8431 | -0.7812 | +0.6786 | -0.5045 |
| Fit local | -0.8479 | -0.6830 | +0.6524 | -0.5404 |
| Fit cross | -0.8974 | -0.8872 | +0.6687 | -0.5935 |
| Prior pool | -0.8385 | -0.7822 | +0.6734 | -0.5743 |

### 60 ms

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.9234 | -0.7473 | +0.6566 | -0.6445 |
| Local | -0.8776 | -0.6463 | +0.6106 | -0.6052 |
| Cross | -0.9077 | -0.6165 | +0.6548 | -0.6051 |
| Prior local | -0.9228 | -0.7428 | +0.6573 | -0.6208 |
| Prior cross | -0.9153 | -0.6982 | +0.6574 | -0.5752 |
| Fit local | -0.9137 | -0.6824 | +0.6316 | -0.6113 |
| Fit cross | -0.9311 | -0.8484 | +0.6441 | -0.6522 |
| Prior pool | -0.9158 | -0.7536 | +0.6491 | -0.6155 |

### 60 ms begins halfway

| Training | Tray | Crane | Tanks | Wheel |
| --- | ---: | ---: | ---: | ---: |
| Original | -0.8388 | -0.7696 | +0.5355 | -0.9341 |
| Local | -0.8073 | -0.6544 | +0.5051 | -0.8711 |
| Cross | -0.8310 | -0.6774 | +0.5430 | -0.8994 |
| Prior local | -0.8549 | -0.7651 | +0.5448 | -0.9246 |
| Prior cross | -0.8374 | -0.7652 | +0.5712 | -0.9182 |
| Fit local | -0.8098 | -0.6476 | +0.5297 | -0.8845 |
| Fit cross | -0.9024 | -0.8786 | +0.5425 | -0.9339 |
| Prior pool | -0.8144 | -0.7715 | +0.5567 | -0.9307 |

## Changes in goals and motors

Feedback compares the same target under correct and mismatched
reward signals. Early and late are the first two and last ten
seconds after changing the motor wiring. Tanks after uses the
second half of the ordinary tank visit. These are separate tests.

| Training | Ring | Feedback | Reversed | Moving | Feedback on moving | Early | Late | Tanks after |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | +0.6259 | +1.0188 | +0.4317 | +0.4235 | +0.1556 | +0.2572 | +0.4623 | +0.5627 |
| Local | +0.6524 | +1.0489 | +0.5078 | +0.4362 | +0.1681 | +0.1704 | +0.3915 | +0.5367 |
| Cross | +0.7326 | +1.1283 | +0.5400 | +0.4761 | +0.2014 | +0.2450 | +0.4257 | +0.5673 |
| Prior local | +0.6165 | +0.9860 | +0.4269 | +0.4199 | +0.1514 | +0.2674 | +0.4699 | +0.5703 |
| Prior cross | +0.6428 | +1.0357 | +0.4916 | +0.4502 | +0.1803 | +0.2448 | +0.4095 | +0.5923 |
| Fit local | +0.7068 | +1.1063 | +0.5344 | +0.4581 | +0.1857 | +0.1820 | +0.3891 | +0.5596 |
| Fit cross | +0.7529 | +1.1474 | +0.4964 | +0.4611 | +0.1924 | +0.2709 | +0.4870 | +0.5718 |
| Prior pool | +0.6525 | +1.0376 | +0.4968 | +0.4556 | +0.1865 | +0.1968 | +0.3998 | +0.5825 |

## Paired goal changes from Original

Both runs start with the same generated body and the same sequence
of possible commands. On Ring the goal is a fixed distance from the
center. For Ring and Moving we score each goal twice. First give
the controller the correct feedback. Then give it feedback for
reaching the center. The first score minus the second tells us how
much the correct feedback helped. On Reversed the target changes
sign halfway through a visit. All five scores use the last ten seconds.

Subtract Original for each fit before averaging. A positive
change is better. Brackets give descriptive 95% intervals from
20,000 paired resamples of twelve training seeds. Parentheses
count fits with a higher score. These are secondary outcomes.

| Training | Ring | Ring feedback | Reversed | Moving | Moving feedback |
| --- | ---: | ---: | ---: | ---: | ---: |
| Local | +0.02648 [-0.00148, +0.05402] (8) | +0.03010 [+0.00372, +0.05579] (9) | +0.07608 [+0.06421, +0.08727] (12) | +0.01268 [-0.01691, +0.04278] (8) | +0.01243 [-0.01581, +0.04213] (8) |
| Cross | +0.10667 [+0.08704, +0.12674] (12) | +0.10953 [+0.09129, +0.12968] (12) | +0.10828 [+0.08435, +0.13226] (12) | +0.05251 [+0.02183, +0.08324] (11) | +0.04572 [+0.01731, +0.07359] (10) |
| Prior local | -0.00940 [-0.02923, +0.01121] (5) | -0.03280 [-0.05761, -0.00827] (3) | -0.00485 [-0.02310, +0.01670] (5) | -0.00365 [-0.03281, +0.02541] (5) | -0.00420 [-0.03727, +0.02884] (5) |
| Prior cross | +0.01685 [-0.00625, +0.03903] (8) | +0.01689 [-0.00447, +0.03720] (7) | +0.05985 [+0.03957, +0.08024] (11) | +0.02664 [+0.00272, +0.04722] (10) | +0.02463 [+0.00338, +0.04515] (10) |
| Fit local | +0.08090 [+0.05860, +0.10529] (12) | +0.08751 [+0.06509, +0.11053] (12) | +0.10272 [+0.07416, +0.12885] (12) | +0.03456 [+0.01304, +0.05508] (10) | +0.03008 [+0.00879, +0.05053] (9) |
| Fit cross | +0.12697 [+0.11060, +0.14499] (12) | +0.12860 [+0.11322, +0.14404] (12) | +0.06471 [+0.04704, +0.08146] (12) | +0.03759 [+0.01158, +0.06254] (10) | +0.03680 [+0.00869, +0.06344] (10) |
| Prior pool | +0.02655 [+0.00765, +0.04432] (8) | +0.01881 [+0.00124, +0.03694] (9) | +0.06505 [+0.04372, +0.08625] (11) | +0.03211 [+0.01950, +0.04409] (11) | +0.03087 [+0.01521, +0.04553] (9) |

## Crashes and falls

Each cell counts planar drone crashes / cart falls / quad crashes across
96 starts for each body. A single visit can have several failures.
The last column counts both halves of the surprise-delay visit.

| Training | Ordinary | 40 ms | 60 ms | 60 ms begins halfway |
| --- | ---: | ---: | ---: | ---: |
| Original | 1180 / 1004 / 988 | 1198 / 1095 / 1019 | 1203 / 1161 / 1021 | 1195 / 1028 / 985 |
| Local | 1220 / 891 / 987 | 1214 / 1097 / 997 | 1231 / 1140 / 1010 | 1227 / 968 / 987 |
| Cross | 1217 / 1088 / 998 | 1225 / 1147 / 1001 | 1229 / 1155 / 1001 | 1228 / 1089 / 1010 |
| Prior local | 1195 / 1068 / 984 | 1207 / 1134 / 1022 | 1201 / 1166 / 1013 | 1215 / 1040 / 990 |
| Prior cross | 1218 / 1043 / 993 | 1206 / 1098 / 1004 | 1217 / 1151 / 1007 | 1224 / 1048 / 1001 |
| Fit local | 1191 / 920 / 982 | 1195 / 1075 / 992 | 1200 / 1119 / 1000 | 1205 / 971 / 980 |
| Fit cross | 1207 / 1005 / 990 | 1203 / 1132 / 1008 | 1223 / 1170 / 1016 | 1220 / 1008 / 979 |
| Prior pool | 1218 / 1093 / 976 | 1214 / 1134 / 996 | 1215 / 1154 / 1000 | 1212 / 1084 / 984 |

[All visits](data/sensors.json) · [Follow-up results](sensors.md)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)
