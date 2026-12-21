# More choices or more situations?

**Seven did not pass against 21 at equal simulation cost.**
All new models use All pairs or the matched Zero control
on small attention. The [coverage test](coverage-protocol.md)
reuses the [fresh study](fresh.md) and its twelve paired seeds
for training. Each trained model faces eight new starts per body.

With seven commands, the same simulator budget covers more states.
The second test keeps 21 commands per state and uses 62.5% more
simulation. Both retain all 130 paired examples and 252 other
forecasts per update. All still choose between 19 or 21 commands.

## Changes in whole visits

The primary comparison is the first row. Other rows are descriptive.
Counts are positive training pairs out of twelve. Failure changes
count planar crashes, cart falls and quad crashes under ordinary timing.

| Training | Reference | Ordinary | Fits ahead | 40 ms | Fits ahead | Extra failures | Pass |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 7 commands | 21 commands | -0.00575 | 3 | +0.00306 | 8 | 5 / 32 / -4 | No |
| 7 commands | 7 vs zero | +0.00015 | 7 | -0.00162 | 7 | 6 / 0 / 2 | No |
| 7 commands | Original training | -0.00879 | 4 | -0.00925 | 4 | 32 / 29 / -15 | No |
| 7 commands | Adaptive 8/16 (CPU) | +0.01022 | 6 | +0.08350 | 12 | 21 / 49 / 4 | No |
| 7 commands | Fixed 8 (CPU) | +0.02173 | 9 | +0.08493 | 12 | -7 / 38 / 13 | No |
| 21, more states | 21 commands | +0.00106 | 8 | +0.00850 | 7 | 9 / 17 / 4 | No |
| 21, more states | 21 vs zero, more states | +0.00209 | 6 | +0.00783 | 8 | 5 / 10 / -1 | No |
| 21, more states | Original training | -0.00198 | 5 | -0.00382 | 7 | 36 / 14 / -7 | No |
| 21, more states | Adaptive 8/16 (CPU) | +0.01702 | 11 | +0.08893 | 12 | 25 / 34 / 12 | No |
| 21, more states | Fixed 8 (CPU) | +0.02854 | 12 | +0.09037 | 12 | -3 / 23 / 21 | No |

## Decisions on the original histories

The 10,752 choices, underlying outcomes and the three shared
observers match the [fresh audit](fresh-decisions.md). Reward missed
is the gap to the best command. Lower is better. The change and
lower fit counts compare each observer with the original 21-command
training allocation using the selected loss.

| Observer | Reward missed | Change | 95% interval | Lower fits | Best chosen | Reward gap error |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original training | 0.024961 | -0.000526 | [-0.001273, +0.000204] | 8 | 38.99% | 0.071299 |
| 21 commands | 0.025487 | +0.000000 | [+0.000000, +0.000000] | 0 | 38.82% | 0.070312 |
| 21 vs zero | 0.025440 | -0.000047 | [-0.000353, +0.000239] | 6 | 38.83% | 0.072110 |
| 7 commands | 0.025498 | +0.000012 | [-0.000782, +0.000765] | 6 | 38.82% | 0.071611 |
| 7 vs zero | 0.025653 | +0.000167 | [-0.000716, +0.001015] | 5 | 38.76% | 0.073612 |
| 21, more states | 0.025899 | +0.000413 | [-0.000079, +0.000947] | 4 | 38.73% | 0.068544 |
| 21 vs zero, more states | 0.025672 | +0.000185 | [-0.000264, +0.000677] | 5 | 38.55% | 0.070555 |

## 7 commands against the original allocation

### Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — none
- Increased ordinary failures — Planar drone, Cart and pole
- Pass against the original 21-command allocation — false

### Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 7 commands | +0.0674 | -0.7342 | -0.8260 | +0.6673 | -0.6014 | 1195 | 1024 | 977 |
| Ordinary | 7 vs zero | +0.0672 | -0.7392 | -0.8004 | +0.6807 | -0.6143 | 1189 | 1024 | 975 |
| Ordinary | 21, more states | +0.0742 | -0.7190 | -0.7898 | +0.6795 | -0.5874 | 1199 | 1009 | 985 |
| Ordinary | 21 vs zero, more states | +0.0721 | -0.7402 | -0.8001 | +0.6748 | -0.6062 | 1194 | 999 | 986 |
| Ordinary | 21 commands | +0.0731 | -0.7405 | -0.8304 | +0.6714 | -0.5984 | 1190 | 992 | 981 |
| Ordinary | 21 vs zero | +0.0727 | -0.7586 | -0.8432 | +0.6751 | -0.5702 | 1197 | 1003 | 969 |
| Ordinary | Original training | +0.0762 | -0.7243 | -0.8323 | +0.6777 | -0.6190 | 1163 | 995 | 992 |
| Ordinary | Fixed 8 (CPU) | +0.0457 | -0.8285 | -0.7915 | +0.6672 | -0.5556 | 1202 | 986 | 964 |
| Ordinary | Adaptive 8/16 (CPU) | +0.0572 | -0.8304 | -0.7904 | +0.6750 | -0.5670 | 1174 | 975 | 973 |
| Ordinary | No drive | -0.5574 | -0.7706 | -0.7909 | -0.1905 | -0.6166 | 864 | 1024 | 672 |
| 40 ms delay | 7 commands | -0.0118 | -0.8314 | -0.8221 | +0.6497 | -0.6009 | 1203 | 1120 | 1011 |
| 40 ms delay | 7 vs zero | -0.0102 | -0.8237 | -0.7815 | +0.6488 | -0.5871 | 1187 | 1116 | 1014 |
| 40 ms delay | 21, more states | -0.0064 | -0.8267 | -0.7683 | +0.6612 | -0.6072 | 1203 | 1146 | 1018 |
| 40 ms delay | 21 vs zero, more states | -0.0142 | -0.8202 | -0.7806 | +0.6678 | -0.5814 | 1187 | 1139 | 1010 |
| 40 ms delay | 21 commands | -0.0149 | -0.8385 | -0.8131 | +0.6567 | -0.5923 | 1175 | 1122 | 994 |
| 40 ms delay | 21 vs zero | -0.0160 | -0.8299 | -0.8060 | +0.6633 | -0.5788 | 1191 | 1126 | 1003 |
| 40 ms delay | Original training | -0.0026 | -0.8369 | -0.8308 | +0.6722 | -0.5962 | 1192 | 1127 | 1015 |
| 40 ms delay | Fixed 8 (CPU) | -0.0967 | -0.8872 | -0.6879 | +0.6314 | -0.5842 | 1183 | 1081 | 1000 |
| 40 ms delay | Adaptive 8/16 (CPU) | -0.0953 | -0.8847 | -0.6766 | +0.6355 | -0.6067 | 1176 | 1102 | 1009 |
| 60 ms delay | 7 commands | -0.1206 | -0.8939 | -0.7542 | +0.6319 | -0.6717 | 1193 | 1149 | 1019 |
| 60 ms delay | 7 vs zero | -0.1174 | -0.8918 | -0.7291 | +0.6378 | -0.6713 | 1187 | 1171 | 1019 |
| 60 ms delay | 21, more states | -0.1261 | -0.8943 | -0.7411 | +0.6463 | -0.6654 | 1194 | 1174 | 1005 |
| 60 ms delay | 21 vs zero, more states | -0.1315 | -0.9033 | -0.7115 | +0.6389 | -0.6479 | 1206 | 1168 | 1025 |
| 60 ms delay | 21 commands | -0.1301 | -0.8969 | -0.7269 | +0.6396 | -0.6494 | 1195 | 1168 | 1010 |
| 60 ms delay | 21 vs zero | -0.1376 | -0.9033 | -0.7257 | +0.6288 | -0.6651 | 1208 | 1173 | 1003 |
| 60 ms delay | Original training | -0.1244 | -0.9062 | -0.7584 | +0.6491 | -0.6589 | 1189 | 1159 | 1027 |
| 60 ms delay | Fixed 8 (CPU) | -0.2207 | -0.9289 | -0.5703 | +0.5989 | -0.6186 | 1187 | 1143 | 1003 |
| 60 ms delay | Adaptive 8/16 (CPU) | -0.2092 | -0.9355 | -0.5803 | +0.5991 | -0.6424 | 1179 | 1145 | 1027 |
| 60 ms begins halfway | 7 commands | -0.0373 | -0.8286 | -0.7530 | +0.5356 | -0.9444 | 1203 | 1039 | 981 |
| 60 ms begins halfway | 7 vs zero | -0.0473 | -0.8227 | -0.7375 | +0.5543 | -0.9453 | 1206 | 1030 | 980 |
| 60 ms begins halfway | 21, more states | -0.0363 | -0.7963 | -0.7675 | +0.5442 | -0.9420 | 1207 | 1034 | 980 |
| 60 ms begins halfway | 21 vs zero, more states | -0.0484 | -0.8160 | -0.7209 | +0.5323 | -0.9523 | 1200 | 1010 | 998 |
| 60 ms begins halfway | 21 commands | -0.0475 | -0.8333 | -0.7519 | +0.5212 | -0.9502 | 1195 | 1024 | 987 |
| 60 ms begins halfway | 21 vs zero | -0.0503 | -0.8432 | -0.7428 | +0.5358 | -0.9300 | 1201 | 1009 | 967 |
| 60 ms begins halfway | Original training | -0.0355 | -0.8145 | -0.7499 | +0.5373 | -0.9547 | 1175 | 1020 | 995 |
| 60 ms begins halfway | Fixed 8 (CPU) | -0.1345 | -0.9186 | -0.5929 | +0.5090 | -0.8943 | 1190 | 1010 | 985 |
| 60 ms begins halfway | Adaptive 8/16 (CPU) | -0.1367 | -0.9186 | -0.6104 | +0.5102 | -0.9190 | 1184 | 1017 | 970 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

### 7 commands against 21 commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0674 | +0.0731 | -0.0057 | [-0.0140, +0.0034] | 338/672 | 3/12 |
| Telescoping arm | +0.6448 | +0.6317 | +0.0131 | [-0.0097, +0.0346] | 56/96 | 8/12 |
| Reaching arm | +0.1404 | +0.1547 | -0.0143 | [-0.0448, +0.0137] | 48/96 | 5/12 |
| Planar drone | -0.8599 | -0.8560 | -0.0039 | [-0.0078, -0.0002] | 38/96 | 4/12 |
| Cart and pole | -0.0985 | -0.0701 | -0.0283 | [-0.0710, +0.0155] | 52/96 | 4/12 |
| Tracker | +0.6566 | +0.6619 | -0.0053 | [-0.0210, +0.0127] | 44/96 | 3/12 |
| Quadcopter | -0.5181 | -0.5224 | +0.0043 | [-0.0046, +0.0131] | 54/96 | 7/12 |
| Rover | +0.5065 | +0.5123 | -0.0058 | [-0.0296, +0.0183] | 46/96 | 7/12 |
| Tilting tray | -0.7342 | -0.7405 | +0.0063 | [-0.0266, +0.0401] | 57/96 | 7/12 |
| Overhead crane | -0.8260 | -0.8304 | +0.0044 | [-0.0236, +0.0265] | 48/96 | 9/12 |
| Connected tanks | +0.6673 | +0.6714 | -0.0041 | [-0.0162, +0.0065] | 50/96 | 7/12 |
| Reaction wheel | -0.6014 | -0.5984 | -0.0030 | [-0.0444, +0.0367] | 46/96 | 7/12 |
| Center | +0.8409 | +0.8416 | -0.0007 | [-0.0113, +0.0094] | 199/384 | 6/12 |
| Ring | +0.5857 | +0.5565 | +0.0292 | [+0.0072, +0.0500] | 214/384 | 10/12 |
| After reversal | +0.3459 | +0.3315 | +0.0143 | [-0.0127, +0.0388] | 210/384 | 7/12 |
| Ring feedback benefit | +0.9478 | +0.9180 | +0.0298 | [+0.0093, +0.0529] | 216/384 | 8/12 |
| Moving goal | +0.3921 | +0.4114 | -0.0192 | [-0.0363, -0.0011] | 44/96 | 3/12 |
| Moving feedback benefit | +0.1197 | +0.1461 | -0.0265 | [-0.0473, -0.0048] | 43/96 | 3/12 |
| Motor reversal, first 2 s | +0.2906 | +0.2768 | +0.0137 | [-0.0249, +0.0521] | 149/288 | 7/12 |
| Motor reversal, last 10 s | +0.4959 | +0.4830 | +0.0129 | [-0.0062, +0.0315] | 154/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4678 | +0.4796 | -0.0119 | [-0.0395, +0.0187] | 152/288 | 4/12 |
| Unchanged motors, same 10 s | +0.5256 | +0.5325 | -0.0070 | [-0.0275, +0.0147] | 132/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1772 | -0.2028 | +0.0256 | [-0.0013, +0.0520] | 156/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0297 | -0.0495 | +0.0198 | [+0.0055, +0.0348] | 155/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.3885 | +0.4066 | -0.0181 | [-0.0649, +0.0300] | 43/96 | 5/12 |
| Reaching arm, 40 ms delay | +0.1128 | +0.0773 | +0.0354 | [-0.0298, +0.0880] | 53/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8540 | -0.8518 | -0.0022 | [-0.0051, +0.0009] | 45/96 | 4/12 |
| Cart and pole, 40 ms delay | -0.1951 | -0.1947 | -0.0004 | [-0.0326, +0.0330] | 46/96 | 6/12 |
| Tracker, 40 ms delay | +0.5869 | +0.5889 | -0.0020 | [-0.0117, +0.0085] | 43/96 | 5/12 |
| Quadcopter, 40 ms delay | -0.5300 | -0.5203 | -0.0097 | [-0.0187, +0.0009] | 41/96 | 2/12 |
| Rover, 40 ms delay | +0.4081 | +0.3898 | +0.0184 | [-0.0298, +0.0638] | 50/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8314 | -0.8385 | +0.0071 | [-0.0273, +0.0354] | 48/96 | 8/12 |
| Overhead crane, 40 ms delay | -0.8221 | -0.8131 | -0.0091 | [-0.0494, +0.0288] | 47/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6497 | +0.6567 | -0.0070 | [-0.0240, +0.0075] | 47/96 | 5/12 |
| Reaction wheel, 40 ms delay | -0.6009 | -0.5923 | -0.0086 | [-0.0397, +0.0176] | 49/96 | 8/12 |
| Seven bodies with 40 ms delay | -0.0118 | -0.0149 | +0.0031 | [-0.0127, +0.0192] | 321/672 | 8/12 |
| Telescoping arm, 60 ms delay | -0.2200 | -0.2390 | +0.0190 | [-0.0507, +0.0897] | 48/96 | 6/12 |
| Reaching arm, 60 ms delay | +0.0203 | -0.0291 | +0.0494 | [-0.0004, +0.1003] | 57/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8543 | -0.8513 | -0.0030 | [-0.0086, +0.0020] | 44/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2301 | -0.2506 | +0.0205 | [+0.0050, +0.0358] | 55/96 | 9/12 |
| Tracker, 60 ms delay | +0.5608 | +0.5415 | +0.0193 | [+0.0045, +0.0326] | 58/96 | 10/12 |
| Quadcopter, 60 ms delay | -0.5332 | -0.5247 | -0.0085 | [-0.0192, +0.0028] | 44/96 | 5/12 |
| Rover, 60 ms delay | +0.4124 | +0.4423 | -0.0300 | [-0.0525, -0.0060] | 43/96 | 3/12 |
| Tilting tray, 60 ms delay | -0.8939 | -0.8969 | +0.0031 | [-0.0129, +0.0191] | 56/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7542 | -0.7269 | -0.0273 | [-0.0828, +0.0283] | 45/96 | 5/12 |
| Connected tanks, 60 ms delay | +0.6319 | +0.6396 | -0.0077 | [-0.0271, +0.0122] | 51/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6717 | -0.6494 | -0.0223 | [-0.0527, +0.0060] | 42/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1206 | -0.1301 | +0.0095 | [-0.0038, +0.0233] | 349/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | +0.0389 | +0.0118 | +0.0271 | [-0.0292, +0.0818] | 47/96 | 7/12 |
| Reaching arm, 60 ms begins halfway | +0.0786 | +0.0397 | +0.0389 | [-0.0115, +0.0882] | 51/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8345 | -0.8368 | +0.0023 | [-0.0041, +0.0082] | 47/96 | 7/12 |
| Cart and pole, 60 ms begins halfway | -0.3296 | -0.3224 | -0.0072 | [-0.0483, +0.0335] | 43/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5676 | +0.5615 | +0.0061 | [-0.0146, +0.0266] | 51/96 | 7/12 |
| Quadcopter, 60 ms begins halfway | -0.5680 | -0.5768 | +0.0088 | [-0.0009, +0.0182] | 50/96 | 9/12 |
| Rover, 60 ms begins halfway | +0.7856 | +0.7901 | -0.0045 | [-0.0199, +0.0117] | 46/96 | 4/12 |
| Tilting tray, 60 ms begins halfway | -0.8286 | -0.8333 | +0.0048 | [-0.0365, +0.0458] | 50/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7530 | -0.7519 | -0.0012 | [-0.0256, +0.0229] | 40/96 | 7/12 |
| Connected tanks, 60 ms begins halfway | +0.5356 | +0.5212 | +0.0144 | [-0.0037, +0.0313] | 57/96 | 8/12 |
| Reaction wheel, 60 ms begins halfway | -0.9444 | -0.9502 | +0.0058 | [-0.0181, +0.0290] | 41/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.0373 | -0.0475 | +0.0102 | [-0.0009, +0.0203] | 335/672 | 8/12 |
| Equal average, ordinary and 40 ms | +0.0278 | +0.0291 | -0.0013 | [-0.0111, +0.0099] | 311/672 | 4/12 |
| Effect of new delay, final 10 s | -0.1321 | -0.1467 | +0.0146 | [+0.0035, +0.0254] | 352/672 | 9/12 |
| Tanks after target swap | +0.5566 | +0.5586 | -0.0020 | [-0.0198, +0.0148] | 50/96 | 6/12 |

### 7 commands against 7 vs zero

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0674 | +0.0672 | +0.0002 | [-0.0097, +0.0091] | 326/672 | 7/12 |
| Telescoping arm | +0.6448 | +0.6587 | -0.0140 | [-0.0292, -0.0030] | 40/96 | 2/12 |
| Reaching arm | +0.1404 | +0.1422 | -0.0018 | [-0.0163, +0.0172] | 45/96 | 4/12 |
| Planar drone | -0.8599 | -0.8533 | -0.0066 | [-0.0109, -0.0026] | 40/96 | 2/12 |
| Cart and pole | -0.0985 | -0.0930 | -0.0055 | [-0.0532, +0.0363] | 50/96 | 6/12 |
| Tracker | +0.6566 | +0.6548 | +0.0018 | [-0.0083, +0.0125] | 48/96 | 6/12 |
| Quadcopter | -0.5181 | -0.5171 | -0.0010 | [-0.0148, +0.0127] | 51/96 | 6/12 |
| Rover | +0.5065 | +0.4784 | +0.0281 | [-0.0024, +0.0581] | 52/96 | 9/12 |
| Tilting tray | -0.7342 | -0.7392 | +0.0050 | [-0.0144, +0.0228] | 45/96 | 5/12 |
| Overhead crane | -0.8260 | -0.8004 | -0.0256 | [-0.0458, -0.0060] | 40/96 | 4/12 |
| Connected tanks | +0.6673 | +0.6807 | -0.0134 | [-0.0242, -0.0027] | 37/96 | 3/12 |
| Reaction wheel | -0.6014 | -0.6143 | +0.0130 | [-0.0242, +0.0452] | 52/96 | 8/12 |
| Center | +0.8409 | +0.8453 | -0.0044 | [-0.0180, +0.0062] | 184/384 | 8/12 |
| Ring | +0.5857 | +0.5957 | -0.0100 | [-0.0263, +0.0061] | 177/384 | 5/12 |
| After reversal | +0.3459 | +0.3625 | -0.0166 | [-0.0370, +0.0090] | 168/384 | 3/12 |
| Ring feedback benefit | +0.9478 | +0.9673 | -0.0195 | [-0.0432, +0.0037] | 172/384 | 5/12 |
| Moving goal | +0.3921 | +0.3820 | +0.0101 | [-0.0130, +0.0348] | 50/96 | 6/12 |
| Moving feedback benefit | +0.1197 | +0.1081 | +0.0116 | [-0.0091, +0.0336] | 54/96 | 7/12 |
| Motor reversal, first 2 s | +0.2906 | +0.2354 | +0.0551 | [+0.0259, +0.0830] | 164/288 | 9/12 |
| Motor reversal, last 10 s | +0.4959 | +0.4657 | +0.0302 | [+0.0150, +0.0481] | 163/288 | 10/12 |
| Unchanged motors, same 2 s | +0.4678 | +0.4522 | +0.0155 | [-0.0119, +0.0456] | 154/288 | 6/12 |
| Unchanged motors, same 10 s | +0.5256 | +0.5232 | +0.0024 | [-0.0145, +0.0199] | 141/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1772 | -0.2168 | +0.0396 | [-0.0006, +0.0752] | 150/288 | 11/12 |
| Effect of motor reversal, last 10 s | -0.0297 | -0.0575 | +0.0279 | [+0.0118, +0.0441] | 159/288 | 10/12 |
| Telescoping arm, 40 ms delay | +0.3885 | +0.3934 | -0.0048 | [-0.0381, +0.0306] | 50/96 | 5/12 |
| Reaching arm, 40 ms delay | +0.1128 | +0.1149 | -0.0021 | [-0.0508, +0.0393] | 50/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8540 | -0.8535 | -0.0005 | [-0.0038, +0.0026] | 49/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1951 | -0.2002 | +0.0050 | [-0.0254, +0.0358] | 49/96 | 8/12 |
| Tracker, 40 ms delay | +0.5869 | +0.5993 | -0.0124 | [-0.0192, -0.0061] | 43/96 | 2/12 |
| Quadcopter, 40 ms delay | -0.5300 | -0.5317 | +0.0017 | [-0.0081, +0.0124] | 42/96 | 7/12 |
| Rover, 40 ms delay | +0.4081 | +0.4064 | +0.0018 | [-0.0314, +0.0349] | 47/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8314 | -0.8237 | -0.0076 | [-0.0225, +0.0074] | 37/96 | 5/12 |
| Overhead crane, 40 ms delay | -0.8221 | -0.7815 | -0.0406 | [-0.0680, -0.0137] | 44/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6497 | +0.6488 | +0.0009 | [-0.0138, +0.0123] | 57/96 | 7/12 |
| Reaction wheel, 40 ms delay | -0.6009 | -0.5871 | -0.0138 | [-0.0400, +0.0111] | 50/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0118 | -0.0102 | -0.0016 | [-0.0109, +0.0071] | 330/672 | 7/12 |
| Telescoping arm, 60 ms delay | -0.2200 | -0.2225 | +0.0025 | [-0.0450, +0.0536] | 39/96 | 6/12 |
| Reaching arm, 60 ms delay | +0.0203 | +0.0426 | -0.0224 | [-0.0689, +0.0309] | 40/96 | 4/12 |
| Planar drone, 60 ms delay | -0.8543 | -0.8524 | -0.0020 | [-0.0062, +0.0025] | 42/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2301 | -0.2443 | +0.0142 | [-0.0150, +0.0394] | 53/96 | 10/12 |
| Tracker, 60 ms delay | +0.5608 | +0.5562 | +0.0046 | [-0.0075, +0.0157] | 57/96 | 8/12 |
| Quadcopter, 60 ms delay | -0.5332 | -0.5355 | +0.0023 | [-0.0120, +0.0173] | 50/96 | 7/12 |
| Rover, 60 ms delay | +0.4124 | +0.4342 | -0.0218 | [-0.0608, +0.0153] | 53/96 | 4/12 |
| Tilting tray, 60 ms delay | -0.8939 | -0.8918 | -0.0021 | [-0.0208, +0.0146] | 53/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7542 | -0.7291 | -0.0251 | [-0.0663, +0.0165] | 46/96 | 4/12 |
| Connected tanks, 60 ms delay | +0.6319 | +0.6378 | -0.0059 | [-0.0197, +0.0095] | 48/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6717 | -0.6713 | -0.0004 | [-0.0146, +0.0149] | 51/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1206 | -0.1174 | -0.0032 | [-0.0122, +0.0035] | 334/672 | 5/12 |
| Telescoping arm, 60 ms begins halfway | +0.0389 | +0.0435 | -0.0046 | [-0.0670, +0.0574] | 50/96 | 7/12 |
| Reaching arm, 60 ms begins halfway | +0.0786 | +0.0225 | +0.0561 | [+0.0140, +0.1091] | 51/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8345 | -0.8362 | +0.0017 | [-0.0044, +0.0075] | 49/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3296 | -0.3173 | -0.0123 | [-0.0317, +0.0074] | 46/96 | 4/12 |
| Tracker, 60 ms begins halfway | +0.5676 | +0.5459 | +0.0217 | [+0.0036, +0.0383] | 61/96 | 9/12 |
| Quadcopter, 60 ms begins halfway | -0.5680 | -0.5628 | -0.0052 | [-0.0282, +0.0155] | 45/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7856 | +0.7736 | +0.0120 | [-0.0125, +0.0349] | 50/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.8286 | -0.8227 | -0.0059 | [-0.0385, +0.0233] | 51/96 | 7/12 |
| Overhead crane, 60 ms begins halfway | -0.7530 | -0.7375 | -0.0155 | [-0.0547, +0.0228] | 39/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5356 | +0.5543 | -0.0187 | [-0.0378, +0.0006] | 37/96 | 4/12 |
| Reaction wheel, 60 ms begins halfway | -0.9444 | -0.9453 | +0.0009 | [-0.0195, +0.0207] | 53/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.0373 | -0.0473 | +0.0099 | [-0.0022, +0.0218] | 352/672 | 7/12 |
| Equal average, ordinary and 40 ms | +0.0278 | +0.0285 | -0.0007 | [-0.0065, +0.0055] | 322/672 | 4/12 |
| Effect of new delay, final 10 s | -0.1321 | -0.1398 | +0.0076 | [-0.0062, +0.0210] | 352/672 | 7/12 |
| Tanks after target swap | +0.5566 | +0.5803 | -0.0237 | [-0.0398, -0.0067] | 40/96 | 3/12 |

## 21, more states against the original allocation

### Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — Moving feedback benefit
- Increased ordinary failures — Planar drone, Cart and pole, Quadcopter
- Pass against the original 21-command allocation — false

### Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 7 commands | +0.0674 | -0.7342 | -0.8260 | +0.6673 | -0.6014 | 1195 | 1024 | 977 |
| Ordinary | 7 vs zero | +0.0672 | -0.7392 | -0.8004 | +0.6807 | -0.6143 | 1189 | 1024 | 975 |
| Ordinary | 21, more states | +0.0742 | -0.7190 | -0.7898 | +0.6795 | -0.5874 | 1199 | 1009 | 985 |
| Ordinary | 21 vs zero, more states | +0.0721 | -0.7402 | -0.8001 | +0.6748 | -0.6062 | 1194 | 999 | 986 |
| Ordinary | 21 commands | +0.0731 | -0.7405 | -0.8304 | +0.6714 | -0.5984 | 1190 | 992 | 981 |
| Ordinary | 21 vs zero | +0.0727 | -0.7586 | -0.8432 | +0.6751 | -0.5702 | 1197 | 1003 | 969 |
| Ordinary | Original training | +0.0762 | -0.7243 | -0.8323 | +0.6777 | -0.6190 | 1163 | 995 | 992 |
| Ordinary | Fixed 8 (CPU) | +0.0457 | -0.8285 | -0.7915 | +0.6672 | -0.5556 | 1202 | 986 | 964 |
| Ordinary | Adaptive 8/16 (CPU) | +0.0572 | -0.8304 | -0.7904 | +0.6750 | -0.5670 | 1174 | 975 | 973 |
| Ordinary | No drive | -0.5574 | -0.7706 | -0.7909 | -0.1905 | -0.6166 | 864 | 1024 | 672 |
| 40 ms delay | 7 commands | -0.0118 | -0.8314 | -0.8221 | +0.6497 | -0.6009 | 1203 | 1120 | 1011 |
| 40 ms delay | 7 vs zero | -0.0102 | -0.8237 | -0.7815 | +0.6488 | -0.5871 | 1187 | 1116 | 1014 |
| 40 ms delay | 21, more states | -0.0064 | -0.8267 | -0.7683 | +0.6612 | -0.6072 | 1203 | 1146 | 1018 |
| 40 ms delay | 21 vs zero, more states | -0.0142 | -0.8202 | -0.7806 | +0.6678 | -0.5814 | 1187 | 1139 | 1010 |
| 40 ms delay | 21 commands | -0.0149 | -0.8385 | -0.8131 | +0.6567 | -0.5923 | 1175 | 1122 | 994 |
| 40 ms delay | 21 vs zero | -0.0160 | -0.8299 | -0.8060 | +0.6633 | -0.5788 | 1191 | 1126 | 1003 |
| 40 ms delay | Original training | -0.0026 | -0.8369 | -0.8308 | +0.6722 | -0.5962 | 1192 | 1127 | 1015 |
| 40 ms delay | Fixed 8 (CPU) | -0.0967 | -0.8872 | -0.6879 | +0.6314 | -0.5842 | 1183 | 1081 | 1000 |
| 40 ms delay | Adaptive 8/16 (CPU) | -0.0953 | -0.8847 | -0.6766 | +0.6355 | -0.6067 | 1176 | 1102 | 1009 |
| 60 ms delay | 7 commands | -0.1206 | -0.8939 | -0.7542 | +0.6319 | -0.6717 | 1193 | 1149 | 1019 |
| 60 ms delay | 7 vs zero | -0.1174 | -0.8918 | -0.7291 | +0.6378 | -0.6713 | 1187 | 1171 | 1019 |
| 60 ms delay | 21, more states | -0.1261 | -0.8943 | -0.7411 | +0.6463 | -0.6654 | 1194 | 1174 | 1005 |
| 60 ms delay | 21 vs zero, more states | -0.1315 | -0.9033 | -0.7115 | +0.6389 | -0.6479 | 1206 | 1168 | 1025 |
| 60 ms delay | 21 commands | -0.1301 | -0.8969 | -0.7269 | +0.6396 | -0.6494 | 1195 | 1168 | 1010 |
| 60 ms delay | 21 vs zero | -0.1376 | -0.9033 | -0.7257 | +0.6288 | -0.6651 | 1208 | 1173 | 1003 |
| 60 ms delay | Original training | -0.1244 | -0.9062 | -0.7584 | +0.6491 | -0.6589 | 1189 | 1159 | 1027 |
| 60 ms delay | Fixed 8 (CPU) | -0.2207 | -0.9289 | -0.5703 | +0.5989 | -0.6186 | 1187 | 1143 | 1003 |
| 60 ms delay | Adaptive 8/16 (CPU) | -0.2092 | -0.9355 | -0.5803 | +0.5991 | -0.6424 | 1179 | 1145 | 1027 |
| 60 ms begins halfway | 7 commands | -0.0373 | -0.8286 | -0.7530 | +0.5356 | -0.9444 | 1203 | 1039 | 981 |
| 60 ms begins halfway | 7 vs zero | -0.0473 | -0.8227 | -0.7375 | +0.5543 | -0.9453 | 1206 | 1030 | 980 |
| 60 ms begins halfway | 21, more states | -0.0363 | -0.7963 | -0.7675 | +0.5442 | -0.9420 | 1207 | 1034 | 980 |
| 60 ms begins halfway | 21 vs zero, more states | -0.0484 | -0.8160 | -0.7209 | +0.5323 | -0.9523 | 1200 | 1010 | 998 |
| 60 ms begins halfway | 21 commands | -0.0475 | -0.8333 | -0.7519 | +0.5212 | -0.9502 | 1195 | 1024 | 987 |
| 60 ms begins halfway | 21 vs zero | -0.0503 | -0.8432 | -0.7428 | +0.5358 | -0.9300 | 1201 | 1009 | 967 |
| 60 ms begins halfway | Original training | -0.0355 | -0.8145 | -0.7499 | +0.5373 | -0.9547 | 1175 | 1020 | 995 |
| 60 ms begins halfway | Fixed 8 (CPU) | -0.1345 | -0.9186 | -0.5929 | +0.5090 | -0.8943 | 1190 | 1010 | 985 |
| 60 ms begins halfway | Adaptive 8/16 (CPU) | -0.1367 | -0.9186 | -0.6104 | +0.5102 | -0.9190 | 1184 | 1017 | 970 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

### 21, more states against 21 commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0742 | +0.0731 | +0.0011 | [-0.0095, +0.0103] | 343/672 | 8/12 |
| Telescoping arm | +0.6456 | +0.6317 | +0.0139 | [-0.0130, +0.0434] | 54/96 | 7/12 |
| Reaching arm | +0.1571 | +0.1547 | +0.0025 | [-0.0319, +0.0344] | 50/96 | 7/12 |
| Planar drone | -0.8532 | -0.8560 | +0.0028 | [-0.0027, +0.0076] | 49/96 | 9/12 |
| Cart and pole | -0.0814 | -0.0701 | -0.0113 | [-0.0543, +0.0301] | 50/96 | 6/12 |
| Tracker | +0.6593 | +0.6619 | -0.0026 | [-0.0151, +0.0128] | 44/96 | 4/12 |
| Quadcopter | -0.5174 | -0.5224 | +0.0050 | [-0.0033, +0.0135] | 49/96 | 8/12 |
| Rover | +0.5093 | +0.5123 | -0.0029 | [-0.0346, +0.0309] | 47/96 | 5/12 |
| Tilting tray | -0.7190 | -0.7405 | +0.0215 | [-0.0156, +0.0619] | 47/96 | 7/12 |
| Overhead crane | -0.7898 | -0.8304 | +0.0406 | [-0.0065, +0.0881] | 52/96 | 10/12 |
| Connected tanks | +0.6795 | +0.6714 | +0.0081 | [-0.0103, +0.0231] | 56/96 | 9/12 |
| Reaction wheel | -0.5874 | -0.5984 | +0.0110 | [-0.0181, +0.0360] | 55/96 | 7/12 |
| Center | +0.8365 | +0.8416 | -0.0050 | [-0.0138, +0.0016] | 192/384 | 5/12 |
| Ring | +0.5687 | +0.5565 | +0.0121 | [-0.0088, +0.0344] | 199/384 | 6/12 |
| After reversal | +0.3354 | +0.3315 | +0.0039 | [-0.0204, +0.0288] | 198/384 | 6/12 |
| Ring feedback benefit | +0.9257 | +0.9180 | +0.0077 | [-0.0165, +0.0349] | 198/384 | 5/12 |
| Moving goal | +0.3750 | +0.4114 | -0.0364 | [-0.0626, -0.0128] | 34/96 | 3/12 |
| Moving feedback benefit | +0.0990 | +0.1461 | -0.0471 | [-0.0799, -0.0163] | 33/96 | 1/12 |
| Motor reversal, first 2 s | +0.2948 | +0.2768 | +0.0179 | [-0.0128, +0.0473] | 149/288 | 8/12 |
| Motor reversal, last 10 s | +0.4916 | +0.4830 | +0.0086 | [-0.0168, +0.0334] | 139/288 | 7/12 |
| Unchanged motors, same 2 s | +0.4882 | +0.4796 | +0.0086 | [-0.0180, +0.0339] | 146/288 | 7/12 |
| Unchanged motors, same 10 s | +0.5379 | +0.5325 | +0.0054 | [-0.0117, +0.0222] | 141/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.1934 | -0.2028 | +0.0093 | [-0.0237, +0.0377] | 148/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0463 | -0.0495 | +0.0032 | [-0.0143, +0.0170] | 141/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.4054 | +0.4066 | -0.0012 | [-0.0496, +0.0501] | 47/96 | 6/12 |
| Reaching arm, 40 ms delay | +0.1075 | +0.0773 | +0.0302 | [-0.0144, +0.0742] | 49/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8538 | -0.8518 | -0.0021 | [-0.0055, +0.0016] | 50/96 | 4/12 |
| Cart and pole, 40 ms delay | -0.2187 | -0.1947 | -0.0240 | [-0.0457, -0.0005] | 36/96 | 4/12 |
| Tracker, 40 ms delay | +0.5879 | +0.5889 | -0.0010 | [-0.0200, +0.0213] | 42/96 | 5/12 |
| Quadcopter, 40 ms delay | -0.5375 | -0.5203 | -0.0172 | [-0.0277, -0.0073] | 36/96 | 3/12 |
| Rover, 40 ms delay | +0.4645 | +0.3898 | +0.0747 | [+0.0300, +0.1261] | 58/96 | 10/12 |
| Tilting tray, 40 ms delay | -0.8267 | -0.8385 | +0.0118 | [-0.0146, +0.0317] | 47/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.7683 | -0.8131 | +0.0448 | [-0.0165, +0.1012] | 47/96 | 7/12 |
| Connected tanks, 40 ms delay | +0.6612 | +0.6567 | +0.0045 | [-0.0081, +0.0163] | 48/96 | 8/12 |
| Reaction wheel, 40 ms delay | -0.6072 | -0.5923 | -0.0148 | [-0.0507, +0.0249] | 44/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0064 | -0.0149 | +0.0085 | [-0.0040, +0.0227] | 318/672 | 7/12 |
| Telescoping arm, 60 ms delay | -0.2221 | -0.2390 | +0.0169 | [-0.0414, +0.0854] | 53/96 | 5/12 |
| Reaching arm, 60 ms delay | +0.0023 | -0.0291 | +0.0314 | [-0.0081, +0.0714] | 51/96 | 10/12 |
| Planar drone, 60 ms delay | -0.8542 | -0.8513 | -0.0028 | [-0.0076, +0.0024] | 45/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2470 | -0.2506 | +0.0036 | [-0.0110, +0.0170] | 50/96 | 6/12 |
| Tracker, 60 ms delay | +0.5549 | +0.5415 | +0.0134 | [-0.0020, +0.0298] | 57/96 | 7/12 |
| Quadcopter, 60 ms delay | -0.5366 | -0.5247 | -0.0119 | [-0.0201, -0.0041] | 33/96 | 2/12 |
| Rover, 60 ms delay | +0.4196 | +0.4423 | -0.0227 | [-0.0696, +0.0344] | 44/96 | 4/12 |
| Tilting tray, 60 ms delay | -0.8943 | -0.8969 | +0.0026 | [-0.0152, +0.0202] | 54/96 | 5/12 |
| Overhead crane, 60 ms delay | -0.7411 | -0.7269 | -0.0142 | [-0.0736, +0.0486] | 42/96 | 5/12 |
| Connected tanks, 60 ms delay | +0.6463 | +0.6396 | +0.0068 | [-0.0101, +0.0229] | 50/96 | 8/12 |
| Reaction wheel, 60 ms delay | -0.6654 | -0.6494 | -0.0160 | [-0.0458, +0.0133] | 41/96 | 5/12 |
| Seven bodies with 60 ms delay | -0.1261 | -0.1301 | +0.0040 | [-0.0094, +0.0170] | 333/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | +0.0839 | +0.0118 | +0.0721 | [+0.0082, +0.1418] | 60/96 | 8/12 |
| Reaching arm, 60 ms begins halfway | +0.0316 | +0.0397 | -0.0081 | [-0.0538, +0.0455] | 45/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8381 | -0.8368 | -0.0013 | [-0.0091, +0.0064] | 47/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3128 | -0.3224 | +0.0096 | [-0.0165, +0.0366] | 47/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5568 | +0.5615 | -0.0048 | [-0.0322, +0.0221] | 49/96 | 5/12 |
| Quadcopter, 60 ms begins halfway | -0.5592 | -0.5768 | +0.0176 | [+0.0044, +0.0323] | 52/96 | 9/12 |
| Rover, 60 ms begins halfway | +0.7833 | +0.7901 | -0.0067 | [-0.0194, +0.0066] | 43/96 | 4/12 |
| Tilting tray, 60 ms begins halfway | -0.7963 | -0.8333 | +0.0370 | [-0.0050, +0.0820] | 57/96 | 7/12 |
| Overhead crane, 60 ms begins halfway | -0.7675 | -0.7519 | -0.0156 | [-0.0618, +0.0319] | 42/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5442 | +0.5212 | +0.0229 | [-0.0052, +0.0475] | 64/96 | 9/12 |
| Reaction wheel, 60 ms begins halfway | -0.9420 | -0.9502 | +0.0082 | [-0.0054, +0.0230] | 47/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.0363 | -0.0475 | +0.0112 | [-0.0016, +0.0237] | 343/672 | 8/12 |
| Equal average, ordinary and 40 ms | +0.0339 | +0.0291 | +0.0048 | [-0.0049, +0.0152] | 336/672 | 7/12 |
| Effect of new delay, final 10 s | -0.1419 | -0.1467 | +0.0048 | [-0.0116, +0.0212] | 347/672 | 7/12 |
| Tanks after target swap | +0.5727 | +0.5586 | +0.0141 | [-0.0104, +0.0337] | 57/96 | 9/12 |

### 21, more states against 21 vs zero, more states

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0742 | +0.0721 | +0.0021 | [-0.0122, +0.0166] | 358/672 | 6/12 |
| Telescoping arm | +0.6456 | +0.6401 | +0.0055 | [-0.0138, +0.0259] | 54/96 | 7/12 |
| Reaching arm | +0.1571 | +0.1494 | +0.0078 | [-0.0302, +0.0498] | 48/96 | 8/12 |
| Planar drone | -0.8532 | -0.8529 | -0.0003 | [-0.0048, +0.0046] | 51/96 | 7/12 |
| Cart and pole | -0.0814 | -0.0740 | -0.0074 | [-0.0447, +0.0256] | 54/96 | 6/12 |
| Tracker | +0.6593 | +0.6551 | +0.0042 | [-0.0078, +0.0162] | 57/96 | 7/12 |
| Quadcopter | -0.5174 | -0.5252 | +0.0078 | [-0.0074, +0.0226] | 51/96 | 9/12 |
| Rover | +0.5093 | +0.5123 | -0.0029 | [-0.0354, +0.0365] | 43/96 | 5/12 |
| Tilting tray | -0.7190 | -0.7402 | +0.0213 | [-0.0106, +0.0497] | 56/96 | 7/12 |
| Overhead crane | -0.7898 | -0.8001 | +0.0103 | [-0.0090, +0.0289] | 49/96 | 8/12 |
| Connected tanks | +0.6795 | +0.6748 | +0.0048 | [-0.0052, +0.0155] | 54/96 | 6/12 |
| Reaction wheel | -0.5874 | -0.6062 | +0.0188 | [-0.0091, +0.0521] | 54/96 | 8/12 |
| Center | +0.8365 | +0.8446 | -0.0081 | [-0.0166, -0.0004] | 182/384 | 4/12 |
| Ring | +0.5687 | +0.5809 | -0.0123 | [-0.0341, +0.0091] | 174/384 | 5/12 |
| After reversal | +0.3354 | +0.3402 | -0.0047 | [-0.0291, +0.0174] | 197/384 | 6/12 |
| Ring feedback benefit | +0.9257 | +0.9493 | -0.0236 | [-0.0511, +0.0033] | 171/384 | 4/12 |
| Moving goal | +0.3750 | +0.4103 | -0.0353 | [-0.0617, -0.0138] | 41/96 | 2/12 |
| Moving feedback benefit | +0.0990 | +0.1359 | -0.0370 | [-0.0721, -0.0095] | 40/96 | 2/12 |
| Motor reversal, first 2 s | +0.2948 | +0.2690 | +0.0258 | [-0.0158, +0.0660] | 148/288 | 7/12 |
| Motor reversal, last 10 s | +0.4916 | +0.4815 | +0.0101 | [-0.0051, +0.0250] | 141/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4882 | +0.4650 | +0.0232 | [-0.0064, +0.0551] | 154/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5379 | +0.5245 | +0.0134 | [-0.0076, +0.0371] | 147/288 | 9/12 |
| Effect of motor reversal, first 2 s | -0.1934 | -0.1960 | +0.0026 | [-0.0430, +0.0430] | 144/288 | 7/12 |
| Effect of motor reversal, last 10 s | -0.0463 | -0.0430 | -0.0033 | [-0.0264, +0.0177] | 141/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.4054 | +0.3786 | +0.0269 | [+0.0021, +0.0549] | 58/96 | 7/12 |
| Reaching arm, 40 ms delay | +0.1075 | +0.0933 | +0.0142 | [-0.0335, +0.0624] | 46/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8538 | -0.8519 | -0.0019 | [-0.0074, +0.0034] | 48/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.2187 | -0.2170 | -0.0017 | [-0.0160, +0.0133] | 49/96 | 4/12 |
| Tracker, 40 ms delay | +0.5879 | +0.5949 | -0.0069 | [-0.0178, +0.0056] | 44/96 | 4/12 |
| Quadcopter, 40 ms delay | -0.5375 | -0.5352 | -0.0024 | [-0.0166, +0.0108] | 48/96 | 6/12 |
| Rover, 40 ms delay | +0.4645 | +0.4379 | +0.0266 | [-0.0132, +0.0771] | 55/96 | 8/12 |
| Tilting tray, 40 ms delay | -0.8267 | -0.8202 | -0.0064 | [-0.0209, +0.0099] | 50/96 | 4/12 |
| Overhead crane, 40 ms delay | -0.7683 | -0.7806 | +0.0123 | [-0.0035, +0.0293] | 46/96 | 8/12 |
| Connected tanks, 40 ms delay | +0.6612 | +0.6678 | -0.0065 | [-0.0115, -0.0013] | 40/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.6072 | -0.5814 | -0.0258 | [-0.0474, -0.0009] | 37/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0064 | -0.0142 | +0.0078 | [-0.0033, +0.0200] | 348/672 | 8/12 |
| Telescoping arm, 60 ms delay | -0.2221 | -0.2485 | +0.0264 | [-0.0212, +0.0742] | 55/96 | 7/12 |
| Reaching arm, 60 ms delay | +0.0023 | +0.0096 | -0.0073 | [-0.0360, +0.0165] | 49/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8542 | -0.8552 | +0.0011 | [-0.0025, +0.0048] | 55/96 | 7/12 |
| Cart and pole, 60 ms delay | -0.2470 | -0.2448 | -0.0022 | [-0.0241, +0.0183] | 47/96 | 6/12 |
| Tracker, 60 ms delay | +0.5549 | +0.5524 | +0.0025 | [-0.0132, +0.0162] | 51/96 | 8/12 |
| Quadcopter, 60 ms delay | -0.5366 | -0.5435 | +0.0070 | [-0.0063, +0.0205] | 54/96 | 8/12 |
| Rover, 60 ms delay | +0.4196 | +0.4098 | +0.0098 | [-0.0251, +0.0441] | 54/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8943 | -0.9033 | +0.0090 | [-0.0004, +0.0179] | 62/96 | 8/12 |
| Overhead crane, 60 ms delay | -0.7411 | -0.7115 | -0.0297 | [-0.0557, -0.0069] | 39/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6463 | +0.6389 | +0.0074 | [-0.0057, +0.0206] | 49/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6654 | -0.6479 | -0.0175 | [-0.0459, +0.0161] | 45/96 | 3/12 |
| Seven bodies with 60 ms delay | -0.1261 | -0.1315 | +0.0053 | [-0.0069, +0.0171] | 365/672 | 6/12 |
| Telescoping arm, 60 ms begins halfway | +0.0839 | -0.0074 | +0.0914 | [+0.0511, +0.1320] | 58/96 | 10/12 |
| Reaching arm, 60 ms begins halfway | +0.0316 | +0.0477 | -0.0160 | [-0.0602, +0.0315] | 49/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8381 | -0.8368 | -0.0012 | [-0.0073, +0.0050] | 48/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.3128 | -0.3062 | -0.0066 | [-0.0459, +0.0303] | 43/96 | 6/12 |
| Tracker, 60 ms begins halfway | +0.5568 | +0.5608 | -0.0041 | [-0.0283, +0.0208] | 51/96 | 6/12 |
| Quadcopter, 60 ms begins halfway | -0.5592 | -0.5738 | +0.0146 | [-0.0041, +0.0326] | 53/96 | 9/12 |
| Rover, 60 ms begins halfway | +0.7833 | +0.7768 | +0.0065 | [-0.0108, +0.0245] | 44/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.7963 | -0.8160 | +0.0197 | [-0.0167, +0.0507] | 56/96 | 9/12 |
| Overhead crane, 60 ms begins halfway | -0.7675 | -0.7209 | -0.0467 | [-0.1025, +0.0085] | 43/96 | 3/12 |
| Connected tanks, 60 ms begins halfway | +0.5442 | +0.5323 | +0.0119 | [-0.0131, +0.0392] | 50/96 | 7/12 |
| Reaction wheel, 60 ms begins halfway | -0.9420 | -0.9523 | +0.0103 | [-0.0076, +0.0336] | 52/96 | 8/12 |
| New 60 ms delay, final 10 s | -0.0363 | -0.0484 | +0.0121 | [+0.0022, +0.0226] | 346/672 | 7/12 |
| Equal average, ordinary and 40 ms | +0.0339 | +0.0289 | +0.0050 | [-0.0043, +0.0146] | 354/672 | 7/12 |
| Effect of new delay, final 10 s | -0.1419 | -0.1424 | +0.0005 | [-0.0178, +0.0185] | 347/672 | 5/12 |
| Tanks after target swap | +0.5727 | +0.5629 | +0.0097 | [-0.0089, +0.0303] | 56/96 | 6/12 |

[Additional visits](data/coverage.json) · [Decision measurements](data/coverage-decisions.json) · [Reproduction](reproduce.md)
