# What should the reward function see during training?

**Measured did not pass against Detached.**
This [exploratory comparison](scoring-protocol.md) reuses the twelve
[physics checkpoints](stages.md), the same goal examples in the same
order and the same test starts. All models continue learning movement.
Physics first also allows reward gradients to change movement.
Detached blocks those gradients. Measured keeps that separation and
supplies measured endpoints instead of forecasts to the reward loss.
At deployment all three must score their own predicted movement.

## Changes in whole visits

The first row isolates the effect of training on true movement.
Positive reward changes favor the first column. Fits ahead counts
training seeds out of twelve. Failure changes refer to planar crashes,
cart falls and quad crashes under ordinary timing. Fewer is better.

| Training | Reference | Ordinary | Fits ahead | 40 ms | Fits ahead | Extra failures | Pass |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Measured | Detached | +0.00850 | 6 | +0.00579 | 7 | -4 / -2 / -6 | No |
| Detached | Physics first | -0.00551 | 5 | -0.02073 | 2 | 9 / 22 / 6 | No |
| Measured | Physics first | +0.00298 | 7 | -0.01494 | 2 | 5 / 20 / 0 | No |

## The same 10,752 decisions

Detached and Measured have identical motion weights within each pair
and identical movement errors on the [shared histories](fresh-decisions.md).
The first cost is the reward missed using each model's forecasts.
The second recomputes the choice offline with true future readings.
Both compare with the best available command. Lower is better.
The last columns compare the first cost with Detached, resampling
twelve pairs of training seeds. Best chosen excludes all-tied sets.

| Training | Forecast cost | True readings cost | Best chosen | Gap RMSE | Change | 95% interval | Lower fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Physics first | 0.027119 | 0.021796 | 22.21% | 0.068657 | -0.000305 | [-0.000495, -0.000135] | 11 |
| Detached | 0.027424 | 0.021719 | 21.79% | 0.070510 | +0.000000 | [+0.000000, +0.000000] | 0 |
| Measured | 0.027178 | 0.021299 | 22.60% | 0.070126 | -0.000246 | [-0.000785, +0.000294] | 7 |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — none
- Increased ordinary failures — none
- Pass against Detached — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Physics first | +0.0675 | -0.7254 | -0.8107 | +0.6621 | -0.5477 | 1186 | 948 | 974 |
| Ordinary | Detached | +0.0620 | -0.7411 | -0.8144 | +0.6719 | -0.5765 | 1195 | 970 | 980 |
| Ordinary | Measured | +0.0705 | -0.7502 | -0.8407 | +0.6732 | -0.5853 | 1191 | 968 | 974 |
| 40 ms delay | Physics first | -0.0230 | -0.8189 | -0.7839 | +0.6462 | -0.6145 | 1198 | 1116 | 995 |
| 40 ms delay | Detached | -0.0437 | -0.8263 | -0.8039 | +0.6474 | -0.6117 | 1199 | 1113 | 1010 |
| 40 ms delay | Measured | -0.0379 | -0.8311 | -0.8101 | +0.6556 | -0.6228 | 1205 | 1113 | 1004 |
| 60 ms delay | Physics first | -0.1236 | -0.8862 | -0.7136 | +0.6275 | -0.6702 | 1206 | 1139 | 1011 |
| 60 ms delay | Detached | -0.1573 | -0.9039 | -0.7107 | +0.6324 | -0.6644 | 1206 | 1158 | 1010 |
| 60 ms delay | Measured | -0.1574 | -0.8973 | -0.7041 | +0.6394 | -0.6791 | 1212 | 1156 | 1004 |
| 60 ms begins halfway | Physics first | -0.0609 | -0.8014 | -0.7442 | +0.5103 | -0.9117 | 1203 | 979 | 981 |
| 60 ms begins halfway | Detached | -0.0759 | -0.8227 | -0.7451 | +0.5267 | -0.9278 | 1193 | 1015 | 979 |
| 60 ms begins halfway | Measured | -0.0770 | -0.8369 | -0.7712 | +0.5246 | -0.9445 | 1192 | 997 | 979 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Measured against detached

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0705 | +0.0620 | +0.0085 | [-0.0021, +0.0219] | 367/672 | 6/12 |
| Telescoping arm | +0.6277 | +0.6109 | +0.0168 | [+0.0006, +0.0331] | 62/96 | 7/12 |
| Reaching arm | +0.1201 | +0.1128 | +0.0074 | [-0.0171, +0.0340] | 46/96 | 6/12 |
| Planar drone | -0.8533 | -0.8548 | +0.0015 | [-0.0015, +0.0047] | 53/96 | 6/12 |
| Cart and pole | -0.0454 | -0.0410 | -0.0044 | [-0.0331, +0.0248] | 52/96 | 6/12 |
| Tracker | +0.6633 | +0.6436 | +0.0197 | [+0.0026, +0.0370] | 62/96 | 9/12 |
| Quadcopter | -0.5197 | -0.5188 | -0.0009 | [-0.0168, +0.0149] | 47/96 | 6/12 |
| Rover | +0.5010 | +0.4816 | +0.0194 | [-0.0179, +0.0556] | 45/96 | 7/12 |
| Tilting tray | -0.7502 | -0.7411 | -0.0090 | [-0.0322, +0.0126] | 46/96 | 5/12 |
| Overhead crane | -0.8407 | -0.8144 | -0.0264 | [-0.0589, +0.0098] | 38/96 | 3/12 |
| Connected tanks | +0.6732 | +0.6719 | +0.0013 | [-0.0106, +0.0133] | 51/96 | 7/12 |
| Reaction wheel | -0.5853 | -0.5765 | -0.0087 | [-0.0470, +0.0269] | 43/96 | 5/12 |
| Center | +0.8092 | +0.8129 | -0.0037 | [-0.0172, +0.0108] | 171/384 | 4/12 |
| Ring | +0.4873 | +0.4986 | -0.0114 | [-0.0276, +0.0038] | 190/384 | 4/12 |
| After reversal | +0.2863 | +0.2684 | +0.0179 | [+0.0002, +0.0369] | 198/384 | 8/12 |
| Ring feedback benefit | +0.8122 | +0.8328 | -0.0206 | [-0.0370, -0.0041] | 180/384 | 3/12 |
| Moving goal | +0.3429 | +0.3670 | -0.0240 | [-0.0625, +0.0090] | 43/96 | 5/12 |
| Moving feedback benefit | +0.0871 | +0.0986 | -0.0115 | [-0.0570, +0.0284] | 45/96 | 6/12 |
| Motor reversal, first 2 s | +0.2796 | +0.2473 | +0.0322 | [-0.0070, +0.0735] | 172/288 | 10/12 |
| Motor reversal, last 10 s | +0.4777 | +0.4509 | +0.0269 | [+0.0135, +0.0415] | 163/288 | 10/12 |
| Unchanged motors, same 2 s | +0.4609 | +0.4364 | +0.0245 | [-0.0029, +0.0509] | 159/288 | 9/12 |
| Unchanged motors, same 10 s | +0.5238 | +0.5037 | +0.0201 | [+0.0003, +0.0410] | 170/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.1813 | -0.1890 | +0.0077 | [-0.0269, +0.0455] | 158/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0461 | -0.0529 | +0.0067 | [-0.0073, +0.0206] | 146/288 | 8/12 |
| Telescoping arm, 40 ms delay | +0.2842 | +0.2803 | +0.0039 | [-0.0312, +0.0359] | 49/96 | 7/12 |
| Reaching arm, 40 ms delay | +0.0495 | +0.0449 | +0.0046 | [-0.0295, +0.0401] | 56/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8541 | -0.8510 | -0.0032 | [-0.0068, +0.0006] | 42/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1908 | -0.1874 | -0.0034 | [-0.0407, +0.0284] | 49/96 | 5/12 |
| Tracker, 40 ms delay | +0.5590 | +0.5380 | +0.0210 | [+0.0110, +0.0282] | 67/96 | 11/12 |
| Quadcopter, 40 ms delay | -0.5313 | -0.5363 | +0.0051 | [-0.0078, +0.0174] | 52/96 | 7/12 |
| Rover, 40 ms delay | +0.4180 | +0.4055 | +0.0126 | [-0.0260, +0.0588] | 53/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8311 | -0.8263 | -0.0047 | [-0.0160, +0.0070] | 48/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.8101 | -0.8039 | -0.0062 | [-0.0312, +0.0214] | 41/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6556 | +0.6474 | +0.0082 | [-0.0028, +0.0196] | 57/96 | 9/12 |
| Reaction wheel, 40 ms delay | -0.6228 | -0.6117 | -0.0111 | [-0.0354, +0.0136] | 45/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0379 | -0.0437 | +0.0058 | [-0.0026, +0.0147] | 368/672 | 7/12 |
| Telescoping arm, 60 ms delay | -0.3815 | -0.3622 | -0.0193 | [-0.0570, +0.0173] | 44/96 | 6/12 |
| Reaching arm, 60 ms delay | -0.0221 | -0.0112 | -0.0110 | [-0.0413, +0.0134] | 45/96 | 5/12 |
| Planar drone, 60 ms delay | -0.8576 | -0.8529 | -0.0047 | [-0.0095, -0.0001] | 43/96 | 4/12 |
| Cart and pole, 60 ms delay | -0.2285 | -0.2331 | +0.0046 | [-0.0147, +0.0242] | 51/96 | 6/12 |
| Tracker, 60 ms delay | +0.5315 | +0.5177 | +0.0137 | [-0.0001, +0.0287] | 56/96 | 8/12 |
| Quadcopter, 60 ms delay | -0.5300 | -0.5269 | -0.0030 | [-0.0125, +0.0064] | 50/96 | 6/12 |
| Rover, 60 ms delay | +0.3862 | +0.3674 | +0.0188 | [-0.0238, +0.0646] | 58/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8973 | -0.9039 | +0.0066 | [-0.0072, +0.0208] | 47/96 | 6/12 |
| Overhead crane, 60 ms delay | -0.7041 | -0.7107 | +0.0066 | [-0.0352, +0.0493] | 49/96 | 7/12 |
| Connected tanks, 60 ms delay | +0.6394 | +0.6324 | +0.0070 | [-0.0063, +0.0228] | 53/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6791 | -0.6644 | -0.0148 | [-0.0283, +0.0017] | 38/96 | 2/12 |
| Seven bodies with 60 ms delay | -0.1574 | -0.1573 | -0.0001 | [-0.0114, +0.0093] | 347/672 | 6/12 |
| Telescoping arm, 60 ms begins halfway | -0.1072 | -0.0801 | -0.0271 | [-0.0827, +0.0326] | 44/96 | 3/12 |
| Reaching arm, 60 ms begins halfway | -0.0290 | -0.0020 | -0.0270 | [-0.0856, +0.0220] | 41/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8332 | -0.8392 | +0.0060 | [+0.0013, +0.0101] | 54/96 | 10/12 |
| Cart and pole, 60 ms begins halfway | -0.3025 | -0.3156 | +0.0131 | [-0.0173, +0.0444] | 50/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5331 | +0.5252 | +0.0079 | [-0.0190, +0.0359] | 48/96 | 6/12 |
| Quadcopter, 60 ms begins halfway | -0.5671 | -0.5704 | +0.0033 | [-0.0147, +0.0207] | 52/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.7666 | +0.7507 | +0.0159 | [-0.0061, +0.0438] | 53/96 | 8/12 |
| Tilting tray, 60 ms begins halfway | -0.8369 | -0.8227 | -0.0142 | [-0.0545, +0.0216] | 47/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7712 | -0.7451 | -0.0261 | [-0.0802, +0.0249] | 45/96 | 5/12 |
| Connected tanks, 60 ms begins halfway | +0.5246 | +0.5267 | -0.0021 | [-0.0262, +0.0248] | 49/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.9445 | -0.9278 | -0.0167 | [-0.0486, +0.0167] | 43/96 | 3/12 |
| New 60 ms delay, final 10 s | -0.0770 | -0.0759 | -0.0011 | [-0.0139, +0.0114] | 342/672 | 5/12 |
| Equal average, ordinary and 40 ms | +0.0163 | +0.0092 | +0.0071 | [+0.0002, +0.0149] | 375/672 | 9/12 |
| Effect of new delay, final 10 s | -0.1749 | -0.1664 | -0.0085 | [-0.0258, +0.0087] | 317/672 | 5/12 |
| Tanks after target swap | +0.5622 | +0.5630 | -0.0008 | [-0.0228, +0.0212] | 49/96 | 6/12 |

## Measured against physics first

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0705 | +0.0675 | +0.0030 | [-0.0065, +0.0144] | 356/672 | 7/12 |
| Telescoping arm | +0.6277 | +0.6122 | +0.0155 | [-0.0097, +0.0397] | 48/96 | 8/12 |
| Reaching arm | +0.1201 | +0.1084 | +0.0118 | [-0.0333, +0.0557] | 58/96 | 5/12 |
| Planar drone | -0.8533 | -0.8572 | +0.0039 | [-0.0007, +0.0084] | 50/96 | 9/12 |
| Cart and pole | -0.0454 | -0.0166 | -0.0288 | [-0.0757, +0.0195] | 42/96 | 4/12 |
| Tracker | +0.6633 | +0.6346 | +0.0287 | [+0.0150, +0.0400] | 70/96 | 10/12 |
| Quadcopter | -0.5197 | -0.5130 | -0.0067 | [-0.0173, +0.0036] | 42/96 | 4/12 |
| Rover | +0.5010 | +0.5044 | -0.0034 | [-0.0509, +0.0431] | 46/96 | 6/12 |
| Tilting tray | -0.7502 | -0.7254 | -0.0247 | [-0.0511, -0.0015] | 38/96 | 3/12 |
| Overhead crane | -0.8407 | -0.8107 | -0.0300 | [-0.0609, +0.0001] | 36/96 | 3/12 |
| Connected tanks | +0.6732 | +0.6621 | +0.0111 | [+0.0022, +0.0207] | 54/96 | 8/12 |
| Reaction wheel | -0.5853 | -0.5477 | -0.0375 | [-0.0717, -0.0043] | 35/96 | 3/12 |
| Center | +0.8092 | +0.8218 | -0.0125 | [-0.0263, +0.0001] | 169/384 | 4/12 |
| Ring | +0.4873 | +0.5163 | -0.0290 | [-0.0489, -0.0109] | 164/384 | 4/12 |
| After reversal | +0.2863 | +0.2913 | -0.0050 | [-0.0241, +0.0142] | 187/384 | 5/12 |
| Ring feedback benefit | +0.8122 | +0.8557 | -0.0435 | [-0.0673, -0.0217] | 161/384 | 2/12 |
| Moving goal | +0.3429 | +0.3870 | -0.0440 | [-0.0771, -0.0119] | 36/96 | 4/12 |
| Moving feedback benefit | +0.0871 | +0.1167 | -0.0296 | [-0.0633, +0.0010] | 39/96 | 5/12 |
| Motor reversal, first 2 s | +0.2796 | +0.2515 | +0.0280 | [-0.0170, +0.0703] | 166/288 | 9/12 |
| Motor reversal, last 10 s | +0.4777 | +0.4597 | +0.0180 | [-0.0038, +0.0405] | 156/288 | 7/12 |
| Unchanged motors, same 2 s | +0.4609 | +0.4468 | +0.0141 | [-0.0142, +0.0454] | 157/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5238 | +0.5062 | +0.0176 | [-0.0046, +0.0392] | 166/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.1813 | -0.1953 | +0.0140 | [-0.0358, +0.0592] | 156/288 | 8/12 |
| Effect of motor reversal, last 10 s | -0.0461 | -0.0465 | +0.0004 | [-0.0288, +0.0314] | 146/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.2842 | +0.3798 | -0.0955 | [-0.1320, -0.0627] | 29/96 | 0/12 |
| Reaching arm, 40 ms delay | +0.0495 | +0.0595 | -0.0100 | [-0.0416, +0.0239] | 42/96 | 4/12 |
| Planar drone, 40 ms delay | -0.8541 | -0.8521 | -0.0021 | [-0.0060, +0.0019] | 41/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1908 | -0.1916 | +0.0009 | [-0.0157, +0.0175] | 44/96 | 6/12 |
| Tracker, 40 ms delay | +0.5590 | +0.5505 | +0.0085 | [-0.0050, +0.0225] | 52/96 | 7/12 |
| Quadcopter, 40 ms delay | -0.5313 | -0.5320 | +0.0008 | [-0.0135, +0.0134] | 49/96 | 7/12 |
| Rover, 40 ms delay | +0.4180 | +0.4251 | -0.0071 | [-0.0559, +0.0428] | 48/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8311 | -0.8189 | -0.0122 | [-0.0269, +0.0030] | 44/96 | 5/12 |
| Overhead crane, 40 ms delay | -0.8101 | -0.7839 | -0.0262 | [-0.0585, +0.0038] | 38/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6556 | +0.6462 | +0.0094 | [-0.0029, +0.0210] | 51/96 | 7/12 |
| Reaction wheel, 40 ms delay | -0.6228 | -0.6145 | -0.0083 | [-0.0389, +0.0239] | 40/96 | 4/12 |
| Seven bodies with 40 ms delay | -0.0379 | -0.0230 | -0.0149 | [-0.0252, -0.0052] | 305/672 | 2/12 |
| Telescoping arm, 60 ms delay | -0.3815 | -0.2248 | -0.1567 | [-0.2366, -0.0768] | 29/96 | 2/12 |
| Reaching arm, 60 ms delay | -0.0221 | +0.0144 | -0.0365 | [-0.0720, -0.0040] | 41/96 | 4/12 |
| Planar drone, 60 ms delay | -0.8576 | -0.8573 | -0.0003 | [-0.0046, +0.0044] | 46/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2285 | -0.2125 | -0.0160 | [-0.0406, +0.0111] | 48/96 | 3/12 |
| Tracker, 60 ms delay | +0.5315 | +0.5453 | -0.0139 | [-0.0317, +0.0048] | 43/96 | 3/12 |
| Quadcopter, 60 ms delay | -0.5300 | -0.5302 | +0.0002 | [-0.0099, +0.0107] | 52/96 | 7/12 |
| Rover, 60 ms delay | +0.3862 | +0.3997 | -0.0135 | [-0.0565, +0.0305] | 48/96 | 5/12 |
| Tilting tray, 60 ms delay | -0.8973 | -0.8862 | -0.0111 | [-0.0325, +0.0075] | 42/96 | 4/12 |
| Overhead crane, 60 ms delay | -0.7041 | -0.7136 | +0.0095 | [-0.0417, +0.0677] | 58/96 | 5/12 |
| Connected tanks, 60 ms delay | +0.6394 | +0.6275 | +0.0120 | [+0.0006, +0.0241] | 57/96 | 7/12 |
| Reaction wheel, 60 ms delay | -0.6791 | -0.6702 | -0.0089 | [-0.0233, +0.0060] | 41/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1574 | -0.1236 | -0.0338 | [-0.0467, -0.0208] | 307/672 | 1/12 |
| Telescoping arm, 60 ms begins halfway | -0.1072 | -0.0096 | -0.0976 | [-0.1386, -0.0502] | 36/96 | 2/12 |
| Reaching arm, 60 ms begins halfway | -0.0290 | -0.0122 | -0.0168 | [-0.0766, +0.0355] | 43/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8332 | -0.8375 | +0.0043 | [-0.0027, +0.0109] | 54/96 | 8/12 |
| Cart and pole, 60 ms begins halfway | -0.3025 | -0.3008 | -0.0017 | [-0.0287, +0.0264] | 49/96 | 5/12 |
| Tracker, 60 ms begins halfway | +0.5331 | +0.5338 | -0.0006 | [-0.0250, +0.0225] | 50/96 | 8/12 |
| Quadcopter, 60 ms begins halfway | -0.5671 | -0.5634 | -0.0037 | [-0.0259, +0.0175] | 48/96 | 7/12 |
| Rover, 60 ms begins halfway | +0.7666 | +0.7636 | +0.0030 | [-0.0370, +0.0412] | 48/96 | 6/12 |
| Tilting tray, 60 ms begins halfway | -0.8369 | -0.8014 | -0.0355 | [-0.0741, -0.0019] | 34/96 | 2/12 |
| Overhead crane, 60 ms begins halfway | -0.7712 | -0.7442 | -0.0270 | [-0.0903, +0.0356] | 50/96 | 6/12 |
| Connected tanks, 60 ms begins halfway | +0.5246 | +0.5103 | +0.0143 | [-0.0060, +0.0365] | 53/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.9445 | -0.9117 | -0.0328 | [-0.0508, -0.0151] | 31/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.0770 | -0.0609 | -0.0161 | [-0.0269, -0.0055] | 328/672 | 3/12 |
| Equal average, ordinary and 40 ms | +0.0163 | +0.0223 | -0.0060 | [-0.0105, -0.0015] | 320/672 | 3/12 |
| Effect of new delay, final 10 s | -0.1749 | -0.1530 | -0.0219 | [-0.0329, -0.0093] | 313/672 | 2/12 |
| Tanks after target swap | +0.5622 | +0.5442 | +0.0180 | [+0.0009, +0.0365] | 53/96 | 7/12 |

[Additional visits](data/scoring.json) · [Decision measurements](data/scoring-decisions.json) · [Reproduction](reproduce.md)
