# Does a physics checkpoint still help on new trajectories?

**Reuse physics did not pass against Fresh start.**
This [follow-up](reuse-protocol.md) keeps the twelve saved
[first phases](stages.md) and replaces the goal training pool
with 32,768 new trajectories per fit from the same generator.
Both Reuse models trained for 8,192 updates in total. Fresh start
trained for 4,096. All three saw the same new examples in the
same order during goal training. Physics first is the earlier
schedule that used one pool for both halves.

## Gains from reusing physics

Positive control gains favor Reuse physics. The first comparison
is primary. Negative changes in missed reward favor Reuse physics
on the [same 10,752 decisions](stages-decisions.md). Each count
is out of twelve training pairs. The pass rule concerns full visits
and includes protected measures and ordinary failures.

| Reference | Ordinary | Fits ahead | 40 ms | Fits ahead | Missed reward change | Lower fits | Pass |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Fresh start | +0.00916 | 9 | +0.03535 | 11 | +0.000524 | 5 | No |
| Reuse joint | +0.00721 | 9 | +0.00022 | 6 | +0.001630 | 0 | No |
| Physics first | +0.00451 | 7 | +0.00358 | 6 | +0.000564 | 3 | No |

The decision below concerns Fresh start only. These are the same
body starts used for the other stage comparisons. Separate pools
double the simulation budget needed from scratch. They do not
establish transfer to a different generator or an actual robot.

## How much does each body contribute?

This descriptive check compares with Fresh start at 40 ms.
We added it after seeing the differences across bodies.
Each row omits one body and recomputes the mean reward change
on the other six. Intervals resample the twelve training pairs.
The decision still uses all seven bodies.

| Omitted body | Change on this body | Mean on the other six | 95% interval | Fits ahead |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.20852 | +0.00649 | [-0.00328, +0.01598] | 9 |
| Reaching arm | -0.01404 | +0.04359 | [+0.02623, +0.05984] | 11 |
| Planar drone | -0.00016 | +0.04127 | [+0.02467, +0.05675] | 11 |
| Cart and pole | +0.00961 | +0.03965 | [+0.02340, +0.05518] | 11 |
| Tracker | +0.03514 | +0.03539 | [+0.01945, +0.05063] | 11 |
| Quadcopter | +0.00991 | +0.03960 | [+0.02234, +0.05550] | 11 |
| Rover | -0.00149 | +0.04150 | [+0.02902, +0.05320] | 11 |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — true
- Consistent losses among decision checks — none
- Increased ordinary failures — Planar drone, Quadcopter
- Pass against Fresh start — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Reuse physics | +0.0721 | -0.7420 | -0.8091 | +0.6684 | -0.5860 | 1195 | 959 | 974 |
| Ordinary | Fresh start | +0.0629 | -0.7615 | -0.8194 | +0.6724 | -0.5832 | 1192 | 989 | 963 |
| Ordinary | Reuse joint | +0.0648 | -0.7505 | -0.8056 | +0.6703 | -0.5992 | 1187 | 1043 | 975 |
| Ordinary | Physics first | +0.0675 | -0.7254 | -0.8107 | +0.6621 | -0.5477 | 1186 | 948 | 974 |
| Ordinary | No drive | -0.5574 | -0.7706 | -0.7909 | -0.1905 | -0.6166 | 864 | 1024 | 672 |
| 40 ms delay | Reuse physics | -0.0194 | -0.8328 | -0.7936 | +0.6531 | -0.6078 | 1189 | 1112 | 992 |
| 40 ms delay | Fresh start | -0.0548 | -0.8509 | -0.7418 | +0.6436 | -0.6151 | 1202 | 1127 | 993 |
| 40 ms delay | Reuse joint | -0.0196 | -0.8416 | -0.7885 | +0.6551 | -0.5863 | 1187 | 1124 | 1012 |
| 40 ms delay | Physics first | -0.0230 | -0.8189 | -0.7839 | +0.6462 | -0.6145 | 1198 | 1116 | 995 |
| 60 ms delay | Reuse physics | -0.1420 | -0.8906 | -0.7567 | +0.6300 | -0.6821 | 1204 | 1138 | 1005 |
| 60 ms delay | Fresh start | -0.1745 | -0.9144 | -0.6447 | +0.6273 | -0.6839 | 1197 | 1165 | 994 |
| 60 ms delay | Reuse joint | -0.1311 | -0.8901 | -0.7432 | +0.6373 | -0.6690 | 1203 | 1166 | 1007 |
| 60 ms delay | Physics first | -0.1236 | -0.8862 | -0.7136 | +0.6275 | -0.6702 | 1206 | 1139 | 1011 |
| 60 ms begins halfway | Reuse physics | -0.0542 | -0.8325 | -0.7769 | +0.5268 | -0.9509 | 1206 | 1008 | 980 |
| 60 ms begins halfway | Fresh start | -0.0883 | -0.8599 | -0.7099 | +0.5070 | -0.9540 | 1199 | 1007 | 965 |
| 60 ms begins halfway | Reuse joint | -0.0473 | -0.8271 | -0.7396 | +0.5395 | -0.9407 | 1186 | 1028 | 985 |
| 60 ms begins halfway | Physics first | -0.0609 | -0.8014 | -0.7442 | +0.5103 | -0.9117 | 1203 | 979 | 981 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Reuse physics against fresh start

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0721 | +0.0629 | +0.0092 | [-0.0036, +0.0212] | 347/672 | 9/12 |
| Telescoping arm | +0.6237 | +0.6017 | +0.0220 | [+0.0045, +0.0376] | 60/96 | 10/12 |
| Reaching arm | +0.1185 | +0.1121 | +0.0064 | [-0.0157, +0.0269] | 41/96 | 8/12 |
| Planar drone | -0.8576 | -0.8550 | -0.0026 | [-0.0071, +0.0016] | 41/96 | 5/12 |
| Cart and pole | -0.0275 | -0.0596 | +0.0320 | [-0.0204, +0.0752] | 55/96 | 10/12 |
| Tracker | +0.6467 | +0.6493 | -0.0026 | [-0.0127, +0.0097] | 46/96 | 4/12 |
| Quadcopter | -0.5147 | -0.5121 | -0.0027 | [-0.0156, +0.0092] | 49/96 | 5/12 |
| Rover | +0.5153 | +0.5038 | +0.0115 | [-0.0419, +0.0644] | 55/96 | 7/12 |
| Tilting tray | -0.7420 | -0.7615 | +0.0195 | [+0.0005, +0.0383] | 51/96 | 9/12 |
| Overhead crane | -0.8091 | -0.8194 | +0.0103 | [-0.0268, +0.0492] | 56/96 | 6/12 |
| Connected tanks | +0.6684 | +0.6724 | -0.0040 | [-0.0146, +0.0064] | 39/96 | 6/12 |
| Reaction wheel | -0.5860 | -0.5832 | -0.0028 | [-0.0309, +0.0263] | 38/96 | 4/12 |
| Center | +0.8127 | +0.7947 | +0.0180 | [+0.0040, +0.0311] | 221/384 | 11/12 |
| Ring | +0.5151 | +0.5130 | +0.0022 | [-0.0164, +0.0248] | 188/384 | 5/12 |
| After reversal | +0.2850 | +0.2932 | -0.0082 | [-0.0280, +0.0099] | 195/384 | 4/12 |
| Ring feedback benefit | +0.8503 | +0.8302 | +0.0201 | [-0.0071, +0.0499] | 213/384 | 8/12 |
| Moving goal | +0.3723 | +0.3682 | +0.0041 | [-0.0367, +0.0500] | 52/96 | 6/12 |
| Moving feedback benefit | +0.1056 | +0.1033 | +0.0023 | [-0.0364, +0.0456] | 53/96 | 5/12 |
| Motor reversal, first 2 s | +0.2426 | +0.2624 | -0.0197 | [-0.0614, +0.0269] | 134/288 | 3/12 |
| Motor reversal, last 10 s | +0.4547 | +0.4647 | -0.0100 | [-0.0339, +0.0116] | 146/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4403 | +0.4469 | -0.0066 | [-0.0392, +0.0242] | 135/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5139 | +0.5143 | -0.0004 | [-0.0184, +0.0163] | 148/288 | 7/12 |
| Effect of motor reversal, first 2 s | -0.1976 | -0.1845 | -0.0132 | [-0.0529, +0.0229] | 135/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0592 | -0.0496 | -0.0096 | [-0.0257, +0.0089] | 145/288 | 3/12 |
| Telescoping arm, 40 ms delay | +0.3930 | +0.1845 | +0.2085 | [+0.1532, +0.2613] | 79/96 | 12/12 |
| Reaching arm, 40 ms delay | +0.0523 | +0.0663 | -0.0140 | [-0.0360, +0.0072] | 54/96 | 4/12 |
| Planar drone, 40 ms delay | -0.8520 | -0.8519 | -0.0002 | [-0.0050, +0.0050] | 46/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1873 | -0.1969 | +0.0096 | [-0.0194, +0.0396] | 51/96 | 6/12 |
| Tracker, 40 ms delay | +0.5600 | +0.5249 | +0.0351 | [+0.0230, +0.0471] | 68/96 | 11/12 |
| Quadcopter, 40 ms delay | -0.5183 | -0.5282 | +0.0099 | [-0.0067, +0.0268] | 61/96 | 7/12 |
| Rover, 40 ms delay | +0.4166 | +0.4181 | -0.0015 | [-0.0471, +0.0498] | 48/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8328 | -0.8509 | +0.0181 | [+0.0041, +0.0305] | 58/96 | 10/12 |
| Overhead crane, 40 ms delay | -0.7936 | -0.7418 | -0.0517 | [-0.1010, -0.0041] | 45/96 | 3/12 |
| Connected tanks, 40 ms delay | +0.6531 | +0.6436 | +0.0095 | [+0.0006, +0.0182] | 55/96 | 8/12 |
| Reaction wheel, 40 ms delay | -0.6078 | -0.6151 | +0.0073 | [-0.0273, +0.0373] | 52/96 | 8/12 |
| Seven bodies with 40 ms delay | -0.0194 | -0.0548 | +0.0354 | [+0.0207, +0.0489] | 407/672 | 11/12 |
| Telescoping arm, 60 ms delay | -0.2978 | -0.4806 | +0.1828 | [+0.1135, +0.2454] | 73/96 | 11/12 |
| Reaching arm, 60 ms delay | -0.0385 | -0.0139 | -0.0246 | [-0.0552, +0.0035] | 50/96 | 5/12 |
| Planar drone, 60 ms delay | -0.8558 | -0.8541 | -0.0017 | [-0.0062, +0.0033] | 46/96 | 5/12 |
| Cart and pole, 60 ms delay | -0.2149 | -0.2392 | +0.0244 | [+0.0101, +0.0381] | 55/96 | 10/12 |
| Tracker, 60 ms delay | +0.5363 | +0.4999 | +0.0364 | [+0.0141, +0.0581] | 60/96 | 10/12 |
| Quadcopter, 60 ms delay | -0.5271 | -0.5209 | -0.0062 | [-0.0139, +0.0014] | 45/96 | 4/12 |
| Rover, 60 ms delay | +0.4040 | +0.3877 | +0.0163 | [-0.0386, +0.0716] | 44/96 | 7/12 |
| Tilting tray, 60 ms delay | -0.8906 | -0.9144 | +0.0238 | [+0.0064, +0.0399] | 66/96 | 9/12 |
| Overhead crane, 60 ms delay | -0.7567 | -0.6447 | -0.1119 | [-0.1722, -0.0460] | 35/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6300 | +0.6273 | +0.0027 | [-0.0064, +0.0135] | 47/96 | 5/12 |
| Reaction wheel, 60 ms delay | -0.6821 | -0.6839 | +0.0018 | [-0.0161, +0.0206] | 48/96 | 6/12 |
| Seven bodies with 60 ms delay | -0.1420 | -0.1745 | +0.0325 | [+0.0182, +0.0458] | 373/672 | 10/12 |
| Telescoping arm, 60 ms begins halfway | -0.0052 | -0.2140 | +0.2088 | [+0.1532, +0.2687] | 75/96 | 12/12 |
| Reaching arm, 60 ms begins halfway | +0.0347 | +0.0050 | +0.0297 | [-0.0073, +0.0671] | 48/96 | 8/12 |
| Planar drone, 60 ms begins halfway | -0.8391 | -0.8363 | -0.0029 | [-0.0107, +0.0042] | 46/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3097 | -0.2735 | -0.0362 | [-0.0647, -0.0075] | 38/96 | 2/12 |
| Tracker, 60 ms begins halfway | +0.5476 | +0.5055 | +0.0421 | [+0.0111, +0.0707] | 61/96 | 10/12 |
| Quadcopter, 60 ms begins halfway | -0.5660 | -0.5722 | +0.0062 | [-0.0086, +0.0199] | 47/96 | 7/12 |
| Rover, 60 ms begins halfway | +0.7587 | +0.7674 | -0.0088 | [-0.0469, +0.0219] | 49/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.8325 | -0.8599 | +0.0274 | [+0.0021, +0.0547] | 55/96 | 7/12 |
| Overhead crane, 60 ms begins halfway | -0.7769 | -0.7099 | -0.0670 | [-0.1094, -0.0191] | 42/96 | 2/12 |
| Connected tanks, 60 ms begins halfway | +0.5268 | +0.5070 | +0.0199 | [-0.0078, +0.0488] | 52/96 | 8/12 |
| Reaction wheel, 60 ms begins halfway | -0.9509 | -0.9540 | +0.0030 | [-0.0193, +0.0246] | 47/96 | 5/12 |
| New 60 ms delay, final 10 s | -0.0542 | -0.0883 | +0.0341 | [+0.0211, +0.0480] | 364/672 | 11/12 |
| Equal average, ordinary and 40 ms | +0.0263 | +0.0041 | +0.0223 | [+0.0113, +0.0314] | 385/672 | 10/12 |
| Effect of new delay, final 10 s | -0.1526 | -0.1813 | +0.0287 | [+0.0076, +0.0485] | 380/672 | 10/12 |
| Tanks after target swap | +0.5545 | +0.5658 | -0.0113 | [-0.0288, +0.0053] | 45/96 | 4/12 |

## Reuse physics against reuse joint

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0721 | +0.0648 | +0.0072 | [-0.0012, +0.0150] | 318/672 | 9/12 |
| Telescoping arm | +0.6237 | +0.6432 | -0.0196 | [-0.0364, +0.0029] | 31/96 | 2/12 |
| Reaching arm | +0.1185 | +0.1490 | -0.0305 | [-0.0514, -0.0029] | 33/96 | 1/12 |
| Planar drone | -0.8576 | -0.8559 | -0.0017 | [-0.0064, +0.0023] | 47/96 | 7/12 |
| Cart and pole | -0.0275 | -0.1134 | +0.0859 | [+0.0535, +0.1196] | 65/96 | 11/12 |
| Tracker | +0.6467 | +0.6641 | -0.0174 | [-0.0267, -0.0092] | 37/96 | 1/12 |
| Quadcopter | -0.5147 | -0.5154 | +0.0007 | [-0.0125, +0.0151] | 50/96 | 5/12 |
| Rover | +0.5153 | +0.4822 | +0.0331 | [-0.0136, +0.0768] | 55/96 | 7/12 |
| Tilting tray | -0.7420 | -0.7505 | +0.0085 | [-0.0107, +0.0317] | 52/96 | 5/12 |
| Overhead crane | -0.8091 | -0.8056 | -0.0035 | [-0.0326, +0.0232] | 57/96 | 5/12 |
| Connected tanks | +0.6684 | +0.6703 | -0.0019 | [-0.0136, +0.0119] | 49/96 | 4/12 |
| Reaction wheel | -0.5860 | -0.5992 | +0.0131 | [-0.0163, +0.0443] | 52/96 | 7/12 |
| Center | +0.8127 | +0.8304 | -0.0178 | [-0.0368, -0.0023] | 164/384 | 3/12 |
| Ring | +0.5151 | +0.5582 | -0.0431 | [-0.0588, -0.0251] | 142/384 | 1/12 |
| After reversal | +0.2850 | +0.3427 | -0.0577 | [-0.0738, -0.0412] | 146/384 | 0/12 |
| Ring feedback benefit | +0.8503 | +0.9093 | -0.0590 | [-0.0862, -0.0288] | 139/384 | 3/12 |
| Moving goal | +0.3723 | +0.3792 | -0.0069 | [-0.0445, +0.0311] | 48/96 | 5/12 |
| Moving feedback benefit | +0.1056 | +0.1122 | -0.0066 | [-0.0444, +0.0323] | 48/96 | 5/12 |
| Motor reversal, first 2 s | +0.2426 | +0.2820 | -0.0394 | [-0.0824, +0.0070] | 126/288 | 4/12 |
| Motor reversal, last 10 s | +0.4547 | +0.4932 | -0.0385 | [-0.0574, -0.0184] | 118/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4403 | +0.4536 | -0.0133 | [-0.0483, +0.0188] | 128/288 | 4/12 |
| Unchanged motors, same 10 s | +0.5139 | +0.5298 | -0.0159 | [-0.0311, -0.0028] | 130/288 | 3/12 |
| Effect of motor reversal, first 2 s | -0.1976 | -0.1716 | -0.0261 | [-0.0701, +0.0267] | 146/288 | 3/12 |
| Effect of motor reversal, last 10 s | -0.0592 | -0.0366 | -0.0226 | [-0.0399, -0.0042] | 130/288 | 3/12 |
| Telescoping arm, 40 ms delay | +0.3930 | +0.3449 | +0.0481 | [+0.0250, +0.0716] | 55/96 | 11/12 |
| Reaching arm, 40 ms delay | +0.0523 | +0.1025 | -0.0502 | [-0.0766, -0.0203] | 36/96 | 2/12 |
| Planar drone, 40 ms delay | -0.8520 | -0.8527 | +0.0006 | [-0.0041, +0.0066] | 48/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.1873 | -0.1992 | +0.0119 | [-0.0083, +0.0335] | 46/96 | 7/12 |
| Tracker, 40 ms delay | +0.5600 | +0.5930 | -0.0330 | [-0.0437, -0.0227] | 21/96 | 0/12 |
| Quadcopter, 40 ms delay | -0.5183 | -0.5338 | +0.0155 | [+0.0009, +0.0291] | 56/96 | 9/12 |
| Rover, 40 ms delay | +0.4166 | +0.4079 | +0.0087 | [-0.0501, +0.0639] | 52/96 | 7/12 |
| Tilting tray, 40 ms delay | -0.8328 | -0.8416 | +0.0088 | [-0.0081, +0.0256] | 51/96 | 7/12 |
| Overhead crane, 40 ms delay | -0.7936 | -0.7885 | -0.0051 | [-0.0307, +0.0228] | 53/96 | 5/12 |
| Connected tanks, 40 ms delay | +0.6531 | +0.6551 | -0.0020 | [-0.0154, +0.0111] | 51/96 | 6/12 |
| Reaction wheel, 40 ms delay | -0.6078 | -0.5863 | -0.0215 | [-0.0481, +0.0048] | 44/96 | 3/12 |
| Seven bodies with 40 ms delay | -0.0194 | -0.0196 | +0.0002 | [-0.0122, +0.0116] | 314/672 | 6/12 |
| Telescoping arm, 60 ms delay | -0.2978 | -0.2686 | -0.0292 | [-0.0972, +0.0294] | 46/96 | 6/12 |
| Reaching arm, 60 ms delay | -0.0385 | +0.0162 | -0.0548 | [-0.0899, -0.0212] | 38/96 | 2/12 |
| Planar drone, 60 ms delay | -0.8558 | -0.8561 | +0.0004 | [-0.0030, +0.0037] | 51/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2149 | -0.2456 | +0.0307 | [+0.0100, +0.0531] | 54/96 | 9/12 |
| Tracker, 60 ms delay | +0.5363 | +0.5535 | -0.0172 | [-0.0297, -0.0046] | 43/96 | 2/12 |
| Quadcopter, 60 ms delay | -0.5271 | -0.5281 | +0.0010 | [-0.0060, +0.0075] | 54/96 | 7/12 |
| Rover, 60 ms delay | +0.4040 | +0.4113 | -0.0074 | [-0.0409, +0.0327] | 49/96 | 4/12 |
| Tilting tray, 60 ms delay | -0.8906 | -0.8901 | -0.0005 | [-0.0143, +0.0144] | 50/96 | 4/12 |
| Overhead crane, 60 ms delay | -0.7567 | -0.7432 | -0.0135 | [-0.0571, +0.0327] | 40/96 | 4/12 |
| Connected tanks, 60 ms delay | +0.6300 | +0.6373 | -0.0072 | [-0.0209, +0.0055] | 44/96 | 4/12 |
| Reaction wheel, 60 ms delay | -0.6821 | -0.6690 | -0.0131 | [-0.0369, +0.0106] | 46/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1420 | -0.1311 | -0.0109 | [-0.0245, +0.0020] | 335/672 | 4/12 |
| Telescoping arm, 60 ms begins halfway | -0.0052 | +0.0014 | -0.0067 | [-0.0608, +0.0451] | 43/96 | 5/12 |
| Reaching arm, 60 ms begins halfway | +0.0347 | +0.0363 | -0.0016 | [-0.0409, +0.0367] | 44/96 | 6/12 |
| Planar drone, 60 ms begins halfway | -0.8391 | -0.8355 | -0.0036 | [-0.0120, +0.0052] | 40/96 | 4/12 |
| Cart and pole, 60 ms begins halfway | -0.3097 | -0.3178 | +0.0080 | [-0.0226, +0.0409] | 55/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5476 | +0.5715 | -0.0239 | [-0.0459, -0.0017] | 39/96 | 3/12 |
| Quadcopter, 60 ms begins halfway | -0.5660 | -0.5634 | -0.0026 | [-0.0233, +0.0190] | 47/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7587 | +0.7762 | -0.0175 | [-0.0619, +0.0193] | 40/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.8325 | -0.8271 | -0.0054 | [-0.0281, +0.0179] | 51/96 | 4/12 |
| Overhead crane, 60 ms begins halfway | -0.7769 | -0.7396 | -0.0373 | [-0.0838, +0.0073] | 49/96 | 5/12 |
| Connected tanks, 60 ms begins halfway | +0.5268 | +0.5395 | -0.0126 | [-0.0251, +0.0003] | 48/96 | 4/12 |
| Reaction wheel, 60 ms begins halfway | -0.9509 | -0.9407 | -0.0103 | [-0.0287, +0.0056] | 55/96 | 5/12 |
| New 60 ms delay, final 10 s | -0.0542 | -0.0473 | -0.0068 | [-0.0224, +0.0085] | 308/672 | 4/12 |
| Equal average, ordinary and 40 ms | +0.0263 | +0.0226 | +0.0037 | [-0.0044, +0.0114] | 317/672 | 7/12 |
| Effect of new delay, final 10 s | -0.1526 | -0.1376 | -0.0150 | [-0.0311, -0.0000] | 328/672 | 5/12 |
| Tanks after target swap | +0.5545 | +0.5688 | -0.0143 | [-0.0286, +0.0015] | 44/96 | 3/12 |

## Reuse physics against physics first

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0721 | +0.0675 | +0.0045 | [-0.0068, +0.0165] | 344/672 | 7/12 |
| Telescoping arm | +0.6237 | +0.6122 | +0.0115 | [-0.0182, +0.0402] | 52/96 | 8/12 |
| Reaching arm | +0.1185 | +0.1084 | +0.0102 | [-0.0387, +0.0607] | 51/96 | 5/12 |
| Planar drone | -0.8576 | -0.8572 | -0.0004 | [-0.0040, +0.0031] | 44/96 | 5/12 |
| Cart and pole | -0.0275 | -0.0166 | -0.0109 | [-0.0562, +0.0315] | 47/96 | 6/12 |
| Tracker | +0.6467 | +0.6346 | +0.0121 | [+0.0024, +0.0220] | 54/96 | 8/12 |
| Quadcopter | -0.5147 | -0.5130 | -0.0017 | [-0.0150, +0.0111] | 47/96 | 6/12 |
| Rover | +0.5153 | +0.5044 | +0.0109 | [-0.0246, +0.0496] | 49/96 | 5/12 |
| Tilting tray | -0.7420 | -0.7254 | -0.0165 | [-0.0455, +0.0094] | 43/96 | 7/12 |
| Overhead crane | -0.8091 | -0.8107 | +0.0016 | [-0.0495, +0.0524] | 48/96 | 6/12 |
| Connected tanks | +0.6684 | +0.6621 | +0.0063 | [-0.0046, +0.0176] | 59/96 | 6/12 |
| Reaction wheel | -0.5860 | -0.5477 | -0.0383 | [-0.0869, +0.0036] | 37/96 | 6/12 |
| Center | +0.8127 | +0.8218 | -0.0091 | [-0.0343, +0.0149] | 198/384 | 6/12 |
| Ring | +0.5151 | +0.5163 | -0.0012 | [-0.0238, +0.0177] | 194/384 | 7/12 |
| After reversal | +0.2850 | +0.2913 | -0.0063 | [-0.0260, +0.0154] | 182/384 | 4/12 |
| Ring feedback benefit | +0.8503 | +0.8557 | -0.0054 | [-0.0442, +0.0312] | 196/384 | 6/12 |
| Moving goal | +0.3723 | +0.3870 | -0.0147 | [-0.0506, +0.0179] | 44/96 | 5/12 |
| Moving feedback benefit | +0.1056 | +0.1167 | -0.0111 | [-0.0515, +0.0259] | 49/96 | 4/12 |
| Motor reversal, first 2 s | +0.2426 | +0.2515 | -0.0089 | [-0.0560, +0.0396] | 147/288 | 6/12 |
| Motor reversal, last 10 s | +0.4547 | +0.4597 | -0.0050 | [-0.0265, +0.0185] | 152/288 | 5/12 |
| Unchanged motors, same 2 s | +0.4403 | +0.4468 | -0.0065 | [-0.0309, +0.0183] | 154/288 | 5/12 |
| Unchanged motors, same 10 s | +0.5139 | +0.5062 | +0.0076 | [-0.0186, +0.0313] | 151/288 | 6/12 |
| Effect of motor reversal, first 2 s | -0.1976 | -0.1953 | -0.0024 | [-0.0385, +0.0367] | 137/288 | 4/12 |
| Effect of motor reversal, last 10 s | -0.0592 | -0.0465 | -0.0127 | [-0.0386, +0.0177] | 150/288 | 6/12 |
| Telescoping arm, 40 ms delay | +0.3930 | +0.3798 | +0.0132 | [-0.0379, +0.0595] | 53/96 | 8/12 |
| Reaching arm, 40 ms delay | +0.0523 | +0.0595 | -0.0072 | [-0.0277, +0.0132] | 49/96 | 4/12 |
| Planar drone, 40 ms delay | -0.8520 | -0.8521 | +0.0000 | [-0.0050, +0.0053] | 49/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1873 | -0.1916 | +0.0043 | [-0.0210, +0.0324] | 47/96 | 7/12 |
| Tracker, 40 ms delay | +0.5600 | +0.5505 | +0.0095 | [-0.0112, +0.0293] | 51/96 | 6/12 |
| Quadcopter, 40 ms delay | -0.5183 | -0.5320 | +0.0137 | [+0.0020, +0.0250] | 54/96 | 8/12 |
| Rover, 40 ms delay | +0.4166 | +0.4251 | -0.0085 | [-0.0708, +0.0603] | 47/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8328 | -0.8189 | -0.0139 | [-0.0299, +0.0009] | 46/96 | 5/12 |
| Overhead crane, 40 ms delay | -0.7936 | -0.7839 | -0.0097 | [-0.0827, +0.0634] | 49/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6531 | +0.6462 | +0.0069 | [-0.0126, +0.0255] | 53/96 | 8/12 |
| Reaction wheel, 40 ms delay | -0.6078 | -0.6145 | +0.0067 | [-0.0251, +0.0372] | 54/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0194 | -0.0230 | +0.0036 | [-0.0116, +0.0199] | 350/672 | 6/12 |
| Telescoping arm, 60 ms delay | -0.2978 | -0.2248 | -0.0730 | [-0.1774, +0.0274] | 38/96 | 4/12 |
| Reaching arm, 60 ms delay | -0.0385 | +0.0144 | -0.0529 | [-0.0817, -0.0258] | 39/96 | 2/12 |
| Planar drone, 60 ms delay | -0.8558 | -0.8573 | +0.0015 | [-0.0026, +0.0056] | 48/96 | 7/12 |
| Cart and pole, 60 ms delay | -0.2149 | -0.2125 | -0.0024 | [-0.0285, +0.0228] | 42/96 | 6/12 |
| Tracker, 60 ms delay | +0.5363 | +0.5453 | -0.0091 | [-0.0266, +0.0089] | 46/96 | 4/12 |
| Quadcopter, 60 ms delay | -0.5271 | -0.5302 | +0.0031 | [-0.0065, +0.0126] | 50/96 | 7/12 |
| Rover, 60 ms delay | +0.4040 | +0.3997 | +0.0042 | [-0.0597, +0.0718] | 45/96 | 5/12 |
| Tilting tray, 60 ms delay | -0.8906 | -0.8862 | -0.0044 | [-0.0219, +0.0120] | 49/96 | 5/12 |
| Overhead crane, 60 ms delay | -0.7567 | -0.7136 | -0.0431 | [-0.0983, +0.0098] | 49/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6300 | +0.6275 | +0.0025 | [-0.0135, +0.0186] | 51/96 | 5/12 |
| Reaction wheel, 60 ms delay | -0.6821 | -0.6702 | -0.0119 | [-0.0257, +0.0020] | 40/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.1420 | -0.1236 | -0.0184 | [-0.0372, -0.0001] | 308/672 | 3/12 |
| Telescoping arm, 60 ms begins halfway | -0.0052 | -0.0096 | +0.0043 | [-0.1055, +0.1103] | 50/96 | 7/12 |
| Reaching arm, 60 ms begins halfway | +0.0347 | -0.0122 | +0.0469 | [+0.0128, +0.0755] | 57/96 | 10/12 |
| Planar drone, 60 ms begins halfway | -0.8391 | -0.8375 | -0.0016 | [-0.0104, +0.0054] | 50/96 | 9/12 |
| Cart and pole, 60 ms begins halfway | -0.3097 | -0.3008 | -0.0089 | [-0.0314, +0.0157] | 43/96 | 3/12 |
| Tracker, 60 ms begins halfway | +0.5476 | +0.5338 | +0.0138 | [-0.0105, +0.0404] | 54/96 | 5/12 |
| Quadcopter, 60 ms begins halfway | -0.5660 | -0.5634 | -0.0025 | [-0.0207, +0.0165] | 44/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7587 | +0.7636 | -0.0050 | [-0.0447, +0.0241] | 53/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.8325 | -0.8014 | -0.0311 | [-0.0742, +0.0050] | 41/96 | 5/12 |
| Overhead crane, 60 ms begins halfway | -0.7769 | -0.7442 | -0.0327 | [-0.1138, +0.0475] | 51/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5268 | +0.5103 | +0.0165 | [-0.0044, +0.0384] | 55/96 | 8/12 |
| Reaction wheel, 60 ms begins halfway | -0.9509 | -0.9117 | -0.0393 | [-0.0784, -0.0116] | 40/96 | 3/12 |
| New 60 ms delay, final 10 s | -0.0542 | -0.0609 | +0.0067 | [-0.0128, +0.0254] | 351/672 | 8/12 |
| Equal average, ordinary and 40 ms | +0.0263 | +0.0223 | +0.0040 | [-0.0076, +0.0158] | 359/672 | 6/12 |
| Effect of new delay, final 10 s | -0.1526 | -0.1530 | +0.0004 | [-0.0148, +0.0167] | 336/672 | 5/12 |
| Tanks after target swap | +0.5545 | +0.5442 | +0.0103 | [-0.0078, +0.0293] | 60/96 | 5/12 |

## Reuse physics against no drive

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0721 | -0.5574 | +0.6295 | [+0.6100, +0.6492] | 453/672 | 12/12 |
| Telescoping arm | +0.6237 | -0.6512 | +1.2748 | [+1.1806, +1.3686] | 96/96 | 12/12 |
| Reaching arm | +0.1185 | -0.7722 | +0.8907 | [+0.8324, +0.9467] | 96/96 | 12/12 |
| Planar drone | -0.8576 | -0.8133 | -0.0443 | [-0.0549, -0.0341] | 15/96 | 0/12 |
| Cart and pole | -0.0275 | -0.0982 | +0.0707 | [+0.0343, +0.1064] | 54/96 | 9/12 |
| Tracker | +0.6467 | -0.3974 | +1.0441 | [+1.0283, +1.0597] | 96/96 | 12/12 |
| Quadcopter | -0.5147 | -0.2741 | -0.2407 | [-0.2618, -0.2236] | 0/96 | 0/12 |
| Rover | +0.5153 | -0.8955 | +1.4109 | [+1.3569, +1.4615] | 96/96 | 12/12 |
| Tilting tray | -0.7420 | -0.7706 | +0.0286 | [-0.0020, +0.0578] | 57/96 | 9/12 |
| Overhead crane | -0.8091 | -0.7909 | -0.0183 | [-0.0576, +0.0259] | 34/96 | 6/12 |
| Connected tanks | +0.6684 | -0.1905 | +0.8589 | [+0.8402, +0.8769] | 96/96 | 12/12 |
| Reaction wheel | -0.5860 | -0.6166 | +0.0306 | [+0.0090, +0.0525] | 50/96 | 9/12 |
| Tanks after target swap | +0.5545 | -0.1989 | +0.7534 | [+0.7389, +0.7667] | 96/96 | 12/12 |

[All stage visits](data/stages.json) · [Repeated choices](data/stages-decisions.json) · [Reproduction](reproduce.md)
