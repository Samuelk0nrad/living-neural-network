# Does reducing the influence of large reward differences help?

**Balanced did not pass against Physics first.**
This [exploratory test](balance-protocol.md) reuses the same twelve
[physics checkpoints](stages.md), optimizer, examples and test starts.
Only the weight of the All pairs loss in goal training changes.
Sets with a large spread in reward have less influence. The median
spread in the training data limits the weight of nearly tied sets.
The original reward scale is preserved for evaluation.

## The same 10,752 decisions

Cost is the reward missed relative to the best command on the
[original histories](fresh-decisions.md). True readings replace
forecast movement with measured sensor endpoints at evaluation.
The last columns compare forecast cost against Physics first.
Lower fits counts reductions out of twelve training pairs.
The interval resamples those pairs 20,000 times.

| Training | Forecast cost | True readings cost | Best when different | Gap RMSE | Movement RMSE | Change | 95% interval | Lower fits |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Balanced | 0.027195 | 0.021710 | 22.76% | 0.069559 | 0.082101 | +0.000076 | [-0.000236, +0.000370] | 4 |
| Physics first | 0.027119 | 0.021796 | 22.21% | 0.068657 | 0.082101 | +0.000000 | [+0.000000, +0.000000] | 0 |
| Joint with restart | 0.025476 | 0.019032 | 23.84% | 0.070392 | 0.082111 | -0.001643 | [-0.002424, -0.000931] | 12 |
| Original training | 0.024961 | 0.018175 | 24.08% | 0.071299 | 0.081109 | -0.002158 | [-0.002770, -0.001533] | 12 |

## Decision

- Ordinary improvement in at least ten training pairs — false
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — none
- Increased ordinary failures — Planar drone, Cart and pole
- Pass against Physics first — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Balanced | +0.0659 | -0.7306 | -0.8239 | +0.6703 | -0.5656 | 1201 | 949 | 966 |
| Ordinary | Physics first | +0.0675 | -0.7254 | -0.8107 | +0.6621 | -0.5477 | 1186 | 948 | 974 |
| Ordinary | Joint with restart | +0.0721 | -0.7442 | -0.8333 | +0.6772 | -0.6008 | 1199 | 1006 | 986 |
| Ordinary | Original training | +0.0762 | -0.7243 | -0.8323 | +0.6777 | -0.6190 | 1163 | 995 | 992 |
| 40 ms delay | Balanced | -0.0185 | -0.8322 | -0.8100 | +0.6495 | -0.5916 | 1195 | 1130 | 996 |
| 40 ms delay | Physics first | -0.0230 | -0.8189 | -0.7839 | +0.6462 | -0.6145 | 1198 | 1116 | 995 |
| 40 ms delay | Joint with restart | -0.0119 | -0.8428 | -0.8299 | +0.6557 | -0.5947 | 1193 | 1117 | 1001 |
| 40 ms delay | Original training | -0.0026 | -0.8369 | -0.8308 | +0.6722 | -0.5962 | 1192 | 1127 | 1015 |
| 60 ms delay | Balanced | -0.1207 | -0.8970 | -0.7514 | +0.6422 | -0.6697 | 1200 | 1140 | 1003 |
| 60 ms delay | Physics first | -0.1236 | -0.8862 | -0.7136 | +0.6275 | -0.6702 | 1206 | 1139 | 1011 |
| 60 ms delay | Joint with restart | -0.1360 | -0.8965 | -0.7261 | +0.6383 | -0.6602 | 1201 | 1171 | 1005 |
| 60 ms delay | Original training | -0.1244 | -0.9062 | -0.7584 | +0.6491 | -0.6589 | 1189 | 1159 | 1027 |
| 60 ms begins halfway | Balanced | -0.0386 | -0.8008 | -0.7778 | +0.5301 | -0.9290 | 1203 | 990 | 972 |
| 60 ms begins halfway | Physics first | -0.0609 | -0.8014 | -0.7442 | +0.5103 | -0.9117 | 1203 | 979 | 981 |
| 60 ms begins halfway | Joint with restart | -0.0433 | -0.8179 | -0.7429 | +0.5355 | -0.9332 | 1190 | 1016 | 981 |
| 60 ms begins halfway | Original training | -0.0355 | -0.8145 | -0.7499 | +0.5373 | -0.9547 | 1175 | 1020 | 995 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Balanced against physics first

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0659 | +0.0675 | -0.0016 | [-0.0107, +0.0081] | 345/672 | 5/12 |
| Telescoping arm | +0.6332 | +0.6122 | +0.0210 | [-0.0022, +0.0439] | 48/96 | 8/12 |
| Reaching arm | +0.1230 | +0.1084 | +0.0147 | [-0.0204, +0.0486] | 55/96 | 7/12 |
| Planar drone | -0.8576 | -0.8572 | -0.0005 | [-0.0054, +0.0043] | 45/96 | 5/12 |
| Cart and pole | -0.0186 | -0.0166 | -0.0020 | [-0.0469, +0.0430] | 56/96 | 7/12 |
| Tracker | +0.6410 | +0.6346 | +0.0064 | [-0.0060, +0.0210] | 51/96 | 6/12 |
| Quadcopter | -0.5134 | -0.5130 | -0.0004 | [-0.0119, +0.0116] | 49/96 | 5/12 |
| Rover | +0.4538 | +0.5044 | -0.0507 | [-0.1045, -0.0011] | 41/96 | 3/12 |
| Tilting tray | -0.7306 | -0.7254 | -0.0051 | [-0.0206, +0.0100] | 48/96 | 6/12 |
| Overhead crane | -0.8239 | -0.8107 | -0.0132 | [-0.0441, +0.0132] | 41/96 | 6/12 |
| Connected tanks | +0.6703 | +0.6621 | +0.0081 | [-0.0030, +0.0191] | 51/96 | 9/12 |
| Reaction wheel | -0.5656 | -0.5477 | -0.0179 | [-0.0464, +0.0078] | 42/96 | 5/12 |
| Center | +0.8269 | +0.8218 | +0.0052 | [-0.0051, +0.0165] | 186/384 | 8/12 |
| Ring | +0.5073 | +0.5163 | -0.0090 | [-0.0245, +0.0078] | 175/384 | 5/12 |
| After reversal | +0.2889 | +0.2913 | -0.0024 | [-0.0273, +0.0213] | 183/384 | 6/12 |
| Ring feedback benefit | +0.8527 | +0.8557 | -0.0030 | [-0.0190, +0.0122] | 186/384 | 7/12 |
| Moving goal | +0.3653 | +0.3870 | -0.0217 | [-0.0652, +0.0217] | 42/96 | 4/12 |
| Moving feedback benefit | +0.1020 | +0.1167 | -0.0147 | [-0.0576, +0.0289] | 46/96 | 5/12 |
| Motor reversal, first 2 s | +0.2409 | +0.2515 | -0.0107 | [-0.0518, +0.0277] | 141/288 | 6/12 |
| Motor reversal, last 10 s | +0.4570 | +0.4597 | -0.0027 | [-0.0287, +0.0222] | 139/288 | 6/12 |
| Unchanged motors, same 2 s | +0.4412 | +0.4468 | -0.0056 | [-0.0408, +0.0304] | 140/288 | 6/12 |
| Unchanged motors, same 10 s | +0.5078 | +0.5062 | +0.0016 | [-0.0184, +0.0233] | 137/288 | 5/12 |
| Effect of motor reversal, first 2 s | -0.2003 | -0.1953 | -0.0051 | [-0.0419, +0.0302] | 143/288 | 6/12 |
| Effect of motor reversal, last 10 s | -0.0508 | -0.0465 | -0.0043 | [-0.0243, +0.0190] | 136/288 | 4/12 |
| Telescoping arm, 40 ms delay | +0.3858 | +0.3798 | +0.0061 | [-0.0213, +0.0329] | 48/96 | 7/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.0595 | +0.0178 | [-0.0268, +0.0700] | 58/96 | 6/12 |
| Planar drone, 40 ms delay | -0.8547 | -0.8521 | -0.0027 | [-0.0049, -0.0004] | 42/96 | 5/12 |
| Cart and pole, 40 ms delay | -0.2004 | -0.1916 | -0.0088 | [-0.0268, +0.0094] | 48/96 | 4/12 |
| Tracker, 40 ms delay | +0.5650 | +0.5505 | +0.0144 | [+0.0042, +0.0249] | 61/96 | 9/12 |
| Quadcopter, 40 ms delay | -0.5230 | -0.5320 | +0.0090 | [+0.0040, +0.0142] | 52/96 | 11/12 |
| Rover, 40 ms delay | +0.4205 | +0.4251 | -0.0046 | [-0.0629, +0.0534] | 44/96 | 5/12 |
| Tilting tray, 40 ms delay | -0.8322 | -0.8189 | -0.0133 | [-0.0283, +0.0030] | 52/96 | 3/12 |
| Overhead crane, 40 ms delay | -0.8100 | -0.7839 | -0.0262 | [-0.0726, +0.0106] | 39/96 | 4/12 |
| Connected tanks, 40 ms delay | +0.6495 | +0.6462 | +0.0033 | [-0.0088, +0.0152] | 49/96 | 6/12 |
| Reaction wheel, 40 ms delay | -0.5916 | -0.6145 | +0.0229 | [-0.0067, +0.0541] | 54/96 | 7/12 |
| Seven bodies with 40 ms delay | -0.0185 | -0.0230 | +0.0045 | [-0.0057, +0.0148] | 353/672 | 8/12 |
| Telescoping arm, 60 ms delay | -0.2078 | -0.2248 | +0.0170 | [-0.0339, +0.0674] | 52/96 | 8/12 |
| Reaching arm, 60 ms delay | -0.0092 | +0.0144 | -0.0236 | [-0.0550, +0.0073] | 41/96 | 3/12 |
| Planar drone, 60 ms delay | -0.8515 | -0.8573 | +0.0058 | [+0.0016, +0.0104] | 57/96 | 9/12 |
| Cart and pole, 60 ms delay | -0.2131 | -0.2125 | -0.0006 | [-0.0403, +0.0408] | 49/96 | 5/12 |
| Tracker, 60 ms delay | +0.5430 | +0.5453 | -0.0023 | [-0.0165, +0.0105] | 52/96 | 6/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5302 | +0.0055 | [-0.0028, +0.0150] | 49/96 | 8/12 |
| Rover, 60 ms delay | +0.4181 | +0.3997 | +0.0184 | [-0.0306, +0.0690] | 48/96 | 6/12 |
| Tilting tray, 60 ms delay | -0.8970 | -0.8862 | -0.0108 | [-0.0264, +0.0051] | 44/96 | 4/12 |
| Overhead crane, 60 ms delay | -0.7514 | -0.7136 | -0.0378 | [-0.0694, -0.0056] | 45/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6422 | +0.6275 | +0.0147 | [+0.0017, +0.0277] | 60/96 | 7/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6702 | +0.0005 | [-0.0138, +0.0145] | 47/96 | 7/12 |
| Seven bodies with 60 ms delay | -0.1207 | -0.1236 | +0.0029 | [-0.0083, +0.0133] | 348/672 | 7/12 |
| Telescoping arm, 60 ms begins halfway | +0.0778 | -0.0096 | +0.0874 | [+0.0234, +0.1606] | 60/96 | 9/12 |
| Reaching arm, 60 ms begins halfway | +0.0378 | -0.0122 | +0.0500 | [+0.0175, +0.0817] | 56/96 | 9/12 |
| Planar drone, 60 ms begins halfway | -0.8404 | -0.8375 | -0.0029 | [-0.0104, +0.0046] | 55/96 | 6/12 |
| Cart and pole, 60 ms begins halfway | -0.2819 | -0.3008 | +0.0189 | [-0.0113, +0.0472] | 51/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5494 | +0.5338 | +0.0156 | [-0.0031, +0.0315] | 55/96 | 10/12 |
| Quadcopter, 60 ms begins halfway | -0.5620 | -0.5634 | +0.0014 | [-0.0120, +0.0159] | 50/96 | 5/12 |
| Rover, 60 ms begins halfway | +0.7493 | +0.7636 | -0.0143 | [-0.0617, +0.0289] | 49/96 | 7/12 |
| Tilting tray, 60 ms begins halfway | -0.8008 | -0.8014 | +0.0006 | [-0.0202, +0.0222] | 49/96 | 5/12 |
| Overhead crane, 60 ms begins halfway | -0.7778 | -0.7442 | -0.0337 | [-0.0826, +0.0063] | 45/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5301 | +0.5103 | +0.0198 | [+0.0002, +0.0402] | 53/96 | 7/12 |
| Reaction wheel, 60 ms begins halfway | -0.9290 | -0.9117 | -0.0173 | [-0.0265, -0.0078] | 33/96 | 2/12 |
| New 60 ms delay, final 10 s | -0.0386 | -0.0609 | +0.0223 | [+0.0078, +0.0365] | 376/672 | 9/12 |
| Equal average, ordinary and 40 ms | +0.0237 | +0.0223 | +0.0014 | [-0.0056, +0.0088] | 349/672 | 7/12 |
| Effect of new delay, final 10 s | -0.1357 | -0.1530 | +0.0172 | [-0.0028, +0.0389] | 371/672 | 9/12 |
| Tanks after target swap | +0.5587 | +0.5442 | +0.0145 | [-0.0070, +0.0367] | 52/96 | 9/12 |

## Balanced against joint with restart

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0659 | +0.0721 | -0.0062 | [-0.0160, +0.0030] | 285/672 | 5/12 |
| Telescoping arm | +0.6332 | +0.6364 | -0.0031 | [-0.0205, +0.0160] | 39/96 | 4/12 |
| Reaching arm | +0.1230 | +0.1473 | -0.0242 | [-0.0509, +0.0047] | 31/96 | 4/12 |
| Planar drone | -0.8576 | -0.8561 | -0.0015 | [-0.0049, +0.0024] | 45/96 | 4/12 |
| Cart and pole | -0.0186 | -0.0824 | +0.0637 | [+0.0132, +0.1127] | 53/96 | 11/12 |
| Tracker | +0.6410 | +0.6657 | -0.0247 | [-0.0352, -0.0130] | 29/96 | 1/12 |
| Quadcopter | -0.5134 | -0.5210 | +0.0076 | [-0.0043, +0.0186] | 53/96 | 8/12 |
| Rover | +0.4538 | +0.5146 | -0.0609 | [-0.1223, -0.0082] | 35/96 | 2/12 |
| Tilting tray | -0.7306 | -0.7442 | +0.0136 | [-0.0100, +0.0398] | 53/96 | 6/12 |
| Overhead crane | -0.8239 | -0.8333 | +0.0095 | [-0.0132, +0.0324] | 51/96 | 6/12 |
| Connected tanks | +0.6703 | +0.6772 | -0.0070 | [-0.0201, +0.0066] | 42/96 | 4/12 |
| Reaction wheel | -0.5656 | -0.6008 | +0.0352 | [-0.0065, +0.0762] | 59/96 | 9/12 |
| Center | +0.8269 | +0.8412 | -0.0143 | [-0.0243, -0.0043] | 150/384 | 4/12 |
| Ring | +0.5073 | +0.5731 | -0.0658 | [-0.0884, -0.0437] | 121/384 | 0/12 |
| After reversal | +0.2889 | +0.3292 | -0.0403 | [-0.0714, -0.0092] | 163/384 | 4/12 |
| Ring feedback benefit | +0.8527 | +0.9311 | -0.0784 | [-0.0977, -0.0582] | 124/384 | 0/12 |
| Moving goal | +0.3653 | +0.3971 | -0.0318 | [-0.0670, +0.0051] | 37/96 | 4/12 |
| Moving feedback benefit | +0.1020 | +0.1253 | -0.0233 | [-0.0599, +0.0158] | 38/96 | 4/12 |
| Motor reversal, first 2 s | +0.2409 | +0.2818 | -0.0410 | [-0.0737, -0.0082] | 135/288 | 4/12 |
| Motor reversal, last 10 s | +0.4570 | +0.4846 | -0.0276 | [-0.0443, -0.0081] | 122/288 | 3/12 |
| Unchanged motors, same 2 s | +0.4412 | +0.4782 | -0.0370 | [-0.0614, -0.0125] | 115/288 | 3/12 |
| Unchanged motors, same 10 s | +0.5078 | +0.5377 | -0.0298 | [-0.0454, -0.0148] | 117/288 | 2/12 |
| Effect of motor reversal, first 2 s | -0.2003 | -0.1963 | -0.0040 | [-0.0447, +0.0394] | 143/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0508 | -0.0530 | +0.0022 | [-0.0155, +0.0183] | 145/288 | 5/12 |
| Telescoping arm, 40 ms delay | +0.3858 | +0.3933 | -0.0075 | [-0.0309, +0.0180] | 48/96 | 5/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.1017 | -0.0244 | [-0.0499, +0.0010] | 39/96 | 5/12 |
| Planar drone, 40 ms delay | -0.8547 | -0.8538 | -0.0010 | [-0.0054, +0.0033] | 45/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.2004 | -0.1864 | -0.0141 | [-0.0351, +0.0081] | 44/96 | 5/12 |
| Tracker, 40 ms delay | +0.5650 | +0.5820 | -0.0170 | [-0.0276, -0.0058] | 33/96 | 2/12 |
| Quadcopter, 40 ms delay | -0.5230 | -0.5184 | -0.0046 | [-0.0157, +0.0072] | 43/96 | 5/12 |
| Rover, 40 ms delay | +0.4205 | +0.3982 | +0.0223 | [-0.0405, +0.0861] | 49/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8322 | -0.8428 | +0.0106 | [-0.0061, +0.0270] | 61/96 | 8/12 |
| Overhead crane, 40 ms delay | -0.8100 | -0.8299 | +0.0199 | [-0.0247, +0.0634] | 53/96 | 8/12 |
| Connected tanks, 40 ms delay | +0.6495 | +0.6557 | -0.0062 | [-0.0199, +0.0067] | 41/96 | 5/12 |
| Reaction wheel, 40 ms delay | -0.5916 | -0.5947 | +0.0031 | [-0.0251, +0.0325] | 56/96 | 6/12 |
| Seven bodies with 40 ms delay | -0.0185 | -0.0119 | -0.0066 | [-0.0190, +0.0049] | 301/672 | 6/12 |
| Telescoping arm, 60 ms delay | -0.2078 | -0.2600 | +0.0522 | [-0.0111, +0.1196] | 56/96 | 7/12 |
| Reaching arm, 60 ms delay | -0.0092 | -0.0217 | +0.0125 | [-0.0212, +0.0472] | 37/96 | 6/12 |
| Planar drone, 60 ms delay | -0.8515 | -0.8551 | +0.0036 | [-0.0013, +0.0079] | 54/96 | 8/12 |
| Cart and pole, 60 ms delay | -0.2131 | -0.2494 | +0.0363 | [+0.0075, +0.0718] | 57/96 | 10/12 |
| Tracker, 60 ms delay | +0.5430 | +0.5497 | -0.0067 | [-0.0154, +0.0033] | 48/96 | 2/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5233 | -0.0014 | [-0.0088, +0.0050] | 48/96 | 6/12 |
| Rover, 60 ms delay | +0.4181 | +0.4078 | +0.0103 | [-0.0479, +0.0670] | 51/96 | 8/12 |
| Tilting tray, 60 ms delay | -0.8970 | -0.8965 | -0.0005 | [-0.0147, +0.0152] | 49/96 | 5/12 |
| Overhead crane, 60 ms delay | -0.7514 | -0.7261 | -0.0253 | [-0.0485, -0.0035] | 42/96 | 3/12 |
| Connected tanks, 60 ms delay | +0.6422 | +0.6383 | +0.0039 | [-0.0127, +0.0216] | 50/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6602 | -0.0095 | [-0.0305, +0.0117] | 44/96 | 6/12 |
| Seven bodies with 60 ms delay | -0.1207 | -0.1360 | +0.0153 | [-0.0033, +0.0331] | 351/672 | 8/12 |
| Telescoping arm, 60 ms begins halfway | +0.0778 | +0.0232 | +0.0546 | [-0.0075, +0.1172] | 56/96 | 7/12 |
| Reaching arm, 60 ms begins halfway | +0.0378 | +0.0408 | -0.0031 | [-0.0505, +0.0423] | 45/96 | 7/12 |
| Planar drone, 60 ms begins halfway | -0.8404 | -0.8361 | -0.0043 | [-0.0136, +0.0059] | 38/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.2819 | -0.2983 | +0.0164 | [-0.0114, +0.0439] | 52/96 | 7/12 |
| Tracker, 60 ms begins halfway | +0.5494 | +0.5572 | -0.0078 | [-0.0245, +0.0075] | 40/96 | 4/12 |
| Quadcopter, 60 ms begins halfway | -0.5620 | -0.5705 | +0.0085 | [-0.0040, +0.0217] | 49/96 | 8/12 |
| Rover, 60 ms begins halfway | +0.7493 | +0.7804 | -0.0311 | [-0.0702, +0.0057] | 46/96 | 4/12 |
| Tilting tray, 60 ms begins halfway | -0.8008 | -0.8179 | +0.0171 | [-0.0113, +0.0465] | 57/96 | 8/12 |
| Overhead crane, 60 ms begins halfway | -0.7778 | -0.7429 | -0.0349 | [-0.0908, +0.0155] | 41/96 | 5/12 |
| Connected tanks, 60 ms begins halfway | +0.5301 | +0.5355 | -0.0054 | [-0.0288, +0.0192] | 43/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.9290 | -0.9332 | +0.0042 | [-0.0257, +0.0310] | 52/96 | 7/12 |
| New 60 ms delay, final 10 s | -0.0386 | -0.0433 | +0.0048 | [-0.0100, +0.0205] | 326/672 | 6/12 |
| Equal average, ordinary and 40 ms | +0.0237 | +0.0301 | -0.0064 | [-0.0141, +0.0006] | 313/672 | 5/12 |
| Effect of new delay, final 10 s | -0.1357 | -0.1422 | +0.0064 | [-0.0166, +0.0302] | 355/672 | 5/12 |
| Tanks after target swap | +0.5587 | +0.5693 | -0.0106 | [-0.0331, +0.0140] | 42/96 | 5/12 |

## Balanced against original training

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0659 | +0.0762 | -0.0103 | [-0.0245, +0.0038] | 277/672 | 5/12 |
| Telescoping arm | +0.6332 | +0.6502 | -0.0170 | [-0.0429, +0.0104] | 33/96 | 3/12 |
| Reaching arm | +0.1230 | +0.1412 | -0.0182 | [-0.0472, +0.0147] | 33/96 | 4/12 |
| Planar drone | -0.8576 | -0.8538 | -0.0038 | [-0.0105, +0.0033] | 42/96 | 4/12 |
| Cart and pole | -0.0186 | -0.0640 | +0.0454 | [+0.0033, +0.0850] | 57/96 | 9/12 |
| Tracker | +0.6410 | +0.6682 | -0.0272 | [-0.0397, -0.0121] | 22/96 | 1/12 |
| Quadcopter | -0.5134 | -0.5201 | +0.0067 | [-0.0052, +0.0180] | 55/96 | 8/12 |
| Rover | +0.4538 | +0.5115 | -0.0578 | [-0.1295, +0.0171] | 35/96 | 4/12 |
| Tilting tray | -0.7306 | -0.7243 | -0.0063 | [-0.0286, +0.0162] | 47/96 | 5/12 |
| Overhead crane | -0.8239 | -0.8323 | +0.0085 | [-0.0192, +0.0395] | 45/96 | 6/12 |
| Connected tanks | +0.6703 | +0.6777 | -0.0074 | [-0.0192, +0.0044] | 39/96 | 4/12 |
| Reaction wheel | -0.5656 | -0.6190 | +0.0534 | [+0.0274, +0.0784] | 60/96 | 11/12 |
| Center | +0.8269 | +0.8495 | -0.0226 | [-0.0369, -0.0108] | 133/384 | 1/12 |
| Ring | +0.5073 | +0.6006 | -0.0933 | [-0.1125, -0.0732] | 99/384 | 0/12 |
| After reversal | +0.2889 | +0.3746 | -0.0857 | [-0.1185, -0.0517] | 138/384 | 1/12 |
| Ring feedback benefit | +0.8527 | +0.9749 | -0.1222 | [-0.1505, -0.0960] | 105/384 | 0/12 |
| Moving goal | +0.3653 | +0.4229 | -0.0576 | [-0.0852, -0.0316] | 36/96 | 1/12 |
| Moving feedback benefit | +0.1020 | +0.1502 | -0.0482 | [-0.0762, -0.0238] | 40/96 | 2/12 |
| Motor reversal, first 2 s | +0.2409 | +0.2864 | -0.0455 | [-0.0792, -0.0120] | 131/288 | 3/12 |
| Motor reversal, last 10 s | +0.4570 | +0.4881 | -0.0311 | [-0.0505, -0.0093] | 118/288 | 2/12 |
| Unchanged motors, same 2 s | +0.4412 | +0.4805 | -0.0393 | [-0.0749, +0.0018] | 112/288 | 3/12 |
| Unchanged motors, same 10 s | +0.5078 | +0.5423 | -0.0345 | [-0.0496, -0.0192] | 95/288 | 2/12 |
| Effect of motor reversal, first 2 s | -0.2003 | -0.1941 | -0.0062 | [-0.0463, +0.0337] | 153/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0508 | -0.0542 | +0.0034 | [-0.0176, +0.0251] | 154/288 | 7/12 |
| Telescoping arm, 40 ms delay | +0.3858 | +0.4289 | -0.0431 | [-0.0748, -0.0047] | 32/96 | 2/12 |
| Reaching arm, 40 ms delay | +0.0773 | +0.1258 | -0.0485 | [-0.0873, -0.0115] | 33/96 | 5/12 |
| Planar drone, 40 ms delay | -0.8547 | -0.8559 | +0.0012 | [-0.0025, +0.0046] | 49/96 | 8/12 |
| Cart and pole, 40 ms delay | -0.2004 | -0.1995 | -0.0009 | [-0.0289, +0.0272] | 45/96 | 6/12 |
| Tracker, 40 ms delay | +0.5650 | +0.6088 | -0.0439 | [-0.0573, -0.0302] | 22/96 | 1/12 |
| Quadcopter, 40 ms delay | -0.5230 | -0.5348 | +0.0118 | [-0.0018, +0.0238] | 57/96 | 9/12 |
| Rover, 40 ms delay | +0.4205 | +0.4087 | +0.0118 | [-0.0419, +0.0651] | 48/96 | 6/12 |
| Tilting tray, 40 ms delay | -0.8322 | -0.8369 | +0.0047 | [-0.0128, +0.0214] | 52/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.8100 | -0.8308 | +0.0208 | [-0.0196, +0.0599] | 45/96 | 8/12 |
| Connected tanks, 40 ms delay | +0.6495 | +0.6722 | -0.0227 | [-0.0385, -0.0070] | 28/96 | 3/12 |
| Reaction wheel, 40 ms delay | -0.5916 | -0.5962 | +0.0046 | [-0.0288, +0.0396] | 49/96 | 5/12 |
| Seven bodies with 40 ms delay | -0.0185 | -0.0026 | -0.0159 | [-0.0274, -0.0053] | 286/672 | 3/12 |
| Telescoping arm, 60 ms delay | -0.2078 | -0.2326 | +0.0248 | [-0.0773, +0.1372] | 48/96 | 5/12 |
| Reaching arm, 60 ms delay | -0.0092 | +0.0164 | -0.0256 | [-0.0668, +0.0134] | 33/96 | 4/12 |
| Planar drone, 60 ms delay | -0.8515 | -0.8533 | +0.0018 | [-0.0022, +0.0058] | 55/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2131 | -0.2373 | +0.0242 | [-0.0050, +0.0575] | 53/96 | 9/12 |
| Tracker, 60 ms delay | +0.5430 | +0.5698 | -0.0268 | [-0.0482, -0.0070] | 32/96 | 3/12 |
| Quadcopter, 60 ms delay | -0.5247 | -0.5350 | +0.0103 | [+0.0007, +0.0188] | 56/96 | 9/12 |
| Rover, 60 ms delay | +0.4181 | +0.4012 | +0.0170 | [-0.0328, +0.0683] | 53/96 | 6/12 |
| Tilting tray, 60 ms delay | -0.8970 | -0.9062 | +0.0092 | [-0.0086, +0.0262] | 57/96 | 7/12 |
| Overhead crane, 60 ms delay | -0.7514 | -0.7584 | +0.0070 | [-0.0392, +0.0543] | 44/96 | 5/12 |
| Connected tanks, 60 ms delay | +0.6422 | +0.6491 | -0.0069 | [-0.0256, +0.0127] | 44/96 | 6/12 |
| Reaction wheel, 60 ms delay | -0.6697 | -0.6589 | -0.0108 | [-0.0396, +0.0157] | 50/96 | 5/12 |
| Seven bodies with 60 ms delay | -0.1207 | -0.1244 | +0.0037 | [-0.0209, +0.0307] | 330/672 | 5/12 |
| Telescoping arm, 60 ms begins halfway | +0.0778 | +0.0913 | -0.0135 | [-0.1041, +0.0776] | 43/96 | 5/12 |
| Reaching arm, 60 ms begins halfway | +0.0378 | +0.0342 | +0.0035 | [-0.0286, +0.0409] | 41/96 | 5/12 |
| Planar drone, 60 ms begins halfway | -0.8404 | -0.8348 | -0.0056 | [-0.0104, -0.0012] | 43/96 | 4/12 |
| Cart and pole, 60 ms begins halfway | -0.2819 | -0.3229 | +0.0410 | [+0.0059, +0.0749] | 58/96 | 8/12 |
| Tracker, 60 ms begins halfway | +0.5494 | +0.5769 | -0.0276 | [-0.0537, -0.0020] | 33/96 | 2/12 |
| Quadcopter, 60 ms begins halfway | -0.5620 | -0.5658 | +0.0038 | [-0.0150, +0.0222] | 51/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7493 | +0.7723 | -0.0230 | [-0.0736, +0.0290] | 40/96 | 5/12 |
| Tilting tray, 60 ms begins halfway | -0.8008 | -0.8145 | +0.0137 | [-0.0178, +0.0462] | 50/96 | 6/12 |
| Overhead crane, 60 ms begins halfway | -0.7778 | -0.7499 | -0.0279 | [-0.0711, +0.0196] | 43/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5301 | +0.5373 | -0.0072 | [-0.0236, +0.0098] | 44/96 | 3/12 |
| Reaction wheel, 60 ms begins halfway | -0.9290 | -0.9547 | +0.0257 | [+0.0112, +0.0418] | 60/96 | 11/12 |
| New 60 ms delay, final 10 s | -0.0386 | -0.0355 | -0.0030 | [-0.0217, +0.0136] | 309/672 | 7/12 |
| Equal average, ordinary and 40 ms | +0.0237 | +0.0368 | -0.0131 | [-0.0246, -0.0022] | 271/672 | 3/12 |
| Effect of new delay, final 10 s | -0.1357 | -0.1438 | +0.0081 | [-0.0121, +0.0288] | 344/672 | 6/12 |
| Tanks after target swap | +0.5587 | +0.5657 | -0.0070 | [-0.0279, +0.0138] | 45/96 | 5/12 |

[Visits and training scales](data/balance.json) · [Decision measurements](data/balance-decisions.json) · [Reproduction](reproduce.md)
