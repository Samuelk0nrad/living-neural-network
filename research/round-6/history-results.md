# Does the same feedback rule work after retraining?

**Keep the eight-outcome reference for general use.**
Twelve new networks each ran twice with identical weights. The
reference always uses up to eight rewards. The alternative uses
the [same rule as adaptive 341](adaptive-choice.md) to estimate
how much older feedback to include. The model still learns about
motion from eight movements. We did not select a new checkpoint.

The [protocol](history-protocol.md) was fixed at `ce3574d` before
training. Each pair had eight new starting conditions per body.
The [individual file comparison](adaptive-results.md) used
different starts and is excluded from all these numbers.

## How well did it transfer?

| Measure | Mean change | 95% interval | Fits ahead | Consistent improvement |
| --- | ---: | ---: | ---: | --- |
| Seven-body mean | +0.0146 | [+0.0059, +0.0239] | 11/12 | Yes |
| Seven bodies with 40 ms delay | +0.0055 | [-0.0061, +0.0166] | 8/12 | No |
| Ring feedback benefit | +0.1582 | [+0.1340, +0.1821] | 12/12 | Yes |
| After reversal | +0.1008 | [+0.0772, +0.1254] | 12/12 | Yes |
| Moving goal | -0.0163 | [-0.0448, +0.0134] | 6/12 | No |
| Moving feedback benefit | -0.0236 | [-0.0583, +0.0135] | 5/12 | No |

A gain must be positive on average and in at least ten training
pairs to count as consistent. The two primary scores and the
failure checks below determine the recommendation. Consistent
gains on a goal task alone cannot qualify the method.

## What happened when the motor delay changed?

The second-half scores themselves were close. The adaptive
controller started from a stronger result without the surprise.
Compared with its own undisturbed second half, it lost more
reward when the delay appeared in 11 of the 12 pairs. The
additional loss was 0.0220, with a 95% resampling interval from
0.0119 to 0.0316. This diagnostic is outside the decision checks,
which use the actual reward during the delay.

## Decision

- Ordinary improvement in at least ten training pairs — true
- Delayed improvement in at least ten training pairs — false
- Consistent losses among decision checks — none
- Increased ordinary failures — Quadcopter
- Recommend adaptive history across fits — false

## Reward and failures

The seven-body mean excludes the tray, crane, tanks and wheel.
The surprise delay begins at 10 seconds. That condition uses the
last ten seconds of reward. Failure counts cover all 20 seconds.
Zero commands have the same effect with or without added delay.

| Timing | Model | Seven | Tray | Crane | Tanks | Wheel | Planar crashes | Cart falls | Quad crashes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | Adaptive history | +0.0457 | -0.8357 | -0.7657 | +0.6719 | -0.5207 | 1190 | 972 | 992 |
| Ordinary | Fixed history | +0.0311 | -0.8297 | -0.7658 | +0.6621 | -0.5168 | 1193 | 983 | 971 |
| Ordinary | Zero commands | -0.5833 | -0.7969 | -0.7964 | -0.1651 | -0.5946 | 864 | 1024 | 672 |
| 40 ms delay | Adaptive history | -0.1077 | -0.8966 | -0.6882 | +0.6400 | -0.5676 | 1179 | 1110 | 1008 |
| 40 ms delay | Fixed history | -0.1132 | -0.9040 | -0.6956 | +0.6304 | -0.5354 | 1196 | 1075 | 994 |
| 60 ms delay | Adaptive history | -0.2172 | -0.9353 | -0.5501 | +0.6086 | -0.6096 | 1192 | 1172 | 1022 |
| 60 ms delay | Fixed history | -0.2294 | -0.9394 | -0.5474 | +0.5875 | -0.5810 | 1184 | 1168 | 1009 |
| 60 ms begins halfway | Adaptive history | -0.1427 | -0.9107 | -0.5935 | +0.5042 | -0.8712 | 1188 | 1035 | 991 |
| 60 ms begins halfway | Fixed history | -0.1462 | -0.9058 | -0.5994 | +0.5015 | -0.8711 | 1194 | 1005 | 981 |

Fits count positive changes per training run. Wins count paired visits.
The intervals resample complete fits 20,000 times and are descriptive.
The effect of a surprise subtracts the matching unchanged second half.
Tank targets swap halfway through all trials. The separate score after
the swap and the other goal and motor tests use ordinary timing.

## Adaptive history against fixed history

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0457 | +0.0311 | +0.0146 | [+0.0059, +0.0239] | 373/672 | 11/12 |
| Telescoping arm | +0.5142 | +0.4826 | +0.0316 | [+0.0092, +0.0568] | 68/96 | 8/12 |
| Reaching arm | +0.1303 | +0.1010 | +0.0293 | [+0.0191, +0.0419] | 64/96 | 12/12 |
| Planar drone | -0.8759 | -0.8763 | +0.0004 | [-0.0038, +0.0045] | 48/96 | 7/12 |
| Cart and pole | -0.0442 | -0.0616 | +0.0174 | [-0.0300, +0.0670] | 48/96 | 7/12 |
| Tracker | +0.6432 | +0.6325 | +0.0107 | [-0.0013, +0.0214] | 47/96 | 9/12 |
| Quadcopter | -0.5242 | -0.5197 | -0.0045 | [-0.0135, +0.0056] | 42/96 | 4/12 |
| Rover | +0.4764 | +0.4592 | +0.0172 | [-0.0050, +0.0392] | 56/96 | 9/12 |
| Tilting tray | -0.8357 | -0.8297 | -0.0059 | [-0.0179, +0.0045] | 50/96 | 6/12 |
| Overhead crane | -0.7657 | -0.7658 | +0.0001 | [-0.0110, +0.0120] | 57/96 | 5/12 |
| Connected tanks | +0.6719 | +0.6621 | +0.0098 | [+0.0011, +0.0191] | 58/96 | 8/12 |
| Reaction wheel | -0.5207 | -0.5168 | -0.0039 | [-0.0323, +0.0256] | 42/96 | 5/12 |
| Center | +0.8294 | +0.8012 | +0.0282 | [+0.0157, +0.0426] | 258/384 | 11/12 |
| Ring | +0.5302 | +0.4142 | +0.1160 | [+0.0944, +0.1396] | 295/384 | 12/12 |
| After reversal | +0.3208 | +0.2200 | +0.1008 | [+0.0772, +0.1254] | 274/384 | 12/12 |
| Ring feedback benefit | +0.8803 | +0.7221 | +0.1582 | [+0.1340, +0.1821] | 312/384 | 12/12 |
| Moving goal | +0.3669 | +0.3832 | -0.0163 | [-0.0448, +0.0134] | 47/96 | 6/12 |
| Moving feedback benefit | +0.1010 | +0.1246 | -0.0236 | [-0.0583, +0.0135] | 45/96 | 5/12 |
| Motor reversal, first 2 s | +0.2686 | +0.2483 | +0.0203 | [-0.0197, +0.0584] | 150/288 | 7/12 |
| Motor reversal, last 10 s | +0.4567 | +0.4477 | +0.0090 | [-0.0009, +0.0203] | 165/288 | 8/12 |
| Unchanged motors, same 2 s | +0.4722 | +0.4502 | +0.0219 | [-0.0049, +0.0509] | 163/288 | 8/12 |
| Unchanged motors, same 10 s | +0.5070 | +0.4877 | +0.0194 | [+0.0084, +0.0319] | 159/288 | 10/12 |
| Effect of motor reversal, first 2 s | -0.2036 | -0.2019 | -0.0017 | [-0.0404, +0.0393] | 144/288 | 5/12 |
| Effect of motor reversal, last 10 s | -0.0504 | -0.0400 | -0.0104 | [-0.0249, +0.0060] | 144/288 | 2/12 |
| Telescoping arm, 40 ms delay | -0.1876 | -0.1906 | +0.0029 | [-0.0390, +0.0442] | 47/96 | 6/12 |
| Reaching arm, 40 ms delay | +0.0691 | +0.0185 | +0.0506 | [+0.0167, +0.0838] | 68/96 | 9/12 |
| Planar drone, 40 ms delay | -0.8757 | -0.8746 | -0.0011 | [-0.0049, +0.0023] | 44/96 | 6/12 |
| Cart and pole, 40 ms delay | -0.1861 | -0.1589 | -0.0272 | [-0.0625, +0.0086] | 41/96 | 4/12 |
| Tracker, 40 ms delay | +0.5117 | +0.5003 | +0.0114 | [-0.0044, +0.0282] | 56/96 | 9/12 |
| Quadcopter, 40 ms delay | -0.5291 | -0.5167 | -0.0124 | [-0.0208, -0.0041] | 41/96 | 2/12 |
| Rover, 40 ms delay | +0.4438 | +0.4293 | +0.0145 | [-0.0218, +0.0602] | 53/96 | 7/12 |
| Tilting tray, 40 ms delay | -0.8966 | -0.9040 | +0.0074 | [-0.0021, +0.0192] | 54/96 | 6/12 |
| Overhead crane, 40 ms delay | -0.6882 | -0.6956 | +0.0074 | [-0.0172, +0.0337] | 52/96 | 6/12 |
| Connected tanks, 40 ms delay | +0.6400 | +0.6304 | +0.0096 | [+0.0006, +0.0188] | 54/96 | 9/12 |
| Reaction wheel, 40 ms delay | -0.5676 | -0.5354 | -0.0322 | [-0.0443, -0.0187] | 19/96 | 1/12 |
| Seven bodies with 40 ms delay | -0.1077 | -0.1132 | +0.0055 | [-0.0061, +0.0166] | 350/672 | 8/12 |
| Telescoping arm, 60 ms delay | -0.6490 | -0.6804 | +0.0314 | [+0.0038, +0.0615] | 53/96 | 7/12 |
| Reaching arm, 60 ms delay | -0.0386 | -0.0436 | +0.0050 | [-0.0317, +0.0395] | 52/96 | 7/12 |
| Planar drone, 60 ms delay | -0.8740 | -0.8736 | -0.0003 | [-0.0051, +0.0042] | 49/96 | 6/12 |
| Cart and pole, 60 ms delay | -0.2495 | -0.2414 | -0.0081 | [-0.0227, +0.0077] | 48/96 | 3/12 |
| Tracker, 60 ms delay | +0.4384 | +0.4263 | +0.0121 | [-0.0004, +0.0244] | 47/96 | 8/12 |
| Quadcopter, 60 ms delay | -0.5369 | -0.5322 | -0.0047 | [-0.0160, +0.0055] | 44/96 | 4/12 |
| Rover, 60 ms delay | +0.3889 | +0.3390 | +0.0499 | [+0.0202, +0.0843] | 59/96 | 10/12 |
| Tilting tray, 60 ms delay | -0.9353 | -0.9394 | +0.0041 | [+0.0005, +0.0075] | 54/96 | 10/12 |
| Overhead crane, 60 ms delay | -0.5501 | -0.5474 | -0.0027 | [-0.0530, +0.0454] | 51/96 | 7/12 |
| Connected tanks, 60 ms delay | +0.6086 | +0.5875 | +0.0211 | [+0.0129, +0.0298] | 63/96 | 12/12 |
| Reaction wheel, 60 ms delay | -0.6096 | -0.5810 | -0.0286 | [-0.0488, -0.0073] | 26/96 | 4/12 |
| Seven bodies with 60 ms delay | -0.2172 | -0.2294 | +0.0122 | [+0.0038, +0.0202] | 352/672 | 10/12 |
| Telescoping arm, 60 ms begins halfway | -0.4193 | -0.4176 | -0.0017 | [-0.0473, +0.0416] | 51/96 | 8/12 |
| Reaching arm, 60 ms begins halfway | -0.0288 | -0.0603 | +0.0315 | [+0.0031, +0.0609] | 53/96 | 9/12 |
| Planar drone, 60 ms begins halfway | -0.8784 | -0.8731 | -0.0054 | [-0.0136, +0.0013] | 46/96 | 5/12 |
| Cart and pole, 60 ms begins halfway | -0.3163 | -0.2769 | -0.0394 | [-0.0609, -0.0202] | 40/96 | 2/12 |
| Tracker, 60 ms begins halfway | +0.4590 | +0.4549 | +0.0042 | [-0.0204, +0.0315] | 48/96 | 5/12 |
| Quadcopter, 60 ms begins halfway | -0.5705 | -0.5717 | +0.0012 | [-0.0160, +0.0179] | 46/96 | 6/12 |
| Rover, 60 ms begins halfway | +0.7556 | +0.7214 | +0.0342 | [+0.0109, +0.0657] | 49/96 | 9/12 |
| Tilting tray, 60 ms begins halfway | -0.9107 | -0.9058 | -0.0049 | [-0.0332, +0.0255] | 49/96 | 4/12 |
| Overhead crane, 60 ms begins halfway | -0.5935 | -0.5994 | +0.0059 | [-0.0659, +0.0854] | 47/96 | 4/12 |
| Connected tanks, 60 ms begins halfway | +0.5042 | +0.5015 | +0.0027 | [-0.0253, +0.0313] | 50/96 | 5/12 |
| Reaction wheel, 60 ms begins halfway | -0.8712 | -0.8711 | -0.0001 | [-0.0286, +0.0273] | 38/96 | 6/12 |
| New 60 ms delay, final 10 s | -0.1427 | -0.1462 | +0.0035 | [-0.0050, +0.0111] | 333/672 | 7/12 |
| Equal average, ordinary and 40 ms | -0.0310 | -0.0411 | +0.0101 | [+0.0034, +0.0156] | 369/672 | 10/12 |
| Effect of new delay, final 10 s | -0.2280 | -0.2060 | -0.0220 | [-0.0316, -0.0119] | 312/672 | 1/12 |
| Tanks after target swap | +0.5739 | +0.5660 | +0.0079 | [-0.0099, +0.0271] | 51/96 | 6/12 |

## Adaptive history against zero commands

| Measure | New | Reference | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seven-body mean | +0.0457 | -0.5833 | +0.6290 | [+0.6164, +0.6413] | 454/672 | 12/12 |
| Telescoping arm | +0.5142 | -0.7587 | +1.2729 | [+1.2092, +1.3285] | 96/96 | 12/12 |
| Reaching arm | +0.1303 | -0.7808 | +0.9111 | [+0.8467, +0.9773] | 96/96 | 12/12 |
| Planar drone | -0.8759 | -0.8300 | -0.0459 | [-0.0586, -0.0325] | 17/96 | 0/12 |
| Cart and pole | -0.0442 | -0.1055 | +0.0614 | [+0.0201, +0.1035] | 53/96 | 10/12 |
| Tracker | +0.6432 | -0.4420 | +1.0852 | [+1.0575, +1.1134] | 96/96 | 12/12 |
| Quadcopter | -0.5242 | -0.2880 | -0.2362 | [-0.2522, -0.2209] | 0/96 | 0/12 |
| Rover | +0.4764 | -0.8781 | +1.3545 | [+1.3189, +1.3853] | 96/96 | 12/12 |
| Tilting tray | -0.8357 | -0.7969 | -0.0388 | [-0.0599, -0.0163] | 33/96 | 1/12 |
| Overhead crane | -0.7657 | -0.7964 | +0.0306 | [-0.0446, +0.1136] | 37/96 | 7/12 |
| Connected tanks | +0.6719 | -0.1651 | +0.8370 | [+0.8092, +0.8587] | 96/96 | 12/12 |
| Reaction wheel | -0.5207 | -0.5946 | +0.0738 | [+0.0323, +0.1130] | 59/96 | 10/12 |
| Tanks after target swap | +0.5739 | -0.1736 | +0.7474 | [+0.7305, +0.7629] | 96/96 | 12/12 |

[All visits](./data/history-check.json) · [Evaluation](../../lab/continual/history_check.py) ·
[Analysis](../../lab/continual/history_results.py) · [Reproduce](reproduce.md)
