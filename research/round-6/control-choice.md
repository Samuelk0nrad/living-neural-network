# Choosing command sizes and reward correction

Selected **p0.001/radius-square** using the [locked rule](control-protocol.md) at `e784d76`.
The [selection record](./data/control-selection.json) covers six existing development fits
and four visits per fit and body. Both main scores use seven bodies. The
new water tanks, crane and tray are absent. All candidates use the same
80 ms mixed-delay weights apart from the 100 ms original. The original
and the unchanged 80 ms parent are comparisons only.

## Primary scores and failures

Full slope denotes the training ridge of 0.01. The other prefixes give
the penalty used when fitting the last eight rewards. Radius square
multiplies each vector by its largest absolute value. Three quarters
and half multiply every component by 0.75 or 0.5. Every comparison uses
5,000 proposals over 20 seconds.

Fits count positive changes versus the 100 ms original. Floor is the
smaller of the ordinary and delayed gains. Failure changes give the
difference in planar crashes, cart falls and quad crashes in that order.

| Setting | Ordinary | Fits | 40 ms | Fits | Floor | Failures | Delayed failures | Consistent losses |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| original | -0.0013 | 0/6 | -0.1829 | 0/6 | +0.0000 | +0 / +0 / +0 | +0 / +0 / +0 | none |
| p0.001/uniform | +0.0537 | 6/6 | -0.1295 | 6/6 | +0.0535 | +4 / -41 / -7 | -3 / -15 / +2 | none |
| p0.001/radius-square | +0.0514 | 6/6 | -0.0911 | 6/6 | +0.0527 | -4 / -48 / -10 | -6 / -31 / +4 | Rover |
| p0.001/three-quarters | +0.0176 | 6/6 | -0.1211 | 6/6 | +0.0189 | -15 / -39 / -16 | -11 / -26 / -8 | Rover |
| p0.001/half | -0.0789 | 0/6 | -0.2469 | 0/6 | -0.0776 | -33 / -44 / -32 | -40 / -24 / -19 | Telescoping arm, Tracker, Rover, moving, moving benefit |
| p0.003/uniform | +0.0530 | 5/6 | -0.1152 | 6/6 | +0.0543 | +0 / -29 / -4 | +2 / -17 / +3 | Ring, After reversal |
| p0.003/radius-square | +0.0454 | 6/6 | -0.0923 | 6/6 | +0.0467 | -8 / -48 / -9 | -5 / -37 / +1 | Ring, moving benefit |
| p0.003/three-quarters | +0.0315 | 5/6 | -0.1076 | 6/6 | +0.0328 | -11 / -47 / -20 | -21 / -33 / -6 | Rover |
| p0.003/half | -0.1028 | 0/6 | -0.2318 | 1/6 | -0.1015 | -35 / -29 / -25 | -43 / -20 / -15 | Telescoping arm, Tracker, Rover, After reversal, moving, moving benefit |
| full-slope/uniform | +0.0815 | 6/6 | -0.0966 | 6/6 | +0.0828 | +0 / -42 / -2 | -2 / -23 / +6 | Ring, After reversal, moving |
| full-slope/radius-square | +0.0636 | 6/6 | -0.0997 | 6/6 | +0.0649 | -1 / -38 / -10 | -2 / -17 / +5 | Ring, After reversal, moving |
| full-slope/three-quarters | +0.0433 | 6/6 | -0.1240 | 6/6 | +0.0446 | -11 / -42 / -17 | -14 / -16 / -4 | moving, moving benefit |
| full-slope/half | -0.0880 | 0/6 | -0.2325 | 1/6 | -0.0867 | -36 / -42 / -26 | -39 / -20 / -15 | Telescoping arm, Reaching arm, Rover, After reversal, moving, moving benefit |

## Goal changes on development visits

Feedback benefit subtracts the same task under center feedback. The
reversal and moving goal scores use the last ten seconds.

| Setting | Center | Ring | Ring benefit | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| original | +0.7942 | +0.3512 | +0.6470 | +0.2568 | +0.3685 | +0.1321 |
| p0.001/uniform | +0.8170 | +0.3504 | +0.6948 | +0.2735 | +0.3862 | +0.1283 |
| p0.001/radius-square | +0.8168 | +0.3700 | +0.6926 | +0.2629 | +0.4146 | +0.1633 |
| p0.001/three-quarters | +0.8292 | +0.4185 | +0.7810 | +0.2817 | +0.3453 | +0.0908 |
| p0.001/half | +0.7518 | +0.4423 | +0.7274 | +0.2386 | +0.2272 | +0.0228 |
| p0.003/uniform | +0.8255 | +0.3083 | +0.6365 | +0.2266 | +0.3920 | +0.1234 |
| p0.003/radius-square | +0.8154 | +0.3344 | +0.6668 | +0.2521 | +0.3746 | +0.1166 |
| p0.003/three-quarters | +0.8212 | +0.3749 | +0.7280 | +0.2342 | +0.3551 | +0.0855 |
| p0.003/half | +0.7463 | +0.3985 | +0.7158 | +0.1744 | +0.2453 | +0.0419 |
| full-slope/uniform | +0.8314 | +0.3076 | +0.6466 | +0.2099 | +0.3544 | +0.1098 |
| full-slope/radius-square | +0.8174 | +0.2905 | +0.6283 | +0.2040 | +0.3335 | +0.0884 |
| full-slope/three-quarters | +0.8284 | +0.3275 | +0.6662 | +0.2219 | +0.3371 | +0.0928 |
| full-slope/half | +0.7472 | +0.3739 | +0.6682 | +0.1581 | +0.1702 | -0.0485 |
