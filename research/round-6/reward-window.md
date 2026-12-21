# How much reward history should we use?

**Keep eight outcomes. No alternative met all selection checks.**
This study reuses the same six development files and changes only
how many recent measured outcomes enter the temporary reward fit
and its calibration. The motion forecast and sensor weighting always
use eight transitions. No stored model weights change.

An [earlier comparison](file-results.md) found better average control
on fit 341 but weaker use of feedback for a ring goal. The
[capacity study](capacity.md) found that training with more history
helped this objective at the cost of other abilities. Here, we
separate how long the model remembers rewards from how long it
remembers movements. This follow-up was planned at `90cc3ea`.

All numbers are changes relative to eight outcomes. The first two
columns average seven bodies. The goal measures use the final ten
seconds. Benefit compares matching goal feedback with center
feedback. Fits count positive changes in ring feedback benefit.

| Rows | Ordinary | 40 ms | Ring | Benefit | Fits | Reversal | Moving | Moving benefit |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | -0.0441 | -0.0452 | -0.0574 | -0.0596 | 1/6 | -0.0295 | +0.0011 | -0.0006 |
| 6 | -0.0238 | -0.0227 | -0.0395 | -0.0541 | 1/6 | -0.0323 | -0.0277 | -0.0095 |
| 8 | +0.0000 | +0.0000 | +0.0000 | +0.0000 | 0/6 | +0.0000 | +0.0000 | +0.0000 |
| 10 | +0.0097 | +0.0084 | +0.0517 | +0.0836 | 6/6 | +0.0320 | -0.0531 | -0.0658 |
| 12 | +0.0082 | +0.0109 | +0.1097 | +0.1219 | 6/6 | +0.0412 | -0.0720 | -0.0696 |
| 16 | +0.0106 | +0.0091 | +0.1812 | +0.1990 | 6/6 | +0.0568 | -0.1122 | -0.1207 |
| 24 | +0.0077 | +0.0097 | +0.3006 | +0.3454 | 6/6 | +0.0193 | -0.2157 | -0.2270 |
| 32 | +0.0090 | +0.0041 | +0.3383 | +0.3730 | 6/6 | -0.0773 | -0.2451 | -0.2461 |

Counts give the change in planar drone crashes, cart falls and
quadcopter crashes, in that order. Negative counts are better.

| Rows | Memory time | Ordinary | 40 ms delay |
| ---: | ---: | --- | --- |
| 4 | 320 ms | +3 / -2 / +2 | +2 / -12 / +1 |
| 6 | 480 ms | -1 / -2 / +0 | +3 / +0 / -5 |
| 8 | 640 ms | +0 / +0 / +0 | +0 / +0 / +0 |
| 10 | 800 ms | -3 / +5 / +2 | +5 / +9 / -2 |
| 12 | 960 ms | -5 / +14 / +4 | -2 / +3 / -7 |
| 16 | 1280 ms | -1 / +17 / +8 | +0 / +16 / -2 |
| 24 | 1920 ms | -3 / +13 / +8 | +3 / +13 / -3 |
| 32 | 2560 ms | +1 / +19 / +2 | +1 / +10 / -7 |

Longer fits take more memory and require solving a larger system.
With penalty 0.001 unchanged, more recent examples can also reduce
the effective strength of regularization. Eight stays the length
of the pretraining labels. Changing this setting can be done without
retraining, but the cost and reward response may depend on the file.

[Protocol](reward-window-protocol.md) · [Raw trials](./data/reward-window.json) ·
[Runner](../../lab/continual/reward_window.py) · [Decision](../../lab/continual/window_choice.py)
