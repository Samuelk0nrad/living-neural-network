# How long did the wheel stay upright?

This diagnostic follows the first live comparison. It has no role
in selecting the controller. An arm can score well near the top
of a swing even if the motor never keeps it there. We replayed
the 96 ordinary visits per controller from the [motion test](motion-results.md)
and checked each reward record before measuring the angle.

Each tick counts as 20 ms if it ends in the given range around
upright. The average time includes every re-entry. First counts
only ticks before leaving the range for the first time. Longest
counts the longest uninterrupted stay, including a later recovery.
The last two columns count visits that stayed in range for the
first two seconds or for the entire trial. A visit lasts 20 seconds.

| Range | Controller | Total time | First stay | Longest stay | First 2 s | Full 20 s |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| ±10° | Motion difference | 0.563 s | 0.474 s | 0.484 s | 0/96 | 0/96 |
| ±10° | Previous 80 ms | 0.598 s | 0.449 s | 0.478 s | 0/96 | 0/96 |
| ±10° | Zero commands | 0.367 s | 0.367 s | 0.367 s | 0/96 | 0/96 |
| ±15° | Motion difference | 0.720 s | 0.576 s | 0.589 s | 0/96 | 0/96 |
| ±15° | Previous 80 ms | 0.775 s | 0.553 s | 0.589 s | 0/96 | 0/96 |
| ±15° | Zero commands | 0.454 s | 0.454 s | 0.454 s | 0/96 | 0/96 |
| ±30° | Motion difference | 1.056 s | 0.730 s | 0.752 s | 0/96 | 0/96 |
| ±30° | Previous 80 ms | 1.146 s | 0.714 s | 0.766 s | 0/96 | 0/96 |
| ±30° | Zero commands | 0.598 s | 0.598 s | 0.598 s | 0/96 | 0/96 |

[Saved durations](./data/wheel-balance.json) · [Code](../../lab/continual/wheel_balance.py) · [Physics](wheel.md)
