# What can the controller learn from a fall?

[Physical practice](coverage-design.md) · [Flight measurements](flight-design.md) · [Reproduction](reproduce.md)

We froze three controllers from each of 12 training runs. Within a run all three see the same 80 newly generated rigs. That gives 960 worlds. The three observations of each world are paired. The first look at fit 1240 used separate development seeds 80431227 and 80431228. This follow-up uses seeds 80441000–80441023 and includes that fit.

The original derivative stops at contact even though the fallen body remains visible to the network. Attached keeps the derivative through those readings. Physical relaunch still resets the pose and velocity. Neither computation differentiates the discrete choice of whether to crash. The two versions must produce exactly the same commands, rewards and contact times.

Each trial changes the first command on one motor, alternating wires across rows. The dose multiplies one minus the absolute command so both perturbations fit. The controller responds to its own next measurements for the rest of the 64 intervals of 40 ms. We draw the ordinary Lag worlds in single precision, then run in double precision with every reading available. We isolate the derivative of mean physical reward by omitting clipping, auxiliary losses and fees.

## Does the derivative match a small real change?

The reference is a symmetric difference at ±0.000001 of the available range. We dropped any visit in which either perturbation changed a contact time. The number of exclusions was 1. A hit means strictly matching positive or negative signs. A zero difference or derivative gives no hit. The error columns give root mean square and median absolute errors.

| Controller and visit | Visits | Zero difference | Original hits | Attached hits | Original RMS | Attached RMS | Original median | Attached median |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing · fall | 917 | 0 | 714 | 917 | 1.58828261 | 0.00000482 | 0.00394540 | 0.00000000 |
| Long Changing · no fall | 42 | 0 | 42 | 42 | 0.00000014 | 0.00000014 | 0.00000000 | 0.00000000 |
| Lag · fall | 696 | 0 | 577 | 696 | 1.47528585 | 0.00003115 | 0.00253743 | 0.00000000 |
| Lag · no fall | 264 | 0 | 264 | 264 | 0.00949045 | 0.00949045 | 0.00000001 | 0.00000001 |
| Focus · fall | 474 | 0 | 394 | 474 | 8.76720570 | 0.55517467 | 0.00092265 | 0.00000000 |
| Focus · no fall | 486 | 0 | 486 | 486 | 1322.33039190 | 1322.33039190 | 0.00000001 | 0.00000001 |
| All three · fall | 2087 | 0 | 1685 | 2087 | 4.39222049 | 0.26458035 | 0.00244148 | 0.00000000 |
| All three · no fall | 792 | 0 | 792 | 792 | 1035.84678761 | 1035.84678761 | 0.00000001 | 0.00000001 |

## Does the direction choose the better of two larger changes?

We compare ±5% of the available range. Weighted agreement gives each choice the weight of its absolute reward gap. Gain compares the chosen return with the mean of both branches. A zero derivative assigns equal probability. Available gain uses the better actual branch. The last three rows pool the controllers. Fixed times replays each original contact schedule only on visits where at least one branch changed it. That diagnostic can carry the body beyond a physical boundary.

| Controller or subset | Visits | Original hits | Attached hits | Original weighted | Attached weighted | Original gain | Attached gain | Available gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 960 | 673 | 795 | 0.6256 | 0.6904 | 0.0013442 | 0.0020379 | 0.0053524 |
| Lag | 960 | 736 | 813 | 0.7466 | 0.7770 | 0.0042242 | 0.0047453 | 0.0085664 |
| Focus | 960 | 683 | 725 | 0.6987 | 0.7131 | 0.0044829 | 0.0048080 | 0.0112788 |
| All three | 2880 | 2092 | 2333 | 0.6995 | 0.7300 | 0.0033504 | 0.0038637 | 0.0083992 |
| Unchanged times | 1920 | 1484 | 1695 | 0.7525 | 0.7779 | 0.0033447 | 0.0036808 | 0.0066235 |
| Changed times | 960 | 608 | 638 | 0.6407 | 0.6770 | 0.0033619 | 0.0042296 | 0.0119506 |
| Fixed times | 960 | 718 | 792 | 0.7261 | 0.7557 | 0.0030827 | 0.0034865 | 0.0068177 |

| Controller | Attached minus original gain [95% interval] | Improved runs |
| --- | ---: | ---: |
| Long Changing | 0.0006937 [-0.0002144, 0.0015880] | 9 |
| Lag | 0.0005210 [0.0001031, 0.0010192] | 10 |
| Focus | 0.0003250 [-0.0000851, 0.0010089] | 4 |
| All three | 0.0005133 [0.0003286, 0.0006894] | 11 |

These descriptive intervals use 20,000 paired resamples of the twelve training runs. The pooled difference averages the three controllers within a run before resampling. An accurate local derivative can still choose a worse action at a larger distance. This audit leaves all weights unchanged. Whether a different derivative teaches better control requires a separate training comparison.
