# One network on different bodies

[Selection rules](demo-design.md) · [Independent training runs](frequency.md) · [Two hidden mechanisms](blind.md) · [Reproduction](reproduce.md)

**Research preview · 65,536 updates · 1241.** Missed Bodies and individual motors, Changed goals and slider. This file passed the eligibility checks and had the best worst margin among eligible files on the development starts. One file supplied all commands in the tests below. The simulation includes failures. This decision leaves the live default and the research qualification tests unchanged.

On the slider, the correct feedback helped on 96 of 96 fresh starts. Mean reward improved by 1.2800 over stale feedback. The paired 95% interval was [1.2498, 1.3081]. We resampled starts 20,000 times. This uncertainty applies to the selected file. Repeated training can produce different weights.

## Did the new information affect what the controller did?

Each goal moved after ten seconds. Both copies experienced the same history until then and earned reward against the same new goal afterward. We changed which reward one copy received. No goal coordinates, task label or switch signal entered the controller. The table covers the final ten seconds, with zero motor delay.

| Hidden goal | Current feedback | Stale feedback | Gain | Wins | Ties |
| --- | ---: | ---: | ---: | ---: | ---: |
| Slide | 0.6781 | -0.6019 | 1.2800 | 96 | 0 |
| Lattice | 0.6719 | -0.5930 | 1.2649 | 96 | 0 |
| Rotors | 0.1144 | -0.4474 | 0.5617 | 87 | 0 |
| Contact | 0.6845 | -0.5970 | 1.2815 | 96 | 0 |

Here is when the two slider runs first differed after the goal moved. The times follow the simulation clock. Each visit included an independent restart with truthful feedback for both copies. Only observations after a different motor command could differ. A fast change in a command need not be a good correction.

| First difference after change | Observed | Min ms | Median ms | Max ms |
| --- | ---: | ---: | ---: | ---: |
| Feedback | 96/96 | 40 | 40 | 40 |
| Memory | 96/96 | 40 | 40 | 40 |
| Command | 96/96 | 40 | 40 | 40 |
| Observation | 96/96 | 80 | 80 | 80 |

## Which bodies could it control?

The same 96 new starts per body were used at both motor delays. Each visit ran for 20 seconds. A positive visit has a mean reward above zero. The last column compares the two-delay average to Long Changing 1240. A dash indicates a body without a failure count in this test.

| Body | 0 ms | 40 ms | Positive visits 0 / 40 ms | Failures 0 / 40 ms | Mean vs reference |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.6635 | 0.6577 | 88 / 90 | — | -0.1514 |
| Arm | 0.4673 | 0.4230 | 84 / 83 | — | -0.0989 |
| Raw drone | 0.7330 | 0.6905 | 96 / 96 | 16 / 19 | 1.5317 |
| Cartpole | 0.6256 | 0.4295 | 95 / 96 | 314 / 500 | -0.0436 |
| Tracker | 0.8676 | 0.8658 | 96 / 96 | — | -0.0102 |
| Quad | -0.3755 | -0.4226 | 0 / 0 | 670 / 773 | 0.0690 |
| Rover | 0.6308 | 0.5803 | 93 / 94 | — | -0.0179 |
| Tray | 0.8072 | 0.8116 | 96 / 96 | — | 0.1683 |
| Crane | 0.6449 | 0.7230 | 90 / 94 | — | 1.2256 |
| Tanks | 0.8213 | 0.8049 | 96 / 96 | — | 0.0124 |
| Wheel | -0.5781 | -0.5464 | 2 / 4 | — | -0.0034 |

The separate planar flight check **passed**. Of 96 visits per delay, 82 at 0 ms and 81 at 40 ms had no crash. Reward includes recovery. This is a planar simulation.

## Could it still respond to a changed motor?

We reversed each wire separately after ten seconds at zero added delay and averaged the remaining ten seconds. Positive margins mean that the loss relative to the reference was less than 0.10.

| Body | First motor | Second motor | Reference average | Change | Margin |
| --- | ---: | ---: | ---: | ---: | ---: |
| Polar | 0.8794 | 0.8449 | 0.9204 | -0.0583 | 0.0417 |
| Tanks | 0.6097 | 0.6278 | 0.5407 | 0.0780 | 0.1780 |
| Rover | 0.8906 | 0.8921 | 0.8371 | 0.0542 | 0.1542 |

On the tracker we reversed both motors. During the first two seconds after the switch the score was 0.7089, compared with 0.8375 without the switch. The early recovery check **passed**. This test does not measure the exact time to recovery.

## How did the locked file handle mechanisms the training team had never seen?

The independent author kept these mechanisms hidden until the original panel and this exact controller were committed. Each row covers 96 visits. The main panel contains the paired controls. These extra measurements could not affect model selection. Real-world transfer remains unknown.

| Mechanism | Delay | Reward | Last ten seconds | Events | Active reward |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0 | -0.2901 | -0.1686 | 399 | -0.1529 |
| 0 | 40 | -0.4243 | -0.3843 | 514 | -0.2716 |
| 1 | 0 | -0.4066 | -0.4785 | 0 | -0.4066 |
| 1 | 40 | -0.3655 | -0.4746 | 0 | -0.3655 |

## How the training decision was made

Only the 24 familiar development starts appear below. Higher margins are better. Eligibility requires both the other-body and feedback margins to reach zero. The separate flight and tracker floors can distinguish eligible controllers.

| Development file | Other bodies | Feedback | Tracker | Flight | Worst | Eligible |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing 1240 | 0.0500 | 0.0500 | 0.0341 | -1.3554 | -1.3554 | reference |
| Original order | -0.5281 | -0.2546 | -0.1702 | -0.4826 | -0.5281 | no |
| Grouped layouts | -0.6152 | -0.3443 | -0.2044 | -0.4399 | -0.6152 | no |
| Continuous lives | -0.2679 | 0.0071 | -0.0202 | -0.3705 | -0.3705 | no |
| 65,536 updates · 1240 | 0.0204 | -0.0373 | 0.1160 | 0.1634 | -0.0373 | no |
| 65,536 updates · 1241 | 0.0320 | 0.0091 | 0.0667 | 0.1243 | 0.0091 | yes |
| 65,536 updates · 1242 | 0.0061 | -0.0453 | 0.1236 | 0.1516 | -0.0453 | no |
| 65,536 updates · 1243 | 0.0057 | 0.0159 | 0.1031 | 0.1632 | 0.0057 | yes |

The next table isolates the individual motor checks. A value below zero means losing more than 0.10 relative to the reference when one wire reverses.

| Single-motor margin | Polar | Tanks | Rover |
| --- | ---: | ---: | ---: |
| Original order | -0.5149 | -0.2614 | -0.5281 |
| Grouped layouts | -0.6152 | -0.6020 | -0.5355 |
| Continuous lives | -0.2679 | -0.0355 | -0.2273 |
| 65,536 updates · 1240 | 0.1355 | 0.2708 | 0.1616 |
| 65,536 updates · 1241 | 0.1221 | 0.1240 | 0.1620 |
| 65,536 updates · 1242 | 0.1721 | 0.3167 | 0.0770 |
| 65,536 updates · 1243 | 0.1223 | 0.2955 | 0.1535 |

The chosen recipe was **Continuous lives**. Training included both single and full motor reversals because each pilot missed a single-wire floor. All four 65,536-update runs started from their own independently trained Long Changing parent. We recorded the recipe first, then locked the file before the fresh rehearsal. The lock includes all inputs to the thresholds and hashes of the development blocks.

## Model card

- File relative to this report is `demonstration/models/long_1241.npz`. It has 101,640 parameters.
- SHA-256 of the checkpoint is `0d77822db805c637d278d2ba0506d15169c10de9e73862a0de8fea845ac7818a`.
- SHA-256 of the selection receipt is `b0545fdd93661ed914e7e88b3374419ebd781827f708829fb90a69307113d5d8`.
- Commit recorded at selection is `e7d708bb560b73f2c819b539336f0114f526dc79`.
- The network has fixed weights and fresh recurrent state in each visit. It uses signed scalar observations, the previous command, scalar feedback, elapsed time, motor noise and the fixed reading price. The evaluator requests both readings every 80 ms. The model issues a command every 40 ms.
- The intended use is a simulated demonstration of feedback-driven behavior. These trials cannot establish autonomous choice of computation, long-term weight adaptation, general planning or control of a real machine.
