# Do weaker commands prevent crashes?

[Design and limits](motor-strength-design.md) · [Eight rounds](endurance.md) · [Viewer files](live.md)

We revisit the first 20 seconds of the same seven bodies, two delays and 96 starts. The original, half and quarter conditions let the controller react to new measurements. Half and quarter reduce the response to every command at the motor. Exchange transmits the full recorded commands of another visit on the same body and delay. Zero sends only zeroes. A rotor can still produce thrust at zero.

Each original first round reproduced its recorded reward, squared command magnitude and failures. Replaying a visit's own commands reproduced every frame reward and event exactly. Exchange uses the same tapes in a different order. It changes their match to the initial state, wiring and disturbances together. The average squared command covers transmitted values before applying the 40 ms queue.

These are exploratory comparisons on the starts that prompted the question. Intervals resample the twelve paired groups of starts. Per body there are 192 visits. First failure is the mean time through the first failing frame, capped at 20 seconds. A final-frame failure counts against the number of clear visits.

## Joint

| Motor response | Mean reward | Change vs original [95% interval] | Mean squared command |
| --- | ---: | ---: | ---: |
| Original | 0.2362 | — | 0.3017 |
| Half | 0.1599 | -0.0762 [-0.0891, -0.0629] | 0.0871 |
| Quarter | -0.0383 | -0.2745 [-0.3008, -0.2471] | 0.0282 |
| Exchange | -0.6711 | -0.9073 [-0.9220, -0.8915] | 0.3017 |
| Zero | -0.5763 | -0.8125 [-0.8301, -0.7951] | 0.0000 |

| Response | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.7362 | 0.2979 | -0.8361 | 0.4509 | 0.8233 | -0.4428 | 0.6238 |
| Half | 0.6068 | 0.1801 | -0.8306 | 0.3785 | 0.8015 | -0.4088 | 0.3922 |
| Quarter | 0.2844 | -0.1040 | -0.8473 | 0.2477 | 0.6868 | -0.3888 | -0.1471 |
| Exchange | -0.7995 | -0.7831 | -0.8787 | -0.2215 | -0.6199 | -0.5221 | -0.8730 |
| Zero | -0.7253 | -0.7882 | -0.8448 | -0.0927 | -0.4280 | -0.2713 | -0.8840 |

| Body | Response | First failure (s) | Clear visits / 192 | Events |
| --- | ---: | ---: | ---: | ---: |
| Raw drone | Original | 0.89 | 0 | 1932 |
| Raw drone | Half | 1.24 | 0 | 1698 |
| Raw drone | Quarter | 1.29 | 0 | 1706 |
| Raw drone | Exchange | 0.80 | 0 | 2337 |
| Raw drone | Zero | 1.36 | 0 | 1728 |
| Cartpole | Original | 6.43 | 1 | 965 |
| Cartpole | Half | 5.61 | 0 | 1112 |
| Cartpole | Quarter | 3.33 | 0 | 1369 |
| Cartpole | Exchange | 0.90 | 0 | 2292 |
| Cartpole | Zero | 0.94 | 0 | 2028 |
| Quad | Original | 1.91 | 0 | 1646 |
| Quad | Half | 2.00 | 0 | 1527 |
| Quad | Quarter | 2.08 | 0 | 1425 |
| Quad | Exchange | 1.45 | 0 | 1999 |
| Quad | Zero | 2.00 | 0 | 1344 |

## Long Mixed

| Motor response | Mean reward | Change vs original [95% interval] | Mean squared command |
| --- | ---: | ---: | ---: |
| Original | 0.3022 | — | 0.3070 |
| Half | 0.2237 | -0.0784 [-0.0876, -0.0691] | 0.0877 |
| Quarter | 0.0589 | -0.2432 [-0.2625, -0.2244] | 0.0288 |
| Exchange | -0.6717 | -0.9738 [-0.9860, -0.9615] | 0.3070 |
| Zero | -0.5763 | -0.8785 [-0.8922, -0.8659] | 0.0000 |

| Response | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.8149 | 0.3771 | -0.8495 | 0.6251 | 0.8833 | -0.4647 | 0.7289 |
| Half | 0.6948 | 0.2575 | -0.8390 | 0.5529 | 0.8328 | -0.4463 | 0.5134 |
| Quarter | 0.4346 | 0.0212 | -0.8472 | 0.4084 | 0.7445 | -0.4206 | 0.0716 |
| Exchange | -0.8135 | -0.7989 | -0.8873 | -0.1911 | -0.6178 | -0.5239 | -0.8691 |
| Zero | -0.7253 | -0.7882 | -0.8448 | -0.0927 | -0.4280 | -0.2713 | -0.8840 |

| Body | Response | First failure (s) | Clear visits / 192 | Events |
| --- | ---: | ---: | ---: | ---: |
| Raw drone | Original | 0.76 | 0 | 2157 |
| Raw drone | Half | 1.19 | 0 | 1818 |
| Raw drone | Quarter | 1.23 | 0 | 1746 |
| Raw drone | Exchange | 0.68 | 0 | 2476 |
| Raw drone | Zero | 1.36 | 0 | 1728 |
| Cartpole | Original | 10.50 | 13 | 631 |
| Cartpole | Half | 10.08 | 17 | 771 |
| Cartpole | Quarter | 6.69 | 5 | 1059 |
| Cartpole | Exchange | 0.90 | 0 | 2226 |
| Cartpole | Zero | 0.94 | 0 | 2028 |
| Quad | Original | 1.84 | 0 | 1747 |
| Quad | Half | 2.06 | 0 | 1642 |
| Quad | Quarter | 2.06 | 0 | 1536 |
| Quad | Exchange | 1.51 | 0 | 2000 |
| Quad | Zero | 2.00 | 0 | 1344 |

## Long Changing

| Motor response | Mean reward | Change vs original [95% interval] | Mean squared command |
| --- | ---: | ---: | ---: |
| Original | 0.2747 | — | 0.3530 |
| Half | 0.2010 | -0.0737 [-0.0848, -0.0636] | 0.0984 |
| Quarter | 0.0552 | -0.2195 [-0.2346, -0.2053] | 0.0306 |
| Exchange | -0.6716 | -0.9463 [-0.9618, -0.9295] | 0.3530 |
| Zero | -0.5763 | -0.8511 [-0.8639, -0.8385] | 0.0000 |

| Response | Polar | Arm | Raw drone | Cartpole | Tracker | Quad | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.7979 | 0.3756 | -0.8439 | 0.5623 | 0.8767 | -0.4669 | 0.6215 |
| Half | 0.7179 | 0.2757 | -0.8405 | 0.4582 | 0.8266 | -0.4338 | 0.4028 |
| Quarter | 0.4938 | 0.1175 | -0.8454 | 0.2853 | 0.7346 | -0.4147 | 0.0153 |
| Exchange | -0.8080 | -0.7906 | -0.8867 | -0.2177 | -0.6185 | -0.5204 | -0.8593 |
| Zero | -0.7253 | -0.7882 | -0.8448 | -0.0927 | -0.4280 | -0.2713 | -0.8840 |

| Body | Response | First failure (s) | Clear visits / 192 | Events |
| --- | ---: | ---: | ---: | ---: |
| Raw drone | Original | 0.70 | 0 | 2081 |
| Raw drone | Half | 1.14 | 0 | 1802 |
| Raw drone | Quarter | 1.24 | 0 | 1725 |
| Raw drone | Exchange | 0.64 | 0 | 2450 |
| Raw drone | Zero | 1.36 | 0 | 1728 |
| Cartpole | Original | 8.23 | 3 | 753 |
| Cartpole | Half | 7.30 | 2 | 955 |
| Cartpole | Quarter | 5.37 | 0 | 1303 |
| Cartpole | Exchange | 0.89 | 0 | 2280 |
| Cartpole | Zero | 0.94 | 0 | 2028 |
| Quad | Original | 1.84 | 0 | 1732 |
| Quad | Half | 2.04 | 0 | 1610 |
| Quad | Quarter | 2.10 | 0 | 1519 |
| Quad | Exchange | 1.51 | 0 | 2007 |
| Quad | Zero | 2.00 | 0 | 1344 |
