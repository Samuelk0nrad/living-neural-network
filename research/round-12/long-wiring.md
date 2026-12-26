# Can the same controller fly and recover from a reversal?

[Pilot design](long-wiring-design.md) · [Short practice](changing-design.md) · [Duration replication](flight-budget.md) · [Round 12](README.md)

This one pair **did not meet both exploratory thresholds**. Adding motor changes during practice changed mean planar reward by -0.3334 [-0.4354, -0.2295] and the first two seconds of tracking after reversal by 0.2487 [0.1618, 0.3366]. The thresholds were −0.10 for flight and +0.20 for the tracker. They apply to the point estimates.

Both controllers started from the same Long Changing file and used the same 16,384-update cosine schedule. Both changes altered the motor behavior in two types of practice world. It did not tell the network when a change happened. This comparison cannot separate the effects of those two training changes.

Each interval uses 20,000 paired resamples of the same 64 starts. The two delays were averaged within each start for pooled flight results. These intervals describe variation between starts conditional on fit 1240. They cannot establish how another training run will behave. Neither file becomes a new default.

| Measure | Both changes minus ordinary [95% interval] | Starts up |
| --- | ---: | ---: |
| Planar, both delays | -0.3334 [-0.4354, -0.2295] | 8 |
| Planar, 0 ms | -0.3043 [-0.4313, -0.1743] | 17 |
| Planar, 40 ms | -0.3625 [-0.4839, -0.2366] | 12 |
| Reversed tracker, 10–12 s | 0.2487 [0.1618, 0.3366] | 51 |
| Reversed tracker, 10–20 s | 0.2630 [0.1641, 0.3697] | 46 |
| Steady tracker, 10–12 s | -0.0100 [-0.0297, 0.0084] | 27 |
| Steady tracker, 10–20 s | -0.0275 [-0.0796, 0.0273] | 24 |
| Ten other bodies | -0.0417 [-0.0684, -0.0159] | 24 |
| Hidden goal, truthful feedback | -0.0899 [-0.1555, -0.0244] | 23 |

## Ordinary flight and retained skills

| Controller | Time | Mean | 0 ms | 40 ms | Crash-free | Crashes | Per active min |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary practice | 20 s | 0.4390 | 0.5105 | 0.3674 | 63/128 | 145 | 3.60 |
| Ordinary practice | 60 s | 0.3818 | 0.4252 | 0.3383 | 17/128 | 587 | 4.96 |
| Both changes | 20 s | 0.1055 | 0.2062 | 0.0049 | 27/128 | 293 | 7.74 |
| Both changes | 60 s | 0.0372 | 0.0357 | 0.0387 | 1/128 | 1014 | 9.11 |

These flights keep the same wiring for the whole minute. The first 20 seconds use the same trajectories. A crash-free visit cannot have needed a recovery.

| Body | Ordinary practice | Both changes |
| --- | ---: | ---: |
| Polar | 0.5980 / 0 | 0.5927 / 0 |
| Arm | 0.3378 / 0 | 0.3002 / 0 |
| Cartpole | 0.6399 / 397 | 0.5568 / 498 |
| Tracker | 0.8586 / 0 | 0.8521 / 0 |
| Quad | -0.4519 / 1129 | -0.3903 / 946 |
| Rover | 0.1546 / 0 | 0.3929 / 0 |
| Tray | 0.5497 / 0 | 0.3240 / 0 |
| Crane | 0.2564 / 0 | 0.0472 / 0 |
| Tanks | 0.8363 / 0 | 0.7913 / 0 |
| Wheel | -0.3691 / 0 | -0.4742 / 0 |

Entries give 20-second reward and total failure events over 128 visits. Bodies without a failure counter contribute zero events.

| Controller | Reversed 2 s | Reversed 10 s | Steady 2 s | Steady 10 s | True goal | Previous goal |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary practice | 0.2621 | 0.5165 | 0.8599 | 0.8582 | 0.4176 | -0.5465 |
| Both changes | 0.5108 | 0.7795 | 0.8499 | 0.8307 | 0.3277 | -0.5105 |

| Hidden goal | Ordinary practice | Both changes |
| --- | ---: | ---: |
| Slide | 0.5409 / -0.6016 | 0.4836 / -0.5891 |
| Lattice | 0.4768 / -0.5790 | 0.3661 / -0.5435 |
| Rotors | 0.1398 / -0.4071 | 0.0568 / -0.3215 |
| Contact | 0.5131 / -0.5981 | 0.4044 / -0.5879 |

Goal entries show true / previous feedback in the last ten seconds. These generated worlds give no direct goal coordinate.

## Reverse the aircraft motors in flight

Both motors change sign at 10 seconds, including any queued command reaching the aircraft at that instant. The paired steady flight uses the same starting world and commands until then. Direct changes below compare files at the same training step. The final column subtracts the steady gain from the switched gain over seconds 10–20. Inspect both components since worse steady control can make this contrast larger.

| Updates | Steady 10–20 s | Switched 10–12 s | Switched 10–20 s | Switched gain minus steady gain |
| --- | ---: | ---: | ---: | ---: |
| 1,024 | -0.0788 [-0.1392, -0.0215] | 0.0374 [0.0107, 0.0657] | 0.0209 [-0.0073, 0.0488] | 0.0998 [0.0394, 0.1620] |
| 2,048 | -0.1605 [-0.2389, -0.0821] | 0.0147 [-0.0092, 0.0392] | 0.0356 [-0.0119, 0.0835] | 0.1961 [0.1142, 0.2786] |
| 4,096 | -0.2299 [-0.3371, -0.1238] | 0.0256 [-0.0044, 0.0570] | 0.1009 [0.0701, 0.1346] | 0.3308 [0.2199, 0.4400] |
| 8,192 | -0.2995 [-0.4220, -0.1730] | 0.0152 [-0.0108, 0.0411] | 0.2305 [0.1668, 0.2973] | 0.5300 [0.3936, 0.6651] |
| 16,384 | -0.4474 [-0.5774, -0.3197] | 0.0081 [-0.0264, 0.0426] | 0.4014 [0.3288, 0.4746] | 0.8487 [0.7076, 0.9939] |

A higher score after switching does not show how the controller inferred the change. Every intervention here is descriptive. All ten intermediate and final checkpoints follow one of two schedules. Extended ends at 4,096 updates and has a different rate schedule from the 4,096th update of either long run.

### 0 ms motor delay

The same 64 starts appear in each row. Clear at 10 s is the number without an earlier crash. Survival is the number of these still crash-free at 20 s over the eligible count. A dash means no eligible starts. Crashes count all events after 10 s.

| Controller | Clear at 10 s | Steady 2 s | Steady 10 s | Crashes | Survival | Switched 2 s | Switched 10 s | Crashes | Survival |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0 | -0.8265 | -0.8348 | 340 | — | -0.8333 | -0.8288 | 347 | — |
| Extended | 17 | -0.2249 | -0.2753 | 113 | 13/17 | -0.8057 | -0.8469 | 409 | 0/17 |
| Ordinary · 1,024 | 2 | -0.5440 | -0.5619 | 150 | 0/2 | -0.8432 | -0.7867 | 324 | 0/2 |
| Changes · 1,024 | 6 | -0.5681 | -0.5921 | 153 | 1/6 | -0.7917 | -0.7512 | 254 | 0/6 |
| Ordinary · 2,048 | 12 | -0.3107 | -0.2937 | 134 | 4/12 | -0.8155 | -0.7706 | 331 | 0/12 |
| Changes · 2,048 | 4 | -0.4530 | -0.5200 | 137 | 4/4 | -0.8177 | -0.6980 | 237 | 0/4 |
| Ordinary · 4,096 | 14 | -0.1218 | -0.0810 | 87 | 6/14 | -0.8047 | -0.8222 | 376 | 0/14 |
| Changes · 4,096 | 15 | -0.3038 | -0.4399 | 104 | 5/15 | -0.7822 | -0.7025 | 250 | 0/15 |
| Ordinary · 8,192 | 40 | 0.2794 | 0.3438 | 47 | 30/40 | -0.7263 | -0.8177 | 387 | 0/40 |
| Changes · 8,192 | 33 | 0.1957 | 0.0607 | 79 | 19/33 | -0.6938 | -0.5294 | 223 | 0/33 |
| Ordinary · 16,384 | 45 | 0.5202 | 0.6142 | 20 | 38/45 | -0.7162 | -0.8175 | 393 | 0/45 |
| Changes · 16,384 | 34 | 0.1081 | 0.1649 | 75 | 16/34 | -0.6954 | -0.3315 | 172 | 1/34 |

### 40 ms motor delay

The same 64 starts appear in each row. Clear at 10 s is the number without an earlier crash. Survival is the number of these still crash-free at 20 s over the eligible count. A dash means no eligible starts. Crashes count all events after 10 s.

| Controller | Clear at 10 s | Steady 2 s | Steady 10 s | Crashes | Survival | Switched 2 s | Switched 10 s | Crashes | Survival |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Long Changing | 0 | -0.8302 | -0.8384 | 342 | — | -0.8546 | -0.8556 | 355 | — |
| Extended | 7 | -0.5008 | -0.5177 | 166 | 1/7 | -0.8537 | -0.8535 | 375 | 0/7 |
| Ordinary · 1,024 | 1 | -0.6772 | -0.6723 | 200 | 0/1 | -0.8649 | -0.8294 | 316 | 0/1 |
| Changes · 1,024 | 1 | -0.8285 | -0.7998 | 206 | 0/1 | -0.8418 | -0.8230 | 275 | 0/1 |
| Ordinary · 2,048 | 0 | -0.6425 | -0.6119 | 165 | — | -0.8578 | -0.8000 | 321 | — |
| Changes · 2,048 | 0 | -0.7226 | -0.7066 | 183 | — | -0.8262 | -0.8014 | 262 | — |
| Ordinary · 4,096 | 7 | -0.4464 | -0.3513 | 131 | 2/7 | -0.8474 | -0.8273 | 353 | 0/7 |
| Changes · 4,096 | 10 | -0.5134 | -0.4522 | 131 | 5/10 | -0.8187 | -0.7451 | 278 | 0/10 |
| Ordinary · 8,192 | 21 | 0.1483 | 0.1605 | 67 | 14/21 | -0.7617 | -0.8030 | 353 | 0/21 |
| Changes · 8,192 | 10 | -0.1936 | -0.1554 | 109 | 7/10 | -0.7639 | -0.6302 | 229 | 0/10 |
| Ordinary · 16,384 | 29 | 0.3270 | 0.5149 | 30 | 25/29 | -0.7281 | -0.8148 | 372 | 0/29 |
| Changes · 16,384 | 24 | -0.0173 | 0.0695 | 77 | 11/24 | -0.7326 | -0.4981 | 205 | 0/24 |
