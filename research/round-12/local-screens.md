# Which motor forecasts survive goal practice?

[Physics screens](physics-sprint-design.md) · [Precision and schedules](precision-design.md)

**Small target movements remained hard to predict.** After goal practice, 5/8 precision lessons beat a zero-effect forecast across sensors in the single-motor test. On the separate target test, 0/24 lesson and shape combinations did so. Each score averages the same three fits.

The 41 development screens and 24 displacement checks reuse starts and parents. Fits carry equal weight. Parentheses count paired reward gains. These screens cannot confirm transfer or select a controller.

After 16 random commands, compare ±0.7 on one motor over 40 ms. Direction (D) weights signs by absolute effect, giving ties half credit. Skill (S) = 1 − squared error / squared target. Gain (G) = predicted RMS / actual RMS. Sensor skill scores the next reading change.

Forecast seed 2320000 and steering seed 2320001 cover base 7/3, mechanism 5/2, arm 9/3, planar flight 8/2 and four-rotor flight 14/4 (sensors/motors). Reward averages starts and 40 ms decisions. Losses count visits below the matched zero-command reward. Flight deltas subtract that baseline, which can still produce lift.

## Three fits from scratch

Seeds 2260000–2260002 used width 64, 512 physics updates and 1,024 goal updates on base 6/2, flight 8/2 and arm 8/4. Updates used 16 lives × 20 decisions. Tests used 48 starts per body × 96 decisions. No action scored -0.2635. Arrows run from physics to goals. Renew redrew balanced commands each period.

| Lesson | White D | Reward | Renew D | Reward | Renew − white |
| --- | --- | --- | --- | --- | --- |
| cold | 0.510 → 0.506 | -0.2227 | 0.510 → 0.506 | -0.2227 | +0.0000 (0/3) |
| single | 0.509 → 0.521 | -0.1757 | 0.502 → 0.483 | -0.1848 | -0.0091 (2/3) |
| matched | 0.499 → 0.516 | -0.1907 | 0.508 → 0.488 | -0.1691 | +0.0217 (2/3) |
| effect | 0.516 → 0.515 | -0.1870 | 0.489 → 0.512 | -0.2294 | -0.0424 (2/3) |
| relative | 0.506 → 0.511 | -0.1792 | 0.503 → 0.500 | -0.2154 | -0.0362 (1/3) |
| shuffled | 0.502 → 0.499 | -0.1692 | 0.503 → 0.481 | -0.1953 | -0.0261 (2/3) |
| together | 0.535 → 0.493 | -0.1989 | 0.504 → 0.491 | -0.1974 | +0.0015 (2/3) |
| sensory | 0.513 → 0.483 | -0.1932 | 0.503 → 0.493 | -0.1980 | -0.0048 (1/3) |

Adding a strong forecast loss during goals (keep_strong) reduced reward by 0.1493 against reward alone (relative) and lost to no action in 3/3 fits. All three panels lost to no action on average for every lesson on both flight simulations.

| Lesson | Sensor skill | Motor D / S / G | Reward | Δ vs relative | Losses | Δ planar | Δ four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| single | -0.370 | 0.521 / 1.43e-05 / 0.0192 | -0.1757 | +0.0035 (2/3) | 326/720 | -0.0185 | -0.0254 |
| relative | -0.285 | 0.511 / -0.000249 / 0.0199 | -0.1792 | — | 338/720 | -0.0168 | -0.0226 |
| keep_single | -0.115 | 0.503 / -0.000789 / 0.0207 | -0.2119 | -0.0327 (0/3) | 360/720 | -0.0240 | -0.0186 |
| keep_weak | 0.012 | 0.521 / 0.000161 / 0.011 | -0.1779 | +0.0013 (1/3) | 320/720 | -0.0054 | -0.0316 |
| keep | -0.041 | 0.527 / 0.000375 / 0.0124 | -0.1858 | -0.0066 (2/3) | 356/720 | -0.0173 | -0.0242 |
| keep_strong | -0.011 | 0.517 / -0.00294 / 0.0624 | -0.3285 | -0.1493 (0/3) | 473/720 | -0.0492 | -0.0461 |
| keep_motion | -0.051 | 0.499 / -0.00224 / 0.042 | -0.1775 | +0.0017 (2/3) | 340/720 | -0.0166 | -0.0275 |
| keep_shuffled | -0.066 | 0.526 / 0.000305 / 0.0106 | -0.1972 | -0.0180 (0/3) | 357/720 | -0.0127 | -0.0205 |

## One fit per pilot

Ranges cover eight lessons. Updates give physics / goals. Compare only matching seeds. The pattern pilots reuse the scratch test. Magnitude varies the training horizon. Depth varies physics coverage at two steps. Both use a 40 ms test with 32 starts per body × 64 decisions. No action scored -0.1781 there.

| Screen | Seed | Updates | D after physics | D after goals | Reward | Below no action |
| --- | --- | --- | --- | --- | --- | --- |
| effect-balanced | 2260000 | 512 / 1024 | 0.469 to 0.527 | 0.464 to 0.533 | -0.210 to -0.165 | 0/8 |
| effect-hold | 2260000 | 512 / 1024 | 0.461 to 0.521 | 0.465 to 0.558 | -0.425 to -0.157 | 1/8 |
| effect-smooth | 2260000 | 512 / 1024 | 0.469 to 0.554 | 0.460 to 0.500 | -0.240 to -0.150 | 0/8 |
| magnitude-1 | 2260200 | 2048 / 512 | 0.462 to 0.931 | 0.464 to 0.851 | -0.136 to -0.059 | 0/8 |
| magnitude-2 | 2260200 | 2048 / 512 | 0.547 to 0.949 | 0.510 to 0.827 | -0.131 to -0.075 | 0/8 |
| magnitude-4 | 2260200 | 2048 / 512 | 0.550 to 0.950 | 0.475 to 0.881 | -0.164 to -0.063 | 0/8 |
| depth-base | 2260300 | 4096 / 1024 | 0.536 to 0.948 | 0.442 to 0.816 | -0.112 to -0.002 | 0/8 |
| depth-wide | 2260300 | 4096 / 1024 | 0.430 to 0.956 | 0.500 to 0.848 | -0.062 to -0.022 | 0/8 |

## Three transferred physics parents

Transfer, precision and the rate study share width-128 parents 1240–1242 after 8,192 physics updates and goal seeds 2260100–2260102. Transfer and precision used 1,024 updates of 16 lives × 24 decisions, starting at 0.0014. Transfer ends at keep_shuffled. Precision shares relative and keep_motion, shown once. Here single and relative have identical weights.

With 32 starts per body and 64 decisions, no action scored -0.1781 overall, -0.7450 on the planar rig and -0.2936 on four rotors. The planar rig has two drives and a tilt limit. Four rotors use a 3D box with rest and relaunch. These rewards alone cannot distinguish survival from tracking.

| Lesson | Sensor skill | Motor D / S / G | Reward | Δ vs relative | Losses | Δ planar | Δ four-rotor |
| --- | --- | --- | --- | --- | --- | --- | --- |
| relative | -12.140 | 0.681 / -4.81 / 2.29 | -0.0823 | — | 221/480 | -0.0081 | +0.0052 |
| keep_single | 0.378 | 0.888 / 0.497 / 0.601 | -0.0396 | +0.0427 (3/3) | 185/480 | -0.0018 | +0.0063 |
| keep_weak | 0.255 | 0.875 / 0.391 / 0.439 | -0.0445 | +0.0378 (3/3) | 180/480 | +0.0018 | +0.0150 |
| keep | 0.512 | 0.891 / 0.662 / 0.669 | -0.0559 | +0.0265 (3/3) | 201/480 | -0.0124 | -0.0001 |
| keep_strong | 0.516 | 0.899 / 0.649 / 0.671 | -0.1108 | -0.0285 (1/3) | 221/480 | -0.0084 | +0.0010 |
| keep_motion | 0.533 | 0.902 / 0.678 / 0.673 | -0.0507 | +0.0316 (2/3) | 184/480 | -0.0130 | +0.0056 |
| keep_shuffled | 0.422 | 0.889 / 0.464 / 0.404 | -0.0501 | +0.0322 (3/3) | 181/480 | -0.0005 | +0.0083 |
| small | 0.520 | 0.908 / 0.694 / 0.735 | -0.0606 | +0.0218 (3/3) | 186/480 | -0.0096 | +0.0017 |
| finer | 0.548 | 0.909 / 0.699 / 0.678 | -0.0433 | +0.0391 (3/3) | 164/480 | +0.0028 | +0.0122 |
| finer_shuffled | 0.464 | 0.871 / 0.61 / 0.579 | -0.0543 | +0.0280 (3/3) | 185/480 | -0.0112 | +0.0002 |
| read | -1.212 | 0.699 / -0.536 / 0.863 | -0.0680 | +0.0143 (2/3) | 201/480 | -0.0059 | +0.0049 |
| read_finer | -1.574 | 0.686 / -1.02 / 1.13 | -0.0684 | +0.0139 (2/3) | 193/480 | -0.0029 | +0.0076 |
| weak_motion | 0.179 | 0.869 / 0.365 / 0.473 | -0.0374 | +0.0449 (3/3) | 185/480 | -0.0091 | +0.0006 |

Joint forecast training improved reward against training the forecast readout alone by +0.0173 (2/3) without compression and +0.0252 (3/3) with finer. Against shuffled targets, finer gained +0.0110 (3/3). Against keep_motion the change was +0.0074 (1/3).

### Target displacement after physics and after goals

Only the scorer knows the target wires. Six batches of 16 histories per shape start at seeds 2321000, 2321100 and 2321200 in column order. The arm here is 8/4. Target wires carry 0.121%, 0.008%, 0.374% of effect energy. Both commands produced identical target readings for 0/384, 92/192, 112/384 pairs. These count toward squared error and have zero direction weight. Compression changes loss scale. Readout training shares gradient clipping.

| Endpoint | Arm D / S / G | Planar D / S / G | Four-rotor D / S / G |
| --- | --- | --- | --- |
| Physics parent | 0.824 / -0.0306 / 1.21 | 0.629 / -66.7 / 8.33 | 0.597 / -18.9 / 4.47 |
| relative | 0.495 / -485 / 21.7 | 0.496 / -3.07e+04 / 174 | 0.466 / -1.02e+04 / 99.6 |
| keep_single | 0.544 / -5.83 / 2.46 | 0.532 / -373 / 19.1 | 0.513 / -106 / 10.3 |
| keep_weak | 0.545 / -4.58 / 2.21 | 0.506 / -302 / 17.3 | 0.502 / -89.9 / 9.44 |
| keep | 0.594 / -1.3 / 1.26 | 0.520 / -68.2 / 8.17 | 0.471 / -30.8 / 5.33 |
| keep_strong | 0.572 / -0.661 / 0.931 | 0.541 / -62.6 / 7.78 | 0.472 / -18.6 / 4.24 |
| keep_motion | 0.585 / -1.25 / 1.25 | 0.558 / -91 / 9.42 | 0.481 / -24.2 / 4.88 |
| keep_shuffled | 0.577 / -0.952 / 1.07 | 0.511 / -72.7 / 8.46 | 0.479 / -25.9 / 4.97 |
| small | 0.614 / -0.922 / 1.1 | 0.531 / -88.2 / 9.21 | 0.473 / -19.5 / 4.32 |
| finer | 0.599 / -0.234 / 0.706 | 0.553 / -30.5 / 5.57 | 0.483 / -10.1 / 3.11 |
| finer_shuffled | 0.546 / -0.311 / 0.637 | 0.548 / -26.4 / 5.13 | 0.502 / -7.48 / 2.6 |
| read | 0.503 / -70.4 / 8.1 | 0.507 / -4.23e+03 / 64.4 | 0.509 / -1.54e+03 / 38.6 |
| read_finer | 0.508 / -106 / 10.2 | 0.494 / -1.17e+04 / 108 | 0.500 / -2.33e+03 / 48.3 |
| weak_motion | 0.531 / -6.22 / 2.55 | 0.538 / -417 / 20.2 | 0.499 / -113 / 10.4 |

## Does the ramp preserve direction?

Triples give full / low / ramp. Full starts at 0.0014, low at one tenth. Ramp raises the multiplier from 0.1 to 1 over 64 steps of the same 1,024-step cosine. Each prefix uses its own controls and the first three displacement batches. Matched parent directions in column order were 0.839, 0.620, 0.560.

| Steps | Lesson | Reward | Ramp − full | Ramp − low | Arm D | Planar D | Four-rotor D |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 64 | relative | -0.2041 / -0.1801 / -0.1804 | +0.0237 (2/3) | -0.0003 (1/3) | 0.462 / 0.656 / 0.512 | 0.524 / 0.523 / 0.546 | 0.478 / 0.527 / 0.510 |
| 64 | keep_motion | -0.2063 / -0.1857 / -0.2133 | -0.0069 (2/3) | -0.0275 (1/3) | 0.612 / 0.768 / 0.670 | 0.495 / 0.587 / 0.607 | 0.516 / 0.523 / 0.538 |
| 64 | finer | -0.2362 / -0.1874 / -0.1974 | +0.0388 (3/3) | -0.0100 (2/3) | 0.608 / 0.790 / 0.664 | 0.518 / 0.579 / 0.484 | 0.547 / 0.512 / 0.507 |
| 64 | weak_motion | -0.2452 / -0.1817 / -0.1971 | +0.0481 (3/3) | -0.0153 (1/3) | 0.589 / 0.797 / 0.621 | 0.497 / 0.614 / 0.602 | 0.522 / 0.502 / 0.475 |
| 1024 | relative | -0.0728 / -0.1149 / -0.0709 | +0.0019 (1/3) | +0.0440 (3/3) | 0.504 / 0.575 / 0.484 | 0.491 / 0.479 / 0.508 | 0.487 / 0.475 / 0.488 |
| 1024 | keep_motion | -0.0427 / -0.1132 / -0.0402 | +0.0024 (2/3) | +0.0730 (3/3) | 0.585 / 0.665 / 0.605 | 0.486 / 0.584 / 0.481 | 0.527 / 0.505 / 0.472 |
| 1024 | finer | -0.0473 / -0.1307 / -0.0535 | -0.0063 (1/3) | +0.0772 (3/3) | 0.589 / 0.678 / 0.633 | 0.550 / 0.585 / 0.464 | 0.468 / 0.492 / 0.478 |
| 1024 | weak_motion | -0.0389 / -0.1124 / -0.0481 | -0.0092 (1/3) | +0.0643 (3/3) | 0.543 / 0.634 / 0.546 | 0.537 / 0.565 / 0.459 | 0.496 / 0.504 / 0.495 |

At 64 steps the ramp beat full on arm direction for all four lessons. Every schedule lost to no action on mean reward. At 1,024 steps the ramp beat full on reward twice and lost twice. Low retained better arm direction than the ramp on all four while earning less reward. Neither flight measure showed a consistent ramp advantage.
