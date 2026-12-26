# Can a simulator teacher keep a cold launch stable?

With 16 packets of lookahead, the teacher avoided contact for five seconds on **127/128** launches. It met all four stability limits continuously from one to five seconds on **38/128**.

The frozen online controller reached the handoff without contact on 128/128 starts. After those 16 packets the teacher kept 89/128 clear from launch through five seconds, compared with 2/128 under continued online control. Mean reward over the remaining 109 packets was 0.7105 and -0.1992, respectively. All starts count.

These are on-policy simulator trajectories. Each teacher replans from states reached under its own commands, with access to differentiable physics and native reward. Only the handoff prefix follows the frozen policy. This measures privileged control and recovery. No student was trained, and these flights cannot establish that the anonymous readings suffice to infer the targets.

One public ColdLesson batch (seed 5013500) pairs all methods on the same 128 generated goals, dynamics, wiring, noise and motor queues. Each start has 38 readings and four motors. The visit uses 125 of 157 allocated 40 ms packets. H8 and H16 take one normalized gradient step from zero with the default line search over a held command for 8 or 16 packets. They issue the winner for four packets, then replan. The final hold lasts one scored packet.

Tied broadcasts the H16 winner’s mean and rotated shifts its wires cyclically by one. Both act after search on each arm’s own trajectory. Zero sends neutral commands, which still provide lift. Online runs `longer-1240-online` every packet. Online16 switches to H16 at 0.64 s, retaining the reached state, including any queued command.

Clear requires no contact. Every 20 ms, stability requires distance to the fixed generated goal <0.4 m, absolute vertical error ≤0.2 m, speed ≤0.5 m/s and tilt ≤15°. First contact ends credit permanently. Streaks can begin at launch. Hold requires every tick from just after one second through five seconds. Score divides qualifying ticks in this window by all 200 ticks. Reward averages every packet, including contacts, downtime and relaunches.

First is mean time to first contact including the contact tick, capped at five seconds. Stable and longest give the mean total stable duration and the mean longest streak per start. Contacts counts all impacts. The other event counts refer to starts.

## All (128 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 95 | 2 | 5 | 0 | 0 | 0.09% | 2.420 | 0.350 | 0.341 | 206 | -0.0628 |
| zero | 59 | 0 | 0 | 0 | 0 | 0.00% | 2.022 | 0.377 | 0.371 | 196 | 0.1629 |
| h8 | 5 | 0 | 3 | 0 | 0 | 0.26% | 1.391 | 0.247 | 0.231 | 281 | -0.0643 |
| h16 | 128 | 127 | 88 | 25 | 38 | 55.38% | 4.978 | 2.768 | 2.433 | 1 | 0.9658 |
| tied | 59 | 12 | 12 | 6 | 8 | 7.32% | 2.269 | 0.704 | 0.698 | 179 | 0.0939 |
| rotated | 7 | 0 | 0 | 0 | 0 | 0.00% | 1.269 | 0.268 | 0.266 | 333 | -0.2413 |
| online16 | 113 | 89 | 19 | 0 | 2 | 8.83% | 4.202 | 0.727 | 0.597 | 44 | 0.7304 |

The remaining tables split the same visits by uniform or mixed motor signs and by the randomly assigned queue. These small groups are descriptive. No start is retested with a different queue or sign pattern.

## Mixed (114 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 84 | 1 | 3 | 0 | 0 | 0.06% | 2.391 | 0.343 | 0.337 | 185 | -0.0669 |
| zero | 53 | 0 | 0 | 0 | 0 | 0.00% | 2.019 | 0.379 | 0.374 | 174 | 0.1576 |
| h8 | 5 | 0 | 3 | 0 | 0 | 0.29% | 1.395 | 0.243 | 0.229 | 251 | -0.0637 |
| h16 | 114 | 113 | 77 | 20 | 31 | 53.16% | 4.975 | 2.673 | 2.326 | 1 | 0.9648 |
| tied | 45 | 0 | 0 | 0 | 0 | 0.00% | 1.942 | 0.368 | 0.361 | 177 | 0.0103 |
| rotated | 7 | 0 | 0 | 0 | 0 | 0.00% | 1.281 | 0.256 | 0.254 | 293 | -0.2430 |
| online16 | 99 | 76 | 14 | 0 | 1 | 8.23% | 4.130 | 0.697 | 0.568 | 43 | 0.7133 |

## 40 ms (65 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 39 | 0 | 2 | 0 | 0 | 0.12% | 2.267 | 0.328 | 0.320 | 110 | -0.1103 |
| zero | 26 | 0 | 0 | 0 | 0 | 0.00% | 2.003 | 0.366 | 0.359 | 103 | 0.1588 |
| h8 | 2 | 0 | 2 | 0 | 0 | 0.28% | 1.401 | 0.264 | 0.245 | 144 | -0.0758 |
| h16 | 65 | 64 | 40 | 9 | 12 | 42.43% | 4.957 | 2.269 | 2.061 | 1 | 0.9566 |
| tied | 28 | 10 | 9 | 5 | 7 | 11.63% | 2.349 | 0.899 | 0.891 | 93 | 0.0965 |
| rotated | 3 | 0 | 0 | 0 | 0 | 0.00% | 1.246 | 0.287 | 0.286 | 176 | -0.2473 |
| online16 | 55 | 37 | 3 | 0 | 1 | 3.65% | 3.889 | 0.485 | 0.414 | 32 | 0.6450 |

## Mixed, 40 ms (55 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 32 | 0 | 1 | 0 | 0 | 0.04% | 2.248 | 0.331 | 0.327 | 94 | -0.1149 |
| zero | 22 | 0 | 0 | 0 | 0 | 0.00% | 1.998 | 0.385 | 0.379 | 87 | 0.1461 |
| h8 | 2 | 0 | 2 | 0 | 0 | 0.33% | 1.389 | 0.265 | 0.248 | 124 | -0.0828 |
| h16 | 55 | 54 | 33 | 6 | 8 | 38.60% | 4.949 | 2.122 | 1.916 | 1 | 0.9547 |
| tied | 18 | 0 | 0 | 0 | 0 | 0.00% | 1.867 | 0.385 | 0.378 | 93 | -0.0412 |
| rotated | 3 | 0 | 0 | 0 | 0 | 0.00% | 1.259 | 0.285 | 0.283 | 147 | -0.2497 |
| online16 | 45 | 28 | 2 | 0 | 0 | 2.19% | 3.740 | 0.432 | 0.368 | 31 | 0.6089 |

## 0 ms (63 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 56 | 2 | 3 | 0 | 0 | 0.07% | 2.579 | 0.372 | 0.363 | 96 | -0.0138 |
| zero | 33 | 0 | 0 | 0 | 0 | 0.00% | 2.043 | 0.389 | 0.384 | 93 | 0.1672 |
| h8 | 3 | 0 | 1 | 0 | 0 | 0.24% | 1.381 | 0.229 | 0.217 | 137 | -0.0524 |
| h16 | 63 | 63 | 48 | 16 | 26 | 68.73% | 5.000 | 3.283 | 2.817 | 0 | 0.9752 |
| tied | 31 | 2 | 3 | 1 | 1 | 2.87% | 2.186 | 0.504 | 0.498 | 86 | 0.0911 |
| rotated | 4 | 0 | 0 | 0 | 0 | 0.00% | 1.294 | 0.247 | 0.245 | 157 | -0.2351 |
| online16 | 58 | 52 | 16 | 0 | 1 | 14.18% | 4.525 | 0.976 | 0.785 | 12 | 0.8186 |

## Mixed, 0 ms (59 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 52 | 1 | 2 | 0 | 0 | 0.08% | 2.525 | 0.355 | 0.346 | 91 | -0.0223 |
| zero | 31 | 0 | 0 | 0 | 0 | 0.00% | 2.039 | 0.374 | 0.368 | 87 | 0.1683 |
| h8 | 3 | 0 | 1 | 0 | 0 | 0.25% | 1.401 | 0.223 | 0.211 | 127 | -0.0460 |
| h16 | 59 | 59 | 44 | 14 | 23 | 66.73% | 5.000 | 3.186 | 2.708 | 0 | 0.9742 |
| tied | 27 | 0 | 0 | 0 | 0 | 0.00% | 2.011 | 0.352 | 0.346 | 84 | 0.0582 |
| rotated | 4 | 0 | 0 | 0 | 0 | 0.00% | 1.302 | 0.229 | 0.227 | 146 | -0.2368 |
| online16 | 54 | 48 | 12 | 0 | 1 | 13.86% | 4.493 | 0.944 | 0.756 | 12 | 0.8105 |

## Uniform (14 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 11 | 1 | 2 | 0 | 0 | 0.39% | 2.657 | 0.401 | 0.379 | 21 | -0.0291 |
| zero | 6 | 0 | 0 | 0 | 0 | 0.00% | 2.047 | 0.363 | 0.353 | 22 | 0.2065 |
| h8 | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.360 | 0.273 | 0.251 | 30 | -0.0690 |
| h16 | 14 | 14 | 11 | 5 | 7 | 73.43% | 5.000 | 3.546 | 3.306 | 0 | 0.9739 |
| tied | 14 | 12 | 12 | 6 | 8 | 66.89% | 4.933 | 3.447 | 3.439 | 2 | 0.7746 |
| rotated | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.174 | 0.360 | 0.360 | 40 | -0.2272 |
| online16 | 14 | 13 | 5 | 0 | 1 | 13.71% | 4.789 | 0.971 | 0.829 | 1 | 0.8703 |

## Uniform, 40 ms (10 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 7 | 0 | 1 | 0 | 0 | 0.55% | 2.370 | 0.310 | 0.282 | 16 | -0.0848 |
| zero | 4 | 0 | 0 | 0 | 0 | 0.00% | 2.030 | 0.264 | 0.250 | 16 | 0.2286 |
| h8 | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.468 | 0.256 | 0.226 | 20 | -0.0374 |
| h16 | 10 | 10 | 7 | 3 | 4 | 63.50% | 5.000 | 3.074 | 2.858 | 0 | 0.9672 |
| tied | 10 | 10 | 9 | 5 | 7 | 75.60% | 5.000 | 3.726 | 3.714 | 0 | 0.8540 |
| rotated | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.174 | 0.300 | 0.300 | 29 | -0.2341 |
| online16 | 10 | 9 | 1 | 0 | 1 | 11.65% | 4.704 | 0.780 | 0.670 | 1 | 0.8431 |

## Uniform, 0 ms (4 starts)

| Method | Clear 2 s | Clear 5 s | Streak ≥1 s | Streak 5 s | Hold | Score | First s | Stable s | Longest s | Contacts | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| online | 4 | 1 | 1 | 0 | 0 | 0.00% | 3.375 | 0.630 | 0.620 | 5 | 0.1101 |
| zero | 2 | 0 | 0 | 0 | 0 | 0.00% | 2.090 | 0.610 | 0.610 | 6 | 0.1512 |
| h8 | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.090 | 0.315 | 0.315 | 10 | -0.1479 |
| h16 | 4 | 4 | 4 | 2 | 3 | 98.25% | 5.000 | 4.725 | 4.425 | 0 | 0.9906 |
| tied | 4 | 2 | 3 | 1 | 1 | 45.12% | 4.765 | 2.750 | 2.750 | 2 | 0.5761 |
| rotated | 0 | 0 | 0 | 0 | 0 | 0.00% | 1.175 | 0.510 | 0.510 | 11 | -0.2099 |
| online16 | 4 | 4 | 4 | 0 | 0 | 18.88% | 5.000 | 1.450 | 1.225 | 0 | 0.9384 |

## Reproduction

Run `python -m lab.continual.loop.teacher_ceiling` to validate the [matched rows](teacher-ceiling/visits.json.gz) offline and print this report. Use `--json` for all summaries, `--replay` for an exact CPU comparison or `--write --out DIR` to collect a fresh copy. Use the same Torch build and one CPU thread for exact replay.

Each row stores zero-based contact ticks, all packet rewards and commands at issue times. Each hexadecimal digit before contact records the distance, vertical, speed and tilt checks in bits 0 through 3. Only `f` passes all four. Signed one-based motor indices map physical rotors to anonymous wires.

Study SHA-256 `860ead2c18f87e795f55afbbf8af2b6a66148f8fa7583309cea3bede056a33c3` • Draws SHA-256 `942329b23bc2ab7a02b6838cbd130baf864a99b1d0882edf562e4946132d224f` • Online SHA-256 `c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345`
