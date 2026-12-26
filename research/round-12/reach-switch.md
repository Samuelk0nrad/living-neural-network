# Can the arm recover when its motors change mid-reach?

[Round 12](README.md) · [Reaching](reach-probe.md) · [Per-start records](local-study/reach-switch/link-world.npz)

On the two-joint challenge, the fingertip stayed on target throughout the last four seconds in **130 visits** with intact motors and a successful first half. Reversing one motor knocked it out of range in 44 of those visits. With feedback the controller recovered in **30/44**. Replaying the intact commands after the same exit recovered in **1/44**. Swapping the motor destinations gave **25 versus 3 recoveries in 34 exits**.

This exploratory development screen tests whether continuing to respond after a deviation helps more than following an old command sequence. The three frozen controllers often recovered after reversals and swaps. The comparison cannot tell whether they inferred the wiring, which feedback signals mattered, or whether the response would persist in another visit.

## What counts as a recovery?

Each visit lasts eight seconds. A successful first half requires every 40 ms sample from 3.04 through 4.00 s to put the tip within 0.10 arm lengths of the target. An exit is any sample over 0.10 from 4.04 through 8.00 s, even a single tick. A final hold requires all 25 samples from 7.04 through 8.00 s within range. A recovery requires both an exit and a final hold.

| Starts | Visits | Successful first half | Failed | By fit (1240 / 1241 / 1242) | Distinct starts with success | Success % |
|---|---:|---:|---:|---:|---:|---:|
| Challenge | 240 | 190 | 50 | 66 / 61 / 63 | 76/80 | 79.17 [72.50, 85.00] |
| Ordinary | 240 | 207 | 33 | 68 / 71 / 68 | 78/80 | 86.25 [80.83, 91.25] |

All visits remain in the archive. The following comparisons condition on first-half success, measured before any intervention. Brackets give pointwise 95% bootstrap intervals. Differences in hold or recovery rates use percentage points (pp). A dash marks an empty comparison.

## What happened after the same deviation?

The active controller keeps receiving fresh readings and reward. Its paired control issues exactly the same commands through that visit’s first exit. Starting on the next tick, it uses open-loop commands from the intact visit at the same clock times. Both branches retain the changed motors, identical state at the exit, the command in flight and the same time to recover. After a wiring change the intact tape comes from a different trajectory. This measures ongoing control against that fallback and cannot separate new feedback from the resulting command differences.

Even with intact motors, 60 of 190 challenge visits left the target. To isolate departures absent under intact delivery, the next table restricts the comparison to the 130 challenge and 168 ordinary visits that never left with intact motors. Within that subset, each row counts visits that exited under active control with the indicated change. This selection differs for each change.

| Starts | Change | Same exits | Active recovered | Active failed | Replay recovered | Replay failed | Active − replay (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Challenge | None | 0 | 0 | 0 | 0 | 0 | — |
| Challenge | Reverse one | 44 | 30 | 14 | 1 | 43 | +65.91 [+51.22, +80.00] |
| Challenge | Swap | 34 | 25 | 9 | 3 | 31 | +64.71 [+46.15, +82.35] |
| Challenge | Half strength | 13 | 3 | 10 | 0 | 13 | +23.08 [+0.00, +50.00] |
| Challenge | Reverse both | 52 | 40 | 12 | 1 | 51 | +75.00 [+62.25, +86.59] |
| Ordinary | None | 0 | 0 | 0 | 0 | 0 | — |
| Ordinary | Reverse one | 48 | 39 | 9 | 3 | 45 | +75.00 [+62.79, +86.36] |
| Ordinary | Swap | 55 | 45 | 10 | 1 | 54 | +80.00 [+68.09, +90.48] |
| Ordinary | Half strength | 19 | 8 | 11 | 1 | 18 | +36.84 [+14.84, +57.14] |
| Ordinary | Reverse both | 77 | 58 | 19 | 5 | 72 | +68.83 [+55.21, +81.11] |

### All active exits, including visits that also left with intact motors

| Starts | Change | Same exits | Active recovered | Active failed | Replay recovered | Replay failed | Active − replay (pp) |
|---|---|---:|---:|---:|---:|---:|---:|
| Challenge | None | 60 | 23 | 37 | 23 | 37 | +0.00 [+0.00, +0.00] |
| Challenge | Reverse one | 65 | 44 | 21 | 2 | 63 | +64.62 [+52.94, +75.93] |
| Challenge | Swap | 66 | 42 | 24 | 4 | 62 | +57.58 [+44.72, +70.28] |
| Challenge | Half strength | 65 | 27 | 38 | 10 | 55 | +26.15 [+16.18, +36.74] |
| Challenge | Reverse both | 82 | 58 | 24 | 2 | 80 | +68.29 [+56.06, +79.07] |
| Ordinary | None | 39 | 17 | 22 | 17 | 22 | +0.00 [+0.00, +0.00] |
| Ordinary | Reverse one | 63 | 51 | 12 | 3 | 60 | +76.19 [+65.22, +86.89] |
| Ordinary | Swap | 76 | 58 | 18 | 1 | 75 | +75.00 [+63.77, +85.33] |
| Ordinary | Half strength | 52 | 26 | 26 | 5 | 47 | +40.38 [+25.63, +54.73] |
| Ordinary | Reverse both | 100 | 74 | 26 | 6 | 94 | +68.00 [+56.38, +78.43] |

## What if replay starts at the switch?

Here the control starts its intact command sequence at 4.00 s, before any deviation. This comparison includes both prevention and recovery. Each row uses every successful first half in its panel. Never left counts uninterrupted active holds. Active final adds recoveries. Late distance averages the last second for active (A) and replay (R), including failures.

| Starts | Change | Never left | Active final | Replay final | Active − replay (pp) | Late distance A / R |
|---|---|---:|---:|---:|---:|---:|
| Challenge | None | 130 | 153 | 153 | +0.00 [+0.00, +0.00] | 0.045 / 0.045 |
| Challenge | Reverse one | 125 | 169 | 130 | +20.53 [+12.50, +28.72] | 0.025 / 0.089 |
| Challenge | Swap | 124 | 166 | 126 | +21.05 [+13.56, +28.86] | 0.030 / 0.100 |
| Challenge | Half strength | 125 | 152 | 155 | -1.58 [-7.45, +4.12] | 0.042 / 0.046 |
| Challenge | Reverse both | 108 | 166 | 148 | +9.47 [+2.22, +16.58] | 0.029 / 0.064 |
| Ordinary | None | 168 | 185 | 185 | +0.00 [+0.00, +0.00] | 0.031 / 0.031 |
| Ordinary | Reverse one | 144 | 195 | 123 | +34.78 [+26.39, +42.99] | 0.022 / 0.162 |
| Ordinary | Swap | 131 | 189 | 119 | +33.82 [+25.91, +41.72] | 0.023 / 0.178 |
| Ordinary | Half strength | 155 | 181 | 164 | +8.21 [+2.82, +13.60] | 0.032 / 0.058 |
| Ordinary | Reverse both | 107 | 181 | 146 | +16.91 [+8.10, +25.46] | 0.025 / 0.082 |

Halving one motor on the challenge gave 152 active versus 155 replay holds out of 190. The interval spans zero. Better recovery on selected exits did not establish an overall advantage here. Reversing both motors is a severity check. The size of an intervention alone does not determine how often the controller leaves the target.

## How long did recovery take?

For active recoveries, time runs from the first exit or the 4.00 s switch to the 25th sample of the final uninterrupted run in range. Repeated exits restart the one-second check. These retrospective means omit failures at 8.00 s and favor earlier, successful exits. Seconds outside averages time beyond the radius over every successful first half, including failures and zeroes.

| Starts | Change | Recovered / exited | Recovery % | Seconds from exit | From switch | Seconds outside |
|---|---|---:|---:|---:|---:|---:|
| Challenge | None | 23/60 | 38.33 [25.85, 51.79] | 1.55 [1.40, 1.72] | 2.92 | 0.30 |
| Challenge | Reverse one | 44/65 | 67.69 [57.41, 77.78] | 1.43 [1.30, 1.59] | 2.24 | 0.16 |
| Challenge | Swap | 42/66 | 63.64 [52.38, 74.63] | 1.42 [1.29, 1.56] | 2.31 | 0.22 |
| Challenge | Half strength | 27/65 | 41.54 [30.54, 53.23] | 1.69 [1.53, 1.86] | 3.03 | 0.31 |
| Challenge | Reverse both | 58/82 | 70.73 [59.72, 80.77] | 1.34 [1.24, 1.47] | 2.10 | 0.26 |
| Ordinary | None | 17/39 | 43.59 [28.89, 58.97] | 1.55 [1.30, 1.86] | 3.08 | 0.12 |
| Ordinary | Reverse one | 51/63 | 80.95 [71.19, 90.32] | 1.42 [1.29, 1.56] | 2.17 | 0.11 |
| Ordinary | Swap | 58/76 | 76.32 [65.38, 86.44] | 1.42 [1.31, 1.54] | 2.42 | 0.17 |
| Ordinary | Half strength | 26/52 | 50.00 [36.84, 62.92] | 1.53 [1.34, 1.76] | 2.95 | 0.14 |
| Ordinary | Reverse both | 74/100 | 74.00 [64.04, 83.16] | 1.41 [1.29, 1.53] | 1.94 | 0.23 |

## How the screen was run

A fresh CPU LinkWorld pool of 4,096 starts used Torch seed 4909100. Ordinary starts were rows 0–79 without filtering. Moving one joint alone from the initial pose traces a circle. The challenge took the first 80 later rows where the target missed both such circles by over 0.15. Across the pool 523 qualified. Selected challenge rows ran from 94 to 716. Both angles must change to get within 0.10, though drag can move an unpowered joint. This filter favors harder geometry.

Mean initial distances were 0.515 ordinary and 0.685 challenge. Mean one-joint bounds were 0.076 and 0.222. We suppressed 39 and 34 native events before the first tick. NumPy seed 4929100 selected one raw port per start for reversal or halving, shared across fits and changes. Port 1 was selected on 40 and 48 starts.

Longer online denotes the prior training stage. Weights stay frozen. Rhythm processes six anonymous readings and previous reward and issues two motor commands every 40 ms, forcing the second pass of each 80 ms cycle. Exploration uses seed 4919100 plus pool row. Only recurrent state evolves. The controller receives no event cue, wiring labels or privileged simulator state.

Each fit runs one common 100-tick prefix. At 4.00 s each branch inherits the same angles, velocities, filtered drives, command queue, feedback, observation history and recurrent state. Permanent changes act after raw-port delay and before rotor filtering, with no impulse or pose jump. Replay verifies equal first commands, exploration draws, first-step distances, intact distances and rewards, and identical distances through the first active exit for the delayed replay.

Each panel uses 8,192 resamples of 80 starts with replacement (NumPy seed 4939100). Resampling keeps all three fits and conditions together and recomputes conditional denominators. Empty resamples are omitted. Sparse comparisons can be unstable. Intervals condition on these three fits and omit retraining uncertainty and adjustments for multiple comparisons. Repeating this single public screen checks reproducibility and supplies no independent confirmation.

## Sources and reproduction

The archive includes candidate bounds, selected rows, original event times, port choices, starting distances, the last second before the switch, and one out-of-range bit per post-switch tick and branch. Per-visit diagnostics retain late distances, paired distance and reward differences and mean absolute command shift. `summary()` returns all comparisons, per-fit counts and valid resample counts.

| Fit | Longer online checkpoint (SHA-256) |
|---|---|
| 1240 | [`c2b27de0563127688a1ed57594277552f81dac8b0d1e4896f4cdae8967b4b345`](capacity/models/longer-1240-online.npz) |
| 1241 | [`5fd844488af353196c89246b30265d6aa203daf9f892fe113d95f87483e9b788`](capacity/models/longer-1241-online.npz) |
| 1242 | [`b4172deb2ef8691cac0a9f6f88424190e1b07d4fa11c3c0b3337f5e15f2835d9`](capacity/models/longer-1242-online.npz) |

From the repository root, the first command verifies the archive and checkpoints and recomputes the report with NumPy. The second uses the original Torch CPU environment to repeat every visit and compare all stored measurements. Neither needs a local training cache.

```sh
python -m lab.continual.loop.reach_switch
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m lab.continual.loop.reach_switch --replay
```
