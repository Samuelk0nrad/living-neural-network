# Screening 42 controller files with two memory rules

**Keep Adaptive 341 for mean reward.** No combination improved both timing means.
Of the 83 alternatives, 3 beat it with ordinary motors and 1 beat it
with a 40 ms delay. The closest challenger (Adaptive, fit 483) scored
-0.00769 and -0.00804 relative to Adaptive 341, respectively.
The rule stops here. The reserved confirmation starts remain unused.

This [development screen](checkpoint-protocol.md) was fixed at `fee2e34`.
It compares trained files. No weights changed. It leaves the live default
and the conclusions about training methods unchanged.

## Shared comparisons

Each combination used the same 16 starts (88000–88015) on seven equally
weighted bodies at both timings. Each 20 s visit used 250 decisions and
5,000 proposals. That gives 18,816 visits, 4,704,000 decisions and
94,080,000 proposals. No other bodies or goal checks entered the ranking.

| Controller | Ordinary | 40 ms | Ordinary failures | 40 ms failures |
| --- | ---: | ---: | --- | --- |
| Adaptive, fit 341 | +0.03191 | -0.12212 | 203 / 150 / 160 | 199 / 181 / 164 |
| Fixed 8, fit 460 | -0.05394 | -0.20512 | 193 / 165 / 160 | 196 / 189 / 163 |

Failure totals list planar drone crashes, cart falls and quadcopter crashes, in that
order. A single visit can include repeated failures and automatic restarts.

The [published 341 weights](../round-6/ends-4-341.npz) use the
[adaptive 8/16 rule](../round-6/adaptive-choice.md) in this comparison.

## All 84 combinations

The smaller gain is the lower of the two reward differences from Adaptive 341.
Exact ties favor fewer kinds of increased ordinary failures versus Fixed 8, fit 460,
then higher mean across timings, lower training seed and finally Fixed 8.
Ranks use full precision. Adaptive mixes estimates from eight and sixteen
outcomes using recent errors. Both rules use the same eight movements.

| Rank | Fit | Rule | Ordinary | 40 ms | Smaller gain | Ordinary failures | 40 ms failures |
| ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| 1 | 341 | Adaptive | +0.03191 | -0.12212 | +0.00000 | 203 / 150 / 160 | 199 / 181 / 164 |
| 2 | 483 | Adaptive | +0.02422 | -0.13016 | -0.00804 | 199 / 149 / 169 | 196 / 180 / 173 |
| 3 | 489 | Adaptive | +0.02964 | -0.13159 | -0.00947 | 200 / 155 / 167 | 197 / 174 / 170 |
| 4 | 489 | Fixed 8 | +0.01738 | -0.13393 | -0.01453 | 196 / 157 / 161 | 201 / 168 / 167 |
| 5 | 480 | Adaptive | +0.03809 | -0.13723 | -0.01512 | 201 / 153 / 161 | 198 / 188 / 166 |
| 6 | 491 | Adaptive | +0.01519 | -0.12768 | -0.01672 | 197 / 153 / 160 | 196 / 180 / 168 |
| 7 | 520 | Adaptive | +0.01562 | -0.14045 | -0.01833 | 198 / 164 / 170 | 199 / 171 / 171 |
| 8 | 342 | Adaptive | +0.01931 | -0.14080 | -0.01868 | 195 / 151 / 166 | 194 / 175 / 169 |
| 9 | 344 | Fixed 8 | +0.01652 | -0.14269 | -0.02057 | 194 / 151 / 156 | 198 / 177 / 159 |
| 10 | 522 | Adaptive | +0.00995 | -0.14234 | -0.02195 | 191 / 162 / 166 | 199 / 182 / 167 |
| 11 | 485 | Adaptive | +0.03864 | -0.14459 | -0.02247 | 197 / 146 / 161 | 198 / 179 / 168 |
| 12 | 487 | Adaptive | +0.00850 | -0.14265 | -0.02341 | 193 / 162 / 155 | 198 / 191 / 157 |
| 13 | 482 | Adaptive | +0.00823 | -0.13213 | -0.02367 | 199 / 161 / 157 | 196 / 171 / 162 |
| 14 | 527 | Adaptive | +0.00804 | -0.14195 | -0.02387 | 202 / 160 / 164 | 196 / 173 / 166 |
| 15 | 527 | Fixed 8 | +0.01906 | -0.14717 | -0.02505 | 199 / 153 / 159 | 199 / 178 / 163 |
| 16 | 485 | Fixed 8 | +0.00621 | -0.13923 | -0.02569 | 199 / 162 / 161 | 198 / 172 / 162 |
| 17 | 526 | Adaptive | +0.00599 | -0.13485 | -0.02592 | 206 / 164 / 160 | 199 / 179 / 166 |
| 18 | 483 | Fixed 8 | +0.02112 | -0.14837 | -0.02626 | 201 / 146 / 163 | 204 / 169 / 168 |
| 19 | 481 | Fixed 8 | +0.00594 | -0.14844 | -0.02632 | 203 / 173 / 164 | 197 / 189 / 165 |
| 20 | 480 | Fixed 8 | +0.00483 | -0.12126 | -0.02708 | 199 / 169 / 160 | 199 / 190 / 161 |
| 21 | 482 | Fixed 8 | +0.00448 | -0.13952 | -0.02742 | 198 / 161 / 153 | 193 / 170 / 156 |
| 22 | 521 | Adaptive | +0.01413 | -0.15036 | -0.02824 | 196 / 161 / 162 | 196 / 181 / 172 |
| 23 | 341 | Fixed 8 | +0.00332 | -0.14772 | -0.02859 | 197 / 170 / 162 | 198 / 192 / 165 |
| 24 | 522 | Fixed 8 | +0.00857 | -0.15099 | -0.02888 | 199 / 155 / 167 | 193 / 188 / 164 |
| 25 | 464 | Adaptive | +0.02940 | -0.15239 | -0.03028 | 196 / 148 / 167 | 198 / 178 / 171 |
| 26 | 526 | Fixed 8 | +0.00002 | -0.14003 | -0.03188 | 199 / 168 / 156 | 199 / 187 / 163 |
| 27 | 463 | Adaptive | +0.00306 | -0.15432 | -0.03220 | 191 / 163 / 166 | 198 / 182 / 165 |
| 28 | 345 | Adaptive | +0.01132 | -0.15456 | -0.03244 | 202 / 153 / 160 | 195 / 176 / 169 |
| 29 | 468 | Adaptive | -0.00064 | -0.15196 | -0.03254 | 196 / 166 / 168 | 195 / 189 / 170 |
| 30 | 488 | Adaptive | +0.01018 | -0.15478 | -0.03266 | 206 / 160 / 161 | 198 / 184 / 163 |
| 31 | 490 | Adaptive | +0.01077 | -0.15494 | -0.03282 | 200 / 158 / 163 | 200 / 175 / 165 |
| 32 | 464 | Fixed 8 | +0.01603 | -0.15548 | -0.03336 | 198 / 145 / 156 | 198 / 173 / 162 |
| 33 | 530 | Adaptive | -0.00264 | -0.14883 | -0.03455 | 199 / 165 / 167 | 192 / 186 / 169 |
| 34 | 340 | Adaptive | +0.00231 | -0.15776 | -0.03564 | 202 / 179 / 165 | 196 / 188 / 169 |
| 35 | 481 | Adaptive | +0.03731 | -0.15896 | -0.03685 | 204 / 159 / 165 | 198 / 187 / 171 |
| 36 | 530 | Fixed 8 | +0.00211 | -0.15900 | -0.03689 | 201 / 154 / 165 | 198 / 184 / 166 |
| 37 | 531 | Fixed 8 | +0.01012 | -0.15986 | -0.03774 | 197 / 163 / 160 | 196 / 165 / 164 |
| 38 | 531 | Adaptive | +0.02339 | -0.15994 | -0.03782 | 196 / 162 / 161 | 193 / 177 / 168 |
| 39 | 529 | Adaptive | +0.00091 | -0.16009 | -0.03797 | 199 / 180 / 165 | 194 / 182 / 171 |
| 40 | 520 | Fixed 8 | +0.00628 | -0.16032 | -0.03820 | 203 / 153 / 165 | 192 / 175 / 162 |
| 41 | 524 | Adaptive | +0.00682 | -0.16038 | -0.03827 | 203 / 162 / 159 | 194 / 182 / 168 |
| 42 | 467 | Adaptive | -0.00465 | -0.16039 | -0.03828 | 198 / 175 / 162 | 193 / 197 / 169 |
| 43 | 465 | Adaptive | -0.00656 | -0.15503 | -0.03847 | 199 / 157 / 165 | 200 / 168 / 166 |
| 44 | 491 | Fixed 8 | +0.00208 | -0.16158 | -0.03947 | 197 / 164 / 163 | 199 / 186 / 166 |
| 45 | 342 | Fixed 8 | -0.00757 | -0.14039 | -0.03947 | 201 / 161 / 164 | 201 / 168 / 169 |
| 46 | 484 | Adaptive | +0.01207 | -0.16369 | -0.04158 | 195 / 152 / 165 | 201 / 189 / 167 |
| 47 | 528 | Adaptive | +0.01303 | -0.16388 | -0.04176 | 201 / 156 / 167 | 196 / 178 / 173 |
| 48 | 465 | Fixed 8 | -0.00539 | -0.16445 | -0.04233 | 200 / 152 / 158 | 204 / 173 / 165 |
| 49 | 471 | Adaptive | -0.01058 | -0.14025 | -0.04249 | 193 / 158 / 165 | 194 / 173 / 169 |
| 50 | 524 | Fixed 8 | -0.00768 | -0.16496 | -0.04284 | 196 / 156 / 156 | 194 / 182 / 162 |
| 51 | 344 | Adaptive | +0.03001 | -0.16515 | -0.04303 | 194 / 152 / 158 | 195 / 187 / 165 |
| 52 | 487 | Fixed 8 | -0.01010 | -0.16568 | -0.04356 | 195 / 168 / 151 | 197 / 194 / 161 |
| 53 | 468 | Fixed 8 | -0.01275 | -0.15579 | -0.04466 | 204 / 157 / 167 | 199 / 182 / 170 |
| 54 | 488 | Fixed 8 | +0.01229 | -0.16765 | -0.04553 | 202 / 157 / 159 | 199 / 186 / 168 |
| 55 | 528 | Fixed 8 | +0.00614 | -0.16842 | -0.04631 | 200 / 147 / 167 | 199 / 176 / 166 |
| 56 | 461 | Adaptive | -0.01451 | -0.15762 | -0.04642 | 195 / 164 / 162 | 194 / 177 / 167 |
| 57 | 529 | Fixed 8 | -0.01511 | -0.14976 | -0.04702 | 202 / 186 / 158 | 199 / 185 / 168 |
| 58 | 340 | Fixed 8 | -0.01551 | -0.15171 | -0.04742 | 197 / 173 / 157 | 197 / 178 / 165 |
| 59 | 490 | Fixed 8 | +0.01612 | -0.16972 | -0.04760 | 199 / 149 / 160 | 199 / 183 / 168 |
| 60 | 521 | Fixed 8 | -0.00238 | -0.16981 | -0.04769 | 197 / 159 / 158 | 199 / 181 / 169 |
| 61 | 463 | Fixed 8 | -0.00947 | -0.17222 | -0.05011 | 193 / 164 / 162 | 199 / 186 / 171 |
| 62 | 469 | Fixed 8 | -0.01990 | -0.16800 | -0.05180 | 199 / 176 / 162 | 196 / 179 / 167 |
| 63 | 471 | Fixed 8 | -0.02040 | -0.15755 | -0.05231 | 200 / 160 / 161 | 193 / 170 / 168 |
| 64 | 470 | Fixed 8 | -0.02126 | -0.16296 | -0.05317 | 206 / 167 / 162 | 198 / 181 / 169 |
| 65 | 467 | Fixed 8 | -0.00535 | -0.17597 | -0.05386 | 203 / 167 / 159 | 195 / 194 / 161 |
| 66 | 484 | Fixed 8 | +0.00393 | -0.17663 | -0.05452 | 201 / 160 / 159 | 200 / 181 / 166 |
| 67 | 523 | Adaptive | -0.02290 | -0.16901 | -0.05481 | 195 / 159 / 167 | 198 / 179 / 167 |
| 68 | 345 | Fixed 8 | -0.00785 | -0.17743 | -0.05531 | 200 / 155 / 161 | 198 / 173 / 168 |
| 69 | 486 | Adaptive | +0.01371 | -0.18131 | -0.05919 | 198 / 167 / 164 | 196 / 187 / 172 |
| 70 | 523 | Fixed 8 | -0.01548 | -0.18169 | -0.05958 | 196 / 148 / 161 | 191 / 171 / 167 |
| 71 | 469 | Adaptive | -0.01332 | -0.18216 | -0.06004 | 201 / 168 / 165 | 198 / 184 / 173 |
| 72 | 470 | Adaptive | -0.01032 | -0.18361 | -0.06149 | 203 / 168 / 161 | 196 / 179 / 168 |
| 73 | 461 | Fixed 8 | -0.03189 | -0.17132 | -0.06380 | 199 / 164 / 159 | 193 / 184 / 162 |
| 74 | 343 | Adaptive | -0.01299 | -0.18622 | -0.06410 | 197 / 170 / 168 | 201 / 195 / 172 |
| 75 | 486 | Fixed 8 | -0.00307 | -0.18805 | -0.06593 | 198 / 162 / 163 | 197 / 193 / 168 |
| 76 | 343 | Fixed 8 | -0.03553 | -0.16719 | -0.06744 | 199 / 186 / 164 | 195 / 190 / 168 |
| 77 | 466 | Adaptive | -0.00918 | -0.19232 | -0.07020 | 201 / 167 / 166 | 197 / 185 / 168 |
| 78 | 466 | Fixed 8 | -0.01018 | -0.19322 | -0.07110 | 201 / 169 / 165 | 197 / 186 / 170 |
| 79 | 460 | Adaptive | -0.03629 | -0.19813 | -0.07602 | 195 / 153 / 161 | 199 / 194 / 168 |
| 80 | 460 | Fixed 8 | -0.05394 | -0.20512 | -0.08585 | 193 / 165 / 160 | 196 / 189 / 163 |
| 81 | 525 | Fixed 8 | -0.05745 | -0.20964 | -0.08935 | 202 / 174 / 156 | 195 / 190 / 159 |
| 82 | 525 | Adaptive | -0.04366 | -0.21783 | -0.09571 | 196 / 164 / 160 | 197 / 196 / 163 |
| 83 | 462 | Adaptive | -0.09461 | -0.24364 | -0.12652 | 203 / 162 / 159 | 195 / 201 / 159 |
| 84 | 462 | Fixed 8 | -0.10980 | -0.25238 | -0.14171 | 194 / 179 / 157 | 203 / 188 / 154 |

## Verify the files and ranking

Controller file for Adaptive, fit 341 under `lab/.cache/r6`

`latency-selection/ends-4-341.npz`

SHA-256 `b8b628fa8778b0ca329be925d2dc8e05cae639bac6d555b9ebb389ba14c2a7d5`

All six development files and twelve history files matched the saved
[training](../round-6/data/current-budget.json) and [history](../round-6/data/history-check.json)
digests. Files 341 and 460 also matched the published weights. The 36 files
in the control, motion and history reproduction folders matched the separate
original archives byte for byte. The validator checks the complete ordered
list of file identities without requiring those archives.

Each [saved record](data/checkpoints.json) identifies one training seed,
start and file digest. Index `pair` by rule, then timing, in the orders given
in the file. Each entry contains seven full-precision mean rewards and three
integer failure counts in the declared body and failure orders.

To check the saved [ranking](../../lab/continual/attention/checkpoint_choice.py), run

```sh
.venv/bin/python -m lab.continual.attention.checkpoint_choice --check
.venv/bin/python -m unittest lab.tests.test_attention_checkpoints
```

To rerun the [screen](../../lab/continual/attention/checkpoints.py) with the
[Round 6 archives](../round-6/reproduce.md) at the paths in `files` under `lab/.cache/r6`, run

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
nice -n 12 .venv/bin/python -m lab.continual.attention.checkpoints --jobs 10 --output research/round-7/data/checkpoints.json
.venv/bin/python -m lab.continual.attention.checkpoint_choice
```
