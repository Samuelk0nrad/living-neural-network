# What improved under the same GPU time budget?

**12 of 12 settings** had median training times within
five percent of the four-second target. The [design](compute-protocol.md)
was fixed at `9a4be50`. Each uses the 32,768 generated visits, 256
pairs per batch and Adaptive 8/16. Training uses the exact prefix of
its [full schedule](scale.md). The number of updates changes with cost.
The controller still makes a new decision every 80 ms.

## Control after approximately four GPU seconds

Each score gives the same weight to each of seven bodies. Each of six
trained files controls the same four starts with ordinary motors and
with 40 ms of additional motor delay. Each failure column counts planar
crashes, cart falls and quad crashes over 24 starts per body. A single
start may include several failures. Higher reward is better.

| Setting | Weights | Updates | Seconds | Range | Matched | Ordinary | 40 ms | Failures | With delay |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| small-original | 4,058 | 7,552 | 4.009 | 4.003–4.029 | Yes | +0.07576 | -0.05188 | 296 / 246 / 247 | 295 / 268 / 254 |
| small-attention | 4,073 | 4,048 | 4.005 | 4.002–4.011 | Yes | +0.08761 | -0.02834 | 298 / 236 / 241 | 301 / 290 / 254 |
| small-signed | 4,073 | 4,064 | 4.016 | 4.008–4.030 | Yes | +0.07818 | -0.01171 | 298 / 235 / 251 | 298 / 278 / 253 |
| medium-original | 49,818 | 6,624 | 4.012 | 3.998–4.032 | Yes | +0.09156 | -0.02056 | 293 / 246 / 247 | 301 / 270 / 255 |
| medium-attention | 49,913 | 3,952 | 4.015 | 4.006–4.024 | Yes | +0.08016 | -0.01519 | 297 / 255 / 246 | 297 / 284 / 255 |
| medium-signed | 49,913 | 3,952 | 4.013 | 4.008–4.023 | Yes | +0.05834 | -0.01854 | 298 / 258 / 244 | 297 / 297 / 255 |
| large-original | 277,818 | 5,024 | 3.995 | 3.992–4.011 | Yes | +0.05839 | -0.05091 | 297 / 241 / 253 | 284 / 275 / 257 |
| large-attention | 276,602 | 3,184 | 4.003 | 3.989–4.009 | Yes | +0.05945 | -0.01532 | 299 / 258 / 241 | 302 / 279 / 253 |
| large-signed | 276,602 | 3,200 | 4.013 | 4.004–4.017 | Yes | +0.03775 | +0.00167 | 300 / 264 / 247 | 301 / 279 / 252 |
| largest-original | 1,079,610 | 3,184 | 4.023 | 4.016–4.034 | Yes | +0.04219 | -0.03429 | 293 / 256 / 244 | 300 / 279 / 254 |
| largest-attention | 1,075,130 | 2,208 | 3.992 | 3.982–3.998 | Yes | +0.02291 | -0.02465 | 299 / 268 / 245 | 299 / 277 / 252 |
| largest-signed | 1,075,130 | 2,224 | 4.012 | 4.001–4.029 | Yes | +0.02100 | -0.05196 | 291 / 267 / 243 | 297 / 289 / 254 |

## Does more capacity help at matched cost?

Each row subtracts the smallest model with the same motion rule.
Wins count positive changes among six pairs at each motor timing. The
final columns use the separate goal tests with ordinary motors.

| Setting | Compared with | Ordinary | 40 ms | Wins | Ring benefit | Reversal | Moving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| medium-original | small-original | +0.01580 | +0.03132 | 5 / 5 | +0.00272 | -0.04763 | -0.02316 |
| medium-attention | small-attention | -0.00745 | +0.01315 | 3 / 4 | +0.00985 | +0.01444 | +0.03123 |
| medium-signed | small-signed | -0.01984 | -0.00683 | 2 / 3 | +0.01700 | -0.00501 | -0.00213 |
| large-original | small-original | -0.01737 | +0.00097 | 1 / 3 | -0.04674 | -0.07005 | -0.02205 |
| large-attention | small-attention | -0.02817 | +0.01302 | 1 / 4 | -0.01282 | -0.02723 | -0.00300 |
| large-signed | small-signed | -0.04043 | +0.01338 | 0 / 3 | -0.03776 | -0.05932 | +0.01041 |
| largest-original | small-original | -0.03357 | +0.01758 | 1 / 4 | -0.06973 | -0.09272 | -0.08871 |
| largest-attention | small-attention | -0.06470 | +0.00369 | 1 / 4 | -0.05139 | -0.05580 | +0.01321 |
| largest-signed | small-signed | -0.05718 | -0.04025 | 0 / 1 | -0.10743 | -0.09275 | -0.03600 |

## Does retrieval help at matched cost?

Each row subtracts the original network with the same parameter budget.
Wins count positive changes among six pairs at each motor timing. The
final columns use the separate goal tests with ordinary motors.

| Setting | Compared with | Ordinary | 40 ms | Wins | Ring benefit | Reversal | Moving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small-attention | small-original | +0.01185 | +0.02354 | 5 / 5 | +0.01006 | -0.04126 | -0.07694 |
| small-signed | small-original | +0.00242 | +0.04016 | 3 / 6 | +0.00507 | -0.01145 | -0.03496 |
| medium-attention | medium-original | -0.01140 | +0.00537 | 3 / 4 | +0.01719 | +0.02081 | -0.02255 |
| medium-signed | medium-original | -0.03322 | +0.00201 | 0 / 3 | +0.01935 | +0.03117 | -0.01393 |
| large-attention | large-original | +0.00105 | +0.03560 | 2 / 4 | +0.04398 | +0.00156 | -0.05789 |
| large-signed | large-original | -0.02064 | +0.05258 | 1 / 5 | +0.01405 | -0.00071 | -0.00250 |
| largest-attention | largest-original | -0.01928 | +0.00964 | 1 / 3 | +0.02839 | -0.00435 | +0.02497 |
| largest-signed | largest-original | -0.02119 | -0.01766 | 2 / 2 | -0.03263 | -0.01149 | +0.01775 |

## What did the remaining updates contribute?

For each setting, subtract the four-second score from the full 8,192-update score.
Wins count positive changes among six pairs at each motor timing. The
final columns use the separate goal tests with ordinary motors.

| Setting | Compared with | Ordinary | 40 ms | Wins | Ring benefit | Reversal | Moving |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| small-original | Shorter run | +0.01393 | -0.00006 | 3 / 5 | +0.02162 | -0.03112 | -0.02705 |
| small-attention | Shorter run | -0.01799 | +0.02481 | 1 / 5 | +0.06642 | +0.06267 | +0.06906 |
| small-signed | Shorter run | -0.00221 | +0.03065 | 2 / 6 | +0.07164 | +0.00272 | +0.04379 |
| medium-original | Shorter run | -0.01997 | -0.01999 | 2 / 2 | +0.02348 | +0.01729 | -0.01302 |
| medium-attention | Shorter run | -0.01900 | +0.01713 | 2 / 4 | +0.07439 | +0.02186 | +0.03708 |
| medium-signed | Shorter run | +0.01664 | +0.01258 | 4 / 3 | +0.06422 | +0.02649 | +0.05230 |
| large-original | Shorter run | +0.02603 | +0.05209 | 5 / 6 | +0.04182 | +0.02587 | -0.01976 |
| large-attention | Shorter run | +0.00181 | +0.00892 | 2 / 4 | +0.02816 | +0.05307 | +0.05078 |
| large-signed | Shorter run | +0.02378 | +0.00560 | 4 / 4 | +0.05684 | +0.06182 | -0.01497 |
| largest-original | Shorter run | -0.00815 | -0.03632 | 4 / 3 | +0.04144 | +0.04322 | -0.00140 |
| largest-attention | Shorter run | +0.01610 | +0.00722 | 3 / 3 | +0.08472 | +0.09265 | +0.01033 |
| largest-signed | Shorter run | +0.01227 | +0.02732 | 2 / 5 | +0.16159 | +0.09053 | +0.06559 |

## Limits

Training time includes replaying the optimizer and exporting its final
parameters. Simulation, graph preparation and testing are separate.
A time limit on this GPU does not equalize arithmetic operations,
energy or inference cost. This diagnostic cannot nominate a model.
All six training seeds and 24 starts were used in earlier development.

[Training and timing records](data/compute.json) · [Reproduction](reproduce.md)
