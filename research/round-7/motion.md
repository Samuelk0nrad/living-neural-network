# Can the motion predictor learn from earlier commands?

**Keep the existing controllers.** No new motion model passed both development comparisons.
The [rule and architecture](motion-protocol.md) were fixed at `a96d59c`.
These are six reused development fits per setting. The two references
reproduced the twelve earlier original and wide networks weight for
weight, and every [archived visit](../round-6/refinements.md) matched.

## What changed when the model controlled a body?

The ordinary and 40 ms columns show mean reward. Higher is better.
Each mean gives equal weight to seven bodies on four paired starts per
fit. Other columns show the benefit of correct goal feedback on the ring,
reward after a goal reversal and reward with a moving goal. Failures count
all ordinary planar crashes, cart falls and quad crashes over 24 visits
per body. A single visit can include multiple restarts.

| Predictor | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Adaptive 8/16 | +0.05919 | -0.07408 | +0.85979 | +0.39925 | +0.37103 | 300 / 237 / 243 |
| Original | +0.05141 | -0.09107 | +0.69261 | +0.26288 | +0.41456 | 294 / 235 / 240 |
| Attention | +0.03921 | -0.06147 | +0.72743 | +0.28683 | +0.42114 | 296 / 263 / 239 |
| Signed | +0.06035 | -0.01106 | +0.76739 | +0.27673 | +0.42846 | 300 / 261 / 246 |
| Wide | +0.04116 | -0.11393 | +0.68028 | +0.28335 | +0.40942 | 298 / 245 / 241 |
| Wide attention | +0.03719 | -0.04457 | +0.74656 | +0.30274 | +0.39763 | 300 / 243 / 240 |
| Wide signed | +0.05560 | -0.03340 | +0.75954 | +0.27325 | +0.36947 | 305 / 251 / 235 |
| Long visits, original | -0.00072 | -0.12172 | +0.74097 | +0.25879 | +0.39828 | 299 / 267 / 235 |
| Long visits, attention 8 | +0.00234 | -0.05331 | +0.77209 | +0.29168 | +0.44605 | 304 / 268 / 238 |
| Long visits, attention 32 | -0.06345 | -0.17854 | +0.86729 | +0.36606 | +0.44274 | 284 / 242 / 248 |
| Long visits, signed 8 | +0.00265 | -0.04887 | +0.79314 | +0.32097 | +0.42558 | 301 / 270 / 236 |
| Long visits, signed 32 | -0.07284 | -0.18829 | +0.82216 | +0.34714 | +0.45429 | 289 / 234 / 243 |

## Which part made a difference?

Each comparison subtracts the second model from the first using
the same six training seeds. Wins count positive paired changes for
ordinary and delayed motors respectively. Increasing the visit length
changes the data. Only the 32 versus 8 comparisons on the same long
visits isolate the effect of reading more history. All predictors
still plan two commands ahead and use eight outcomes for reward.
Adaptive uses the original weights with its existing feedback rule.

| Model | Compared with | Ordinary | 40 ms | Wins |
| --- | --- | ---: | ---: | ---: |
| Attention | Original | -0.01220 | +0.02959 | 1 / 3 |
| Signed | Original | +0.00894 | +0.08001 | 4 / 6 |
| Signed | Attention | +0.02113 | +0.05041 | 5 / 5 |
| Wide | Original | -0.01024 | -0.02286 | 2 / 2 |
| Wide attention | Wide | -0.00398 | +0.06936 | 3 / 5 |
| Wide signed | Wide | +0.01444 | +0.08053 | 4 / 6 |
| Wide signed | Wide attention | +0.01841 | +0.01117 | 5 / 3 |
| Wide attention | Attention | -0.00203 | +0.01691 | 4 / 5 |
| Wide signed | Signed | -0.00474 | -0.02234 | 2 / 2 |
| Long visits, original | Original | -0.05213 | -0.03065 | 0 / 1 |
| Long visits, attention 8 | Attention | -0.03687 | +0.00817 | 0 / 3 |
| Long visits, signed 8 | Signed | -0.05769 | -0.03781 | 1 / 2 |
| Long visits, attention 32 | Long visits, attention 8 | -0.06579 | -0.12523 | 0 / 0 |
| Long visits, signed 32 | Long visits, signed 8 | -0.07549 | -0.13942 | 0 / 0 |
| Long visits, attention 32 | Long visits, original | -0.06274 | -0.05682 | 1 / 0 |
| Long visits, signed 32 | Long visits, original | -0.07212 | -0.06658 | 1 / 1 |
| Long visits, signed 32 | Long visits, attention 32 | -0.00938 | -0.00975 | 2 / 3 |

## Selection against Fixed 8

Minimum is the worst combined change when omitting any one body.
A loss means that at least five of six fits and the mean got worse
on an ordinary body or goal check. Negative failure changes are better.

| Predictor | Ordinary | 40 ms | Wins | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Attention | -0.01220 | +0.02959 | 1 / 3 | -0.02388 | +2 / +28 / -1 | +6 / +22 / -5 | Cart and pole, Tracker |
| Signed | +0.00894 | +0.08001 | 4 / 6 | +0.00069 | +6 / +26 / +6 | +4 / +15 / -5 | Reaching arm, Cart and pole |
| Wide | -0.01024 | -0.02286 | 2 / 2 | -0.02240 | +4 / +10 / +1 | +3 / +19 / +0 | moving, moving_benefit |
| Wide attention | -0.01422 | +0.04650 | 2 / 5 | -0.02324 | +6 / +8 / +0 | +8 / +20 / -2 | None |
| Wide signed | +0.00419 | +0.05767 | 3 / 6 | -0.01012 | +11 / +16 / -5 | +15 / +18 / -4 | Reaching arm, Cart and pole, moving, moving_benefit |
| Long visits, original | -0.05213 | -0.03065 | 0 / 1 | -0.05265 | +5 / +32 / -5 | +5 / +7 / -13 | Telescoping arm, Reaching arm, Cart and pole, Tracker |
| Long visits, attention 8 | -0.04907 | +0.03776 | 0 / 6 | -0.03460 | +10 / +33 / -2 | +13 / +15 / -3 | Reaching arm, Cart and pole, Tracker |
| Long visits, attention 32 | -0.11486 | -0.08747 | 0 / 0 | -0.11845 | -10 / +7 / +8 | +1 / -5 / -1 | Reaching arm, Tracker, Rover |
| Long visits, signed 8 | -0.04875 | +0.04219 | 0 / 5 | -0.04033 | +7 / +35 / -4 | +10 / +25 / -5 | Reaching arm, Cart and pole, Tracker, moving_benefit |
| Long visits, signed 32 | -0.12424 | -0.09723 | 0 / 1 | -0.13731 | -5 / -1 / +3 | +2 / -8 / -1 | Reaching arm, Tracker, Quadcopter, Rover |

## Selection against Adaptive 8/16

Minimum is the worst combined change when omitting any one body.
A loss means that at least five of six fits and the mean got worse
on an ordinary body or goal check. Negative failure changes are better.

| Predictor | Ordinary | 40 ms | Wins | Minimum | Failure changes | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Attention | -0.01997 | +0.01261 | 1 / 3 | -0.03102 | -4 / +26 / -4 | +5 / +25 / -9 | Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal |
| Signed | +0.00116 | +0.06302 | 3 / 6 | -0.00644 | +0 / +24 / +3 | +3 / +18 / -9 | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Wide | -0.01802 | -0.03985 | 2 / 1 | -0.03487 | -2 / +8 / -2 | +2 / +22 / -4 | Telescoping arm, Reaching arm, Tracker, Ring, Ring feedback benefit, After reversal |
| Wide attention | -0.02200 | +0.02951 | 1 / 4 | -0.03038 | +0 / +6 / -3 | +7 / +23 / -6 | Reaching arm, Ring, Ring feedback benefit, After reversal |
| Wide signed | -0.00359 | +0.04068 | 3 / 5 | -0.01725 | +5 / +14 / -8 | +14 / +21 / -8 | Reaching arm, Cart and pole, Ring, Ring feedback benefit, After reversal |
| Long visits, original | -0.05990 | -0.04763 | 0 / 0 | -0.06792 | -1 / +30 / -8 | +4 / +10 / -17 | Telescoping arm, Reaching arm, Cart and pole, Tracker, Ring, Ring feedback benefit, After reversal |
| Long visits, attention 8 | -0.05684 | +0.02078 | 0 / 4 | -0.04174 | +4 / +31 / -5 | +12 / +18 / -7 | Reaching arm, Cart and pole, Ring, After reversal |
| Long visits, attention 32 | -0.12264 | -0.10446 | 0 / 0 | -0.13389 | -16 / +5 / +5 | +0 / -2 / -5 | Telescoping arm, Reaching arm, Tracker, Rover, After reversal |
| Long visits, signed 8 | -0.05653 | +0.02521 | 0 / 4 | -0.04746 | +1 / +33 / -7 | +9 / +28 / -9 | Reaching arm, Cart and pole, Tracker, Rover, Ring, Ring feedback benefit, After reversal |
| Long visits, signed 32 | -0.13202 | -0.11421 | 0 / 0 | -0.14515 | -11 / -3 / +0 | +1 / -5 / -5 | Reaching arm, Tracker, Rover, Ring, After reversal |

## Ordinary motors on individual bodies

Each cell shows the change in mean reward from Adaptive 8/16.

| Predictor | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | -0.0419 | -0.0265 | -0.0005 | +0.0115 | +0.0007 | +0.0042 | -0.0019 |
| Attention | +0.0075 | -0.0375 | +0.0022 | -0.0967 | -0.0109 | +0.0019 | -0.0062 |
| Signed | +0.0706 | -0.0576 | -0.0013 | -0.0834 | -0.0123 | -0.0037 | +0.0958 |
| Wide | -0.0556 | -0.0577 | +0.0031 | -0.0467 | -0.0283 | +0.0049 | +0.0541 |
| Wide attention | +0.0314 | -0.0580 | -0.0006 | -0.0231 | -0.0221 | +0.0182 | -0.0998 |
| Wide signed | +0.0514 | -0.0998 | -0.0021 | -0.0424 | +0.0045 | +0.0106 | +0.0527 |
| Long visits, original | -0.1635 | -0.1072 | -0.0015 | -0.1244 | -0.0560 | +0.0224 | +0.0110 |
| Long visits, attention 8 | -0.0383 | -0.1745 | -0.0013 | -0.1321 | -0.0385 | +0.0072 | -0.0204 |
| Long visits, attention 32 | -0.1738 | -0.1816 | +0.0094 | -0.0237 | -0.0735 | -0.0190 | -0.3962 |
| Long visits, signed 8 | -0.0058 | -0.1356 | +0.0002 | -0.1381 | -0.0440 | +0.0101 | -0.0826 |
| Long visits, signed 32 | -0.1204 | -0.1615 | +0.0095 | +0.0023 | -0.1622 | -0.0080 | -0.4839 |

## 40 ms delay on individual bodies

Each cell shows the change in mean reward from Adaptive 8/16.

| Predictor | Telescoping arm | Reaching arm | Planar drone | Cart and pole | Tracker | Quadcopter | Rover |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | -0.0458 | -0.0458 | +0.0125 | -0.0134 | -0.0104 | +0.0058 | -0.0218 |
| Attention | +0.3132 | -0.0609 | +0.0029 | -0.0996 | +0.0327 | +0.0035 | -0.1036 |
| Signed | +0.4560 | -0.0189 | -0.0023 | -0.0740 | +0.0727 | +0.0225 | -0.0149 |
| Wide | -0.0530 | -0.0844 | +0.0009 | -0.0822 | -0.0006 | -0.0189 | -0.0407 |
| Wide attention | +0.3857 | -0.0352 | -0.0010 | -0.0949 | +0.0484 | +0.0161 | -0.1125 |
| Wide signed | +0.4153 | -0.0842 | -0.0043 | -0.0791 | +0.0802 | +0.0066 | -0.0497 |
| Long visits, original | -0.1165 | -0.0965 | +0.0036 | -0.0318 | -0.0836 | +0.0400 | -0.0487 |
| Long visits, attention 8 | +0.2867 | -0.0277 | -0.0075 | -0.0723 | +0.0183 | +0.0007 | -0.0528 |
| Long visits, attention 32 | -0.0471 | -0.1058 | +0.0077 | -0.0038 | -0.2279 | -0.0013 | -0.3529 |
| Long visits, signed 8 | +0.3561 | -0.0534 | -0.0026 | -0.1086 | +0.0375 | +0.0220 | -0.0745 |
| Long visits, signed 32 | +0.1301 | -0.1063 | -0.0021 | +0.0158 | -0.1597 | -0.0009 | -0.6764 |

## How much work did each model need?

Every fit used 229,376 simulated commands including forks, 32,768
branch pairs and 8,192 parameter updates. CPU seconds span generation,
training, checkpoint writing and reloading. The median and range cover
six single-threaded jobs running alongside other jobs on this machine.
These are descriptive times. Updates and data budgets are matched,
but the number of arithmetic operations differs.

| Predictor | Weights | Commands per visit | History | Median CPU s | Range |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original | 4,058 | 32 | 8 | 72.7 | 42.3–84.8 |
| Attention | 4,073 | 32 | 8 | 59.7 | 38.8–92.2 |
| Signed | 4,073 | 32 | 8 | 76.8 | 37.2–95.4 |
| Wide | 12,410 | 32 | 8 | 84.2 | 39.8–113.9 |
| Wide attention | 12,506 | 32 | 8 | 81.1 | 49.0–131.5 |
| Wide signed | 12,506 | 32 | 8 | 88.0 | 51.6–129.2 |
| Long visits, original | 4,058 | 128 | 8 | 43.5 | 36.5–66.2 |
| Long visits, attention 8 | 4,073 | 128 | 8 | 71.8 | 54.4–97.8 |
| Long visits, attention 32 | 4,073 | 128 | 32 | 94.9 | 52.7–104.8 |
| Long visits, signed 8 | 4,073 | 128 | 8 | 65.2 | 52.9–98.1 |
| Long visits, signed 32 | 4,073 | 128 | 32 | 95.3 | 77.1–109.6 |

[Saved visits](data/motion.json) · [Timings](data/motion-times.json) ·
[Motion predictor](../../lab/continual/attention/retrieval.py) ·
[Training](../../lab/continual/attention/motion.py) · [Reproduction](reproduce.md)
