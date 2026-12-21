# Can the model learn which measured outcomes matter?

**Keep the existing controllers.** No new estimator qualified for independent testing.
The [rule](memory-protocol.md) was fixed at `c25dd53` before the first fit.
All six base networks reproduced the ordinary and adaptive comparison
visits exactly. Only the weighting of the reward history changes here.

## Did exchanging information across time help?

Attention 18 and Feedforward 18 each have 5,367 parameters, of which
4,058 were frozen. They use the same examples and training schedule.
A row in the feedforward version can compare itself to the latest
outcome. The transformer can also attend to every other measured row.
Attention changed ordinary reward by -0.00021 and delayed reward by
-0.01420. It won 3/6 ordinary and 1/6 delayed pairs.
The comparison did not support an advantage at both timings.

## What did the controllers do?

Each score is a mean over six models. Each model sees four starts per
body with or without a 40 ms motor delay. Each row covers 336 primary
visits plus the separate feedback tests. Failures count ordinary planar
crashes, cart falls and quad crashes over 24 visits per mechanism.
A visit can include several restarts. Higher reward is better.

| Estimator | Ordinary | 40 ms | Ring benefit | Reversal | Moving | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Fixed 8 | +0.05141 | -0.09107 | +0.69261 | +0.26288 | +0.41456 | 294 / 235 / 240 |
| Adaptive 8/16 | +0.05919 | -0.07408 | +0.85979 | +0.39925 | +0.37103 | 300 / 237 / 243 |
| Fixed 18 | +0.06440 | -0.08285 | +0.95137 | +0.32402 | +0.22648 | 295 / 252 / 251 |
| Learned recency | +0.05018 | -0.08970 | +0.91947 | +0.30799 | +0.30283 | 292 / 253 / 247 |
| Feedforward 18 | +0.01721 | -0.14103 | +0.88564 | +0.28032 | +0.42733 | 300 / 204 / 241 |
| Attention 18 | +0.01700 | -0.15523 | +0.85566 | +0.24420 | +0.44530 | 294 / 214 / 246 |
| Attention 8 | +0.00848 | -0.16326 | +0.79433 | +0.26000 | +0.47065 | 297 / 208 / 250 |
| Attention 18, fixed goals | +0.04331 | -0.13055 | +0.84901 | +0.30714 | +0.35096 | 298 / 225 / 254 |

## Changes from Fixed 8

Fits counts improvements out of six at each timing. Minimum is the
worst change in the combined mean after leaving any one body out.
Losses count checks where the mean fell and at least five fits lost.
Negative failure differences mean fewer failures.

| Estimator | Ordinary | 40 ms | Fits | Minimum | Failures | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 18 | +0.01299 | +0.00821 | 5 / 4 | +0.00252 | +1 / +17 / +11 | -2 / +16 / +1 | 2 |
| Learned recency | -0.00123 | +0.00137 | 3 / 3 | -0.00793 | -2 / +18 / +7 | -3 / +10 / +3 | 3 |
| Feedforward 18 | -0.03420 | -0.04996 | 1 / 0 | -0.06212 | +6 / -31 / +1 | -1 / -4 / +2 | 3 |
| Attention 18 | -0.03441 | -0.06416 | 0 / 0 | -0.06203 | +0 / -21 / +6 | +6 / +10 / -2 | 3 |
| Attention 8 | -0.04293 | -0.07220 | 1 / 0 | -0.07371 | +3 / -27 / +10 | +3 / +13 / +0 | 3 |
| Attention 18, fixed goals | -0.00810 | -0.03948 | 2 / 0 | -0.03305 | +4 / -10 / +14 | +0 / +7 / +3 | 3 |

## Changes from Adaptive 8/16

Fits counts improvements out of six at each timing. Minimum is the
worst change in the combined mean after leaving any one body out.
Losses count checks where the mean fell and at least five fits lost.
Negative failure differences mean fewer failures.

| Estimator | Ordinary | 40 ms | Fits | Minimum | Failures | With delay | Losses |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fixed 18 | +0.00521 | -0.00877 | 3 / 2 | -0.00995 | -5 / +15 / +8 | -3 / +19 / -3 | 4 |
| Learned recency | -0.00901 | -0.01562 | 3 / 1 | -0.01530 | -8 / +16 / +4 | -4 / +13 / -1 | 5 |
| Feedforward 18 | -0.04198 | -0.06695 | 1 / 0 | -0.07640 | +0 / -33 / -2 | -2 / -1 / -2 | 4 |
| Attention 18 | -0.04218 | -0.08115 | 0 / 0 | -0.07598 | -6 / -23 / +3 | +5 / +13 / -6 | 4 |
| Attention 8 | -0.05070 | -0.08918 | 0 / 0 | -0.08799 | -3 / -29 / +7 | +2 / +16 / -4 | 6 |
| Attention 18, fixed goals | -0.01588 | -0.05646 | 1 / 0 | -0.04552 | -2 / -12 / +11 | -1 / +10 / -1 | 5 |

## What changed on individual bodies?

Differences below subtract the adaptive reference and average both
motor timings. Each body contributed equally to the primary score.

| Body | Fixed 18 | Recency | Feedforward | Attention 18 | Attention 8 | Fixed goals |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Telescoping arm | -0.00619 | +0.00418 | -0.22098 | -0.20149 | -0.22147 | -0.14924 |
| Reaching arm | -0.03091 | -0.02936 | -0.15859 | -0.18612 | -0.18138 | -0.08753 |
| Planar drone | +0.00380 | +0.00429 | +0.00121 | -0.00392 | +0.00075 | +0.00141 |
| Cart and pole | -0.05835 | -0.05403 | +0.07715 | +0.02421 | +0.03836 | +0.00466 |
| Tracker | +0.03296 | +0.00562 | -0.09357 | -0.07318 | -0.08125 | -0.03035 |
| Quadcopter | -0.00100 | +0.00202 | +0.00087 | -0.00648 | -0.00692 | -0.01205 |
| Rover | +0.04722 | -0.01892 | +0.01267 | +0.01531 | -0.03769 | +0.01991 |

## What was learned?

Each row describes a past outcome with nine numbers, including
the reward, the pretrained score, age and similarity to the most
recent observation. The network assigns a nonnegative weight
to that row for a single local reward fit. The same fit scores
every command. Recency learns 18 numbers that depend only on age.
Fixed 18 uses the same weight for every real outcome.

We kept all the original actions and observations. Half of the
episodes retained their original goals, a quarter had a surprise
goal change and the rest had drift. The fixed-goal control kept
all the original goals. Each estimator received 1,024 additional
updates. Training compares the predicted rewards at 80 and 160 ms
with the two actual outcomes for each branch. The motion predictors
are identical within each group. None learns during evaluation.

The starts supported many earlier design decisions. This is a
development comparison on familiar mechanisms. It gives no estimate
of how the best individual checkpoint would do on a new robot.

[Saved visits](data/memory.json) · [Inference](../../lab/continual/attention/trust.py) ·
[Training](../../lab/continual/attention/fit.py) · [Reproduction](reproduce.md)
