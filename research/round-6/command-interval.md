# How often should the model act?

**Shortlist 80 ms with matching training and a fixed proposal budget.**
This is a joint change to training, feedback rate, menu and physical
horizon. Simply running the original model faster lost reward.
The [new timing experiment](timing.md) tested whether the choice held up.

## What stays the same?

All visits last 1,000 ticks (20 seconds). The planner predicts two
commands ahead and gets one new reading and reward after applying
the first one. No forced exploration. The 25-option menu always
includes zero and twelve pairs of opposite random commands. For the
budget menu we distribute about 5,000 options across the entire visit,
retaining complete pairs and one zero per decision. At 80 ms we
alternate 19 and 21 options, giving exactly 5,000. At 160 ms, 125
odd menus give 4,999. All other budget settings use exactly 5,000.

At each multiple of five ticks we reuse the original planner's first
twelve random directions if needed. Other directions come from a
separate bank indexed by physics time. The 100 ms run matches the
original commands. We score each visit by the time average of all
tick rewards. The early and late summaries allocate each command's
mean reward proportionally across any window boundary inside it.
The main 20-second mean needs no approximation.

In the tables, change is relative to the ordinary 100 ms model at its
own rate. Fits and wins count positive paired mean changes and visit
changes, respectively. Planar, cart and quad are differences in counts
of crashes or falls. Negative means fewer failures.

## Change only the rate at evaluation

All models trained at 100 ms. Three development fits with four
visits per body. [All trials](./data/command-interval.json) ·
[Control and scoring code](../../lab/continual/command_interval.py)

| Training (ms) | Act (ms) | Menu | Options | Mean | Change | Fits | Wins | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 20 | 25 | 25000 | -0.4287 | -0.4243 | 0/3 | 34/84 | -60 | -3 | -21 |
| 100 | 40 | 25 | 12500 | -0.2414 | -0.2370 | 0/3 | 37/84 | -24 | -22 | -16 |
| 100 | 80 | 25 | 6250 | -0.0494 | -0.0449 | 0/3 | 42/84 | -5 | 2 | -1 |
| 100 | 100 | 25 | 5000 | -0.0045 | +0.0000 | 0/3 | 0/84 | 0 | 0 | 0 |
| 100 | 160 | 25 | 3125 | -0.1089 | -0.1044 | 0/3 | 20/84 | 8 | 17 | 7 |
| 100 | 200 | 25 | 2500 | -0.2231 | -0.2187 | 0/3 | 11/84 | 20 | 25 | 3 |
| 100 | 400 | 25 | 1250 | -0.5990 | -0.5946 | 0/3 | 6/84 | 19 | 31 | 10 |
| 100 | 20 | budget | 5000 | -0.3930 | -0.3886 | 0/3 | 38/84 | -50 | -15 | -30 |
| 100 | 40 | budget | 5000 | -0.2469 | -0.2425 | 0/3 | 38/84 | -35 | -10 | -15 |
| 100 | 80 | budget | 5000 | -0.0402 | -0.0357 | 0/3 | 39/84 | 1 | -4 | -4 |
| 100 | 160 | budget | 4999 | -0.1474 | -0.1429 | 0/3 | 20/84 | 11 | 18 | 5 |
| 100 | 200 | budget | 5000 | -0.2240 | -0.2196 | 0/3 | 13/84 | 17 | 27 | 7 |
| 100 | 400 | budget | 5000 | -0.5821 | -0.5777 | 0/3 | 9/84 | 21 | 27 | 11 |

## Change the training interval

Repeat the entire synthetic training procedure at each listed rate.
For mixtures use one rate per episode, stratified by family and port
layout. Generate each possible rate with identical starts and command
draws, retaining one complete trajectory and its alternative branches
per episode. This costs extra simulation but preserves the number of
examples and updates. No explicit clock enters the network.

Training and acting every 40 ms with 25 options nearly halved cart
falls, from 138 to 66. It cost 2.5 times as many options, and the weaker
rover and telescoping arm offset the balance gain. At 80 ms the
25-option model trained on four intervals improved the mean by 0.0373.
Matching 80 ms throughout with the budget menu gained 0.0407 but
increased failures on both drones. [All trials](./data/interval-training.json) ·
[Training code](../../lab/continual/interval_training.py)

| Training (ms) | Act (ms) | Menu | Options | Mean | Change | Fits | Wins | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 40 | 25 | 12500 | -0.0228 | -0.0184 | 1/3 | 55/84 | -6 | -72 | -6 |
| 40 | 40 | budget | 5000 | -0.0526 | -0.0481 | 0/3 | 47/84 | -5 | -61 | -3 |
| 40 | 80 | 25 | 6250 | -0.0725 | -0.0681 | 0/3 | 37/84 | 7 | -4 | 4 |
| 40 | 80 | budget | 5000 | -0.0451 | -0.0406 | 0/3 | 42/84 | -2 | -12 | 0 |
| 40 | 100 | 25 | 5000 | -0.1320 | -0.1275 | 0/3 | 26/84 | 1 | 22 | 3 |
| 80 | 40 | 25 | 12500 | -0.1687 | -0.1643 | 0/3 | 39/84 | -19 | -27 | -6 |
| 80 | 40 | budget | 5000 | -0.1828 | -0.1783 | 0/3 | 44/84 | -27 | -36 | -9 |
| 80 | 80 | 25 | 6250 | -0.0100 | -0.0055 | 2/3 | 50/84 | 3 | 1 | 1 |
| 80 | 80 | budget | 5000 | +0.0362 | +0.0407 | 3/3 | 49/84 | 5 | -16 | 1 |
| 80 | 100 | 25 | 5000 | +0.0090 | +0.0135 | 2/3 | 44/84 | 6 | 8 | 3 |
| 40, 100 | 40 | 25 | 12500 | -0.2159 | -0.2114 | 0/3 | 37/84 | -38 | -12 | -11 |
| 40, 100 | 40 | budget | 5000 | -0.2667 | -0.2623 | 0/3 | 36/84 | -32 | -15 | -12 |
| 40, 100 | 80 | 25 | 6250 | +0.0094 | +0.0138 | 3/3 | 45/84 | -1 | -9 | -3 |
| 40, 100 | 80 | budget | 5000 | -0.0079 | -0.0034 | 1/3 | 42/84 | 1 | -4 | -5 |
| 40, 100 | 100 | 25 | 5000 | +0.0133 | +0.0178 | 2/3 | 38/84 | 5 | -9 | 0 |
| 20, 40, 80, 100 | 40 | 25 | 12500 | -0.2097 | -0.2053 | 0/3 | 41/84 | -31 | -15 | -10 |
| 20, 40, 80, 100 | 40 | budget | 5000 | -0.2104 | -0.2059 | 0/3 | 35/84 | -30 | -19 | -11 |
| 20, 40, 80, 100 | 80 | 25 | 6250 | +0.0328 | +0.0373 | 3/3 | 45/84 | 0 | -10 | -7 |
| 20, 40, 80, 100 | 80 | budget | 5000 | +0.0304 | +0.0348 | 2/3 | 49/84 | -3 | -12 | -4 |
| 20, 40, 80, 100 | 100 | 25 | 5000 | +0.0137 | +0.0182 | 3/3 | 40/84 | 8 | 2 | -5 |
| 40, 80, 100, 160 | 40 | 25 | 12500 | -0.3255 | -0.3210 | 0/3 | 31/84 | -51 | 15 | -12 |
| 40, 80, 100, 160 | 40 | budget | 5000 | -0.3408 | -0.3364 | 0/3 | 28/84 | -47 | 15 | -10 |
| 40, 80, 100, 160 | 80 | 25 | 6250 | -0.0736 | -0.0692 | 0/3 | 33/84 | -3 | 5 | -3 |
| 40, 80, 100, 160 | 80 | budget | 5000 | -0.0937 | -0.0892 | 0/3 | 25/84 | -8 | 9 | -6 |
| 40, 80, 100, 160 | 100 | 25 | 5000 | -0.0172 | -0.0127 | 0/3 | 32/84 | 2 | 1 | -1 |

## Which results survived six selection fits?

Here and only here the comparison is with the
[immediate planner on the six selection fits](./data/adaptation-selection.json).
All seven tested settings appear in the [raw selection results](./data/interval-selection.json).

| Training (ms) | Act (ms) | Menu | Options | Mean | Change | Fits | Wins | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 40 | 40 | 25 | 12500 | +0.0003 | +0.0016 | 3/6 | 108/168 | 0 | -150 | -12 |
| 40 | 40 | budget | 5000 | -0.0344 | -0.0331 | 3/6 | 105/168 | -5 | -127 | -18 |
| 80 | 80 | 25 | 6250 | +0.0210 | +0.0223 | 5/6 | 98/168 | 5 | -17 | -3 |
| 80 | 80 | budget | 5000 | +0.0468 | +0.0482 | 6/6 | 104/168 | -5 | -46 | 0 |
| 20, 40, 80, 100 | 80 | 25 | 6250 | +0.0012 | +0.0025 | 3/6 | 91/168 | -1 | -34 | -9 |
| 20, 40, 80, 100 | 80 | budget | 5000 | -0.0086 | -0.0073 | 2/6 | 82/168 | -5 | -23 | -10 |
| 20, 40, 80, 100 | 100 | 25 | 5000 | -0.0027 | -0.0013 | 3/6 | 85/168 | 10 | 2 | -6 |

At 80 ms the budget menu beat the wider menu by 0.0259 in five of six
fits. The gain over 100 ms came mostly from the reaching arm and cart.
Without those two, the mean gain was 0.0077 in three of six fits.
Training with four intervals lost its advantage on these new starts.
We chose the 80 ms matched rate and budget for [confirmation](timing-protocol.md).
A separate [cost study](timed-cost.md) found fewer drone crashes but
lower overall reward with penalties on large commands.
