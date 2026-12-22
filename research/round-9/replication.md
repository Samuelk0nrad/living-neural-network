# Does the correction-only result repeat?

These models used training seeds 980–991 and starts 156000–156095.
The single candidate, Fit cross, lets readings interact only in
the fitted reward correction. It must beat both Original and the
same-size Fit local control on the seven main bodies.

- Passed the primary decision test against Original — **Yes**. One-sided sign p = 0.00317.
- Also beat the size control under the decision rule — **Yes**.
- Retained a negative mean difference after every single omission — **Yes**.
- Passed the independent driving requirements against Original — **No**.
- Passed the separate four-body transfer check against Original — **No**.

## Missed reward and full visits

Lower missed reward is better. Higher visit rewards are better.
Failures count ordinary planar crashes / cart falls / quad crashes.
Seconds are median GPU training times excluding data and setup.

| Model | Cost | True endpoints | Best when different | Ordinary | 40 ms | Failures | Seconds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original | 0.025018 | 0.018950 | 24.05% | +0.07608 | -0.00087 | 1186 / 1009 / 975 | 8.10 |
| Fit local | 0.027118 | 0.022253 | 22.51% | +0.05453 | -0.03751 | 1174 / 891 / 980 | 8.31 |
| Fit cross | 0.023393 | 0.016651 | 26.48% | +0.08588 | +0.00844 | 1194 / 1012 / 985 | 8.33 |

## Did the improvement extend beyond the reaching arm?

The main test uses 10,752 choices, and the transfer check uses
6,144 additional choices. Each set uses its own Original visits.
Intervals use 20,000 paired resamples of twelve training seeds.
Wins count training pairs with less missed reward. Negative saves
reward. Omitting the arm is a diagnostic on the other six main bodies.

| Bodies | Comparison | Change [95% interval] | Wins |
| --- | ---: | ---: | ---: |
| Main seven | Fit local vs Original | +0.002100 [+0.001140, +0.003139] | 2 |
| Main seven | Fit cross vs Original | -0.001625 [-0.002251, -0.001025] | 11 |
| Main seven | Fit cross vs Fit local | -0.003725 [-0.004887, -0.002570] | 12 |
| Four transfer | Fit local vs Original | +0.000645 [+0.000382, +0.000863] | 1 |
| Four transfer | Fit cross vs Original | +0.000192 [+0.000022, +0.000380] | 5 |
| Four transfer | Fit cross vs Fit local | -0.000453 [-0.000664, -0.000242] | 10 |
| Main without arm | Fit cross vs Original | -0.000221 [-0.000636, +0.000286] | 9 |

Wins are paired wins for Fit cross over Original. Change if omitted
removes that body from its own seven-body or four-body group.

| Body | Original | Fit local | Fit cross | Change vs Original | Wins | Change if omitted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Polar arm | 0.015590 | 0.019582 | 0.014700 | -0.000890 | 7 | -0.001748 |
| Arm | 0.075452 | 0.076268 | 0.065404 | -0.010048 | 11 | -0.000221 |
| Planar drone | 0.007034 | 0.007127 | 0.007185 | +0.000151 | 4 | -0.001921 |
| Cart | 0.024485 | 0.020912 | 0.024934 | +0.000449 | 4 | -0.001971 |
| Tracker | 0.031037 | 0.039727 | 0.029330 | -0.001708 | 10 | -0.001611 |
| Quad | 0.000661 | 0.000739 | 0.000752 | +0.000091 | 6 | -0.001911 |
| Rover | 0.020865 | 0.025471 | 0.021444 | +0.000579 | 5 | -0.001992 |
| Main seven | 0.025018 | 0.027118 | 0.023393 | -0.001625 | 11 | — |
| Tray | 0.002235 | 0.002191 | 0.002322 | +0.000087 | 3 | +0.000227 |
| Crane | 0.000651 | 0.000763 | 0.000701 | +0.000050 | 0 | +0.000239 |
| Tanks | 0.010225 | 0.012928 | 0.010804 | +0.000579 | 5 | +0.000063 |
| Wheel | 0.008722 | 0.008531 | 0.008774 | +0.000053 | 5 | +0.000238 |
| Four transfer | 0.005458 | 0.006103 | 0.005650 | +0.000192 | 5 | — |

## How much does a mistake cost on each body?

These descriptive checks help interpret the absolute differences.
Random is the expected cost of choosing uniformly from the same
menu. Tied is the fraction where every choice earned the same
reward. The last two columns compare mean cost with random choice.
A negative number means less reward missed than a random choice.
These are short choices on fixed histories. Random never drives.

| Body | Random | Tied | Original − random | Fit cross − random |
| --- | ---: | ---: | ---: | ---: |
| Polar arm | 0.032875 | 0.00% | -0.017285 | -0.018175 |
| Arm | 0.112034 | 0.00% | -0.036581 | -0.046629 |
| Planar drone | 0.007784 | 58.53% | -0.000750 | -0.000599 |
| Cart | 0.023264 | 42.97% | +0.001221 | +0.001670 |
| Tracker | 0.064591 | 0.00% | -0.033554 | -0.035262 |
| Quad | 0.000847 | 35.94% | -0.000186 | -0.000095 |
| Rover | 0.032476 | 0.00% | -0.011612 | -0.011032 |
| Tray | 0.002288 | 0.00% | -0.000053 | +0.000034 |
| Crane | 0.000655 | 0.00% | -0.000004 | +0.000046 |
| Tanks | 0.018615 | 0.00% | -0.008390 | -0.007812 |
| Wheel | 0.009486 | 0.00% | -0.000764 | -0.000712 |

### How sensitive is the result to the reward scale?

We added this descriptive check after seeing the results. Divide
each model’s mean missed reward on a body by Random on that body,
then average the ratios with equal weight per body. A score of
1 matches random choice. Lower is better. Small denominators can
magnify small absolute changes. The last two columns leave out
one body at a time to show that sensitivity. The original
decision and driving tests still use the simulator’s reward units.

| Bodies | Model | Scaled cost | Change vs Original | Lowest change after omission | Highest change after omission |
| --- | ---: | ---: | ---: | ---: | ---: |
| Main seven | Original | 0.715282 | — | — | — |
| Main seven | Fit local | 0.766150 | +0.050868 | +0.035708 | +0.084946 |
| Main seven | Fit cross | 0.718285 | +0.003003 | -0.014453 | +0.018451 |
| Four transfer | Original | 0.859909 | — | — | — |
| Four transfer | Fit local | 0.928967 | +0.069058 | +0.035334 | +0.098788 |
| Four transfer | Fit cross | 0.897493 | +0.037584 | +0.024840 | +0.048265 |

## Reward changes when each model drives

Higher is better. Parentheses give winning training pairs out of twelve.

| Comparison | Ordinary [95% interval] | 40 ms [95% interval] | Protected losses | More failures | Visit pass |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fit local vs Original | -0.02155 [-0.03204, -0.01097] (2) | -0.03665 [-0.04911, -0.02495] (1) | Polar arm, Arm, Tracker, Motor reversal, first 2 s, Motor reversal, last 10 s, Tanks, Tanks after | Quad | No |
| Fit cross vs Original | +0.00980 [+0.00117, +0.01819] (9) | +0.00930 [+0.00137, +0.01783] (9) | Tray, Crane, Tanks, Tanks after | Planar drone, Cart, Quad | No |
| Fit cross vs Fit local | +0.03136 [+0.02565, +0.03684] (12) | +0.04595 [+0.03160, +0.06330] (12) | Cart, Tray, Crane, After reversal | Planar drone, Cart, Quad | No |

[Replication design](replication-protocol.md) · [Full visits](replication-transfer.md) · [Earlier study](sensors.md)

[Main choices](data/replication-decisions.json) · [Transfer choices](data/replication-transfer.json) · [Training and visits](data/replication.json)

[Overview](README.md) · [Test design](protocol.md) · [Reproduce](reproduce.md)
