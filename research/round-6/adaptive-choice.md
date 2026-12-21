# Can the model estimate when older feedback will help?

**Select last16-check2 for one independent comparison.**
The [rule](adaptive-protocol.md) was fixed at `76fbc0e`. All changes
below subtract the eight-outcome reference on the same trained
weights and visits. This is a selection study. Six training files
were evaluated over four starts each at both timings.

## Learning from previously observed rewards

The short fit uses eight outcomes. Each long fit uses 16 or 24.
We temporarily exclude the most recent one, two or four outcomes
from both fits. Given those recent readings, which mix would have
predicted their rewards most accurately? We choose the fraction of
the long estimate that minimizes the squared errors on those rows.
Then we include all the recent outcomes in both fits and apply
that fraction to the fitted weights and bias.

This uses at most 28 real outcomes per decision and up to four
linear solves. A mixture is computed once for the current context,
before evaluating any proposals. Sensor gains use the same eight
observed movements throughout. The controller gets no goal labels.
We also compare a single fixed fit of nine outcomes, the untested
length between eight and ten in the [earlier study](reward-window.md).

| Setting | Ordinary | 40 ms | Ring | Ring benefit | Fits | Reversal | Moving | Moving benefit |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| fixed8 | +0.00000 | +0.00000 | +0.00000 | +0.00000 | 0/6 | +0.00000 | +0.00000 | +0.00000 |
| fixed9 | +0.00831 | -0.00746 | +0.04042 | +0.05477 | 5/6 | -0.01199 | -0.07923 | -0.04563 |
| last16-check1 | +0.01659 | -0.00115 | +0.14722 | +0.19526 | 6/6 | +0.12077 | -0.06014 | -0.05757 |
| last16-check2 | +0.00778 | +0.01698 | +0.13191 | +0.16718 | 6/6 | +0.13637 | -0.04353 | -0.04867 |
| last16-check4 | +0.00509 | -0.00430 | +0.12011 | +0.16898 | 6/6 | +0.08776 | -0.06945 | -0.05495 |
| last24-check1 | +0.00955 | +0.00053 | +0.17676 | +0.24128 | 6/6 | +0.17683 | -0.09009 | -0.11089 |
| last24-check2 | +0.01377 | +0.01399 | +0.18679 | +0.25832 | 6/6 | +0.12784 | -0.09015 | -0.10245 |
| last24-check4 | +0.01498 | -0.00984 | +0.22416 | +0.27347 | 6/6 | +0.16380 | -0.08310 | -0.08292 |

Fits count positive changes in ring feedback benefit. The counts
below give the change in planar crashes, cart falls and quadcopter
crashes in that order. Negative counts are better.

| Setting | Ordinary | 40 ms delay |
| --- | --- | --- |
| fixed8 | +0 / +0 / +0 | +0 / +0 / +0 |
| fixed9 | +2 / +7 / +0 | +2 / +1 / -5 |
| last16-check1 | +2 / +0 / +2 | +0 / +13 / +0 |
| last16-check2 | +6 / +2 / +3 | +1 / -3 / +4 |
| last16-check4 | -4 / +1 / +2 | +9 / +14 / +1 |
| last24-check1 | +3 / -4 / +7 | +2 / +17 / +1 |
| last24-check2 | -7 / +6 / +4 | +6 / +6 / -1 |
| last24-check4 | +1 / -1 / +9 | +2 / +20 / +2 |

[Measured trials](./data/adaptive-reward.json) · [Calibration](../../lab/continual/adaptive_reward.py) ·
[Selection](../../lab/continual/adaptive_choice.py) · [Reproduce](reproduce.md)
