# Which ideas held up?

This page records the search, including weak results. Development uses
three training seeds 330–332. Each gets four visit seeds per body
from 43000–43011. Selection uses six new training seeds 340–345 and
visits 44000–44023. These data informed decisions. We keep the
[separate tests](README.md) on new starts and training seeds intact.

## How long should the model predict during training?

The model feeds its own predictions back through the same shared
weights. A longer horizon lets a late error train an earlier
prediction. It also exposes the model to compounding mistakes.
[Benechehab and colleagues](https://arxiv.org/abs/2402.03146)
studied a weighted multi-step objective. We tried geometric discounts
on motion and reward, and evaluated what the resulting controller did.

We preserve 128 training endpoints per batch, 8,192 parameter updates
and a two-step planner. Discount 1 gives every endpoint equal weight.
At the original 0.01 penalty, four-step training changed mean reward by
−0.0004 and eight steps by −0.0429. With a much stronger penalty of 1
at evaluation, the four-step model gained +0.2332. The ordinary two-step
model with that penalty already gained +0.2067. Evaluating changes to
the training horizon without controlling the strength of the temporary
fit would attribute most of the effect to the wrong change.

In both tables we subtract the original centered controller trained
from the same initial weights. Fits and wins count positive paired
changes. Planar, cart and quad are changes in crash or fall counts.
Negative is better in those three columns. All runs in these two tables
use scheduled random exploration, including the first eight decisions.
[Training trials](./data/training-horizon.json) ·
[Reference](./data/reference.json) ·
[Loss](../../lab/continual/forecast_training.py)

| Training steps | Discount | Train penalty | Test penalty | Updates | Mean | Change | Fits | Wins | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1.0 | 1.0 | 1.0 | 8192 | -0.1821 | +0.0932 | 3/3 | 55/84 | -5 | -13 | -4 |
| 1 | 1.0 | 1.0 | 0.01 | 8192 | -0.2795 | -0.0042 | 1/3 | 43/84 | -1 | -2 | 3 |
| 1 | 1.0 | 1.0 | 0.1 | 8192 | -0.2978 | -0.0226 | 0/3 | 36/84 | -4 | -6 | 1 |
| 2 | 1.0 | 1.0 | 1.0 | 8192 | -0.1582 | +0.1171 | 3/3 | 59/84 | -10 | -24 | -2 |
| 2 | 1.0 | 1.0 | 0.01 | 8192 | -0.2905 | -0.0152 | 1/3 | 40/84 | -6 | -3 | 0 |
| 2 | 1.0 | 1.0 | 0.1 | 8192 | -0.3006 | -0.0253 | 0/3 | 36/84 | -3 | -6 | -3 |
| 4 | 1.0 | 0.01 | 1.0 | 8192 | -0.0421 | +0.2332 | 3/3 | 71/84 | -11 | -19 | -5 |
| 4 | 1.0 | 0.01 | 0.01 | 8192 | -0.2757 | -0.0004 | 2/3 | 43/84 | -7 | -10 | 0 |
| 4 | 1.0 | 0.01 | 0.1 | 8192 | -0.2194 | +0.0558 | 3/3 | 60/84 | -5 | -15 | -5 |
| 4 | 0.5 | 0.01 | 1.0 | 8192 | -0.0746 | +0.2006 | 3/3 | 67/84 | -9 | -19 | -5 |
| 4 | 0.5 | 0.01 | 0.01 | 8192 | -0.2964 | -0.0211 | 0/3 | 41/84 | -4 | -7 | 0 |
| 4 | 0.5 | 0.01 | 0.1 | 8192 | -0.2177 | +0.0576 | 3/3 | 56/84 | -7 | -12 | -4 |
| 4 | 1.0 | 1.0 | 1.0 | 8192 | -0.1420 | +0.1332 | 3/3 | 59/84 | -13 | -16 | -6 |
| 4 | 1.0 | 1.0 | 0.01 | 8192 | -0.3435 | -0.0682 | 0/3 | 34/84 | -4 | -12 | -3 |
| 4 | 1.0 | 1.0 | 0.1 | 8192 | -0.3079 | -0.0327 | 0/3 | 39/84 | -8 | -15 | -6 |
| 8 | 1.0 | 0.01 | 1.0 | 8192 | -0.0720 | +0.2033 | 3/3 | 65/84 | -14 | -28 | -5 |
| 8 | 1.0 | 0.01 | 0.01 | 8192 | -0.3181 | -0.0429 | 0/3 | 34/84 | -9 | -20 | -2 |
| 8 | 1.0 | 0.01 | 0.1 | 8192 | -0.1996 | +0.0757 | 3/3 | 59/84 | -11 | -21 | -1 |
| 8 | 0.5 | 0.01 | 1.0 | 8192 | -0.1016 | +0.1737 | 3/3 | 61/84 | -11 | -34 | -1 |
| 8 | 0.5 | 0.01 | 0.01 | 8192 | -0.3068 | -0.0316 | 0/3 | 38/84 | -4 | -13 | -1 |
| 8 | 0.5 | 0.01 | 0.1 | 8192 | -0.2419 | +0.0333 | 2/3 | 53/84 | -7 | -19 | -3 |
| 2 | 0.5 | 0.01 | 1.0 | 8192 | -0.0899 | +0.1853 | 3/3 | 60/84 | -4 | -25 | -4 |
| 2 | 0.5 | 0.01 | 0.01 | 8192 | -0.2779 | -0.0027 | 2/3 | 42/84 | -2 | -8 | 2 |
| 2 | 0.5 | 0.01 | 0.1 | 8192 | -0.2547 | +0.0205 | 3/3 | 48/84 | -3 | -9 | 2 |
| 2 | 1.0 | 0.1 | 1.0 | 8192 | -0.1252 | +0.1501 | 3/3 | 62/84 | -8 | -16 | -3 |
| 2 | 1.0 | 0.1 | 0.01 | 8192 | -0.2764 | -0.0012 | 2/3 | 45/84 | -3 | -7 | 0 |
| 2 | 1.0 | 0.1 | 0.1 | 8192 | -0.2639 | +0.0113 | 2/3 | 46/84 | -8 | -7 | -2 |
| 1 | 1.0 | 0.1 | 1.0 | 8192 | -0.1043 | +0.1710 | 3/3 | 68/84 | -9 | -19 | -6 |
| 1 | 1.0 | 0.1 | 0.01 | 8192 | -0.2435 | +0.0317 | 3/3 | 51/84 | -5 | -2 | -1 |
| 1 | 1.0 | 0.1 | 0.1 | 8192 | -0.2704 | +0.0048 | 2/3 | 44/84 | -8 | -6 | 2 |
| 4 | 0.5 | 0.1 | 1.0 | 8192 | -0.0823 | +0.1929 | 3/3 | 66/84 | -11 | -17 | -7 |
| 4 | 0.5 | 0.1 | 0.01 | 8192 | -0.2748 | +0.0004 | 2/3 | 46/84 | -9 | -8 | -1 |
| 4 | 0.5 | 0.1 | 0.1 | 8192 | -0.2624 | +0.0129 | 1/3 | 51/84 | -6 | -8 | 0 |
| 4 | 1.0 | 0.1 | 1.0 | 8192 | -0.0579 | +0.2174 | 3/3 | 71/84 | -5 | -19 | -7 |
| 4 | 1.0 | 0.1 | 0.01 | 8192 | -0.2832 | -0.0080 | 1/3 | 43/84 | -4 | -10 | -1 |
| 4 | 1.0 | 0.1 | 0.1 | 8192 | -0.2499 | +0.0253 | 3/3 | 54/84 | -7 | -17 | -3 |

## How many forecasts help during control?

Vary the planning horizon without retraining. On the consecutive
two-step model at penalty 1, looking two steps ahead scored better
than one, three, four or six. This result is specific to these
development tasks, learned dynamics and proposal distribution.
[Planning trials](./data/planning-horizon.json) ·
[Runner](../../lab/continual/horizon_search.py)

| Training | Planning steps | Test penalty | Updates | Mean | Change | Fits | Wins | Planar | Cart | Quad |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| centered | 1 | 1.0 | 8192 | -0.1541 | +0.1211 | 3/3 | 61/84 | -6 | -20 | -4 |
| centered | 1 | 0.01 | 8192 | -0.3231 | -0.0479 | 0/3 | 29/84 | -1 | -5 | 2 |
| centered | 2 | 1.0 | 8192 | -0.0786 | +0.1966 | 3/3 | 66/84 | -9 | -24 | -3 |
| centered | 2 | 0.01 | 8192 | -0.2753 | +0.0000 | 0/3 | 0/84 | 0 | 0 | 0 |
| centered | 3 | 1.0 | 8192 | -0.0734 | +0.2018 | 3/3 | 61/84 | -8 | -20 | -1 |
| centered | 3 | 0.01 | 8192 | -0.2629 | +0.0124 | 3/3 | 48/84 | -1 | -1 | 0 |
| centered | 4 | 1.0 | 8192 | -0.0816 | +0.1936 | 3/3 | 64/84 | -14 | -15 | -2 |
| centered | 4 | 0.01 | 8192 | -0.2439 | +0.0314 | 3/3 | 49/84 | -9 | -3 | 0 |
| centered | 6 | 1.0 | 8192 | -0.1545 | +0.1208 | 3/3 | 60/84 | -14 | -17 | -8 |
| centered | 6 | 0.01 | 8192 | -0.2167 | +0.0585 | 3/3 | 49/84 | -6 | -3 | 0 |
| path | 1 | 1.0 | 8192 | -0.1195 | +0.1557 | 3/3 | 65/84 | -8 | -17 | -6 |
| path | 1 | 0.01 | 8192 | -0.3193 | -0.0440 | 0/3 | 31/84 | -3 | -4 | -2 |
| path | 2 | 1.0 | 8192 | -0.0685 | +0.2067 | 3/3 | 63/84 | -7 | -21 | -2 |
| path | 2 | 0.01 | 8192 | -0.2710 | +0.0043 | 2/3 | 47/84 | -5 | -3 | 0 |
| path | 3 | 1.0 | 8192 | -0.0826 | +0.1927 | 3/3 | 62/84 | -7 | -21 | -4 |
| path | 3 | 0.01 | 8192 | -0.2502 | +0.0251 | 3/3 | 44/84 | 2 | -7 | 0 |
| path | 4 | 1.0 | 8192 | -0.1009 | +0.1744 | 3/3 | 67/84 | -9 | -26 | -5 |
| path | 4 | 0.01 | 8192 | -0.2335 | +0.0417 | 3/3 | 44/84 | 2 | -7 | 1 |
| path | 6 | 1.0 | 8192 | -0.1795 | +0.0958 | 3/3 | 62/84 | -10 | -20 | -5 |
| path | 6 | 0.01 | 8192 | -0.2493 | +0.0259 | 2/3 | 49/84 | -4 | -7 | -2 |

## Which parts of the training signal matter?

- [Goals from experience](diverse-training.md) tested changed targets,
  sensor layouts, transformed readings and goal distributions. The
  connection to [Hindsight Experience Replay](https://arxiv.org/abs/1707.01495)
  is the idea of training against achieved goals. Our learner predicts
  motion and reward on relabeled trajectories and simulated forks.
- [Alternative commands](rank-training.md) compared two futures
  starting from the same world and history. This adds information
  about the effect of an action beyond predicting the next reading.
- [Feedback](context-learning.md) varied the temporary adjustment to
  the learned reward. Reducing the adjustment when the prior agreed
  with recent outcomes retained more useful behavior on changed goals.
- [Sign averaging](symmetry.md) tested what happens when predictions
  are pooled across equivalent signal orientations. [Motion correction](motion-calibration.md)
  tested using recent prediction errors directly.

The [63 complete combinations](choice.md) used for the initial decision
had to work across seven bodies with three additional goal measures
and separate failure counts. We froze one candidate, then evaluated
it alongside controls for each ingredient. [All confirmation rows](results.md)

## Early explorations

The [pilot archive](./data/pilots.json) contains 221 individual
measurements rounded to eight decimals. Each row gives the fit,
variant, per-body means and failures over four visits per body.
The coverage differs by variant. A single promising row is a reason
to test a method further. The [reproduction runner](./pilots/README.md)
rebuilt 44 checkpoints. All 221 records matched at the stored precision,
including 1,547 body means and 663 failure counts.

- 57 combinations on fit 330 varied widths, additional examples,
  branch direction, reached goals, projections and four-step forecasts
  under several correction rules.
- 132 checks included calibration across existing checkpoints and
  small learned functions of agreement, residuals or variance. For
  the latter we compared four objectives on command advantage, signs
  and which reward estimate was closer.
- 12 searches optimized the amount of reward correction using
  closed-loop return on generated worlds. They used 16 generations,
  a population of 12 and four retained scores per generation.
- 20 partial checks on selection initializations 340 and 341 included
  extrapolation and alternative penalties. The selection tables in
  [choice](choice.md) cover the variants tested on all six fits.

## What came after the first confirmation?

1. [Delayed effects](decision-horizon.md) measured cases where a good
   two-step choice leads to poor long-term reward. [Extra training on
   later consequences](delayed-effect.md) lost its early advantage
   when repeated on selection data.
2. [Exploration cost](exploration-cost.md) prompted a new test of
   [planning immediately](planning.md). We also tested
   [averaging nearby commands](soft-planning.md) and
   [combining three networks](ensemble-planning.md).
3. [Collecting new practice](closed-loop-training.md) led to
   [selection](adaptation.md) and the [crane comparison](practice.md).
   The [command cost](command-scale.md) helped prevent crashes while
   sacrificing control elsewhere.
4. [Training at different command intervals](command-interval.md) led
   to [the timing test](timing.md) and [costs at faster rates](timed-cost.md).
   The result changed when the motors started late.
5. [Variable delays](latency-training.md) test a general change in
   generated physics. [Tan and colleagues](https://arxiv.org/pdf/1804.10332)
   measured feedback latency on hardware and simulated it using delayed
   observations. Here we explicitly delay actuator input only. These
   synthetic delays do not estimate the timing of any physical device.
   See the [selection plan](latency-protocol.md) and [full test](latency.md).
6. [Command sizes](proposal-sampling.md) and [feedback regularization](delay-calibration.md)
   led to a [joint selection](control-choice.md). The [fresh test](control.md)
   included two connected tanks. We also [compared the exact live files](checkpoints.md).

7. [Motion differences](motion-choice.md) helped with delayed commands
   in [new training runs](motion.md) but increased every type of
   ordinary failure. Neither training method [balanced the wheel](wheel-balance.md)
   for the first two seconds. We also [tested where the second
   prediction sends its training error](two-step.md).
8. [Model size and memory](capacity.md), [motor histories](command-history.md),
   [unstable physics](instability.md) and [reward training](train-penalty.md)
   added 25 settings. [None](refinements.md) made the required gains
   across the seven primary bodies at both timings.
9. [Selecting weights](file-choice.md) on 16 common starts gave fit 341.
   This changed which model a user can choose without training anything
   new. The [independent test](file-results.md) found a gain in ordinary
   and delayed control with a clear loss in benefit from ring feedback.
10. [Longer reward histories](reward-window.md) helped with a stationary
    goal and hurt moving ones. [Selecting a mix](adaptive-choice.md) from
    the two most recent measured outcomes led to [one independent
    test](adaptive-results.md) on the same weights.
11. [Twelve retrained networks](history-results.md) check the same rule with
    identical weights in each pair and fresh starts. The [feedback audit](feedback-audit.md)
    separately measures how accurately the two reward estimates scored
    the real observations on development trajectories.
12. [Forcing one command](replanning.md) and then letting both branches
    replan identified longer-term advantages on the cart and quad.
    [Four sets of future choices](averaged.md) gave a stronger signal
    on a fifth set. It still missed one of the twelve comparisons with
    a different controller replanning on the generated worlds.
13. [Nine new variations](experience-choice.md) in training experience
    changed the field repeatedly, changed the shape of the reward or
    changed the second command on both branches. All nine reduced
    delayed control. We then [tested a random command against zero](pair-audit.md)
    on simulator copies, comparing short and long measures of its value.
14. [Teaching from replanned futures](branch-choice.md) tested eight
    settings on the same six fits. Learning the preferred action
    improved delayed reward and hurt ordinary reward. Learning the
    size of the advantage hurt both. Simulating four times as many
    short episodes helped only at ordinary timing. None qualified
    under the [rule agreed before training](branch-protocol.md).

[Reproduction guide](reproduce.md)
