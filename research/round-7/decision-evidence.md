# Can the same action become good or bad when only feedback changes?

**Try paired hidden goals first.** Replay each eligible generated history
with two different reward sequences. Train the existing model to predict
how much that change alters the advantage of acting. This needs no extra
physics, parameters or work at inference. The [registered study](learning-protocol.md)
adopted the paired-goal test. Whole-menu ranking remains a proposal.

## What the evidence rules out

- In the [prediction study](unseen.md), attention reduced both validation
  loss and command-versus-zero decision cost in 36/36 comparisons. Only
  9/36 improved control at both motor timings. The million-weight original
  on fit 344 ranked second of six by decision cost yet scored −0.276 on
  ordinary control versus +0.045 for the smaller 278,000-weight model.
- On [states reached by the controller](reached-states.md), longer history
  helped on generated worlds even with replanning. On the [actual seven
  bodies](transfer-audit.md), it improved movement error and known-distance
  regret in all four comparisons but hurt native reward ranking in all four.
  Supplying measured endpoints improved ranking offline. That implicates
  motion as well as reward estimation. An endpoint can also hide a reset
  or a different reward along the path.
- [Comparing actions with zero](../round-6/rank-training.md) is already
  part of training. [Longer returns and binary preferences](../round-6/branch-choice.md),
  [changing the second command or reward curve](../round-6/experience-choice.md),
  [training at the deployment ridge](../round-6/train-penalty.md) and
  [self-directed practice](../round-6/practice-results.md) failed their
  respective checks. [Adaptive feedback](../round-6/history-results.md)
  helped after goal reversal in 12/12 fresh fits but missed the delayed
  control and quad failure criteria.

## 1. Isolate what past rewards contribute

Start with [Small signed](scale.md) as an example. Reuse its
32,768 generated visits per fit, 8,192 updates, batches of 256 forks,
0/40 ms delays and two 80 ms forecasts. The [goal generator](../../lab/continual/goals.py)
gives roughly one third of visits an independent nonzero hidden target
after [reached-goal relabeling](../../lab/continual/diverse_training.py).

On those visits, score the **same** readings and command branches against
`g` and `−g`. Evaluating the existing distance score on `−x` at `g` gives
the twin labels. Feed **unchanged** `x` into both histories. Apply the same
reached-goal overrides, with the original goal draws and the actual
32-command path only. Recompute the entire past reward sequence for each
goal. Branch labels stay out of memory.

Let `d` be half the error in predicted command-minus-zero mean reward,
exactly the [GPU gap](../../lab/continual/attention/accelerated.py).
Keep motion loss once, average the two squared reward losses, and retain
the coefficient 30 on the following term.

| Variant | Gap term on paired visits |
| --- | --- |
| Extra-label control | `B = (d₊² + d₋²) / 2` |
| Feedback contrast | `B / 2 + (d₊ − d₋)² / 4` |

Leave other visits unchanged. With a fixed trajectory the training ridge
fit is affine in the reward labels. Subtraction cancels the shared reward
prior exactly. This triples the weight on goal-dependent errors relative
to errors common to both goals. Share forecasts and solve one ridge system
with two right-hand sides. Check that the difference term alone gives zero
gradient to the prior's final output weights, and that exchanging the
twins preserves the loss. [Adaptive 8/16](../../lab/continual/adaptive_reward.py)
uses reward-dependent mixing at inference, so cancellation is specific to training.

[Hindsight replay, section 3.3](https://papers.neurips.cc/paper_files/paper/2017/file/453fadbd8a1a3af50a9df4df899537b5-Paper.pdf#page=4)
reuses transitions under other explicit goals. [Sharma et al.](https://proceedings.mlr.press/v252/sharma24a.html)
optimize decisions across a specified reward distribution. Here the goal
stays hidden. This only tests a family of distance objectives.

## 2. Compare the whole proposal set

The [planner](../../lab/continual/command_interval.py) picks the maximum of
19 or 21 scores. [Fixed 8 chose zero on only 0.085%](command-audit.md)
of generated menus. In a separate experiment, select one of eight forks per
visit, balanced by position. [All forks](../../lab/continual/attention/streams.py)
occur on odd zero-based decisions, so
use 21 proposals with [the live scaling](../../lab/continual/proposal_sampling.py).
Reuse zero, simulate ten fresh vectors and their negatives twice on
independent copies retaining any pending command. This adds 40 simulated
commands per visit, 1,310,720 per fit. Shuffle 32 menus per update alongside
the old batch. Keep menus out of goal selection.

Replace one eighth of the gap term with either the population variance
of per-action mean reward errors or
`2τ² KL(softmax(actual/τ) || softmax(predicted/τ))` with `τ = 0.03`.
Variance exactly recovers `d²` for two actions. The second loss emphasizes
competition near the top and can overweight tiny differences.
[Mandi et al., section 4.4](https://proceedings.mlr.press/v162/mandi22a/mandi22a.pdf#page=5)
study this ranking principle in discrete optimization. Their results
cannot establish closed-loop transfer.

## What determines the decision?

The [registered paired-goal comparison](learning-protocol.md) covers all
three predictors at Small and Large. It also tests changing which sensors
determine reward. Every GPU model uses **Adaptive 8/16**. The unchanged
GPU model and both CPU references must each be beaten at both timings,
with at least four of six paired wins per timing and a positive combined
gain after omitting any body. Attributing a gain to Contrast requires the
same checks against Labels. Fresh fits and four additional bodies stay
outside selection.

Separately, I would inspect regret when the better action flips between
goals and when past reward labels are swapped. Report raw ring and moving
scores beside feedback benefit, since a benefit can grow because
[wrong feedback got worse](../round-6/reward-shape.md). These diagnostics
do not select a model. Neither proposal fixes a
[nearly flat short-term objective](../round-6/decision-horizon.md).
