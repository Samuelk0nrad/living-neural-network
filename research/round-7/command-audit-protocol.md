# Does the model know what a different command would do?

**Compare every proposal with the measured result of trying it from
the same state.** The main diagnostic is how much reward the model
leaves on the table when it chooses a command. Motion and reward
differences against zero, and ranking errors within each menu, help
locate the problem. This study has no role in selecting a controller.

## What stays paired

Use the [eight memory estimators](memory.md) on the same six base fits
340–345. Assign fresh generator seeds **84000–84005** in order, one per
fit. Reuse each seed across all eight estimators. Report paired changes
against Fixed 8 and compare Attention 18 to Feedforward 18. Compare
whole fits before averaging across the six pairs. The eight estimators
for one base fit share the same frozen movement weights. Their motion
scores should agree.

Each seed draws eight starts for each of the four [training
families](../../lab/continual/worlds.py) and four [sensor and motor
layouts](../../lab/continual/data.py). The resulting 128 starts each
have four histories. Cross the two command patterns below with immediate
motors and a 40 ms motor delay. Each command lasts 80 ms.

- **Uniform** draws each motor independently in [−1, 1] at each step.
- **Held** reuses the draw at the start of each four-command block for
  320 ms. Individual commands have the same marginal distribution,
  but the temporal pattern differs from the baseline training paths.

Measure each path after 32 and 128 completed commands. These are two
different physical states on the same path. A model sees only the
most recent rows that fit its own windows. Comparing these two times
alone cannot isolate the value of more memory. Changing the command
pattern or delay also changes the states visited.

At each of the **1,024 states**, copy the complete simulator before any
proposal, including the previous command still in flight. Try every
candidate for two successive 80 ms periods. With delay, the previous
request continues for the first 40 ms, even on the zero branch.
Discard the copies and continue the original path unchanged.

Take four 19-command and four 21-command [live menus](../../lab/continual/command_interval.py)
per group of eight starts at each prefix. Each contains zero and opposite
pairs, with [radius-square scaling](../../lab/continual/proposal_sampling.py).
This balances the two menu sizes at both prefixes. Menus are identical
across delays, history patterns, goals, coordinate systems and controllers.
Only the **past commands** change distribution in the held condition.

## Separate a reached target from showing the goal

For each path, use the same [distance reward](../../lab/continual/goals.py)
on the first one or two original positional readings. Draw two targets.

- **Reached** uses the position measured after a uniformly sampled
  completed command from 1 through 31. Relabel the entire past and
  both future endpoints consistently. The target can depend on earlier
  motion, but no evaluated command can help create it. This excludes
  the [future-anchor shortcut](limits.md#three-shortcuts-to-rule-out).
- **Independent** draws each target coordinate uniformly from
  [−0.55, 0.55], independently of the trajectory. The target is the
  same across delay and command variants of a start. Reached targets
  can differ between variants. The two distributions may differ in
  difficulty as well as in how the target is sampled.

For each target, **original** readings leave its location hidden.
**Centered** readings subtract it from the positional wires at every
time, making zero error observable. Both encodings receive identical
rewards. Apply one fixed permutation across all sensor wires throughout
each visit, including the future motion labels. Never pass the order,
target, body, delay or time to the predictor. Only completed outcomes,
the latest reading and proposed commands enter the live
[forecast routine](../../lab/continual/context.py). The second step
uses the predicted first movement. Weights remain fixed.

The four relabelings give **4,096 scored menus** and 81,920 proposal
scores per fit and estimator. They share physical measurements. They
are neither independent trials nor closed-loop visits.

## How to read the measurements

The [audit](../../lab/continual/attention/command_audit.py) exposes
`measure(net, seed)` for a configured 80 ms model. It returns the seed,
a summary and 32 cells split by prefix, history pattern, delay, goal and
coordinates. Each cell has 128 equally weighted menus. Average within
each menu first so extra channels or proposals cannot dominate.

For command *a*, let *R(a)* be its measured mean reward at 80 and 160 ms.
Use that same mean for the forecasts. The planner actually sends only
the first command and then replans. These measurements assess its
two-step forecast under a held command.

| Metric | Definition |
|---|---|
| `menu_regret` | Best measured menu reward minus the measured reward of the predicted winner. Lower is better. The first proposed command wins exact predicted ties, as in live control. |
| `zero_regret`, `random_regret` | Cost of always choosing zero or choosing uniformly at random from the entire menu. The latter is computed exactly. |
| `best_rate`, `zero_rate` | Fraction choosing any measured best command and fraction choosing zero. |
| `rank`, `rank_nonzero`, `rank_zero` | Fraction of correctly ordered unordered pairs. Use all pairs, two nonzero commands only, or a command against zero. Ties on either side count half. |
| `pair_regret`, `pair_zero_regret` | Mean reward lost by picking the predicted winner from each nonzero pair or from each command versus zero. Predicted ties split the cost equally. True ties cost zero. |
| `motion_rmse` | Compare predicted and measured changes **relative to the zero branch**, averaged in squared units across nonzero proposals, sensor wires and both endpoint times. Take the square root after averaging the menu errors. |
| `reward_rmse` | Same calculation on the scalar gap *R(a) − R(0)*, after taking each command's two-step mean. |
| `motion_null_rmse`, `reward_null_rmse` | Corresponding errors when predicting no difference between commands. |

Use the null errors to judge whether a small error reflects weak
physical effects. An error shared by all proposals cancels. Lower
regret here cannot establish survival, recovery, control beyond 160 ms
or transfer to an unseen mechanism. These are new draws from familiar
simulators and previously trained networks.

The [tests](../../lab/tests/test_attention_command_audit.py) use
untrained weights. They independently replay 20 ms physics ticks,
reconstruct whole histories through the live agent, check menu
generation and goal pairing, and verify exact losses on hand-worked
examples. Run from the repository root.

```sh
OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -W error -m unittest lab.tests.test_attention_command_audit
```
