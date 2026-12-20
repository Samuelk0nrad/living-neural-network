# Can one training schedule serve both arms?

In the first [four-step experiment](multistep.md), training on cumulative
motion raised average reward on the delayed arm by 0.135 and lowered it
on the ordinary arm by 0.102. The [recorded trials](./data/multistep.json)
also show a split in command choice. The mean gap from the best simulated
grid command fell from 0.042 to 0.030 on the delayed arm and rose from
0.073 to 0.086 on the ordinary arm. Can we retain the benefits of each
objective by changing which batches train for each horizon?

[Chiappa and colleagues](https://arxiv.org/pdf/1704.02254#page=5)
found a tradeoff between short and long forecasts in action-conditioned
video. The number of consecutive predicted inputs mattered. We keep
four-step sequences intact when we train on predictions.
[Benechehab and colleagues, appendix D.3](https://arxiv.org/pdf/2402.03146#page=20)
found that useful multi-step losses could still put substantial weight
on short horizons. Here we allocate whole updates to each objective to
preserve the example budget.

[Bengio and colleagues](https://arxiv.org/pdf/1506.03099#page=4)
gradually reduced the use of measured inputs during sequence training.
We change objectives between batches and differentiate through each
rollout. Whether a curriculum helps is open. In a control study,
[Lutter and colleagues, figure 9](https://arxiv.org/pdf/2109.14311#page=14)
found that increasing the horizon over training gave similar or worse
reward than starting with the multi-step loss.

## Development protocol fixed before fitting

Use fresh training seeds 160–165 and four matched lives per seed
(23000–23023). For each seed, initialize four copies of the same
3,745-weight predictor. Each sees the same 1,024 varied episodes from
the four training families, two readings and two motors, in identical
shuffled batches. Keep the tether closed. The learner sees no task name
or delay flag. Every label is a measured response to a recorded command.

Keep the [original losses and budget](multistep.md#protocol-fixed-before-fitting).
Each update uses 32 blocks of four actions. Each pass has 256 updates.
Use 16 passes, a single Adam optimizer per model at 0.002 and 4,096 updates
total. Carry that optimizer across objective changes. The first loss
scores each change after a measured history. The second scores cumulative
change after the predictor supplies its own history within each block.

| Schedule | Four-step updates per pass, passes 1–8 | Passes 9–16 | Total four-step updates |
|---|---:|---:|---:|
| `teacher` | 0 | 0 | 0 |
| `path` | 256 | 256 | 4,096 |
| `mixed` | 128 | 128 | 2,048 |
| `curriculum` | 64 | 192 | 2,048 |

Use one random ranking of batch positions per pass, independent of the
training data shuffle. Assign the top positions to the four-step loss,
the rest to ordinary training. Share the ranking between schedules.
Each mixed schedule makes exactly 262,144 predictions under each loss.
Equal update counts do not guarantee equally large gradients.

## How to decide

The primary test compares `mixed` with both single-objective schedules.
Test `curriculum` by the same rule and report both. Use mean reward over
the full 20-second visit on each arm. Average the four paired lives per
seed first, then the six seed means. Give each arm equal weight.

1. For each arm, take the higher mean reward of `teacher` and `path` as
   the reference. For each schedule compute the larger of its two
   shortfalls from those references. A gain above a reference is a
   negative shortfall.
2. A mixed schedule qualifies for follow-up if it **reduces this worst
   shortfall and raises the two-arm average** compared with each of the
   two single-objective schedules. Both comparisons must be strict.
3. If both qualify, prefer the smaller worst shortfall, then the higher
   two-arm average and finally `mixed` for an exact tie. If neither
   qualifies, keep the separate baselines. This rule selects a candidate
   for independent evaluation. It cannot establish an improvement on
   new mechanisms.

Keep all [forecast, command and control probes](multistep.md#development-measurements).
Report changes for each training seed, both arm means, early reward,
the gap from the best two-step grid command, action-effect error, drone
reward and crashes. Check drift against stillness on all four source
families and the three transfer bodies at 1, 2, 4 and 8 steps. For a
relative measure of squared error at each horizon, divide the sum of
squared drift RMSEs by the sum of squared no-motion RMSEs within a body
or family. Each replay contributes equally many prefixes. One means
the same squared error as predicting no motion. These diagnostics do
not select the schedule.

Run from the repository root with

```sh
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  .venv/bin/python -m lab.continual.mixed_horizon --jobs 3 --output lab/.cache/multistep/mixed-horizon.json
```
