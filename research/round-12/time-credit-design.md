# Does choosing the right command for 160 ms help over 1.28 seconds?

Recorded 23 December 2026 after a two-file exploratory check and before visiting the new worlds below. This follow-up holds the controller, actions and physical continuation fixed and changes how long we score the consequences. It does not alter any training run, nomination, adoption test or live decision.

## What prompted this

The [first action series](consequence-design.md) trains Amplified to predict differences between actions over four 40 ms events. The motor also learns from reward over an entire 64-event training life. A direct command can be worse in the first few events and still set up a better recovery. Even a perfect short forecast could then give the motor the wrong lesson.

We first checked Amplified fits 1240 and 1241 in **generated practice worlds**. Each row covers 576 questions. Entries are changes in mean reward relative to keeping the command the network actually sent. The best actual choice uses the evaluator's knowledge of the future.

| Fit | Best actual 160 ms choice scored over 160 ms | Same choice scored over 1,280 ms | Best actual 1,280 ms choice scored over 1,280 ms | Highest forecast scored over 160 ms | Highest forecast scored over 1,280 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1240 | +0.007966 | −0.006814 | +0.029901 | −0.000642 | −0.003884 |
| 1241 | +0.005781 | −0.003670 | +0.027278 | −0.000543 | −0.010493 |

These are exploratory observations. The first loss already appears when the forecast and evaluation both cover 160 ms. A mismatch in horizon cannot explain that loss. The actual short winner losing later suggests a **second** problem for any attempt to teach the motor from short wins. We test both problems separately.

The exploratory sample used CPU double precision, seeds 948417–948420 and 948421–948424 in layout order, and a vectorized evaluation of the seven continuations. It checked the issued branch against the first four events of an uninterrupted life. The new comparison checks all 32 events and uses the same batch shape for each command. None of those exploratory worlds enter the new measurements. The two files do reappear among the twelve trained controllers.

## A single intervention with four scoring intervals

* Use the twelve frozen Amplified continuations from the [first series](consequence-design.md), in order from training seed 1240 through 1251. Do not select a checkpoint based on this test. Each controller drives its own lives.
* Use the ordinary [practice simulator](../../lab/continual/loop/practice.py), variety 4, with 64 events, full-rate packets every 40 ms and 48 independent lives in each batch. Use four layouts of anonymous sensor and motor wires in order, 4 × 2, 6 × 3, 5 × 1 and 8 × 2. Draw one batch per layout. For zero-based training block b and layout j, use seed 946400 + 4b + j. Each run therefore supplies 192 physical lives and 576 questions.
* Use [the same draw order](../../lab/continual/loop/interference.py) as the motor experiment, including the price and the unused budget and alternative draws. After the uninterrupted trajectory, draw eight sets of six new commands uniformly in [−1, 1] per motor. Use sets 0, 2 and 4 at events 0, 16 and 32. The controller sees only the real packet. The evaluator asks its private, single-call forecast for each of those six alternatives and the original command. The estimate uses the network's third output coordinate, averaged over sensor–motor pairs and divided by five. All differences use the same reference.
* Start each continuation at the same physical and recurrent state **after processing the packet and before actuating the motor**. Only this first command can be replaced. On all subsequent events, the same controller acts on the branch's actual observations, feedback, changes and last issued command. Exogenous inputs, hidden physical parameters, pending motor delay, motor noise and all other draws match the unbroken life. No forecast dictates an action on that life.
* For the original command require exact agreement with every issued motor vector and every reward of the corresponding 32 events of the uninterrupted life. Also check the complete physical state and recurrent state at the end of those events. Store the unbroken 64-event rewards and commands, all initial choices, forecasts and full reward traces. Padding after the last actual motor is zero. Use CPU double precision. A replay checks all fields exactly, including the checkpoint identity.

## How to read the comparison

Score each continuation by mean reward over its first 4, 8, 16 and 32 events. The four horizons span 160, 320, 640 and 1,280 ms. Choose the command once, then score it on the **same continuation** at every horizon. Compare keeping the issued command, drawing uniformly from all seven, drawing uniformly from the six alternatives, following the highest forecast, and picking the actual best command over each of the four horizons. These are evaluation choices only. Split weight evenly over tied maxima. Uniform choices use exact averages over the set.

The main diagnostic is the gain from the **actual 160 ms winner** over the issued command when scored over **1,280 ms**. Also measure the gain still available in the seven choices at each horizon. Decompose the forecast's missed reward at every horizon into two signed differences.

1. **Horizon cost** is the best realized outcome at that horizon minus the realized outcome of the actual 160 ms winner, both scored at that horizon. It is zero at 160 ms and nonnegative thereafter.
2. **Forecast cost** is the realized outcome of the actual 160 ms winner minus the realized outcome of the forecast's favorite, again using the same scoring horizon. At 160 ms it measures missed reward from imperfect prediction. At longer horizons it can turn negative if a short-term mistake happens to help later.

For each choice, average its positive gains and the magnitudes of its losses separately, including zeros. Count the probability of doing worse than the issued command, matching an actual winner, and coming within 5% of the seven actions' realized reward range of that winner. The last measure distinguishes consequential disagreement from choosing a nearly equivalent action. An exactly flat question gives every choice full credit for being best and near best. The tolerance only describes the results. No threshold reaches the controller. On tied forecasts average each command's harm and benefit separately before averaging across questions.

For the trained 160 ms question report mean absolute error on predicted alternative-minus-issued differences, predicted gain of the highest forecast, and mean optimism of that choice (predicted minus realized gain). Average equally over questions within a training block. Bootstrap complete training blocks with 20,000 draws and seed 12009 using [the shared paired calculation](../../lab/continual/loop/statistics.py). Intervals are descriptive. Overlapping questions, motor wires and physical events supply no additional independent training runs.

Choosing among seven actions in hindsight does not show that a controller could anticipate the winner. Unobserved changes and the reactions of the controller later in the episode can change the best choice. Agreement here would still leave open whether the forecast transfers to new bodies and whether a policy can improve a full visit by learning from a different horizon.

## Reproduce

Use the [training interpreter and single-thread environment](reproduce.md). With the corresponding first-series model files already available, run all fits or add `--fits 1240` to each command for one block.

```sh
"$gpu" -u -m lab.continual.loop.time_credit --evaluate --resume --jobs 1
"$gpu" -u -m lab.continual.loop.time_credit --replay --jobs 1
```

The [measurement program](../../lab/continual/loop/time_credit.py) runs on the CPU and keeps one archive per fit under `time-credit/`. [Results](time-credit.md) · [Local motor teaching](actor-design.md) · [How forecasts narrow the choices](shortlist-design.md)
