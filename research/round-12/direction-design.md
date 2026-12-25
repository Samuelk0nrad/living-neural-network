# Can a forecast tell which small change to make?

Recorded before the local measurements. The [action-effect tests](effect-design.md) compare independent commands. Here we ask whether the same forecasts can distinguish two commands **near the one the network actually sent**. This is a simulator diagnostic. Neither the alternatives nor their outcomes enter the live policy.

## What stays fixed

W at update 3,072 drives for 20 seconds, acting every 40 ms. Use the same seven primary bodies, 0 and 40 ms motor delays and 16 fresh starts numbered 328000–328015. Sample the first command of 80 ms cycles 0, 3, 8, 16, 32, 63, 125 and 224. That gives 896 checks per delay. Checks in the same visit share a history.

All readers receive W's observations, feedback, actual commands and motor noise. Each retains its own recurrent state. At a check, draw one equally likely sign per motor from a separate random stream keyed by start and cycle. Use the same signs at both delays. Add 0.1 times this vector to the sent command and subtract it in the other direction. Clip both to the motor range of −1 to 1. Save all three commands. Report the mean absolute separation per motor and the fraction of motor coordinates where a bound shortens a step. Each check has equal weight regardless of motor count. At a bound one side can coincide with W, and the two steps can have different lengths.

Have every reader forecast all three commands **before** running any branch. Copy the full physical state, the pending action and W's memory separately for each command. Change only this first command. W then responds to that branch's observations and rewards using the same random draws. Require the original command's four rewards to match the live stream exactly. With delayed motors, require the first reward to match across all three branches. Continue the main visit from the unmodified state.

## What to measure

Compare each predicted difference against mean realized reward differences through 40, 80, 120 and 160 ms, including time spent waiting for the motors. Each reader gives one forecast per command. Testing it at several horizons does not turn it into four independent forecasts. A common reward reference cancels in the differences.

* **Ordering** compares plus against minus. A second comparison pools the two nudges, each measured against W. Count exact physical ties separately. Give a tied prediction half credit and omit tied outcomes from accuracy. Also weight correct order by the absolute measured gap. When all outcomes tie, both accuracies are undefined. Include all comparisons in signed error (estimate minus outcome), absolute error and the error of always forecasting zero difference.
* **Value of the direction** compares the reward on the predicted better side with the mean of the two sides and with the original command. A tied prediction uses the two-side mean. The better measured side gives a hindsight upper bound among these two nudges. Count checks where neither improves on W. Choosing the better side can still harm the controller if W already did better than both.

Gap-weighted accuracy and gain over a random sign measure the same ordering skill. If the measured better side beats the two-side mean by `B` on average and the weighted accuracy is `A`, then the forecast gains `(2A − 1) × B` over random. Add the mean change from W to a random side to recover the gain over W. When every outcome ties, both gains over random are zero.

The [implementation](../../lab/continual/loop/direction.py) measures finite changes, including subsequent responses of W. It cannot establish the exact derivative at W's command, the effect of repeatedly changing actions or how a reader would drive on its own. The sign tape, clipping and comparisons exist only in this test.
