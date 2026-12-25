# Would examining more actions help?

Recorded 23 December after the first development studies of seven commands, before the independent action continuations and before calculating these curves. This is a descriptive reanalysis of the [independent measurements](consequence-design.md). No training method is selected on these results.

## Question

A larger set of actions has a greater chance of containing a good alternative. A controller also has more chances to make an unusually optimistic forecast. The important quantity is the measured improvement over the command it would have sent immediately. The [research note](research.md) gives some precedents.

For each of the three series, use the same seven primary bodies, two delays, eight starts per block, eight measurement times and twelve training seeds as the [command test](effect-design.md). The sent command is always available. Zero additional actions means keeping it. For each number from one to six, average over **every subset of that size** of the six independent uniform challengers. There are 64 subsets including the empty one. Keep the six draws together within each question. They do not give 64 independent observations.

1. **Forecast gain** is the highest forecast minus the forecast for the sent command.
2. **Realized gain** is the actual improvement from the action with the highest forecast over the sent one, averaging over tied winners. The evaluator measures mean reward over four 40 ms intervals with the controller back in charge after the first command.
3. **Possible gain** is the best actual improvement in the same subset. Only the evaluator can compute it. **Optimism** subtracts realized from forecast gain and can be negative.
4. Calculate the same realized gain on the shared Parent histories to separate the quality of the acting policy from that of the forecasts. On those histories the Parent also makes all subsequent real decisions.

The endpoints with one and six challengers must reproduce the existing one-challenger and best-of-seven measures. The model never learns from or acts on these selections. The curves describe one decision at a time, before charging for computation. They do not estimate the performance of a controller repeatedly picking whichever forecast looks best. Uniform action proposals can be particularly poor in high dimensions. They serve as a common probe of the learned weights.

## Can its self-estimate tell us where to look?

Before the new actions are drawn the acting network already reports its estimated probability of beating a random command. Test whether less confident readings identify questions where a search could help. Only use its own histories. At each body, delay, measurement time and training seed, assign half of the starts the six additional alternatives and the other half none. Favor the lowest probabilities. Share inclusion mass equally among ties at the boundary. Compare with the exact expectation of assigning the same number of searches uniformly at random within the group. No outcome is used to set this budget or break a tie.

Show the difference per **all** decisions for both possible and realized gain. A network might identify where there is room to improve and still miss the better action. This allocation uses rankings across simultaneous independent simulator lives that a single live controller never sees. It is an offline diagnostic of the information in the output, with no change to the motor rule and no additional network.

Summarize the two lags separately and together. Use the existing paired bootstrap over whole training seeds for the gain from the sixth versus first breadth setting, and for the allocation contrasts. Intervals describe sensitivity to training seeds with these bodies and starts. There is no separate acceptance test for this large group of related diagnostics. [Measurements](breadth.md).

## Does it work closer to the training distribution?

We added a practice comparison after observing that seven of forty exploratory checkpoints gained reward by following their top forecast on fresh generated lives. The independent continuations had not started. Repeat the subset analysis on each model’s own histories in the [practice probe](order-design.md). The simulator uses its ordinary exposed goal and one 40 ms sensor cadence. It draws a motor lag per life. Practice results pool those lags, including fractional delays. It records forecasts and physical outcomes without the initial probability, so this part has no confidence allocation measure. The comparison can identify opposing results in the two environments. The magnitude of a reward unit can differ between them.

## What if searching always loses?

Added on 23 December after a reviewer checked the development screen, before training the independent action continuations. Keep both original allocation comparisons. Also report each strategy against the immediate command, with paired intervals. The random strategy has expected gain equal to half the measured gain from six alternatives. The targeted strategy weights each decision's gain by its allocated share. A positive difference between strategies can still mean both underperform the original action.
