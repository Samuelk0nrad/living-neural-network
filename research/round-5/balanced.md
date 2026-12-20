# What happens if wires compete for weight?

## Why did reversing the rewards change nothing?

In the [wire study](wire-probe.md), reversing the rewards supplied to
the learned multiplier preserved all 336 visit summaries exactly. We
retrained the original reward condition once with seed 90. Its 48
generated visits and eight native visits matched the saved scores.
At each planned choice we also scored the same candidate commands with
the reversed model on the identical history.

On the first planned command, decision 10 of slide 16000 in original
units, the largest input difference was 6.53. The five original gains
were 1.999961, 1.999959, 1.999969, 1.999938 and 1.999972. The upper
limit is 2. Although the inputs changed, the output function had almost
no slope left.

| Measured on 9,318 planned decisions | Value |
|---|---:|
| Range of actual gains, seed 90 | 1.998395 to 1.999976 |
| Median spread between wires within a decision | 0.00002353 |
| Median largest change in a gain under reversal | 0.00002334 |
| Median largest change in a candidate's predicted total | 0.00000127 |
| Median gap between first and second place | 0.00729343 |
| Decisions with some change of candidate order | 10 |
| Decisions with a different winning command | 0 |

Every planned choice saw different gain inputs, gains and predictions.
Even the largest ratio of the spread of the 25 score changes to the
gap between the two best original scores was only 0.8621 after rounding
up. No runner-up could overtake the original winner. Random exploration
does not consult the model. This explains the exact match on seed 90.
The other five fits have matching saved scores but were not traced.

Reproduce the check from the repository root with the original
[measurements](./data/wire-probe.json) present.

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m lab.continual.gain_diagnostic --init 90
```

The [diagnostic](../../lab/continual/gain_diagnostic.py) prints a compact
JSON summary. The fields `gain_min`, `gain_max` and `gain_span_median`
describe the original gain. The median of the largest absolute changes
per choice is reported in `input_change_median`, `gain_change_median`
and `total_change_median`. The latter concerns the sum over both imagined
steps. `margin_median` and `max_relative_span` measure the gap and the
largest ratio described above. The first choice is included separately.

## Follow-up protocol before fitting

The gain can increase the scale of every wire at once. That changes
the effective strength of the temporary regression even if the network
never learns which wire matters. Remove this common offset before the
final nonlinearity. Keep all 4,058 parameters and train every layer.

For each prediction let z be the vector of final scores for the visible
wires. Cross the two [sources of evidence](wire-probe.md), Motion and
Reward, with these two transformations.

- Original uses `1 + tanh(z)`.
- Centered uses `1 + tanh(z − mean(z))`. The mean is over the wires of
  one example. Backpropagate through this mean. If there is only one
  reading, its gain is exactly one and its gain gradient is zero.

Centering removes a shared offset in z. It does not fix the mean after
tanh or rule out individual saturation. The idea is related to
[normalizing activations within one example](https://arxiv.org/abs/1607.06450).
We use only centering, with no division by the spread and no additional
bias or multiplier. No sensor is identified by its position, body,
units or importance to the simulator.

Use fresh training seeds 150–155. Match starting weights, 4,096
32-decision episodes, varied hidden goals, original sensor units, all
four development physics families and layouts, order, loss and optimizer
across the four fits for each seed. Use eight passes of 128-example
batches for 8,192 Adam updates at 0.002. At evaluation freeze all
weights and keep updating the eight real outcomes. Run a second
evaluation of each Reward fit with the order of rewards reversed
only in the gain inputs. No additional fitting is allowed for this
diagnostic.

Use the [previous evaluations](wire-probe.md) with fresh seeds. Each
training initialization contributes four paired instances per test.
Seeds 22000–22023 use slide, lattice, rotors and contact in all three
unit settings. Compare reward over decisions 101–200 following the
hidden reversal. Average families within an instance before counting
paired wins or training-seed means. Seeds 22100–22123 use the native
tracker and arm. Compare each body's whole 200-decision mean with the
other conditions and zero commands. Keep the two-step planner, 25
proposals, eight initial random commands and 15% further exploration.
These are development tests. The tether stays closed.

Record `gain` during actual planned choices only, once per decision.
Each visit stores the number of plans, minimum, maximum, mean, the
mean within-decision spread across wires (`span`) and the fraction
below 0.01 or above 1.99 (`near_limit`). These diagnostics measure
how weights are used. The selection criteria use control reward.

## What would justify a change?

The primary comparison is Centered Reward minus Original Reward when
the three extra readings have quarter-size units. Require a positive
mean difference and positive differences for at least five of the six
training seeds. Show all means and paired wins. This is a development
decision rule, with no claim of statistical significance.

Recommend replacing the motion reference only if that test passes and
Centered Reward also beats both Original Motion and its own reversed
diagnostic by the same criterion on the quarter-size test. In addition
require no drop in the mean relative to Original Motion separately
for original units, random units, tracker and arm. Report the Centered
Motion control whether or not any criterion passes. This distinguishes
the effect of changing the gain function from the effect of changing
the information it receives.
