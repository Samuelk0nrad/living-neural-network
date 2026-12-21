# Why can a wider model predict better and steer worse?

**Test smaller Adam steps on the weights that sum over a growing
number of inputs.** Keep the existing initialization, objectives, data,
planner and deployed architecture. This isolates a width-dependent
change in how the network learns. We have no control result for this
change yet.

## What the completed experiments show

The [GPU comparison](scale.md) gave Small through Largest the same
32,768 generated visits for each seed, eight passes, batches of 256
paired forks and 8,192 updates. Increasing capacity from about 277,000
weights to 1.08 million improved both control means in **zero of six**
comparisons across three movement models and two feedback rules.
The six comparisons share weights and starts.

The [fresh synthetic test](unseen.md) separates two problems.

* **A better fit can still steer worse.** Medium reduced validation
  loss in 17 of 18 paired comparisons with Small. Only two of those 17
  improved both control timings under Adaptive 8/16. Training compares
  a random command with zero on generated trajectories. The controller
  ranks 19 or 21 commands, then acts on its own history under a body's
  reward. [Synthetic validation](../../lab/continual/attention/unseen.py)
  also uses eight outcomes, penalty 0.01 and no online calibration.
  Control uses penalty 0.001 and [calibration](../../lab/continual/context_learning.py).
  Lambert et al. found a related [prediction versus control mismatch](https://proceedings.mlr.press/v120/lambert20a.html)
  with one-step likelihoods. Our two-step reward contrast already
  addresses part of that mismatch.
* **At the largest size even optimization looks weaker.** For the
  original predictor, increasing width from 512 to 1,024 raised mean
  loss over the first 1,024 updates from 0.21314 to 0.22882. The gap
  shrank by the last 1,024 updates (0.14377 to 0.14486). Validation loss
  was almost unchanged (0.14165 to 0.14166). This gives little evidence
  for ordinary memorization as the whole explanation.

Fit 344 matters. Subtract the 512-wide control from the 1,024-wide
original, using Adaptive 8/16 and the [six paired fits](./data/scale.json).
Ordinary and delayed changes average −0.05037 and −0.07179. Omitting
344 after seeing its outcome changes those to +0.00366 and −0.03066.
All six delayed pairs lost. With 344 omitted, the largest attention
and signed models still lost on average at both timings. This is a
sensitivity check. The primary comparison includes all fits.

The [four-second test](compute-protocol.md) truncates each optimizer
schedule according to measured runtime. It changes how many examples
are seen. [Repeat versus Expand](volume-protocol.md) changes diversity
at a larger batch size. Neither comparison isolates the scale of a
parameter update.

## What actually changes with width

[PortPredictor](../../lab/continual/ports.py) already initializes its
shared context matrix with standard deviation `0.3 / √W` and its final
motion vector with `0.1 / √W`, where W is the hidden width. The history
and command projections have fixed input size. The same seed reproduces
the examples and shuffle, though different shapes consume different
random draws. In the original predictor, the square context matrix
grows from 57% to 97% of all weights. The [reward features](../../lab/continual/value.py)
and [sensor weighting](../../lab/continual/context.py) stay at 313
parameters in total. Widening mainly buys capacity for shared motion.

[The trainer](../../lab/continual/attention/accelerated.py) uses one
base rate of 0.002. Moments are separate for every coordinate. Packing
the parameters into one vector does not mix their gradients. With the
project's [Adam convention](https://arxiv.org/pdf/1412.6980#page=2),
the first update for gradient g is
`−0.002 g / (|g| + 1e−8 / √0.001)`. Most coordinates can move by nearly
the same absolute amount despite their smaller initialization. For the
original predictor, the median first-step RMS relative to the motion
vector's initial RMS rises from 14% to 64%. Only about 2% of the largest
context matrix's gradients are below the effective epsilon on this check.

That change matters when many terms point the same way. Using the
first [training minibatch](../../lab/continual/attention/scale_data.py)
of each seed 340–345, I computed the full two-step gradient at
initialization, keeping all weights read-only. Below are medians of
six paired Largest / Small RMS ratios. Each column isolates one effect.

| Predictor | Initial motion | Readout change | Context change | Readout change in command difference |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.94× | 19.90× | 20.95× | 6.05× |
| Attention | 0.99× | 23.46× | 23.59× | 6.74× |
| Signed | 0.95× | 23.56× | 23.68× | 6.60× |

Readout change is the initial hidden activity times the proposed motion
vector update. Context change uses the mean sensor state times the
proposed context matrix update, before the final tanh. The last column
subtracts the zero branch from its paired command before taking RMS.
These are exact effects on individual linear maps at fixed inputs,
computed in CPU float64. No weights changed. They cannot establish
what simultaneous updates, later moments or closed-loop control will do.
In particular, the command difference grows much less quickly than the
overall change. A smaller rate could slow learning that difference.

## One experiment worth running

Keep the current initialization. Multiply the **final Adam update**
of each projection with a growing input dimension by the ratio below
raised to a common exponent. Scaling raw gradients would largely
cancel in Adam's normalization. The [rate helper](../../lab/continual/attention/width.py)
returns one scalar for each tensor.

| Motion parameters | Ratio | Large original | Large signed |
| --- | --- | ---: | ---: |
| Shared context and motion output, indices 2 and 7 | Small W / W | 48/512 | 41/480 |
| [Retrieval](../../lab/continual/attention/retrieval.py) output, index 12 | Small projection width / projection width | — | 16/64 |
| Fixed-input projections, biases and reward parameters | 1 | 1 | 1 |

Exponent 0 reproduces the current rule. Exponent 1 targets the roughly
linear growth of the total readout change. Exponent 0.5 is a useful
control because the *relative* step on the individual weights grows
more slowly. For the original predictor, these two alternatives give
expected first-step command difference ratios of 0.28× and 1.31×,
respectively, from the unchanged 6.05×. Neither balances every effect.

[Everett et al., Figure 3 and §4.2.1](https://arxiv.org/pdf/2407.05872#page=12)
found that ordinary initialization with constant input-layer rates and
inverse-width hidden and readout rates performed well with Adam in
language models. Their constants were tuned. Their alignment assumptions
can change during training, and this controller also has multiplicative
gates and a fitted reward correction. [Yang et al., Table 3 and Definition 4.1](https://arxiv.org/pdf/2203.03466#page=5)
describe additional initialization and attention changes for full μP.
This trial leaves those alone. In particular the query-key contraction
still divides by the square root of motors times head width. The effect
of growing that head width remains an open question.

Start with Large original and Large signed. The former isolates the
two common projections. The latter tests the movement rule selected at
Small. Twelve new fits per nonzero exponent would take about 101 seconds
of GPU training at the [old median costs](./data/scale-times.json), excluding generation,
setup and control visits. Keep the 8,192 updates, loss, batch order,
precision and Adaptive 8/16. Check that the Small multiplier is exactly
one, that its training replay is unchanged and that every other run
matches its original initial weights and example digest. Record the
actual projection changes throughout training to detect undertraining.

Before scoring, lock the comparison against the same architecture at
its old rate and against its Small counterpart. Use the same seven
development bodies, both delays and goal checks. Require improved means
and four of six paired wins at both timings, a positive combined gain
after omitting any one body, and report all failure counts. A gain over
the old Large run alone would support a rate effect without showing a
benefit from extra capacity. Reserve any generalization claim for a
separate locked comparison on fresh fits and starts.

## Reproduce the initialization check

The [CPU diagnostic](../../lab/continual/attention/width_probe.py)
uses the original first 256 pairs for each seed and the analytic NumPy
gradient. It creates fresh initial weights and never calls an optimizer
or runs a controller.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
.venv/bin/python -m lab.continual.attention.width_probe
.venv/bin/python -m unittest lab.tests.test_attention_width
```
