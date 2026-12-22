# Follow-up · Can a sensor learn which other readings matter?

Registered on 22 December 2026 after the primary [choices](decisions.md)
and [complete visits](visits.md), before any results from the
[separate placement comparison](sensor-protocol.md). Cross missed
0.001277 less reward than an equally large Local model but 0.000218
more than Original. Cross lost full-visit reward to Original in
eleven of twelve training pairs at each timing. The average of
every other sensor might conceal specific relationships. That
is a hypothesis. Another possibility is that the simpler model
already handles the relationships these examples can teach.

## Change how the existing reward features interact

[Lee et al.](https://proceedings.mlr.press/v97/lee19d.html) use
attention to model relationships in unordered sets. We will test
one small, shared operation on the sensor axis, using scaled dot
products as in [Vaswani et al.](https://arxiv.org/abs/1706.03762).
The model still uses the same eight-step motion predictor and the
same reward regression. The earlier [reward transformer](../round-7/README.md)
attended to observations across time. Here the readings interact
**within one observation**, before the reward estimator uses it.
Nothing connects different actions, examples or time steps in this
operation. There are no wire names, positions, body labels or goals
as inputs.

Each reading i already has 24 features hᵢ after the motion gain.
Project them to twelve numbers zᵢ = hᵢ A using the same matrix
for every reading, with six queries qᵢ and six keys kᵢ. Use all
twelve coordinates as the value, after tanh. This keeps both
halves trainable even when the attention weights are fixed.

- **Self** takes only the value of the same sensor.
- **Uniform** averages the values of the other sensors.
- **Select** weights the other sensors by softmax of qᵢ · kⱼ / √6.
  One other sensor necessarily receives all the weight. With no
  other sensor, both cross-sensor transforms leave hᵢ unchanged.

For the resulting context cᵢ, use hᵢ × (1 + tanh(cᵢ B)), with a
shared 12 × 24 matrix B. Start A with a seeded Xavier uniform draw
and B at zero so all start at the original function. All variants
add the same 576 weights as the earlier Cross and Local. The hidden
projection changes the feature family. Compare **Select with Uniform**
to isolate weighting. Compare with Self to test cross-sensor access.
Train all three with the same tensor operations including the score
matrix, applying the corresponding fixed mask and a score scale of
zero for the controls. Measure actual training cost. The CPU may
simplify the fixed weights. Pairwise attention costs quadratic work
in the number of sensors. Measure controller latency separately.

## New seeds and fixed comparisons

Ten treatments, each trained from twelve seeds. Include Original and
each of Self, Uniform and Select in three positions. Change both the
prior and correction, just the prior, or just the correction. Use
Original training with eight outcomes, penalty 0.01 and no slope.
All ten use live Adaptive 8/16. Training seeds are 960–971, starts
152000–152095, paired resampling seed 9619. Match data, updates,
parameter initialization of shared layers and all other settings
in the [main design](protocol.md). Check permutation symmetry, CPU
and training equivalence, gradient flow and isolated commands before
starting. Use distinct starts from all three other studies.

The three primary contrasts compare Select in each position with
Original on 10,752 identical decisions. Apply the same Holm adjustment,
ten wins and paired interval requirements. Also require ten wins and
a negative interval against **both** Self and Uniform at that position.
Report the fixed-weight controls for all three positions as diagnostics.
For each Select fit, also score a copy with weights on other sensors
forced equal at inference, holding all learned parameters fixed.
Require identical motion forecasts. These extra observers do not
drive or count towards qualification. No pooling between studies.

Repeat the full visits, all timing, transfer, goal, switch and crash
checks in the main design. Any recommendation still needs the gain
to survive removing any body, both driving improvements with at
least ten wins each, no protected loss and no extra ordinary failures.
For diagnosis, measure 1,000 controller cycles per layout with
the [existing timer](../../lab/continual/attention/latency.py) on
the first seed in all ten treatments after training. Report the
99th percentile against the 80 ms decision budget, separately from
the statistical checks. No file selection or change to the live
default follows from this experiment alone.
