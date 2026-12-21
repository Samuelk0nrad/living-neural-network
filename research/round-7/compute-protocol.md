# What can each model learn in four seconds on the GPU?

The [first scaling comparison](scale-protocol.md) trains each model
for 8,192 updates. Equal updates have different costs. This separate
diagnostic asks how much control performance we can buy with the
same approximate GPU training time on the local 4080 SUPER. It cannot
change a selection decision or nominate a controller.

## Fix a time budget before measuring these fits

Compare the four sizes and three motion rules in the eight-pass,
32,768-visit group. Use all six development seeds. A four-second budget
is shorter than the fastest complete fit observed so far. The earlier
pilots and partial GPU fits inform that number. This test is specific
to this hardware and software.

Collect the six full training times for each setting. Use the median
seconds for 8,192 updates to choose one fixed update count for that
setting. Round 8,192 times four divided by those seconds to the nearest
multiple of 16. Cap at 8,192. Use the same length for all six fits of
the setting. Save the exact lengths and measured times for reproduction.
A future run can reuse these lengths on other hardware. Do not select
lengths by score.

Use the same weights at initialization and an exact prefix of each fit's
training batches. Each update still includes 256 comparison pairs. Time
only the training loop including exporting updated parameters, as in the
original GPU study. Exclude the common initial generation, disk access,
device upload and graph setup. Alternate settings in a shuffled order
with `default_rng(7314)` within each seed. Do not run any other experiment
on the GPU at the same time. Show all measured timings. Call a comparison
time matched only if both median measured times are within five percent
of four seconds. This measures cost on this machine. It makes no claim
of exact equality in arithmetic operations or energy used.

## Compare performance

Keep the existing Adaptive 8/16 rule for every file. Evaluate all 72
trained controllers on the same seven bodies and starts 44000–44023
with 0 and 40 ms motor delay and the full set of development goal checks.
Report ordinary failures and failures with delay. Compare equal times
across architectures and the full versus truncated schedules within
each setting. Use paired differences by training seed. Show all scores
even when timing or control is poor. These are familiar development
starts, so no winner here can establish generalization.
