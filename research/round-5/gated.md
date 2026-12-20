# Gated recurrent predictor

The [GRU](../../lab/continual/gated.py) replaces the tanh state transition
with trainable update and reset gates plus a tanh candidate. It retains
the six-number action-conditioned readout. Width 32 yields exactly 3,750
parameters. The three groups of 4×32 input weights, 32×32 recurrent weights
and 32 biases make 3,552 parameters. The readout adds 198.

The state, learning rates, pretraining and online updates follow the
[recurrent protocol](recurrent.md). This matches the parameter count and
experience of the eight-step temporal model, with different optimizer step
counts. [Numerical checks](../../lab/tests/test_continual_gated.py) cover
all eleven parameter arrays. An initial derivative had the temporal order
wrong. We corrected it before running comparisons. The readout sees the
state before consuming the current transition. The gates at that transition
receive gradients from later predictions.
