# Recurrent predictor

Each incoming transition combines two commands and two clipped, normalized
sensor changes with the previous 32-unit state. A learned recurrent matrix,
input matrix and bias feed tanh. The state **before** the next command predicts
a two-dimensional drift and a two-by-two motor response. Predictions depend
only on earlier measurements and the proposed command. Each imagined path
uses its own state. The live state is never replaced with an imagined one.

Both [this model](../../lab/continual/recurrent.py) and the [GRU](gated.md)
train with backpropagation through all 32 steps of each generated episode.
The training batch is 32 episodes, shuffled on each of six passes. There
are 131,072 unique transitions, 786,432 presentations and 768 updates at
0.002. The temporal network sees the same examples and passes with 6,144
updates on individual transitions in batches of 128. This is an equal
experience comparison. Optimization budgets and architectures differ.

Online updates at 0.001 or 0.0001 use up to 16 consecutive real transitions
with backpropagation through that window and all parameters. The starting
state is the recorded state at its oldest transition. The online optimizer
never rewrites earlier live states. Frozen weights still allow state changes.
The live state persists across bodies and continues from the most recent
state after each update. This truncation saves time and can lose longer
dependencies. Prediction retention uses fresh episodes starting at zero
state without mutating the learner.

See the [tests](../../lab/tests/test_continual_recurrent.py) for numerical
gradient, causality and non-mutating planning checks.
