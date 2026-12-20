# Retaining experience from pretraining

For these two update rules, select 256 examples without replacement from
the pretraining data. The selection stream uses the training seed and
index 9. It is disjoint from the independent source panel used to measure
forgetting. Each learner starts with fresh Adam state and uses rate 0.001.
No body labels or switch notifications enter the optimizer.

**Rehearsal** stores the fixed sample. For each new observation it draws
up to 16 compatible rows from the last 32 actual transitions and 16 from
the stored source examples. It averages the two mean gradients. The
domains have equal weight even before 16 fresh transitions arrive. When
no compatible source rows exist it uses recent experience only. This costs
a second gradient computation. It can miss rare examples.

**Importance** evaluates the gradient of each of the 256 source examples
once at birth. It averages squared gradients separately for each parameter,
then divides by the equally weighted mean of the per-array means, floored
at 1e−12. Discard the examples and keep these weights and a snapshot of the
starting network. Add 0.01 times the weighted displacement from that snapshot
to each update gradient. This is a diagonal sensitivity heuristic. Sparse
gradients can amplify protection of a few parameters. Each step samples up
to 16 of the last 32 compatible observations. Compared with plain anchoring,
both sampling and protection change. This comparison alone cannot isolate
the effect of the importance weights.

The [implementation](../../lab/continual/retention.py) accepts one source
layout per instance. It groups real observations by shape, so a change of
layout preserves learned weights and avoids mixing incompatible array shapes.
The model itself must support those shapes. The main screen uses two
motors and two sensors throughout.
