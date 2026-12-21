# Can we tell when one random command beats zero?

**Test the mixed signal in training.**
Combining short and long scores reduced the loss from wrong choices in 8 of 8 comparisons.
The [rule](pair-protocol.md) was fixed at `66112cb` before testing
64 new starts. This study measures the potential value of training
examples using simulator copies. These measurements never enter
training. The [training test](branch-choice.md) uses separate examples.

## Why compare only two commands?

Much of our [two-step training](two-step.md) asks how much better
a random command was than zero. In an exploratory analysis of the
[previous test](averaged.md), we paired every nonzero proposal with
zero, scoring on one of four sequences and averaging the other three.
We rotated the held-out sequence and gave each recorded state equal
weight. Mixing the short and long estimates reduced the loss by 33.3%
on seven bodies and 6.1% on generated worlds. Those proposals
had been scaled toward zero. We now use fresh uniform commands.

## How much reward did each kind of mistake cost?

We measured both branches again with different future menus and
fit 460 or 341 in control after the first command. A correct choice
costs zero. A wrong choice costs the difference in mean reward over
1.20 seconds. **Lower is better** in the four cost columns.

- **Short** holds each command twice and compares the 160 ms returns.
- **One** tests the first command on one 1.20 second sequence with
  fit 460 replanning every 80 ms. **Long** averages three sequences.
- **Mixed** averages the Short and Long reward differences before
  deciding between the two commands.

Reduction is Short cost minus Mixed cost. Positive favors Mixed.
The 95% intervals resample all bodies and decisions from each start
together. Changed counts how often Mixed picked a different command.

| Group | Extra delay | Replans | Short | One | Long | Mixed | Reduction | 95% interval | Changed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: |
| Seven-body mean | 0 ms | 460 | 0.02771 | 0.02084 | 0.01724 | 0.01784 | +0.00987 | [+0.00715, +0.01275] | 1033/3584 |
| Seven-body mean | 0 ms | 341 | 0.02650 | 0.02470 | 0.02280 | 0.02213 | +0.00438 | [+0.00161, +0.00726] | 1033/3584 |
| Seven-body mean | 40 ms | 460 | 0.02913 | 0.02098 | 0.01891 | 0.01871 | +0.01042 | [+0.00811, +0.01282] | 1188/3584 |
| Seven-body mean | 40 ms | 341 | 0.02860 | 0.02603 | 0.02598 | 0.02558 | +0.00302 | [+0.00018, +0.00603] | 1188/3584 |
| Generated mean | 0 ms | 460 | 0.02178 | 0.02285 | 0.02159 | 0.01972 | +0.00206 | [-0.00100, +0.00504] | 323/2048 |
| Generated mean | 0 ms | 341 | 0.02123 | 0.02649 | 0.02218 | 0.01919 | +0.00204 | [-0.00024, +0.00433] | 323/2048 |
| Generated mean | 40 ms | 460 | 0.04686 | 0.04685 | 0.04408 | 0.04431 | +0.00256 | [-0.00193, +0.00704] | 578/2048 |
| Generated mean | 40 ms | 341 | 0.04736 | 0.05357 | 0.04942 | 0.04730 | +0.00006 | [-0.00454, +0.00497] | 578/2048 |

All four intervals for the seven evaluation bodies exclude zero.
All four intervals for generated worlds include zero.

## Reduction in loss by body

Each body has 512 sampled states per timing. States during resets
count. A zero first command can still produce movement and thrust.

| Body | 460 ordinary | 341 ordinary | 460 delayed | 341 delayed |
| --- | ---: | ---: | ---: | ---: |
| Telescoping arm | +0.01062 | -0.00011 | +0.00707 | +0.00677 |
| Reaching arm | +0.00889 | +0.00296 | +0.00908 | -0.00147 |
| Planar drone | +0.00749 | -0.00052 | +0.00581 | +0.00118 |
| Cart and pole | +0.02429 | +0.01230 | +0.03223 | +0.01287 |
| Tracker | +0.00521 | +0.00391 | +0.00755 | +0.00017 |
| Quadcopter | +0.00281 | +0.00470 | +0.00465 | +0.00015 |
| Rover | +0.00978 | +0.00739 | +0.00655 | +0.00145 |
| Sliding body | +0.00036 | +0.00109 | +0.01137 | +0.00141 |
| Spring joints | +0.00222 | +0.00365 | +0.00139 | +0.00098 |
| Paired rotors | +0.00662 | +0.00259 | +0.00104 | -0.00218 |
| Colliding discs | -0.00094 | +0.00083 | -0.00357 | +0.00004 |

These states come from actual fit 460 visits. Generated bodies
use center feedback. The training distribution also has random
prefixes, shifted and reached goals, and different wiring layouts.
Even a reliable teaching signal can be difficult to predict from
a short anonymous history. The copies are for measurement only.

[Saved differences](./data/pair-audit.json) · [Simulator](../../lab/continual/pair_audit.py) ·
[Analysis](../../lab/continual/pair_results.py) · [Reproduce](reproduce.md)
