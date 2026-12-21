# Does the controller remember more at the right moment?

**Recent errors contain useful information about when to trust older
feedback.** On the same measured paths, moving the observed mixtures
to random times within a visit raised error for every goal type. The
model still trusted some old evidence when forgetting it would have
helped. The short estimate alone predicted rewards better just after
a goal reversal and slightly better on moving targets.

This is a diagnostic on the [development files](adaptive-choice.md).
It does not change any decision, select another method or enter the
[confirmation](adaptive-results.md).

## Predicting the next reward given the observed movement

The controller chooses its action before seeing the outcome. We save
two reward estimates from its current memory and the fraction assigned
to the longer one. Next, given the **same measured sensor readings**
after the step, we ask what reward each estimate assigned to those
readings. Only then do the readings and reward become past experience.
This isolates errors in assigning reward from errors in predicting
motion. Using actual next readings this way is only for evaluation.

The table reports root mean squared error over observed rewards.
Smaller is better. Long share is the mean fraction the model assigned
to the 16-outcome estimate. Half always mixes both estimates equally.
Visits ahead counts visits where adaptive error is below expected
shuffled error.

| Goal | Outcomes | Long share | 8 | 16 | Half | Shuffled | Adaptive | Visits ahead |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Center | 22,272 | 53.1% | 0.0820 | 0.1039 | 0.0863 | 0.0924 | 0.0781 | 96/96 |
| Ring | 22,272 | 55.6% | 0.3236 | 0.3252 | 0.2972 | 0.3183 | 0.3116 | 65/96 |
| Reversal | 22,272 | 58.0% | 0.2088 | 0.2391 | 0.2045 | 0.2242 | 0.2024 | 91/96 |
| Moving | 5,568 | 38.2% | 0.1834 | 0.2465 | 0.1970 | 0.2059 | 0.1843 | 24/24 |
| After reversal | 1,536 | 32.6% | 0.6091 | 0.7301 | 0.6291 | 0.6352 | 0.6282 | 62/96 |

Over all reversal visits the long share was 58%. In the first sixteen
decisions after the goal changed, it fell to 33%. The short estimate
was best in that interval. On the ring, the simple equal mix had lower
error than the adaptive estimate. These scores describe predictions
on the paths the adaptive policy visited. A different controller would
change those paths. The table cannot tell us whether deploying a
constant mix would improve control.

## How to verify it

We used six development networks and four starts per network. The
center, ring and reversal tasks each cover four generated families.
The moving goal uses one. All 312 visits reproduced their original
second-half scores exactly. We skip the first 18 decisions so both
estimates have all the required outcomes. This leaves 72,384 observed
rewards. The final row reuses the first 16 decisions after the change,
or 1.28 seconds of each reversal trial.

For the shuffled estimate let `a` be the short estimate's error, `d`
the long error minus the short error and `w` the observed fraction of
the long estimate. The actual squared error is `(a + w × d)²`. Averaging
over all permutations of the weights within that visit gives

```text
mean(a²) + 2 × mean(w) × mean(a × d) + mean(w²) × mean(d²)
```

This keeps the distribution of weights exactly fixed. It changes their
timing only. The short transition row shuffles inside that interval.
[Tests](../../lab/tests/test_feedback_audit.py) enumerate permutations
on small inputs to check the formula. Timesteps share histories.

[Saved measurements](./data/feedback-audit.json) · [Code](../../lab/continual/feedback_audit.py) · [Reproduce](reproduce.md)
