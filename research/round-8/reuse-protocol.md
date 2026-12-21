# Can we reuse a physics checkpoint with new training examples?

Follow-up specified before the fresh fits and after seeing the first
five development seeds. A software check already established that a
single physics checkpoint can start two distinct training runs. We used
a separate small model, seeds 18400 and 18401, and compared only the
files, data identifiers and minibatches. We did not test that model's
performance.

The [staged comparison](stages-protocol.md) keeps the entire example
order fixed. Both halves draw from the same pool. That makes the
comparison with uninterrupted training clean, but a useful first phase
could owe some of its value to seeing those particular trajectories.
This additional test asks whether the initial weights still help on a
**different pool**.

## Keep the first phase and replace the second pool

Use the same twelve initializations 800–811, chosen architecture,
comparison loss and optimizer settings. Reuse the exact saved first
phases of Physics first and Restart. Each gets a new optimizer. For
initialization `i` use a new procedural sample with seed
`130000 + i − 800` and the second 4,096 updates of that seed's usual
minibatch schedule. Give the same new examples in the same order to
all three models. Both families of examples use the same generator,
same simulation budget per pool and same distribution of goals.

| Method | First half, original pool | Second half, new pool |
| --- | --- | --- |
| Reuse physics | Saved movement predictor | Full selected objective |
| Reuse joint | Saved joint predictor | Full selected objective |
| Fresh start | No first half | Full selected objective from initial weights |

The first two use equal numbers of updates. The third spends half as
many updates overall. All three require a fresh pool of 32,768 generated
visits per seed. The two saved first halves were already trained for
the preceding study. From scratch, separate pools cost twice as much
data generation as reusing one. New training examples are distinct from
the evaluation starts and generated-world checks.

## Decide what the comparison can show

1. **Primary.** Reuse physics against Fresh start measures the value
   of the pretrained weights at equal goal-training exposure.
2. **Equal updates.** Reuse physics against Reuse joint asks whether
   withholding goals in the first pool helps.
3. **Same first checkpoint.** Reuse physics against the original
   Physics first schedule shows what happens after changing the pool
   and its shuffle. It cannot isolate repeated examples from the
   effects of the new worlds and their order.

Use the same eleven bodies, 96 starts, four timing conditions, changes
in goals and motors and predeclared seven-body score. Keep failures and
protected measures. Require both mean gains, ten of twelve paired wins
at both main timings and the same vetoes as in the
[fresh test](protocol.md) for a positive conclusion about a comparison.
Show the cost of the same sampled decisions with the original driver.
This analysis reuses the test starts and training seeds. It cannot
change the main decision or the default. The new data do not establish
generalization to new laws of physics, goals outside our generator,
physical robots or continual learning.
