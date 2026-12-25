# Can four updates undo recent gains on other worlds?

[Physical practice](coverage-design.md) · [Refinements](refinement-design.md)

We restarted from Long Changing with Lag's fresh optimizer. At steps 0, 8, 16 and 24 we copied both the weights and AdamW moments. One branch took four rig updates followed by four ordinary updates. The other reversed these groups using the same draws and layouts. The learning rate followed update position along the original 1,024-step schedule. Only the rig-first branch continued.

Each check started with fresh evaluation memory on the same independent generated worlds within a fit. Two batches of 16 rigs ran for four consecutive 64-tick windows each. Eight ordinary batches of 16 used one window each. We measured mean reward before fees under the training schedule for delivery and requests. A different command can change the next state, even with identical random draws.

The first four rows measure change during the named group. The last compares both endpoints after the same eight updates. Each fit averages four related branch points. Positive values in the final row favor the original order.

| Update or contrast | On rigs | Fits up | On ordinary worlds | Fits up |
| --- | ---: | ---: | ---: | ---: |
| Rig first | -0.008660 | 1/4 | -0.010872 | 0/4 |
| Ordinary first | -0.008492 | 0/4 | -0.006047 | 1/4 |
| Ordinary after rig | 0.011587 | 4/4 | 0.004891 | 2/4 |
| Rig after ordinary | 0.000428 | 2/4 | -0.007086 | 0/4 |
| Final, rig first minus ordinary first | 0.010992 | 3/4 | 0.007152 | 3/4 |

## How much happens at the optimizer restart?

The first fork starts with empty AdamW moments. All three later forks inherit them. Each column below averages changes on ordinary worlds across the four parents. Later columns summarize all twelve observations from steps 8, 16 and 24. The standard deviation measures spread among related updates, not uncertainty in the mean.

| Update or contrast | Step 0 | Step 8 | Step 16 | Step 24 | Later mean | Later SD |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Rig first | -0.045299 | -0.004660 | 0.003181 | 0.003291 | 0.000604 | 0.009059 |
| Ordinary first | -0.025780 | -0.000391 | -0.003800 | 0.005782 | 0.000530 | 0.012455 |
| Ordinary after rig | 0.019995 | 0.004832 | -0.003555 | -0.001709 | -0.000144 | 0.009331 |
| Rig after ordinary | -0.012346 | -0.005493 | 0.001388 | -0.011894 | -0.005333 | 0.011909 |
| Final, rig first minus ordinary first | 0.012822 | 0.006056 | 0.002037 | 0.007695 | 0.005263 | 0.011085 |

The split by position was suggested after inspecting the original results. Elapsed steps, starting weights and training worlds also differ across columns. A direct test must change how training restarts while leaving the examples in the same order.

## Did the same gains survive?

For each family, look at the branch that practised it first. Count the times its own reward improved, then check those same gains after the other family. A loss back to the initial score or below counts as fully erased. These 16 branch points share four training histories.

| Practised first | Initial gains | Then reduced | Of which fully erased |
| --- | ---: | ---: | ---: |
| Rigs | 7 | 2 | 1 |
| Ordinary | 9 | 6 | 6 |

We selected the branches with gains after observing their scores. Small upward fluctuations can therefore look like forgetting when the next score returns to its usual level. The counts alone cannot distinguish interference from regression to the mean.

## Effect of order on each parent

| Fit | Rigs | Ordinary worlds |
| --- | ---: | ---: |
| 1240 | -0.003993 | -0.000344 |
| 1241 | 0.009188 | 0.003257 |
| 1242 | 0.013816 | 0.008022 |
| 1243 | 0.024955 | 0.017675 |

This is a short diagnostic of the training distribution. It includes the effect of optimizer momentum and changing learning rates. It cannot establish long-term forgetting or transfer to a new body.
