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

## Did the same gains survive?

For each family, look at the branch that practised it first. Count the times its own reward improved, then check those same gains after the other family. A loss back to the initial score or below counts as fully erased. These 16 branch points share four training histories.

| Practised first | Initial gains | Then reduced | Of which fully erased |
| --- | ---: | ---: | ---: |
| Rigs | 7 | 2 | 1 |
| Ordinary | 9 | 6 | 6 |

## Effect of order on each parent

| Fit | Rigs | Ordinary worlds |
| --- | ---: | ---: |
| 1240 | -0.003993 | -0.000344 |
| 1241 | 0.009188 | 0.003257 |
| 1242 | 0.013816 | 0.008022 |
| 1243 | 0.024955 | 0.017675 |

This is a short diagnostic of the training distribution. It includes the effect of optimizer momentum and changing learning rates. It cannot establish long-term forgetting or transfer to a new body.
