# Can the model learn which move leaves it better off a second later?

**Keep the existing two-step recipe.** No setting qualified for an independent test.
We tested the [rule fixed at `171b4f9`](branch-protocol.md). Each
setting used the same six development seeds and 24 starts per
body, with the same two-step planner making decisions every 80 ms.
All six reference runs reproduced the earlier weights and scores.

## What we taught the model

During two of the eight comparisons in a training episode, we
continued from the first command on two simulator copies. In each
copy the same frozen network made 14 more decisions from its own
measurements. We repeated this with three sets of future choices.
The teaching signal was half the measured advantage of acting over
zero after 160 ms, and half its average advantage over 1.20 seconds.
We used only generated worlds and rewards to train the model.

**Regression** asks for the size of that advantage in the extra
contrast loss. **Preference** adds a reward for ranking the
actions correctly, weighted by the size of that advantage. Both
retain both original short forecasts and their endpoint losses.
Each has controls using common random commands instead of the
frozen planner, or shuffling the mixed target between examples
of the same family, wiring layout, delay and fork position.

## Does the trained model do better?

Changes are relative to the ordinary 4,096-episode controller.
Fits counts improvements out of six at each timing. Minimum is
the worst combined change when omitting one body. The last two
columns give changes in planar crashes, cart falls and quad crashes.
Negative means fewer failures. All settings use 8,192 updates.

| Training | Ordinary | 40 ms | Fits | Combined | Minimum | Failures | With delay |
| --- | ---: | ---: | --- | ---: | ---: | --- | --- |
| Four times as many short episodes | +0.00655 | -0.00382 | 4 / 3 | +0.00137 | -0.00576 | +1 / +7 / +3 | +7 / +16 / +0 |
| Regression | -0.02260 | -0.02528 | 0 / 1 | -0.02394 | -0.02775 | +1 / +19 / +0 | -3 / +4 / +0 |
| Regression with random actions | -0.00681 | -0.00455 | 2 / 1 | -0.00568 | -0.01060 | +6 / +9 / +2 | +1 / +15 / -6 |
| Regression with shuffled labels | -0.04159 | -0.04618 | 0 / 0 | -0.04389 | -0.05117 | -1 / +19 / +4 | -1 / +13 / +2 |
| Preference | -0.01122 | +0.01163 | 3 / 4 | +0.00020 | -0.00493 | +1 / +11 / +3 | -1 / +13 / -7 |
| Preference with random actions | -0.00453 | -0.00196 | 2 / 2 | -0.00324 | -0.00555 | -4 / +9 / -2 | -1 / +4 / -5 |
| Preference with shuffled labels | -0.01477 | -0.03360 | 1 / 0 | -0.02418 | -0.02825 | +3 / +19 / +2 | +7 / +16 / +1 |

The [ordinary rule](selection-protocol.md#which-new-recipes-warrant-an-independent-training-comparison)
requires gains at both timings with at least four of six fits
ahead at each, and a positive minimum. Teaching with replanning
also has to beat the larger short study and both matched controls
on the mean of the two timing conditions.

## Which comparisons changed?

Each timing includes 24,576 selected training points across six
fits. Values are mean absolute reward gaps. Changed counts switches
in which command beats zero between the short and mixed comparisons.

| Extra delay | Future actions | Short | Long | Mixed | Changed |
| --- | --- | ---: | ---: | ---: | ---: |
| 0 ms | Replan | 0.03943 | 0.05956 | 0.04617 | 3,440 / 24,576 (14.0%) |
| 0 ms | Random | 0.03943 | 0.06578 | 0.05012 | 2,334 / 24,576 (9.5%) |
| 40 ms | Replan | 0.01988 | 0.08618 | 0.04878 | 6,358 / 24,576 (25.9%) |
| 40 ms | Random | 0.01988 | 0.06458 | 0.04065 | 2,827 / 24,576 (11.5%) |

## Do different futures agree on the better command?

We checked the training labels after selection. When mixing changed
the preferred action, all three long comparisons agreed on the winner
in fewer than half of those cases. We then held out one of the three
futures, combined the other two with the short comparison, and scored
the decision against the unused future. A mistake costs the reward
gap on that future. Lower is better.

| Extra delay | Unanimous among changes | Short cost | Mixed cost |
| --- | ---: | ---: | ---: |
| 0 ms | 1,365 / 3,440 | 0.01871 | 0.01662 |
| 40 ms | 2,464 / 6,358 | 0.03614 | 0.02849 |

The three splits reuse the same generated training states. On these
states mixing measured returns reduced the cost of a wrong choice.
The trained predictor only sees a history and a proposed command.
We used the complete visit scores above to decide what to keep.

## Where did the scores change?

The body rows average both timings. The goal rows use ordinary
timing. Every column subtracts the matching two-step reference.

| Measure | More short episodes | Regression | Preference |
| --- | ---: | ---: | ---: |
| Telescoping arm | +0.04414 | -0.04831 | +0.03098 |
| Reaching arm | -0.01791 | -0.00993 | -0.00273 |
| Planar drone | -0.00346 | -0.00676 | +0.00124 |
| Cart and pole | -0.04787 | -0.03832 | -0.04199 |
| Tracker | +0.01647 | -0.00682 | -0.00256 |
| Quadcopter | -0.00210 | -0.00106 | +0.01215 |
| Rover | +0.02029 | -0.05639 | +0.00432 |
| Ring | -0.00288 | +0.01811 | +0.00247 |
| Ring feedback benefit | +0.02809 | +0.02701 | +0.01460 |
| After reversal | -0.00096 | +0.03622 | -0.00712 |
| Moving goal | -0.02429 | +0.01005 | -0.01916 |
| Moving feedback benefit | -0.03220 | +0.01453 | -0.03114 |

## Cost and limits

We matched 917,504 simulator commands between each longer setting
and the larger short control. The original costs 229,376. Replanned
futures also need 688,128 extra choices from an existing teacher
per fit, or 13,762,560 scored command proposals. Training that
teacher previously took 8,192 updates of its own. We shared the
same measured futures across both objectives and their shuffles.
Elapsed training time can differ at the same simulator budget.

The [initial pair check](pair-audit.md) tested which action won with
measured outcomes on histories from fit 460. Here the network must
predict the answer on different histories from random commands.
Its tests cover complete visits with 19 or 21 options per decision.

[Saved trials](./data/branch-training.json) · [Teaching examples](../../lab/continual/branch_teacher.py) ·
[Training](../../lab/continual/branch_training.py) · [Preference loss](../../lab/continual/branch_objective.py) ·
[Reproduce](reproduce.md)
