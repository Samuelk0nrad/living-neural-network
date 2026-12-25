# Do the motor and prediction losses help one another?

**The motor and forecast gradients pointed almost at right angles in this test.** A small step to predict differences between commands more accurately reduced that error on fresh worlds in 20 of 20 cases. Reward improved in 10 of 20. The results give little support to persistent opposition between the objectives at these checkpoints. Each count covers five models on four layouts, with the same worlds across models.

## How much did the directions agree?

We compared gradients over all 101,640 parameters. A cosine of +1 means the descent directions agree. A negative cosine means that a very small step for one objective points against the other. The bounded motor direction includes training's clamps on the signals passing through each trajectory. Its cosine with a forecast gradient describes how that motor step would affect a fixed forecast. The raw derivative gives the local effect of a forecast step on realized reward.

| Forecast term | Median cosine with raw motor | Median cosine with bounded motor | Median absolute cosine with bounded motor | Negative with bounded motor | Median weighted norm relative to bounded motor |
| --- | ---: | ---: | ---: | ---: | ---: |
| Motion | +0.0011 | +0.0017 | 0.0168 | 10/20 | 1.43% |
| Gap between commands | −0.0060 | −0.0022 | 0.0202 | 11/20 | 0.21% |
| Whole forecast loss | +0.0033 | +0.0142 | 0.0250 | 9/20 | 18.20% |

Different output rows could reduce the apparent agreement. As a follow-up check we repeated the calculation on the 100,608 parameters of the [shared recurrent map](../../lab/continual/loop/cell.py) alone. For the whole forecast loss and bounded motor direction, the median cosine was +0.0180 and 9 of 20 comparisons were negative.

The trajectory clamps changed the motor direction substantially. The median cosine between raw and bounded motor gradients was 0.390. Clamping reversed the sign of the comparison with the whole forecast loss in 6 of 20 cases. Adding the weighted forecast gradient to the bounded motor gradient left a median cosine of 0.984 with the bounded direction. All 20 combined gradients exceeded the global norm limit.

The small gap gradient is worth distinguishing from the other terms. Other parts of the loss also teach the value of a command. The norm of one term alone cannot tell us how much the network learns from it or whether increasing its weight would improve control.

## What changed when the controller acted again?

Each row moves the weights by 0.001 in Euclidean distance along a descent direction. Counts compare with the original weights. A positive change in mean reward is better. The matched worlds produced the gradients. The fresh worlds tested the same directions on independent draws.

| Step | Matched reward improved | Fresh reward improved | Mean change in fresh reward | Fresh motion error fell | Fresh gap error fell | Fresh forecast loss fell |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Raw motor | 17/20 | 13/20 | +0.000167 | 8/20 | 9/20 | 9/20 |
| Bounded motor | 20/20 | 9/20 | −0.000184 | 13/20 | 11/20 | 10/20 |
| Motion | 10/20 | 12/20 | +0.000026 | 15/20 | 11/20 | 15/20 |
| Gap between commands | 8/20 | 10/20 | +0.000022 | 12/20 | 20/20 | 17/20 |
| Whole forecast loss | 10/20 | 8/20 | −0.000008 | 12/20 | 17/20 | 20/20 |
| Bounded motor plus weighted forecast | 20/20 | 9/20 | −0.000171 | 14/20 | 14/20 | 20/20 |

Adding the forecast term to the bounded step improved fresh forecast loss in all 20 direct comparisons. It improved fresh reward over the bounded step in 7 of 20. The mean advantage of +0.000013 changed to −0.000029 when we used half the difference between descent and ascent to cancel effects shared by both signs. The reward comparison is sensitive to the measurement.

After a first check on W showed a large difference between a local slope and a finite change, we added a shorter distance of 0.0000001. At that distance the symmetric change in matched reward agreed in sign with the raw derivative for all 120 combinations of fit, layout and direction. At 0.001 the signs agreed in 110. Even a correct derivative can give a poor estimate of a finite change across 64 physical events.

These are local measurements at five checkpoints. Equal-length steps omit AdamW's moments, weight decay and the changing trajectories of a training run. The fresh worlds come from the same generator. Transfer to unfamiliar bodies and the effects of prolonged joint training remain open. We used no new weights in the live controller.

## What we measured

We tested [W at update 3,072](development/pilot-w/step-3072.npz) and the first four independently trained physics-first online controllers
([1240](models/post-physics-1240.npz), [1241](models/post-physics-1241.npz), [1242](models/post-physics-1242.npz), [1243](models/post-physics-1243.npz)).
Each ran at full rate on fresh [Practice worlds](../../lab/continual/loop/practice.py). Each of the four layouts had 48 lives of 64 events, one call per 40 ms. We gave the distinct layouts equal weight. The 20 fit and layout combinations share weights or worlds, so the counts are descriptive.

We asked what the [BO objective](effect-design.md) would do at each fixed checkpoint. We used minus mean realized reward as the motor loss and W's weight of 0.065 for the forecast loss. Starting with the first event and every eight events thereafter we used [six continuations](../../lab/continual/loop/effect_learning.py) from a common history. Three commands were forecast and three set the return reference. We also isolated two terms from the forecast loss.

* **Motion** measures squared error in the next sensory displacement.
* **Gap** measures squared error in the differences in mean reward between commands over four events, including the controller's subsequent responses.

Both use the training scale of five times the measured value. The full forecast loss also covers relative return, absolute error, the value of the proposed command and the chance that it beats a random alternative. The [training code](../../lab/continual/loop/online.py) clamps gradients at each motor output and recurrent state before aggregating parameter gradients. Here the bound is 4 / (48 × 64). We measured the raw motor derivative and this bounded direction separately. The [final norm limit](../../lab/continual/loop/train.py) of 0.5 scales the entire combined gradient and preserves its direction.

For each direction we moved a private copy of the weights equally far in both directions. The forecast check holds the pre-event state, packet, commands, consequences and detached uncertainty target fixed. It recomputes the local update and the command forecasts. The reward check lets the changed model drive again from the start. We repeated both checks on a second set of worlds drawn independently of the gradients. All calculations used double precision on one CPU thread.

## Reproduce the diagnostic

The [small archive](development/interference.npz) records model digests, seeds 740100–740107, gradient dot products, unmodified scores and both signs of each change. The [program](../../lab/continual/loop/interference.py) validates metadata, direction identities and numerical derivatives of the frozen forecasts with NumPy. The optional CPU checks use the [training environment](reproduce.md). The shorter command verifies the gradient products and recomputes the recurrent comparison. Full replay repeats all changes and compares the scores. Neither writes new measurements. The [tests](../../lab/tests/test_loop_interference.py) also compare the decomposition with the training loss and both backward passes.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -W error -m lab.continual.loop.interference
py=lab/.cache/r12/training-env/bin/python
test -x "$py" || py=lab/.cache/r7/env/bin/python
"$py" -W error -m lab.continual.loop.interference --gradients
"$py" -W error -m lab.continual.loop.interference --replay
"$py" -W error -m unittest lab.tests.test_loop_interference
```
