# Can a forecast guide the motor that made it?

Recorded 23 December 2026 after the [local gradient measurement](interference.md), before measuring the [action effect pilots](effect-design.md) on any native body. We first fixed the BO comparison on a single development parent. The following teaching signals extend it. See the [underlying research](research.md) and [local action test](direction-design.md).

## Why test this?

Across five checkpoints and four generated layouts, the median norm of the gradient teaching differences between pairs of actions was 0.21% of the bounded motor gradient. A small update to this part of the prediction loss reduced its error on new generated lives in all twenty cases. Reward improved in ten. That test used small changes to the weights and no optimizer state. It cannot say what longer training with a different loss would do.

There are two distinct limitations. Learning that one action is better than a substantially different one may miss the benefit of a slight change. And even a perfect estimate of the effect of a change can be unused. A shared set of weights can learn multiple outputs that have little influence on each other.

## Keep the controller fixed

All pilots start from W and use the exact BO training layout, batch size, physical tapes, 3,072 updates and action queries. Every trajectory is steered by the network's single continuous output. The same recurrence and the same output projection produce the action, forecast, error and self-estimate. The first action is always released immediately. No derivative, simulator, alternative action or scoring loop is needed to act.

| Pilot | Training change from BO |
| --- | --- |
| BX | Increase just the mean squared error on unordered action gaps by 64 times. |
| BY | Keep the original gap term and teach the local derivative of each query's outcome. |
| BZ | As BY. Give the acting output an extra update using the derivative predicted by the same weights. |
| CA | As BY. Use the training simulator's actual derivative for that extra update. |
| CB | As BZ. Rotate the predicted derivative to the next life in the same minibatch. |

The multiplier in BX would bring 0.21% to about 13% at the earlier median before adaptation. BO also learns changes relative to independent reference commands. Only its explicit pair term is amplified. This is a finite test of the idea of weak supervision. A large weight may swamp helpful signals or amplify a noisy target.

### What changes in BY?

At the original BO probes, take the derivative of **mean reward over the next four 40 ms events** with respect to the first motor vector. Each later action uses its own new reading, prior command and feedback. Keep all later policy weights fixed while taking this derivative. No derivative passes into the shared real history. The reference outcomes are independent of the three query commands. Subtracting their mean does not change the query derivatives.

The same recurrent cell receives each query command. Its forecast is expressed in units of five times the return difference. Differentiate that forecast with respect to the query. Add 32 times the squared Euclidean error between the predicted and target derivatives in these scaled units, averaged over queries and lives. Differentiate through the network's estimate during training. Freeze the simulator target. This is a local approximation, especially at saturated motors, impacts or abrupt changes. The coefficient sets the approximate scale of the term. It was chosen before comparing any results.

### What changes in BZ, CA and CB?

Use the slope at the issued command, in actual reward units, as an additional local teaching direction at the motor output. On the detached history, apply an extra loss of −4 times the inner product of that fixed slope and the change in motor command from its current value. The change is initially zero. Its derivative teaches the network how to increase its return without sending any gradient into the target. Like the other auxiliary terms, this contribution is multiplied by 0.065. The whole-trajectory reward gradient remains active. All three conditions use the same gradient scaling. The loss value itself stays unchanged on the same weights.

This extra update partly repeats the physical reward gradient, now over a short window and on a detached local history. CA checks whether the extra update helps even with accurate training information. It is not a guaranteed upper bound. CB keeps the marginal distribution of updates matched within a batch, and breaks the link to the particular life. The comparison can lose power if all lives call for a similar correction.

## What we will report

Use the [local action test](direction-design.md) with one common W trajectory for all methods. Include W, the seven previous pilots, and all five new pilots. Compare the 160 ms forecasts first. Also report 40, 80 and 120 ms and show ties. A higher fraction correct with zero gain relative to W is insufficient evidence of better decisions. The policy never receives a better-of-two choice during evaluation.

Measure actual control on the same fresh 16 starts beginning at 328000, across the seven primary bodies and four additional ones and the two motor delays. Each full-rate controller drives independently. Evaluate its original self-assessment, six random alternatives, sensor substitution and 160 ms ordering on the seven primary bodies. Keep the 40 ms forecasts as a diagnostic even though those commands cannot change the first outcome under a 40 ms motor delay.

This is a development study on a single common training parent. A large number of action queries cannot replace independent training runs. Preserve each prior result and use new physical starts for any repeated training study. A positive result on forecast accuracy alone is insufficient to adopt a training rule.
