# How one network acts

[Overview](README.md) · [Research](research.md) · [Implementation](../../lab/continual/loop/cell.py) · [Live examples](live.md)

## A single command

Imagine a body with four unidentified sensors and two motors. At the start we allocate eight vectors of 128 numbers, one for each possible sensor and motor pair. Every vector starts at zero. **All eight use the same weights.** On each reading each vector can see a summary of the other sensors connected to its motor and a summary of the other motors connected to its sensor.

The network updates these vectors, learns which readings matter and emits two continuous motor values. The physical body can move immediately. On the next call it can preserve some information and replace other information. All eight vectors evolve together as one state. We never store a variable named for the goal, the task, an emergency or a current plan. A new measurement needs no special reaction code.

This removes the live dependency on a trained candidate generator, a second prediction model and a hand-written selection procedure. It also removes a useful property of the earlier system. We can no longer inspect a list of scored actions to see why one was chosen. We need intervention experiments.

In the [recorded example](http://127.0.0.1:8770/dashboard.html#model?memory=loop&packet=251&motor=1) you can inspect one motor at a time. Each sensor contributes a learned score multiplied by a learned weight. The motor applies tanh to the sum. A large weight alone cannot tell us what caused the action. Each score already incorporates information from other wires, feedback and memory. Switching the feedback in [two otherwise identical histories](live.md) lets us isolate its influence on the first command after the switch.

## The shared update

For each sensor s and motor m, form one input from:

* The current hidden vector for that pair.
* A learned weighted mean across sensors sharing that motor. A scalar from the same output mapping provides the weights after a softmax.
* The mean across motors sharing that sensor.
* Eight scalars. The current reading and its change, last issued command, a random draw per motor renewed each 80 ms cycle and reused at its midpoint, feedback and its change, elapsed time and a price for an optional update. The two change features use 0.5 × asinh(40 × change) in the nominated runs. Time is measured in units of 80 ms. A private projection can have zero elapsed physical time.

The first affine mapping turns this input into a candidate and a write gate. The update blends the previous state and the tanh of the candidate using the sigmoid of the gate. The second affine mapping reads eight coordinates from each new vector. No parameters depend on the names or number of wires. For width 128 the count is (3 × 128 + 8 + 1) × 256 + (128 + 1) × 8 = **101,640 parameters**, including outputs unused by some schedules. Some development models add one indicator of a private call to the first mapping, for 256 more weights.

The hidden state occupies 128 × sensors × motors numbers per ordinary life. The computation per step grows approximately with the product of those two counts and the square of the width. Additional paths multiply state and work. A larger physical body is possible without changing the model file. A fixed parameter count does not guarantee efficient execution on arbitrary bodies.

| Coordinate | How it is used |
| --- | --- |
| 0 | A sensor-weighted motor score. Apply tanh after pooling to obtain a bounded command per motor. |
| 1 | On a copy of the state with a proposed command, estimate the next change of each reading. |
| 2 | From the same copy, estimate the change in feedback. |
| 3 | Estimate the expected absolute error of that prediction. |
| 4 | Estimate whether to spend an optional call. The interface samples the resulting probability, subject to a finite budget. |
| 5 | Estimate the next feedback change for the network's own command, available immediately. |
| 6 | Predict the probability of beating a random command over the next training interval. A tie is worth half. |
| 7 | Give different readings learned influence over the state summary and the emitted command. |

These are columns of **one shared readout**. They are an explicit design choice. We teach predictions by asking concrete questions during training. We do not train a separate network per answer. Outputs that have no training signal in a given study should be ignored. In the strongest direct controller the motor computation does not query columns 1–3, 5 or 6 to select a winner. Shared training can change the state it uses. This is weaker than demonstrating deliberate use of its own forecasts.

Applying a fixed permutation to sensor wires, or permuting motor wires together with their histories and random inputs, commutes with the cell update up to numerical precision. Independent draws allow initially identical motors to differentiate. Swapping wires after building up history is a different task. The context now describes the wrong connections. No permutation, body ID, hidden friction, future target, actual motor delay or simulator object reaches the controller.

## What happens while the body moves?

| Time in one ordinary cycle | Interface |
| --- | --- |
| 0 ms | Consume the reading and feedback. Immediately send the first motor command. |
| 0–40 ms | The simulated body moves. A developmental variant can use spare work on its recurrent state. |
| 40 ms | A full-rate controller consumes every new packet. A request-based controller can spend one update to receive a fresh packet and revise the command. If the call is skipped, the previous command stays in force. |
| 40–80 ms | The physical body continues moving. At 80 ms the next cycle starts. Feedback covers the interval since the last observation. |

With 40 ms motor lag the previous command is still in effect throughout the first interval. A choice can be excellent and still have zero effect on the first reported outcome. This is why the timing of the test matters.

The [irregular arrival experiment](prediction-design.md) separates packet arrival from a private update opportunity. A packet can arrive between any two updates, including in the middle of a sequence of projections, with no advance notice. The next update uses the real data and the current hidden state. It can change the command immediately. The implementation is synchronous. It cannot interrupt a running matrix operation. The simulator advances on assigned physical ticks. CPU timing checks whether the work would fit the available time, without proving that a deployed device meets deadlines.

## What is actually learned?

1. **Pretraining.** Random commands in generated worlds teach motion, feedback and forecast error. The same shared weights process real packets and hypothetical commands. Columns without a target need post-training before they are useful.
2. **Post-training.** First optimize rewards on trajectories, then practice control as new observations arrive. The simulator provides gradients and private counterfactual examples during training. The primary tests compare direct training and pretraining, fixed and learned schedules, and the importance of new evidence. Some pilots use private predictions inside the evolving state. AQ additionally trains the timing estimate by giving and withholding a call in two matched continuations. All learning updates the same checkpoint.
3. **Continual learning remains open.** During a visit, new evidence can alter the state and the next action. All weight tensors stay fixed. Restarting clears the state. Remembering a goal for a few intervals says nothing about permanent learning across days.

The [training simulator](../../lab/continual/loop/practice.py) varies dynamics and observations. It is differentiable and deliberately cheaper than the evaluation worlds. It supplies neither demonstrations from Rank nor a learned generator of realistic video. There is no physical robot, camera controller or evidence of real-world adaptation here.

## How much information reaches a hypothetical forecast?

The original private query inserts each proposed motor value into its column of the recurrent state. The summary of other columns has already been calculated by that point. The final linear average therefore cannot express some joint outcomes, no matter how wide the cell becomes. [The derivation](coupling-design.md) shows why. The Joint experiment repeats that same update on the private state, allowing proposed values to influence each other before the forecast. This costs a second query. The physical clock, learned parameter count and immediate motor output stay the same. We evaluate [accuracy and control](interactions.md) separately.

## What remains a human choice?

The wire interface, reward definition, cost scale, number of available calls, shape of the recurrent cell, normalization and clock are designed. In the multi-path experiments we also fix the maximum number of paths, their initial random variation and the way their outputs are pooled. Those constraints can become bottlenecks. The network chooses continuous motor values and can learn to request resources. There is no scripted reflex, safety behavior, list of named strategies, best-path rule or special control logic for a particular body.

A quick output is evidence of direct control. A useful advantage from the correct memory is evidence of retained information. A gain from an extra sensor packet is evidence for using new information. A useful internal plan requires additional evidence that acting on a better predicted alternative improves the actual outcome. Those are different claims. The [diagnostics](diagnostics.md) and [development measurements](measurements.md) keep them separate.

## Why a symmetric update can send unequal commands

The [motor-input tests](motor-noise.md) distinguish giving each motor a different random value from drawing that value repeatedly. Without any difference in history or inputs, the exact mathematical operation gives identical commands. In single precision, the order in which the CPU combines the products can vary slightly across rows of a matrix. A difference of one unit in its last significant bit can be amplified when fed back through the model hundreds of times.

We observed exactly this on the four-motor drone when deliberately giving each motor the same number. The [arithmetic check](numerics-design.md) keeps the weights and readings unchanged and arranges the multiplication so that each motor occupies the same relative row position in its own matrix. The [measurements](numerics.md) compare full control with ordinary independent random values, in addition to the symmetric negative controls. Original benchmark scores and viewer checkpoints keep the original layout. Exact reproducibility across different libraries and processors is an open engineering constraint.
