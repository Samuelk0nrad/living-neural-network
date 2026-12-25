# Would predictions and the real simulator teach the motor the same lesson?

Recorded on 23 December before collecting these measurements. We had seen the development pilots, two independent blocks in the [action comparison](consequence-design.md), and a reviewer’s three numerical checks on one separate batch. Training and the existing comparisons stay unchanged. These [results](actor.md) are diagnostic.

The [earlier gradient audit](interference.md) compared training to predict with training to steer. Here both updates train **the same movement**. Only the source of the feedback changes. [Policy-Aware Model Learning](https://arxiv.org/abs/2003.00030) and [deterministic policy gradients](https://proceedings.mlr.press/v32/silver14.html) motivate the distinction. This test takes the derivative of a short return through one command at a fixed history. It omits changes to how the controller arrived there and to the weights making future decisions. It does not implement either paper’s full algorithm.

## One movement and three teachers

For each frozen controller run new batches of 48 lives in the ordinary full-rate practice distribution, variety 4. Use layouts 4 × 2, 6 × 3, 5 × 1 and 8 × 2. At each layout draw two independent batches of 64 packets. The first generates an update and the second tests it on fresh worlds of that layout. For zero-based training block b and layout j the two seeds are 892000 + 8b + 2j and the following integer. Use CPU double precision for the small changes. This changes rounding and the random draws relative to earlier float32 measurements.

On the controller’s own trajectory, save the state before and after each packet numbered 0, 8, …, 56. Let u be the actual motor command. Ask how a small change in u would change the mean of the next four rewards, including the first 40 ms of actuation. The full pending command, dynamics, sensor timing, feedback, exogenous noise and the opportunity to react are the same in every branch.

1. **Real** differentiates through the practice simulator and the next three decisions of the same frozen network.
2. **Forecast** differentiates the model’s existing private reward estimate with respect to the proposed command, dividing its output by five to recover reward units. Its one or two passes follow the trained query. The previous reward or independent reference actions used to center its target do not depend on the command.
3. **Reassigned** moves each predicted command gradient to the next life in the same batch, separately at each age. The multiset of predictions and the direction common to a layout are preserved. The association with an individual world changes.

For each teacher hold these command gradients fixed. Multiply by the derivative of the current motor command with respect to the shared parameters and average across the 384 decisions. The network receives the original input and incoming memory. Only the current command can change. Keep the **original outgoing memory** and original parameters when continuing the simulation. The result isolates the local way the motor would learn. No forecast weight receives credit for claiming its own prediction is better.

## What to measure

Compare teachers first in command space and again after propagating the gradients into the weights. Report the cosine of the two directions and the ratio of their lengths, using the real direction as denominator. Zero-length vectors carry no directional information and are reported separately. Multiplying a direction by a large constant can leave its cosine unchanged.

At every layout try both signs of a parameter step of Euclidean length 0.001 in each direction, holding the rest of the trajectory fixed as above. Measure the average change from moving in the positive direction and the symmetric half-difference between positive and negative interventions on both the original and the fresh histories. Compare the symmetric change on the original histories with its first-order prediction. The fresh positive step is the main diagnostic of whether the signal transfers to another batch. A genuine local derivative can generalize poorly. The same interventions never change a deployed file or any reported control score.

Include all unique continuations in [the three action studies](consequence-design.md) trained with a four-event forecast, plus the four prediction-trained continuations of [the short teaching study](teaching-design.md). Exclude one-event questions, controllers with no further prediction training and the repeated short files in the scaling comparison. All retain the ordinary 40 ms action interface. Pool the layouts equally within each training block. Report every method with descriptive 95% resampling intervals over twelve independent training blocks. Only compare matching worlds and training resources when attributing a difference to a particular objective. The studies reuse parents.

Even a positive result only establishes useful local guidance on generated worlds. An actual learning algorithm takes many steps and must also manage how updates change memory and the states visited. A short improvement on practice worlds cannot establish better control on new bodies. The [live trials](results.md) and [independent action tests](consequences.md) address different questions.
