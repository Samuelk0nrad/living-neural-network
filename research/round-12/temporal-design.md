# Which future should an action forecast describe?

Recorded on 23 December before fitting this exploratory study. We had seen the first two Amplified files in the [generated-world](time-credit-design.md) and [project-body](lasting-design.md) horizon checks, and twelve initial [loss weighting](teaching-design.md) evaluations before their full replay. The existing studies keep their original comparisons and decisions. These new tests cannot promote a controller.

## What changes during learning

The original 160 ms question can miss the later cost of a command. We let performance on new simulated lives teach a single forecast how much of the future to describe. The same 101,640 parameters still process every real packet, remember the past and send the command. No horizon enters the live network. The optimizer learns one distribution over time for the whole training run. Learning a different duration for each situation is a separate question.

* Start each condition from each of the twelve frozen physics-first online parents 1240–1251. Continue for 512 CPU float32 updates with the usual eight-slot layout order. A batch has 24 generated lives of variety 4 and 64 events each, spaced 40 ms apart. At zero-based step j of block b use seed 1030000 + 512b + j. Draw the same worlds, noise, prices, unused request draws and command alternatives in every method. Each controller drives its own lives as training proceeds.
* Use the first of the eight sets of five uniform command alternatives. Map the first unused number from the second set from [−1, 1) to one of 33 equal bins. This selects the same starting packet 0–32 for all 24 lives in a batch. All 32 future rewards then fit in the original life. The sent action plus five alternatives each get a 32-event continuation. This matches the 192 simulated branch events per life of eight six-way four-event probes. It changes how many distinct packets we can supervise. Comparisons here all use the same one-packet protocol.
* Start from the actual physical and recurrent state after reading that packet. Replace only the command at that instant. Each branch then receives its own physical readings and feedback and uses the same network to steer with the original motor noise, wiring, lag and subsequent disturbances. These training simulations are detached from the optimizer. None of their outcomes enters the actual trajectory.
* At each possible duration h from 1 to 32 events, average rewards from the first through the h-th event. For each of the first three commands subtract the mean of the last three independent references. Weight these 32 differences by the duration probabilities and add them to obtain one target per command. Use the same distribution to average the original command's chance of beating the five alternatives, assigning half credit to ties at each duration. This is the chance of winning at a sampled duration.
* Keep the [Amplified](effect-design.md) losses for movement after 40 ms, centered reward forecasts, their absolute errors, the sent command's expected advantage and win probability, and 64 times the explicit squared difference term. Only the time weights change the feedback targets. Detach the forecast itself when forming its absolute-error label. Keep the derivative from the weighted reward target to the optimizer's time preferences.

## One update of credit

Start 32 training logits at zero and use their softmax as the duration distribution. Take the bounded motor gradient plus 0.065 times the auxiliary gradient. Use the [same clipped AdamW step](teaching-design.md) with learning rate 0.0004 × (0.55 + 0.45 cos(πj / 512)). Treat incoming weights, optimizer moments, physical outcomes and motor gradient as fixed. For the auxiliary gradient use a temporary snapshot of the same network so subsequently updating the weights cannot alter this derivative.

On the next batch compute the raw derivative of negative mean reward through the actual trajectory at the updated weights. Differentiate back through that one preceding optimizer step and update the 32 logits with Adam at learning rate 0.03. There are 511 such measurements. Each batch also supplies the usual bounded learning gradient. Only new training worlds supply this feedback. The logits are discarded at deployment.

| Method | Time weights |
| --- | --- |
| Parent | Keep the starting weights |
| Learned | Start uniform and train the duration weights from later steering |
| Short | Always average the first four rewards, 160 ms |
| Long | Always average all 32 rewards, 1.28 s |
| Uniform | Give all 32 prefix means the same weight |
| Mean | Preserve the first uniform step. Apply Learned's average weights over the other 511 steps thereafter |
| Shuffled | Preserve the first uniform step. Permute the other Learned vectors within each layout slot using seed 1039000 + b |
| Motor | Generate uniform duration labels with zero auxiliary weight, so only the motor gradient reaches the optimizer |

Mean and Shuffled reuse the completed Learned schedule retrospectively. Shuffling changes the stage and learning rate where a vector is used. Longer horizons can also change the magnitude and noise of the prediction loss. The probability of choosing h is distinct from the influence on each individual reward. Event j receives a coefficient equal to the sum of probability(h) / h over durations h ≥ j, numbering rewards from one. The resulting coefficients are nonnegative, sum to one and can only decrease over time. Uniform over durations already emphasizes early events.

An off-study numerical check before the full run found that processing all six commands together changed accumulation order. After 32 events the largest absolute difference from the uninterrupted rewards reached 0.000044 across eight layout draws, seeds 1050400–1050407. The experiment runs the six commands separately to preserve the original batch size. At every update the original command must reproduce all 32 uninterrupted rewards exactly.

## What decides the comparison

Every method receives all real packets. Score 20 s of actual driving at motor delays of 0 and 40 ms on all eleven project bodies. Use eight consecutive physical starts per block beginning at 1040000 + 8b. The primary outcome is the equal-weight mean over the seven main bodies, both delays and all starts. Group all visits from one training seed as one block. Compare Learned with each of the other seven methods in one Holm family using the [paired criteria](confirmation.md). Require a positive mean and lower 95% resampling limit, at least ten paired improvements and an adjusted one-sided sign test below 0.05. Report the four additional bodies separately with descriptive paired intervals.

Each training file stores the exact applied schedule, sampled packet indices and optimizer measurements. Repeat training from the original parent and check byte identity. Repeat evaluation and compare all stored measurements exactly. A gain over Short alone cannot establish that the schedule matters. In particular Mean, Shuffled and Uniform address different explanations. These measurements concern the training target. They cannot establish planning or gains from spending more time on an individual decision.

[Results](temporal.md) · [Implementation](../../lab/continual/loop/temporal.py) · [Overview](README.md)
