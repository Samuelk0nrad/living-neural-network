# How to tell whether a later prediction helps

These are development experiments. The independent [direct](confirmation.md), [pretraining](pretraining-design.md) and [combined](online-design.md) comparisons stay fixed. All pilots use training seed 1200. We do not promote a pilot on these results.

## What should be possible?

The first action goes to the motors immediately. Each path initially represents the same movement. A forecast that disagrees about this first action is an error. On the second update the paths can consider different actions. Their consequences can appear on the second interval with ordinary motors or the third with a 40 ms actuator delay. A network trained to predict only the first two intervals has never seen a delayed comparison of the second command. Giving it more parameters cannot change this timing constraint.

The same recurrent cell updates all paths and can pool information across them. Each path requests a further update with a learned probability. An inactive path retains its state until the next real packet. At a real packet every path can use the actual feedback and the last issued action. The network combines its features into one continuous command. The simulator never selects a winner or supplies the outcomes of rejected options to the controller.

We check whether two paths advance far enough, how precisely their predictions distinguish the real outcomes, whether the next action responds usefully to better information and whether steering improves. Success at one step does not imply success at the others. A long or divergent internal sequence is insufficient evidence of planning.

## Timing, depth and training coverage

- Z uses separate proposed commands from the start. AD adds one trainable input column for a zero-duration update. AH tests blocking the control gradient through the predicted readings while leaving prediction supervision on. AF fixes the first action to the one already sent and AG permits more private work after both commands.
- AM and AN use a common tape of experience and four supervised predictions. AM can take two extra steps. AN can take three. AO also gives a quarter of training opportunities the whole available depth, regardless of the initial stopping probabilities. AP additionally penalizes differences in predicted reward that disagree with the actual ordering and size of differences within a state. The extra supervision uses centered prediction errors with a smooth L1 penalty. The scale of 100 puts the transition between quadratic and linear penalty at a reward difference of 0.01.
- We test actual requests, equal numbers of path updates at shuffled times or assigned to different paths, forced depth, evenly distributed versus concentrated computation, and the exploration probabilities used during training. A path update and a millisecond are different units. Only measured timings support claims about clock time. Exact physical replacements are diagnostic controls on private evaluator copies. They cannot run in the live controller.

## Is a single interval too short?

Decided after measuring the AF pilot, before training AS–AV. Across seven bodies the mean range of outcomes in [the common continuation probe](../../lab/continual/loop/suffix.py) was 0.00372 and 0.00375 for one affected interval, increasing to 0.02351 and 0.02605 over eight. The ratios are descriptive. All choices within a state share a physical history. The measurements at different horizons are correlated. The same-body continuation is a way of isolating one changed action. It omits possible recovery by the policy.

Use the same W checkpoint at step 2048, the same sequence of random draws, 3,072 training updates, three paths, a maximum of three projections, the AO depth exposures and the AP relative error loss. Match label times across all four pilots so a shorter horizon cannot earn more training examples. At each label take the proposed action and then continue every private physical copy with identical, randomly generated commands. The first movement and its forecast remain the same time interval. Change the target of the feedback coordinate that re-enters the state. The separate immediate score and win estimate always cover one interval.

| Pilot | When the forecast is computed | Feedback target |
| --- | --- | --- |
| AS | At the same time as the command | One interval |
| AT | At the same time as the command | Average of eight intervals |
| AU | After reading the actual proposed command | One interval |
| AV | After reading the actual proposed command | Average of eight intervals |

In AU and AV the same cell reads the command on a temporary copy. Its predicted changes, along with the command, enter the next update. This adds a second cell evaluation per projected path and no new weights. Compare AU with AV and AS with AT at matched maximum compute. The comparisons across columns do not have equal arithmetic cost. Training objectives are evaluated on simulations detached from the acting trajectory. No future measurements enter the live network.

At evaluation use the seven native bodies with and without 40 ms of lag. On 16 starts per body from 312700, compare the second action at eight checkpoints, holding later issued commands to their recorded sequence in the unmodified visit. Predictions and averages now start at **issue time** in both timing conditions, as they do during training. Delayed actions necessarily tie for the first interval. A missed range of up to 10⁻⁸ counts as a physical tie for pairwise ordering. Exclude these pairs and give a predicted tie half credit. Also report results weighted by the absolute difference in measured reward. A separate set of 16 starts from 314000 measures the actual closed loop. Include every body and every start.

Holding future commands fixed measures causal leverage. It does not show that the learned controller uses it. At matching path budgets, rotate forecasts between the paths, replace them with no change, remove only reward or only motion, or cross the forecast's command input while preserving the original motor signal. Compare against identical weights with no projections and against shuffling the times. We will not distill these pilots into an immediate response unless extra work reliably improves control on independent runs.

## A real packet arriving between private steps

Added after the AM and AN tests. The longer limit barely helped the network reach a useful comparison. We also saw better steering with the predictions blanked in several earlier pilots. This raises a separate question about our interface. Does the controller need an explicit forecast as an input during extra processing?

AY, AZ, BA and BB use the same W weights at 2,048 online updates, followed by 3,072 training updates on a new common stream. Each update uses 36 generated lives and 28 real packets per life. Gaps vary independently over 20, 40, 60 and 80 ms. The model can spend one private step per intervening 20 ms boundary. It reads the elapsed time since the last packet only when the next one arrives. During training one quarter of the windows expose all available depth. During testing the learned request is sampled directly. Keeping track of an elapsed time or a maximum number of steps is an external resource constraint. No code identifies an emergency, switches goals or decides which movement is appropriate.

| Pilot | Paths | During a private step |
| --- | ---: | --- |
| AY | 1 | Use predicted readings and feedback |
| AZ | 1 | Use the last real readings and feedback, keep evolving the state |
| BA | 3 | Use each path's predicted readings and feedback |
| BB | 3 | Use the last real readings and feedback, keep evolving all paths |

All four keep the same forecasting loss, including private prediction rollouts during training. Only the acting trajectory differs. Drawing the same tape before slicing to one or three paths keeps the sampled laws, commands for comparisons, first motor noise and coverage aligned. Learned policies still visit different states. Three paths mean three times as many sensor–motor entries. Compare them as a change in compute.

The [packet interface](../../lab/continual/loop/packets.py) accepts a measurement or one private computation at a time. A measurement produces a command immediately. A private computation leaves the issued command intact. Each arriving packet takes precedence at the next call boundary and re-anchors the paths in the current measurement. The previously updated hidden state remains available. The next clock interval and the actual simulator object are inaccessible to either operation. This is interruptibility between calls. It does not preempt a running matrix multiplication or identify an internal plan.

Use 12 starts per native body from 316000 with 0 and 40 ms motor lag, with the same two clocks for all models. One tape shuffles 100 occurrences of each possible interval. The other delivers every 40 ms. Both last 1,000 physical ticks. The irregular tape has 400 real packets and the regular one has 500. Comparisons across clocks therefore change both information and computation. Test the following within each clock.

- Reassign whole vectors of private steps within opportunities of identical duration. Match each life's total work and the number of rounds actually executed.
- Allow no private computation or all available computation.
- Blank the predicted changes at the original call times. This must be an exact identity for latent-only execution.
- At a real packet after one or two active private steps with room for another, either repeat the last real packet or erase only the recurrent state. Hold the schedule fixed. A remaining opportunity does not imply the network would have chosen another step.

This study isolates the interface for interruption. Successful response to a packet cannot by itself show that the network can resume a long-term goal. For the latter we also vary a remembered goal and an unannounced impulse independently in [the cable test](../../lab/continual/loop/rejoin.py).

## Does the longer, action-conditioned pilot repeat?

AV looked promising on the first sixteen development starts. With the pooled command supplied during prediction and an eight-interval feedback target it averaged +0.2055, versus +0.1956 without private projections and +0.1810 with shuffled scheduling. The gain against no private computation was entirely on ordinary motors. The single-command order test was still weak. AU, which uses a one-interval target, did not beat shuffled requests.

Before collecting any of the new visits we fixed a repeat on starts 320000–320063, seven bodies, 20 seconds, both timings and the same AV checkpoint. Compare the learned trajectory to zero private steps, shuffled timing, rotating per-path allocations, suppressing projected motion or reward, keeping the latest inputs, rotating forecasts and rotating the command used for prediction. Requiring positive changes over both zero and shuffled is a minimal screen. An intervention can damage computation without establishing that the model prefers a genuinely better future. One training seed still cannot confirm the method.

**Result of the repeat.** The direction reversed. The adaptive run averaged +0.21174, versus +0.22724 with private steps disabled and +0.22573 with their times shuffled. It lost to disabling them both at zero lag (+0.21348 versus +0.22378) and at 40 ms (+0.21000 versus +0.23071). Reassigning the command used to make the forecast gave +0.21236. This fails the screen. A positive first result on sixteen starts was a poor reason to distill this behavior into the first action. We kept both sets of starts in the evidence and made no change to the original nominations.

## Repeat the irregular-clock comparison

BA cleared a narrow development screen on the original irregular tape, averaging +0.1266 against +0.1213 with no private steps and +0.1230 when shuffled. It lost with regular arrivals (+0.1025 against +0.1395 with no private steps). Even on the irregular clock, the gain over no steps came from immediate motors. At 40 ms motor lag the same comparison went the other way.

Before measuring fresh starts and before BB finished training, we fixed four new tapes with 12 new starts each. Starts are 324000–324047. Each tape is a new permutation of the original interval multiset. The regular clock stays fixed. Rerun BA (three predicted paths) and BB (three latent paths), including all seven original interventions. Average all four groups equally. Report lag separately and the number of tapes on which the requested steps beat each control. Each group changes both the starts and the timing permutation, so it cannot isolate either. Require the average to beat shuffled requests and no private steps on the irregular clock before treating the irregular result as a lead. Keep the two clocks visible. This is a trajectory repeat using the same two checkpoints. It cannot confirm learning across initializations.

**What happened on the four new tapes.** BA lost to both controls on every irregular tape, averaging +0.12953 versus +0.15320 without extra work and +0.14522 shuffled. Clearing state gave −0.52151 and withholding the arriving evidence gave +0.01314. Keeping information and responding to readings matter. The particular extra steps did not earn their cost. We added a [controlled test without midpoint readings](private-design.md) to examine whether the training assumption itself prevented useful private steps.

BB, which keeps working without generating explicit sensor predictions, averaged +0.16453. That beat its shuffled schedule on all four irregular groups (+0.13616 on average). It still lost to skipping the private steps (+0.17178) on three groups. With a regular 40 ms clock it scored +0.14451 against +0.20598 without them. The placement of computation can matter even when the best tested use of that computation is to leave it out.
