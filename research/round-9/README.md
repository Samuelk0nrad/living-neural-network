# Round 9 · How should the network learn from reward?

**Keep the simpler training rule and keep the live correction.**
Making the two rules identical hurt in both directions. Training
through the entire live calculation increased missed reward by
56.5%. Using the training rule live increased it by 40.8% on a
separate test of frozen weights.

**The most promising change was letting sensors interact only
when correcting a prediction.** On fresh training seeds this
reduced missed reward by 6.5%. The most consistent benefit was
using feedback to reach a ring. The gain on ordinary choices was
concentrated on the reaching arm. Transfer and failure counts
prevented a recommendation. No proposed recipe passed both the
decision and driving requirements. Fit 460 stays in Live 3D.

[Compare models](http://127.0.0.1:8770/dashboard.html#research?group=adaptationConfirm)
· [Inspect all 21 actions](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=rover-64&observer=r9-matched)
· [Watch two models drive](live.md)
· [Reproduce the evidence](reproduce.md)

## Find a comparison

| Question | Results | Paired controls |
| --- | --- | --- |
| Should the training update match Live 3D? | [Training settings](decisions.md) | [Training rule vs live rule](http://127.0.0.1:8770/dashboard.html#research?group=adaptationConfirm) |
| Which learning signals hurt? | [Calibration](calibration.md) | [Stop both vs Matched](http://127.0.0.1:8770/dashboard.html#research?group=calibrationConfirm&first=stop-both&ref=matched) |
| Which part of the estimator should combine sensors? | [Placement](sensors.md) | [Fit cross vs Fit local](http://127.0.0.1:8770/dashboard.html#research?group=sensorConfirm&first=fit-cross&ref=fit-local) |
| Does the improvement repeat? | [Replication](replication.md) | [Fresh Fit cross vs Original](http://127.0.0.1:8770/dashboard.html#research?group=replicationConfirm) |
| Should the network learn how much each reading matters? | [Attention](selection.md) | [Fit select vs Fit uniform](http://127.0.0.1:8770/dashboard.html#research?group=selectionConfirm&first=fit-select&ref=fit-uniform) |
| What if the model ignores recent reward? | [Frozen networks](deployment.md) | [Prior alone vs Live](http://127.0.0.1:8770/dashboard.html#research?group=deploymentCheck) |

The dashboard opens a representative comparison in each study. These
are viewing choices. The reports include every comparison and the
criteria set before evaluation.

## Read this as two different tests

1. **Compare one choice at a time.** Stop a driver, show every
   model the same history and menu, and record its choice. Try
   each of the 19 or 21 commands for 160 ms in a copy of that world.
   Missed reward is the best mean reward in the menu minus the mean
   reward from the chosen command. Lower is better. Zero means the
   choice tied for best. This is a local comparison. It cannot say
   what a perfect long-term strategy would earn.
2. **Measure a complete visit.** Let each model steer for 20 seconds, choosing
   again every 80 ms. A better decision in one place can take the
   body somewhere unfamiliar. Measure average reward, crashes,
   falls and adaptation to changes. Higher reward is better.

In each of the five training studies, Original is a new fit of the
4,073-parameter [Round 8 controller](../round-8/fresh-decisions.md).
It learns movement and reward jointly. Each study uses twelve
independent training seeds. Within a seed, every variant has the same initial
shared parameters, simulated examples and order of updates. Original
drives the 10,752 common choices on seven bodies. The complete visits
cover eleven bodies including four transfer mechanisms. Each model
has 96 starts per body and timing. We pair **whole training seeds**
for uncertainty. There are twelve replications in a comparison.

There are **480 new fits** across 60 distinct training seeds. Each
seed supplies 32,768 generated trajectories, 262,144 examples with
two alternative commands and 8,192 parameter updates. A short
training history and a longer one share the same final eight
movements, candidate actions and outcomes. Only the longer version
supplies older reward history. This lets us isolate the effect of
the training rule without changing the amount of practice.

Across these fits we measured 168,960 complete visits under four
motor timings. Another 38,016 used nine scoring rules with the
same twelve frozen models. These counts exclude the separate
tests of goals and motor swaps. We also [retrained the first seed
of each recipe](reproduce.md#repeat-one-fit-per-recipe) from a
clean copy of the training code. All 40 files and loss histories
matched exactly.

The live default is still **Fit 460**, a separate file. Round 9
tests how to train the shared model. It does not rank these files
against Fit 460.

## What actually learns?

A single network handles every body. Its 3,760 motion weights use the
last eight movements to predict where each command will take the
sensors after 80 and 160 ms. Its 313 reward weights give each predicted
reading 24 features. These features answer two questions.

- The **prior** estimates how much reward to expect before fitting
  anything to the current visit.
- The **correction** uses similarities between readings to decide how
  past prediction errors should change the estimate.

The network adds the correction to the prior, averages the predicted
rewards over both steps and sends the highest scoring command for
80 ms. The next decision starts with real feedback. A sensor
interaction can change either calculation, or both. The new weights
are shared across every sensor, including on bodies with a different
number of wires.

As a check, we renamed sensors and motors consistently throughout
a synthetic history, reordered the proposed commands and reversed
those permutations before comparing the scores. We tried seven
layouts per trained file, from a single sensor to 38. All **3,360**
checks preserved the selected command. The largest change in a
predicted reward was below 0.000000000071. This tests that a name
or position has no special meaning. Dealing with a motor that
changes its function mid-visit is harder and measured separately.

In [training](../../lab/continual/adaptation/training.py) the optimizer
can change the shared weights. Every new prediction can teach the
network which features make a small fit useful. In [Live 3D](live.md)
only the recent observations and the temporary correction change.
Starting a new visit forgets them. We trained movement and reward
together here. Learning to retain an improvement between lives is
still an open part of the [three-phase plan](../round-8/README.md#three-training-phases-and-two-forecast-steps).

## See the model change its mind

In the [first rover visit](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=rover-32),
all twelve models chose command 8 at decision 32. The best was
20, but the difference was only 0.00044 reward. At
[decision 64](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=rover-64)
they picked eight different commands. Matched missed 0.01475
reward there, less than Original’s 0.03238. At decision 128
Matched missed 0.09682, far more than Original’s 0.00366.

Switch models, select a command and open **How recent rewards
changed the estimate** to see its starting prediction and the
correction applied at both future instants. The examples include
every 21-command checkpoint on the first scheduled rover and
[Tracker](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=tracker-64)
visits at both timings. We included Tracker because it accounted
for the largest part of the loss.

The independent repeat adds two bodies. We picked these moments
from the first runs to show disagreements in both directions.

- At [reaching arm decision 32 with 40 ms delay](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=arm-32&timing=late),
  Fit cross chose command 12, the best in the set. Original chose
  18 and missed 0.01293. Fit local chose 11 and missed 0.02831.
- At [Tanks decision 224 with ordinary motors](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&round=9&moment=tanks-224),
  Original chose the best command, 7. Fit cross chose 3 and missed
  0.03755. Fit local chose 17 and missed 0.04489.
- Change either example to decision 64 with ordinary motors.
  All three chose 19 and missed nothing on both bodies.

The inspector holds the past fixed. In Live 3D the two controllers
make independent decisions from the first moment, so their paths and
later histories can differ. The results include every scheduled start.

## What happens if training matches the live calculation?

The [current trainer](../../lab/continual/attention/accelerated.py)
learns through a temporary regression on eight measured rewards.
Its penalty is 0.01. In the live model the penalty is 0.001. The
model also chooses how much to use eight or sixteen rewards based
on how well each history predicts the last two completed outcomes.
It then refits with those two included. A separate slope calculation
reduces the part of the correction that varies between commands
when the initial prediction already tracks changes in reward.

The [primary study](protocol.md) switched all three choices on and
off independently **during training**. Evaluation always used the
same live calculation. Each row below changes the specified training
settings from Original. The last two columns give full-visit reward.

| Training | Missed reward ↓ | Fits missing less | Ordinary ↑ | 40 ms delay ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.023783 | — | +0.07980 | −0.00541 |
| Lower penalty | 0.023946 | 6/12 | +0.07653 | +0.00142 |
| Adaptive history | 0.025387 | 1/12 | +0.06931 | −0.00473 |
| Both | 0.026349 | 1/12 | +0.05347 | −0.02933 |
| Slope alone | 0.033063 | 0/12 | −0.19471 | −0.31017 |
| All three, Matched | 0.037230 | 0/12 | −0.30407 | −0.39070 |

**Matching all three cost 56.5% more missed reward.** The paired
difference was +0.013447 with a 95% interval of [+0.011730, +0.015196].
Matched also had 117 more planar crashes, 187 more cart falls and
20 more quad crashes at ordinary timing. These count events, and
a single run can fail repeatedly. Every recipe trained through the
slope in the eight-way comparison lost full-visit reward on every
seed at both main timings. Across all four combinations of the other
two settings, the slope added 0.010626 missed reward on average.
The smaller penalty alone had an uncertain effect.

[Identical decisions and all contrasts](decisions.md) · [Complete visits](visits.md)
· [Each body and failure](transfer.md) · [GPU costs](training.md)

### Why look at the scorer?

Movement error hardly changed, from 0.081605 to 0.081710. We then
gave the scorer **the actual future sensor readings** after logging
the original choices. It still had to infer reward. Missed reward
rose from 0.017471 to 0.034558 in that test. Even perfect endpoints
could not repair the ranking. Tracker accounted for 44% of the
ordinary and delayed decision gap combined. Removing Tracker still
left a loss on the other six bodies. This locates an important
scoring error. It does not exclude smaller changes in motion.

### Is the live calculation bad, or does learning through it hurt?

We changed the backward pass on a [new set of seeds](calibration-protocol.md).
At fixed weights each pair produced the same scores. One model used
the full derivative. Its partner treated one or two fitted numbers as
constants when learning. Both continued to recompute them in every
decision. We also replayed each model with calibration disabled,
using identical movement forecasts and histories.

| Training method | Missed reward ↓ | Compared with | Pairs improved |
| --- | ---: | --- | ---: |
| Original | 0.023917 | — | — |
| Matched | 0.036984 | Original | 0/12 |
| Stop the slope gradient in Matched | 0.027916 | Matched | 12/12 |
| Also stop the history mixing gradient | 0.025447 | Stop slope gradient | 12/12 |

Holding both numbers fixed in the backward pass removed 0.011536
of the 0.013067 gap. The remaining +0.001531 had a 95% interval of
[+0.000819, +0.002272]. Slope calibration itself helped Original.
Bypassing calibration at prediction time raised Original’s cost to 0.028643
and barely changed Matched’s cost, to 0.036971. The evidence supports
a harmful **learning signal**. It does not by itself identify what
the network learned to exploit.

There was one trade-off worth keeping in view. Adding slope
calibration to the short training fit and blocking its derivative
reduced all three ordinary failure counts. It earned 0.00692 more
reward at ordinary timing, with a paired interval of [−0.00499,
+0.01675]. It lost 0.00244 at 40 ms, missed more reward on nine
of twelve pairs and had consistent losses on both arms and late
motor reversal. In the fully matched comparison, blocking both
derivatives improved driving on all twelve pairs at both timings.
It still fell short of Original on average at both timings.

### Did the correction simply switch off?

Quite the opposite. With eighteen outcomes available on the driver's
histories, Matched kept the full varying correction 56.66% of the
time. Original did so 22.85% of the time and Stop both 21.31%.
On equally long histories sampled from training, the figures were
61.95%, 6.67% and 6.40%. We applied the same live calculation to
frozen networks throughout. These are measurements after training.

Across all 10,752 decisions, Matched had a higher average cost than
Original in each of the three groups defined by Matched’s own
multiplier. Of the total increase, 16% came from the cases where
the varying correction was suppressed, 41% from partial correction
and 43% from full correction. Histories can differ in difficulty.
This tells us where the extra cost occurred. It cannot establish
that clipping caused it.

[Recovery tests and all seven controls](calibration.md)
· [Transfer and failures](calibration-transfer.md)
· [When the correction switches off](saturation.md)
· [Swapping learned functions](swaps.md)

### Which learned function changed?

We [swapped whole functions](swaps.md) between frozen models from
the same training seed. The left column below asks what happens
when replacing parts of Original with Matched. The right column
asks which parts recover when replacing Matched with Stop both.
Each entry averages the change in missed reward over all six
orders of replacement. The three entries add to the total before
rounding.

| Function exchanged | Original to Matched | Matched to Stop both |
| --- | ---: | ---: |
| Movement forecast | +0.000174 | −0.000060 |
| Starting reward estimate | +0.009485 | −0.011201 |
| Features for the correction | +0.003408 | −0.000276 |
| Total | +0.013067 | −0.011536 |

The starting estimate accounted for about 73% of the loss and
97% of the recovery. In all twelve pairs, changing this estimate
hurt in the first comparison and helped in the second. Swapping
in Matched’s movement predictions alone took the cost from
0.023917 to 0.024162. Swapping only its starting reward estimate
took it to 0.032816. The functions interact with calibration, so
these amounts describe the frozen calculations. They cannot tell
us which individual weight or training step caused a change.

There are **two different ways to turn off part of the estimator**.
Removing slope calibration lets the entire fitted correction through.
Removing the fit leaves the starting estimate alone. On these choices
the first raised Original’s cost to 0.028643. The second reduced it
to 0.022372. With Matched the starting estimate alone cost 0.046158,
worse than a random choice at 0.038166. Its correction was helping
compensate for a much weaker starting estimate.

### Should we match in the other direction?

In a [separate check](deployment-protocol.md) we froze the twelve
Original models from the correction repeat. We changed how each
used the last few rewards and tested on new starts. This time
every comparison within a seed used exactly the same learned
weights. Movement error was identical for every scoring rule.

| Rule at decision time | Main missed reward ↓ | Fits beating Live | Transfer missed reward ↓ |
| --- | ---: | ---: | ---: |
| Live · 8/16, penalty 0.001, calibrated | 0.024564 | — | 0.005921 |
| As trained · 8, penalty 0.01, uncalibrated | 0.034577 | 0/12 | 0.006026 |
| Prior alone · ignore reward feedback | 0.022216 | 11/12 | 0.004290 |

**Matching also hurt in the reverse direction.** Changing the live
rule to match training increased cost by 0.010012 [+0.008587,
+0.011228] on the seven main bodies. Of the eight combinations that
kept the correction, the current live rule had the lowest average
cost there. On frozen weights, applying slope calibration reduced
cost by 0.006790 on average across the other settings. During
training the same calculation had made the learned model worse.

The reverse match also lost whole-visit reward on every seed at
ordinary timing (−0.17011) and with 40 ms delay (−0.19011). Ordinary
failures rose by 60 planar crashes, 119 cart falls and 31 quad crashes.

**Removing all correction improved this particular test.** On
10,752 common choices the change from Live was −0.002349
[−0.003422, −0.001272], or 9.6% less missed reward. The adjusted
sign-test probability was 0.00635. The prior alone also missed
27.5% less reward on the 6,144 transfer choices. It won on the
four-body average on all twelve seeds. About 90% of the net transfer
gain came from Tanks. The prior benefits from the driver's history
on this test. It has no way to change its answer when only the
reward signal changes.

### What gets lost when we ignore feedback?

The full visits exposed a trade-off on these same twelve models.
These values compare the current live rule with the prior alone.

| Measure | Live | Prior alone |
| --- | ---: | ---: |
| Ordinary visit reward | +0.07740 | +0.03728 |
| Reward with 40 ms motor delay | +0.00694 | +0.02420 |
| Benefit of correct ring feedback | +0.95635 | 0 |
| Benefit of correct feedback for a moving goal | +0.13030 | 0 |
| Reward after the target reverses | +0.38281 | −0.11578 |
| Ordinary planar crashes / cart falls / quad crashes | 1178 / 996 / 984 | 1215 / 1122 / 909 |

Ignoring feedback lost 0.04012 on ordinary visits [−0.05458,
−0.02475]. It gained 0.01726 with delay [+0.00686, +0.02831]
and improved ordinary Tanks reward on every seed. At ordinary
timing it had fewer quad crashes and more planar crashes and cart
falls. Removing the correction was a genuine trade-off.

For the two feedback tests we score the same objective twice.
One visit receives the correct rewards. The other receives rewards
for moving to the center. The difference measures the benefit
of feedback. With the correction removed, every such difference
was exactly zero. On every seed, that model also scored worse
on the ring, the moving goal and the goal that reversed halfway.

One other setting was close. Raising the live penalty from 0.001 to
0.01 while keeping both histories and slope calibration increased
ordinary reward by 0.00340 [−0.00498, +0.01090] and delayed reward
by 0.00774 [−0.00394, +0.01876]. Both improved in eight of twelve
pairs. The higher penalty also missed more reward on the main
choices, lost performance on the ring and reversal tests and had
32 more cart falls and seven more quad crashes.

A short test asks what to do on someone else’s trajectory for
160 ms. During a visit, every choice changes the next observations
and the feedback the model can learn from. This is why the short
test alone would have given a poor recommendation.

[All nine inference rules](deployment.md) · [Goals, transfer and failures](deployment-transfer.md)

## Can readings help interpret other readings?

The existing network already shares weights across wires. It sums
their features for its initial reward prediction and fits a temporary
correction using their combined features. Cross allowed every wire to
modify its 24 features using the mean features of all the other
wires. Local used the same 576 added weights on its own features.
Nothing received a sensor name, body identifier or privileged state.

| Training | Missed reward ↓ | Fits beating Original | Ordinary ↑ | 40 ms delay ↑ |
| --- | ---: | ---: | ---: | ---: |
| Original | 0.023783 | — | +0.07980 | −0.00541 |
| Local | 0.025278 | 2/12 | +0.04920 | −0.03269 |
| Cross | 0.024001 | 5/12 | +0.05151 | −0.03119 |
| Matched + Cross | 0.036916 | 0/12 | −0.28303 | −0.39040 |

Cross saved 0.001277 against Local on the same choices, with ten
wins and an interval of [−0.002147, −0.000306]. Against Original the
change was +0.000218 [−0.000769, +0.001253]. Cross lost full-visit
reward to Original on eleven of twelve seeds at each timing. It
had 38 additional planar crashes, 84 more cart falls and 17 more
quad crashes at ordinary timing. The direct comparison with the
simpler network matters.

For the combined change, Matched + Cross saved 0.000314 over Matched
with an interval of [−0.003082, +0.002939]. It lost to its same-size
control Matched + Local on all twelve training pairs and missed
0.013133 more than Original.

Using only the [old Round 8 result](bridge.md) would also mislead us.
On those old histories Cross missed 0.024535, better than the old
driver’s 0.024961. Repeating Original with the new seeds gave 0.024436.
Changing the training seed alone can explain that apparent gain.
We reproduced all twelve old driver files, their training losses
and their decisions before making that comparison.

### Where should the readings interact?

We trained eight versions on new seeds. **Fit cross** uses the
other readings only to decide which past observations should
correct the current estimate. It preserves the original formula
for the initial prediction. **Fit local** uses the same 576 added
weights, with each sensor looking only at itself. Both learn all
their weights jointly. Neither uses a body or sensor identifier.

| Model | Missed reward ↓ | Ordinary ↑ | 40 ms delay ↑ |
| --- | ---: | ---: | ---: |
| Original | 0.022604 | +0.07411 | −0.00323 |
| Fit local | 0.025968 | +0.04075 | −0.04262 |
| Fit cross | 0.021542 | +0.07439 | −0.00586 |
| Cross in the initial prediction only | 0.023219 | +0.04009 | −0.02869 |
| Cross in both calculations | 0.024014 | +0.03545 | −0.03955 |
| Nonlinear pooled initial prediction | 0.024188 | +0.03002 | −0.04267 |

Fit cross beat Fit local in all twelve pairs on common choices
and on both visit timings. Against Original it missed 4.7% less
reward, a difference of −0.001062 [−0.001687, −0.000512]. The
paired interval describes the average. Our separate consistency
test required ten wins and an adjusted sign probability of 0.05
or below. We saw nine wins and 0.219. Leaving out the reaching
arm reduced the mean gain to 0.000140 over the other six bodies.

On full visits the ordinary change was +0.00028 [−0.01034,
+0.01120] with six wins. The delayed change was −0.00263
[−0.01405, +0.00798] with seven. Fit cross consistently lost
reward on Tray and Crane. It had 27 more planar crashes, one
more cart fall and two more quad crashes at ordinary timing.

[Eight placements and paired tests](sensors.md) · [Each transfer and failure](sensors-transfer.md)

### Can the network learn which other sensors matter?

We let the network compute a weight for each pair of readings. The operation
uses the existing reward features from one instant. The earlier
[attention model](../round-7/README.md) compared observations over
time. These are different relationships. Every version here has
the same 576 additional weights and the same projection. Self
can use only its own sensor, Uniform averages the others and
Select learns their relative importance.

**Within this study, Select in the correction alone gave the
largest improvement in individual choices.** It reduced missed reward from 0.023956
to 0.022478. The difference was −0.001478 [−0.002170, −0.000709],
a 6.2% reduction. It beat Original in eleven pairs, with an
adjusted sign-test probability of 0.00952. It beat Self in ten.
It beat Uniform in nine, short of the ten required to credit
learned weighting. The mean advantage over Uniform was 0.000912
with a paired difference interval of [−0.001538, −0.000278].

On the reaching arm alone, the difference from Original was
−0.009072. Across the six other bodies it was −0.000213.
That arm accounts for about 88% of the net gain. All bodies
here have equal weight in the seven-body average.

What if we **force the trained model to weight all other sensors
equally**? This keeps the learned features intact. For Select
in the correction, the change in cost was +0.000336 [−0.000125,
+0.000835]. For Select in both roles the change was +0.001907
[+0.000934, +0.003066]. A network can come to depend on
selective weights without showing an advantage over training
an identical model to use uniform weights throughout.

**Driving did not establish a general advantage.** Fit select
gained 0.00981 [−0.00532, +0.02452] over Original on ordinary
visits, winning seven pairs. With delay it gained 0.00563
[−0.00573, +0.01616], winning eight. It had 14 more planar
crashes, 43 more cart falls and seven more quad crashes at
ordinary timing. It consistently lost on the planar drone,
Tray and Crane.

Against Fit uniform, the reaching arm gained 0.05370 at ordinary
timing, with twelve wins. Tray lost 0.04860 and Crane lost 0.05389.
Average driving reward rose at both timings with seven wins each.
The change in ring feedback benefit was −0.00879 [−0.03922,
+0.01972]. This leaves little evidence that learning a separate
weight for every pair of readings explains the response to feedback.

On a single CPU core, the slowest layout had a 99th percentile
decision time of 6.100 ms for Fit select, 4.409 ms for Fit uniform
and 2.955 ms for Original. The slowest individual cycle took
6.981 ms. All 40,000 cycles across ten controllers and four
layouts finished within 80 ms. These measurements include the
controller's update after the action. They exclude the simulator,
rendering, networking and loading the model.

[Attention and equal-weight controls](selection.md) · [Goals and failures](selection-transfer.md)
· [Time per decision](selection-times.md)

### Does the simpler interaction replicate?

We chose Fit cross from the placement comparison before those
networks had driven their full visits. We then [registered a
repeat](replication-protocol.md) using only Original, Fit local and
Fit cross. The repeat uses twelve different training seeds and
entirely new visits. We keep its result separate from the study
that suggested it.

| Paired choices | Change from Original [95% interval] ↓ | Wins |
| --- | ---: | ---: |
| Seven main bodies | −0.001625 [−0.002251, −0.001025] | 11/12 |
| Same seven, excluding the reaching arm | −0.000221 [−0.000636, +0.000286] | 9/12 |
| Four transfer bodies, separate | +0.000192 [+0.000022, +0.000380] | 5/12 |

**The gain repeated on the main test.** On 10,752 decisions,
Fit cross missed 0.023393, compared with Original’s 0.025018.
It passed the planned comparison with Original (p = 0.00317) and
beat Fit local in all twelve pairs. Movement error changed little,
from 0.080967 to 0.080977. Given the actual future readings,
Fit cross missed 0.016651 compared with Original’s 0.018950.

**The improvement was narrow.** The reaching arm accounted for
88% of the net reduction. Its cost dropped from 0.075452 to
0.065404. Tracker improved in ten pairs. The polar arm improved
on average. Both drones, the cart and the rover lost on average.
The reward scale matters. Even a random choice cost 0.112034 on
the reaching arm, compared with 0.000847 on the quad. The bodies
have equal weight in the test, but very different opportunities
to gain or lose reward over 160 ms.

**The gain did not transfer.** In 6,144 additional choices,
mean cost rose from 0.005458 to 0.005650. It rose on each of
Tray, Crane, Tanks and Wheel. The largest increase was on Tanks.
Fit cross still beat Fit local on this average. Fit local
has the same weight count as Fit cross. The comparison with
the smaller Original network changes the conclusion.

**The full visits improved on average.** Fit cross gained 0.00980
[+0.00117, +0.01819] with ordinary motors and 0.00930 [+0.00137,
+0.01783] with 40 ms delay. It beat Original in nine of twelve
pairs at both timings. We required ten. It beat Fit local in all
twelve pairs at each timing. At ordinary timing it had eight more
planar crashes, three more cart falls and ten more quad crashes
than Original. It lost consistently on Tray, Crane and Tanks,
including after the tank targets changed.

[Repeat and omissions](replication.md) · [Independent visits and failures](replication-transfer.md)

### Did interactions improve the use of feedback?

**The most consistent improvement came when the goal changed.**
We found it in both the [placement runs](sensors-transfer.md) and
the [independent repeat](replication-transfer.md). Every number
below is Fit cross minus its own Original. Parentheses count training
seeds with higher reward out of twelve.

| Measure | Placement | Repeat |
| --- | ---: | ---: |
| Reward for reaching a ring | +0.12697 (12) | +0.12996 (12) |
| Benefit of correct ring feedback | +0.12860 (12) | +0.12766 (12) |
| Reward after a target reversal | +0.06471 (12) | +0.07569 (11) |
| Reward on a moving goal | +0.03759 (10) | +0.04756 (10) |
| Benefit of correct moving feedback | +0.03680 (10) | +0.04541 (10) |
| Ordinary Tray reward | −0.07129 (1) | −0.05378 (1) |
| Ordinary Crane reward | −0.05978 (0) | −0.05911 (1) |

On the repeat, the 95% interval for the improvement in ring
feedback was [+0.10593, +0.15172]. The ring score itself also
increased. That matters because the feedback difference could grow
simply by getting worse with incorrect feedback. The losses on
Tray and Crane also repeated. Changing the goal in a familiar
simulator and transferring to a different mechanism are distinct
tests. These are secondary outcomes. We kept each study separate.

**How much of that gain needs other sensors?** Compare Fit cross
directly with the same-size Fit local. The ring feedback advantage
was +0.04109 (12 wins) in placement and +0.05039 (11 wins) in
the repeat. For the reversing target, Fit local actually did
better in both studies. Fit cross trailed by 0.03801 and 0.03792.
Adding 576 weights helped with that goal even when each sensor
used only its own value. The strongest evidence for using other
readings specifically is on the ring. The ring depends on distance
computed from two readings. We have not established that the model
learned that calculation.

### How much does the reward scale matter?

The primary test measures the reward actually missed. As an
additional check **after seeing the results**, we divided each
body’s mean missed reward by the expected cost of a random choice
on that body. We then averaged those ratios. A value of 1 matches
random choice. Small denominators can exaggerate small effects.
This diagnostic does not change any pass or fail decision.

| Study | Original ↓ | Correction using other sensors ↓ | Change |
| --- | ---: | ---: | ---: |
| [Placement](sensors.md) · Fit cross | 0.649228 | 0.655055 | +0.005826 |
| [Repeat](replication.md) · Fit cross | 0.715282 | 0.718285 | +0.003003 |
| [Repeat](replication.md) · four transfer bodies | 0.859909 | 0.897493 | +0.037584 |
| [Attention](selection.md) · Fit select | 0.773409 | 0.689899 | −0.083510 |

In both Fit cross comparisons on the seven bodies, the small
difference changed sign depending on which body we left out.
For Fit select the scaled difference from Original stayed negative
with any one body removed. Uniform also improved this measure,
to 0.721041. The comparison with Uniform remains essential when
asking whether learning the weights adds value.

## What to keep and what to test next

- **Keep the reference training rule.** Learn motion and reward together
  with the most recent eight real outcomes, ridge penalty 0.01 and
  the full correction. At decision time keep the calibrated mix of
  eight and sixteen, two temporarily held out, and penalty 0.001.
  That combination remains the reference for this architecture.
- **Keep Fit cross as an experiment.** It is the simplest change
  here with a repeated improvement in short choices and a benefit
  on the ring against a same-size control. It needs no body identifiers.
  Its transfer losses and failures rule out replacing the reference.
  Fit select is useful for studying unequal weighting. Its added
  computation has no demonstrated general advantage over equal weights.
- **Test when feedback deserves to change the prediction.** The
  prior alone made strong short choices and failed badly after a new
  goal. A useful next test would compare the prior and the corrected
  score on later outcomes neither has seen. Use those errors to
  teach the existing estimator how strongly to adjust. A prediction
  must be recorded before its outcome becomes available. Compare
  against the current rule, the prior alone and Fit cross.
  Include both unchanged and changed goals, and keep the transfer
  and crash requirements. We have not run this proposal.

## What we still do not know

The simulator supplies candidate commands and a scalar reward.
This study evaluates choices **within those menus**. It cannot
establish how close any controller is to the best possible action.
Original generated the shared histories. Those histories need not
look like the ones a different model would encounter on its own.

The transfer bodies were absent from training. We knew their
designs from previous rounds. We need new designs and eventually
physical measurements to assess real-world transfer. No test
here demonstrates that the model can repair arbitrary errors in a
simulator. The changes during a visit are temporary. We have not
shown that a network can keep what it learns on one body without
forgetting how to control another.

The five studies answer two questions about reward estimation.
We have not moved on to the separate proposals for goal inference,
self-generated practice or rewards on transitions.

[Research history](../TREE.md) · [Earlier action and pretraining studies](../round-8/README.md)
· [Run a model](live.md) · [Rebuild the results](reproduce.md)
