# Round 8 · Learning to choose between actions

**A model can predict the size of an effect more accurately and still
make a worse choice.** We taught the same network to predict what each
of 21 commands would do from one state, how they compared and which
one would earn the most reward. No method passed all four development
comparisons. **Fit 460 remains the live default.**

[See each training phase](http://127.0.0.1:8770/dashboard.html#model?memory=phases)
· [Inspect a decision](http://127.0.0.1:8770/dashboard.html#model?memory=alternatives&timing=late)
· [Try the training recipes and checkpoints in 3D](live.md)
· [Train a single network](reproduce.md#train-just-one-network-in-two-stages)

[Round 9](../round-9/README.md) follows up on the reward estimate.
It tests how recent outcomes and interactions between sensor readings
change the value the network assigns to the same possible futures.

## One decision in detail

Open the rover example above. The original controller drove the first
31 commands. Six networks see that same history, start 44004 and the
same 21 proposals at decision 32. We recorded their predictions before
simulating the alternatives. With ordinary motors all six chose command
18. Command 16 actually earned more over the next 160 ms. With 40 ms
delay the six split across commands 6, 13 and 18. Pick any row to see
both motor signals, the predicted and measured changes on each sensor
and both rewards.

This single example is for inspection. In Live 3D, each controller
drives its own body and its observations can diverge from the first
step. The archived [decision test](development-decisions.md) holds
history fixed. The [full visits](development.md) include the
consequences of all earlier decisions.

## Three training phases and two forecast steps

| Phase | Learning signal | What can persist |
| --- | --- | --- |
| Pretraining | Learn what a command changes, from motor inputs and changes in readings. Withhold rewards and absolute positions. | A saved motion model. Its reward weights are still at initialization. |
| Post-training | Learn which futures a goal favors from reward feedback. Keep predicting movement. Adjust all weights. | A saved model that estimates consequences and compares actions. |
| Continual learning | A future test would let the deployed model learn from a particular body as it changes. | Retention and forgetting across visits remain open. |

[Watch a rover before and after goal training](http://127.0.0.1:8770/live.html?body=rover&model=r8-physics&reference=r8-world&seed=110000&stop=1).
The distinction is useful because the first checkpoint can be reused
with a different set of goals. The older model learned about movement
and goals together. The new comparison also tests that joint recipe.
In every schedule, **two forecast steps** means predicting 80 ms, then
feeding the predicted movement back in to reach 160 ms. Both steps
can train together during either phase.

The small attention model has **4,073 parameters**. Its 3,760 motion
parameters combine the proposed command with eight recent changes
and retrieve past motion through four attention heads. A further
313 parameters learn features and a default estimate of reward.
Recent readings and rewards adjust that estimate during a visit.
The live Adaptive rule uses two recent prediction errors to choose
how to combine eight and sixteen outcomes. It never writes those
adjustments back to the file.

The model receives anonymous numeric channels, commands and reward.
It has no image of the scene and no language instruction. The simulator
still defines the scores. The planner still proposes 19 or 21 commands,
predicts two steps for each and sends the winning command for 80 ms
before looking again. No additional policy, task detector or
body-specific controller was added.

## What we changed and why

The [research review](evidence.md) led to four alternatives. All pairs
fits all 210 differences in mean reward. Soft ranking compares
distributions over actions. Regret penalizes an overrated competitor.
Effects also compares changes in movement. Each sees the same labels
as a control that measures each command's advantage over zero drive.
A second control uses the previous training data, with pairs of
commands at more distinct states.

We fixed the [design](protocol.md) before training and ran six fits
for each of five objectives and nine network configurations. All
270 fits matched the earlier simulation and forecast counts. The
training cost in real time changed. The median for All pairs was
12.73 seconds of GPU training per fit, compared with 8.09 seconds
recorded in Round 7. These timings exclude data generation and
evaluation. Separate verification jobs briefly shared the GPU.

Across all nine configurations, [All pairs](development-decisions.md)
lowered the root mean squared error in predicted reward differences
from 0.07415 to 0.07017 against the old training method. At the same
time the reward missed by its chosen command **rose** from 0.025071
to 0.026231. These figures come from 24,192 choices per method.
They explain why accuracy alone is insufficient to select a controller.

The [development rule](development.md) chose All pairs with small
attention for follow-up. Against the identical data scored relative
to zero, it gained 0.01602 with ordinary motors and 0.00575 with a
40 ms delay. Against the old training recipe it gained 0.01952
and lost 0.00054 respectively. One comparison failed, so the new
test is exploratory even if it looks strong.

## What survived retraining

We retrained the selected recipe, the two GPU controls and the CPU
reference on twelve new seeds. Every fit drove eight fresh starts
on each of eleven bodies. The first seven count equally in the main
score. The tray, crane, tanks and reaction wheel test transfer.
The [20-second visits](fresh.md) and [identical decisions](fresh-decisions.md)
give different information.

| Seven-body result | All pairs | Same examples against zero | Original GPU |
| --- | ---: | ---: | ---: |
| Mean reward, ordinary | +0.0731 | +0.0727 | +0.0762 |
| Mean reward, 40 ms delay | −0.0149 | −0.0160 | −0.0026 |
| Reward missed per decision, both timings | 0.025487 | 0.025440 | 0.024961 |

At ordinary timing, All pairs had higher reward than the same-data
control in five of twelve training pairs. At 40 ms it won six.
The mean changes against the original GPU method were −0.00304
and −0.01232. Both 95% intervals include zero. The new method
recorded 27 more planar crashes, three fewer cart falls and eleven
fewer quad crashes across the 96 ordinary visits per body.

All pairs chose a best command on 38.82% of 10,752 decisions.
All commands earned identical rewards on 19.63% of them. Excluding
those sets, All pairs chose a best command on 23.87%, against 23.89%
for the same-data control and 24.08% for the original GPU method.
The difference in missed reward against the same-data control
was +0.000047 with a 95% interval of [−0.000239, +0.000353].
Six fits improved. We cannot distinguish a reliable benefit from
the change of objective. **There is a useful learned signal.** A
uniformly random choice missed 0.038885 reward on these histories.
All pairs reduced this by 34%, the original method by 36%. These
figures apply to the next 160 ms of those decisions only.

A 21-command set supplies 210 pair comparisons. Only 20 differences
are linearly independent. Subtracting the advantages against zero gives any
other pair difference. Learning all pairs changes **how the network
weights errors**, even when both methods have the same information.
It is also costly to spend so many simulations at one position.
The [coverage experiment](coverage.md) measures that tradeoff.

## Would more different situations help?

We trained on seven alternatives per state. That let each update
cover three times as many situations at the same simulation cost.
Mean reward changed by −0.00575 on ordinary motors and +0.00306
at 40 ms compared with the same loss on 21 commands. There were
32 more ordinary cart falls. Missed reward barely changed, from
0.025487 to 0.025498.

We also kept 21 commands and spent **62.5% more simulation** to
collect more situations. The optimizer still saw the same number
of examples. Mean reward rose by 0.00106 and 0.00850 respectively.
Only eight and seven training pairs improved. Ordinary planar
crashes, cart falls and quad crashes rose by nine, seventeen and
four. Missed reward rose to 0.025899. We have no clear gain from
either allocation. This leaves open what would happen if we also
increased the number of optimizer updates.

## What the two training phases learned

[We saved the network](stages-protocol.md) after 4,096 updates on
movement alone and trained for 4,096 more updates on movement and
goals. The first half improved the final movement forecast over
starting goal training from scratch on all twelve training seeds.
The average error fell from 0.08466 to 0.08210 on held-out bodies.
The model's untrained reward function could still use recent feedback.
After goal training its [missed reward](stages-decisions.md) fell from
0.04627 to 0.02712, improving on all twelve seeds. The joint control
that also restarted halfway did even better at 0.02548, beating
the staged network on this measure in all twelve pairs.

On [12,288 new physical situations](generated.md) from the four
procedural families, post-training reduced missed reward from
0.02272 to 0.01424. Joint training with a restart reached 0.01382.
These tests change physical parameters and goal representations.
They do not establish transfer to a physical robot.

## Why a fair comparison needs two controls

The [whole visits](stages.md) answer two different questions.
In each row, subtract the comparison model's mean reward from the
reward of Physics first. The four comparisons share
the same initial parameters and simulation pool.

| Comparison | What it tests | Ordinary | 40 ms | Fits ahead at 40 ms |
| --- | --- | ---: | ---: | ---: |
| Joint with restart | Equal updates and optimizer schedule | −0.00453 | −0.01108 | 4/12 |
| Joint throughout | Equal updates without resetting the joint optimizer | −0.00560 | −0.00810 | 4/12 |
| Start from scratch | Equal updates with rewards, twice as much total training for Physics first | +0.00332 | +0.03396 | 11/12 |
| Physics then zero | Same saved motion model, change only how alternatives are compared | +0.00303 | +0.00226 | 7/12 |

**Pretraining helped when goal training was limited and the motors
were delayed.** At equal update counts, the joint model with a
restart earned higher mean reward. Physics first used less GPU time
for those updates. Median training took 11.00 seconds, compared with
12.41 seconds for the joint model with a restart. Physics first had
thirteen fewer planar crashes, 58 fewer cart falls and twelve fewer quad crashes in
ordinary visits than that joint model. These tradeoffs matter even
though the change failed the original decision rule. For example,
the staged model gained 0.0658 on the cart and pole at ordinary
timing, while the tracker gained from joint training in **all
twelve** pairs at both ordinary and 40 ms timing.

The first stage uses a movement-only loss. It learns to predict
changes in the sensors from action history. It does not learn what
counts as success. The second stage gets the outcome of every
alternative and gradients can flow through the reward estimator
into the motion weights. During a visit, both checkpoints can still
adjust the reward estimate from recent feedback. That is why the
motion-only model can make useful choices on some tasks. It beat
random selection on the new generated worlds. On the shared
histories from the seven unfamiliar bodies, the motion-only
checkpoint missed more reward than a random choice.

## Can another task reuse the physics checkpoint?

For the [reuse test](reuse.md) the second phase used a new pool of
32,768 trajectories per seed. The new trajectories and goals came
from the same generator. We checked the exact parent weights and
used the same pool and batch order for all three schedules.

Compared with learning from scratch on that pool, reusing physics
improved ordinary reward by 0.00916 in the mean with nine of twelve
pairs ahead. With a 40 ms motor delay it gained 0.03535 with eleven
pairs ahead. The interval for that delayed gain was [0.0207, 0.0489].
It also recorded three more planar crashes, thirty fewer cart falls
and eleven more quad crashes on ordinary visits. The two-phase
schedule has twice the updates and simulation budget of this
from-scratch control.

With equal updates across both pools, the physics checkpoint's
advantage over reusing joint training fell to 0.00022 under delay
with six pairs ahead. The first phase can buy a useful starting
point when new goal examples are limited. We have no clear evidence
that withholding the previous goals is necessary. All follow-ups
use the same evaluation starts. They are related checks within
one experiment.

## How broadly did pretraining help?

One body accounted for most of the apparent gain over starting
from scratch. We added a descriptive check to the [first](stages.md)
and [second](reuse.md) comparisons after seeing their results.
We left out each body in turn. At 40 ms, the telescoping arm
accounted for **79% of the gain** on the first pool and **84%**
on the next one. Its gains alone were 0.18742 and 0.20852.
Each body contributes one seventh of its gain to the average.

Across the other six, the advantage fell to 0.00838 and 0.00649.
Both intervals included zero. This is a reason to test transfer
more broadly before claiming general adaptation to delayed motors.
All seven bodies remain in the official results.

## Is the trouble predicting movement or knowing its value?

We can separate them imperfectly. Keep the scorer, history and action
set fixed and supply the true readings at 80 and 160 ms *after* the
live choice. For All pairs, missed reward falls from 0.025487 to
0.019123, a reduction of 25% across the [identical decisions](fresh-decisions.md).
This is a diagnostic. The deployed model never sees future readings.
The true readings help a lot on the rover, slightly worsen choices
on both drones and leave three quarters of the overall cost. Average
position alone can hide a crash between readings. Past feedback can
also leave the goal ambiguous. This experiment cannot distinguish
those sources of error.

We then varied [what teaches the reward estimator](scoring-protocol.md).
Detached scores its own forecasts but blocks reward gradients from
changing the motion model. Measured uses real endpoints to train its
scorer and blocks the same gradients. After training, the two movement
models were **identical within every pair**. Both had to use predicted
readings while driving. Measured reduced missed reward by 0.000246
against Detached with an interval of [−0.000785, +0.000294]. Seven
of twelve pairs improved. Neither beat Physics first on average
on those decisions. Detaching reduced movement error from 0.082101
to 0.081848 and made the selected command worse in eleven pairs.
More accurate movement alone still fails to tell us which models
will choose well.

In [whole visits](scoring.md), Measured gained 0.00850 and 0.00579
over Detached, but improved only six and seven training pairs.
Against Physics first, both treatments lost reward with delay.
Measured also recorded five more planar crashes and twenty more
cart falls at ordinary timing. Keep reward gradients flowing into
the motion model for now.

## Do large reward differences dominate training?

In the 73,728 development situations, the tenth with the widest
spread in reward accounted for 55.55% of squared differences
between commands and 30.49% of the cost of choosing randomly.
The [final comparison](balance-protocol.md) reduced their influence
on the decision loss and bounded the effect on near-ties. It
kept the same physics checkpoints, reward units, goal examples,
training order and number of updates.

On the shared decisions, [Balanced](balance.md) missed 0.027195
reward against 0.027119 for Physics first. Four of twelve pairs
improved. The estimated change was +0.000076 with a 95% interval
of [−0.000236, +0.000370]. Reducing the imbalance did not produce
a clear benefit on these decisions.

In complete visits, Balanced changed ordinary reward by −0.00163
and delayed reward by +0.00446. Five and eight pairs improved.
It recorded fifteen extra planar crashes and one extra cart fall
with eight fewer quad crashes. A small increase in how often it
chose a best action, from 22.21% to 22.76% after excluding ties
across the entire set, did not reduce the average cost of its mistakes.

## What to keep

- Keep **Fit 460** as the default. The alternative objectives changed
  training and left the live planning budget unchanged. They did
  not beat the controls consistently. The selected recipe never
  qualified for a second, independent selection of a deployment file.
- Keep the reusable motion checkpoint and post-training interface.
  They let us measure learning with and without task feedback.
  Use joint training as a reference whenever early rewards are available.
- Keep the decision audit. Compare forecasts, the cost of the selected
  command and complete visits. None of those measures replaces the others.

The [reproduction guide](reproduce.md) covers the 354 full and
144 half-length GPU runs plus twelve CPU fits. Those are training
records, including intermediate checkpoints. Many share either data
or starting weights. The fresh comparisons have **twelve independent
training seeds**, not hundreds. The nine demonstration files in
[Live 3D](live.md) were specified by training seed. Two body copies
can diverge immediately. One demonstration cannot stand in for the
paired evidence.

## What remains open

1. **Find out which goal information is missing.** Use the same
   measured futures under several hidden goals. Hold sensor and
   action history fixed. Vary how many informative rewards are
   visible in the history. Measure the cost of the chosen action
   against what can actually be inferred. Identical histories can
   imply conflicting best actions. This would test the source of
   ambiguity before changing the network.
2. **Train on states the model visits.** Compare random trajectories
   with trajectories generated by a frozen copy of the learner.
   Match the number of simulated commands and the amount of learning.
   Keep the same network and evaluation budget. Check new mechanisms,
   new starts and earlier skills together.
3. **Test continual learning separately.** Revisit a body after
   an intervening one. Change motor delay or wiring partway through.
   Compare a frozen model, one using only temporary feedback and
   one allowed to retain updates. Measure recovery time and how much
   the first body loses. The current two-stage files cannot establish
   retention, lifelong learning or real-world transfer.

The measurements cover a simulator, mostly random training histories,
a short two-step planning horizon and four generated training families.
The shared histories come from the original controller. They cannot
tell us which states another controller would have reached. The
whole-visit tests address that question under the tested conditions.
