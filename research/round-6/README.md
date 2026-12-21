# Round 6 · One controller across eleven bodies

**The new live controller makes a decision every 80 ms.** The same
4,058 weights send commands to arms, a rover, drones and a pair of
connected water tanks. They can also attempt to balance a pendulum.
Each body has different sensor and motor wiring. The default model
learns from generated simulation and adapts using its last eight
measured outcomes. It receives no body name.

[Watch Adaptive 341 on the rover](http://127.0.0.1:8770/live.html?body=rover&model=adaptive&reference=candidate&seed=66000&stop=1) ·
[Compare all eleven bodies](http://127.0.0.1:8770/dashboard.html#overview?set=adaptive) ·
[Compare the same weights with different memory](http://127.0.0.1:8770/live.html?body=tracker&model=adaptive&reference=selected&seed=66000&stop=1)

## Which model should I try?

**Adaptive 341 had the best mean reward in the latest head-to-head
test.** It uses recent prediction errors to choose how much older
feedback to trust. [Fit 460](control-ends-460.npz) is still the default.
Adaptive 341 had more ordinary drone crashes. The [decision rule](reward-window-protocol.md)
requires no increase in any ordinary failure count.

| Controller | Seven bodies | With 40 ms delay | After goal reversal | Planar crashes | Cart falls | Quad crashes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Adaptive 341 | +0.0595 | −0.0843 | +0.3733 | 1,184 | 980 | 973 |
| Fit 341 | +0.0490 | −0.0968 | +0.2478 | 1,195 | 951 | 954 |
| Fit 460 | −0.0095 | −0.1569 | +0.2778 | 1,182 | 1,004 | 966 |

[These measurements](adaptive-results.md) cover the same 96 new starts
per body and condition. Each visit lasts 20 seconds and can include
several falls or crashes. Counts use ordinary motors. The seven-body
mean excludes the tray, crane, tanks and wheel. The reversal score
uses the second half of a separate hidden-goal test. Higher reward
and fewer failures are better.

Against 460, Adaptive 341 gained **0.0689** on the primary mean and
**0.0726** with delay. A comparison with ordinary 341 isolates the
memory change. That gain was 0.0104 with a 95% resampling interval
of −0.0006 to +0.0215. The biggest clear benefit came on the hidden
ring task, where the model gained 0.1610 more from correct feedback.
Compared with 460 it did worse on the moving goal and tilting tray.
[Twelve more networks](history-results.md) each tried both estimators
on the same weights. Adaptive history increased ordinary reward in
11 of 12 pairs and improved ring feedback and reversal recovery in
all 12. It improved delayed reward in only eight and added 21 ordinary
quad crashes. These runs test the memory rule across new weights.
They do not include either file from the comparison above.

How did we get here?

1. [Fit 341](ends-4-341.npz) ranked highest among six existing files
   on [16 shared starts](file-choice.md). On [96 other starts](file-results.md)
   it gained 0.0694 with normal motors and 0.0588 under delay over
   fit 460. Compared with the older 100 ms file the gains were
   0.0450 and 0.1421. The loss of 0.0719 in benefit from correct ring
   feedback kept 341 from becoming the default. [Compare files](http://127.0.0.1:8770/dashboard.html#overview?set=files)
2. [Fixed longer memories](reward-window.md) improved ring feedback
   but hurt tracking a moving target. The [adaptive estimate](adaptive-choice.md)
   checks two recently measured rewards to mix fits on up to eight and
   sixteen outcomes. It applies the same calculation to every body.
   It can use up to 18 outcomes and four linear solves per decision.
   No weights are added. Movement history still spans eight commands.
3. [New starts](adaptive-results.md) tested exactly that choice on fit
   341, ordinary 341 and 460. The earlier comparison and this one use
   different starts. Compare within each table.

## What improved in pretraining and control?

[Watch the water levels follow changing targets](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=original460&seed=56000&stop=1) ·
[Inspect a two-step prediction](http://127.0.0.1:8770/dashboard.html#model) ·
[Compare all trials](http://127.0.0.1:8770/dashboard.html#overview?set=sampling)

In the [comparison that set the live default](control.md) the new controller beat the
100 ms training recipe in 11 of 12 fits under ordinary conditions
and 12 of 12 with 40 ms of additional motor delay. It had 24 fewer
planar crashes, 105 fewer cart falls and 28 fewer quad crashes in
ordinary conditions. It still lost every quadcopter trial to zero
commands. The tanks were kept out of training and selection. There
the model beat zero on all 96 visits, including after the goals
swapped. The previous trained model scored about as well.

The [new motion objective](motion.md) did **not** earn a promotion.
Neither version kept the [reaction-wheel pendulum](wheel.md) near
upright for two seconds in any of 96 fresh attempts.
[Watch the first attempt](http://127.0.0.1:8770/live.html?body=wheel&model=effect&reference=original480&seed=60000&stop=1).

## What is two-step pretraining?

A step is the time between decisions. It lasts **80 ms now**.
The [original experiment](../round-5/center-path.md) used 100 ms.
Two steps describes the forecast horizon. A single training run
updates all the weights together.

1. From recent commands, movements, readings and rewards, predict
   how a proposed motor command will change the readings and what
   reward it will produce at the first step, 80 ms later.
2. Feed the **predicted** movement into a private copy of that
   history. Predict what happens at 160 ms. Compare both forecasts
   with the simulator. The second error also trains the first
   prediction because the second step depends on the first.

At training time the simulator can copy one situation. It holds a
command for two steps in one copy and sends zero for two steps in
another. The network practices estimating both motion sequences,
both rewards and the difference in reward between choices.

In use it ranks 19 or 21 commands, sends the best one for **only the
first 80 ms**, observes what actually happened and makes a new plan.
Only real outcomes enter its continuing memory. On decision nine of
the first rover test, the predicted winner ranked tenth of 19 by the
measured two-step return on simulator copies. The [interactive
example](http://127.0.0.1:8770/dashboard.html#model) lets you compare
all 19 alternatives. Their measurements never enter the choice.

We tested this explanation by [blocking the return of the second
error](two-step.md) while keeping the forward calculations identical
at any fixed weights. All six development fits got worse in both
timing conditions. Training with the actual first observation also
worked, but its small average advantage disappeared without the rover.

## What changed inside the model?

The same 4,058 trainable values serve every body. The shared
[motion predictor](../../lab/continual/ports.py) processes anonymous
command and sensor histories. A learned weight for each sensor
depends on how it has moved. The [reward predictor](../../lab/continual/context.py)
uses learned features and fits a temporary correction from the last
eight measured outcomes. The planner ranks the forecasts.

Three lines of research contributed to this version.

- **Goals.** In half the synthetic episodes, choose something the
  system actually reached as a training goal. Rescore the recorded
  path and its alternative futures consistently. The remaining
  examples keep the previous mix of centered and hidden shifted goals.
  [What we tried with the training data](diverse-training.md)
- **Consequences of actions.** Teach the same predictor the reward
  difference between two commands starting at the same state. It
  has to distinguish the effect of a command from motion the body
  already had. [Matched branch study](rank-training.md)
- **Using feedback.** Check how well the pretrained reward predictions
  agree with the recent observations. When the evidence agrees, reduce
  the temporary correction. When it disagrees, more of the correction
  survives. The features are learned. The regression and its bounds are
  a mathematical rule we chose. [Calibration study](context-learning.md)

No body name, hand-written flight routine, simulator state, target
index or task-specific controller enters the model. The simulator
still defines the laws of motion, observation channels and rewards.
The action sampler, memory length, training objective, calibration
rule and planning horizon remain design choices.

## How did the first transfer study perform?

Before testing, we committed the [protocol](protocol.md) at `3e27cbc`
and [choice among 63 configurations](choice.md) at `9c15307`.
The selected recipe was fixed before the new mechanism or confirmation
seeds were used. All results below come from the [paired measurements](results.md).
A larger reward is better. These are simulator scores between −1 and +1.

| Test | Transfer model | Previous recipe | Difference | Fits ahead |
|---|---:|---:|---:|---:|
| Seven bodies, equally weighted | −0.065 | −0.283 | +0.218 | 12 / 12 |
| New tilting tray | −0.838 | −0.885 | +0.047 | 11 / 12 |
| Reach a ring instead of its center | +0.359 | +0.283 | +0.076 | 11 / 12 |
| Benefit of receiving the right ring feedback | +0.449 | +0.351 | +0.098 | 11 / 12 |
| Hidden target reverses halfway through | +0.124 | +0.124 | +0.001 | 6 / 12 |

The main gain's 95% resampling interval was +0.202 to +0.238.
We resampled whole training runs and kept all their trials together.
The seven mechanisms were familiar from previous evaluations. They
are distinct from the four generated training families. The new tray
was the only mechanism withheld from the search. It has its own score.
The old **live checkpoint** was trained with a different seed. Against
that fixed checkpoint the new model won 581 of 672 comparisons.

The model had 51 fewer planar drone crashes, 133 fewer cart falls and
63 fewer quadcopter crashes. Absolute performance remains poor. It
still crashed 994 times in 96 quadcopter visits. Sending zero on all
four wires, which still produces rotor thrust, beat it in all 96.
Its result after a hidden goal reversal was inconclusive.

## Which changes earned their cost?

With the old weights, the new handling of recent outcomes improved
the seven-body average by 0.159. Changing training alone gained 0.065.
Using both gained 0.218. The effects overlap. The original two-step
training by itself gained only 0.006.

We can also remove one ingredient at a time. Training on reached
goals with ordinary consecutive commands and the new calibration
was within 0.005 of the full model on average. The 95% interval for
the difference included zero. Alternative branches helped after a
hidden reversal by 0.025 in this comparison. They cost 75% more
simulation steps, from 131,072 to 229,376 per fit. Both used 8,192
optimizer updates. The comparison changes the action distribution,
spacing of prefixes and loss together. It cannot identify a separate
effect for each of those choices.

A version with stronger regularization on the temporary fit scored
highest on the seven-body mean, −0.043. It did worse on changed goals,
including a drop from +0.124 to +0.072 after the reversal. It remains
available as **Transfer · less adaptation** in the viewer. We kept the weaker penalty for the following experiments.

## What the simulation establishes

All weights were frozen for each 20-second test. The model adapts
through recent measurements, with a fresh context for each visit.
This experiment does not demonstrate long-term retention, recovery
after a sensor changes meaning or learning on hardware. Training
across varied physics gives the model a chance to infer dynamics
from evidence. Wrong or missing physics can still teach it a bad
prior. A fair real-world check needs measured commands and responses
from a device that was never used to fit or choose the model.

The [tilting tray](../../lab/continual/tray.py) has two lagged servos,
a rolling ball, damping and partly elastic rails. The six readings and
two motors have random order and signs. The controller receives no
wiring labels. The sphere's acceleration uses the solid-sphere
rolling factor 5/7 from [rolling without slipping](https://openstax.org/books/university-physics-volume-1/pages/11-1-rolling-motion).
The plate model is quasi-static. It neglects the additional inertial
forces caused by rotating the plate. It is an independent simulation
of a different mechanism, with one ball and no slipping or jumping.

## Which changes survived fresh comparisons?

All seven experiments use new training starts and matched visit seeds.
Each gain below subtracts its own control. The gains cannot be
added together. The seven-body average includes both arms, both drones,
the tracker, cart and rover. Extra mechanisms are scored separately.

| Study | Main change | Fits ahead | Decision |
| --- | ---: | ---: | --- |
| [Shared training and reward correction](results.md) | +0.2184 | 12/12 | Adopt |
| [Plan immediately](planning.md) | +0.0579 | 11/12 | Adopt |
| [Practice on self-generated visits](practice.md) | +0.0201 | 9/12 | Too few gains and more drone crashes |
| [Shorten decisions to 80 ms](timing.md) | +0.0312 | 12/12 | Worse when motors respond late |
| [Add delay during pretraining](latency.md) | +0.0533 | 11/12 | Three additional planar crashes |
| [Mixed delays and scaled commands](control.md) | +0.0835 | 11/12 | Adopt the full recipe |
| [Training on motion differences](motion.md) | −0.0108 | 6/12 | More crashes and falls |

The combined timing and command recipe passed the rule committed before training. The
control with the same weights and unmodified proposals was close.
We did not establish that scaling commands by itself improves reward.
The [fixed checkpoint comparison](checkpoints.md) evaluates the two
files a user can actually select. Those results are separate from
the across-training comparisons. On 96 fresh starts, the new file
gained +0.0706 with 40 ms of delay. With ordinary motors it scored
0.0087 lower, with a 95% interval spanning zero. The stronger cart
and tracker results could not make up the rover's −0.2152.

## What did we learn from the follow-ups?

- Looking further ahead helped the cart and quadcopter on simulator
  copies. We forced just the first command, then let each copy replan
  every 80 ms. [One set of future choices](replanning.md) supplied a
  weak signal on the worlds used for training. [Averaging four possible
  futures](averaged.md) helped. On a fifth set, the change relative to
  the best measured 160 ms decision was +0.0338 and +0.0126 on the
  seven bodies depending on who replanned. On generated worlds
  it was +0.0062 and −0.0033. The simulator can see future outcomes.
  The network still needs to predict them from its observations.
- [Comparing a random command with zero](pair-audit.md) asked a
  narrower question, closer to how the model learns. When we combined
  short and longer outcomes the cost of choosing the wrong command
  fell in all eight comparisons. The four intervals for generated
  worlds included zero. The [48 training runs](branch-choice.md)
  kept decisions at 80 ms and tested both predicting the reward gap
  and learning which first move to prefer. Predicting the gap hurt
  both timing conditions. The preference loss gained 0.0116 with
  delay and lost 0.0112 with immediate motors. Four times as many
  short episodes also failed. All three added ordinary crashes and
  falls. The original two-step model remains the comparison to beat.
- In the [feedback audit](feedback-audit.md), the long estimate's
  contribution averaged 58% on reversal visits and 33% just after the
  change. Shuffling that mix over time made prediction worse on every
  task. A short memory alone was still better in the first 1.28 seconds
  after the goal changed. These are reward estimates on measured paths.
- The [rover](rover.md) spent longer with its goal to the side.
  Predicting the effect of commands better could help. Training more
  heavily on those differences [failed on fresh fits](motion.md).
- [Averaging training weights](averaging.md) helped the rover in most
  settings. All eleven alternatives lowered cart and moving-goal scores.
- [Doubling the training budget](budget.md) on the same worlds gave a
  small gain mostly on the telescoping arm. Training with twice as many
  worlds for the same number of updates won only three of six pairs.
- [Twenty-five training changes](refinements.md) tested [motor history](command-history.md),
  [model size and memory](capacity.md), [instability](instability.md)
  and [training the reward predictor](train-penalty.md). None passed
  the test across both timings and the seven bodies.
- [Nine more changes](experience-choice.md) varied [repeated
  disturbances](disturbance.md), the [reward scale](reward-shape.md)
  or [what happens after the first command](second-action.md). All
  nine lost reward with 40 ms of motor delay. The steep field made
  tiny displacements grow much more often, yet reduced the reward
  difference between acting and doing nothing by 5.9%. Changing
  the second command reduced that difference too.
- On [five real motor recordings](recordings.md) fit 341 reduced
  mean speed forecast error 4.0% at 400 ms compared with repeating
  the last speed. The actual command plan helped on only two of the
  recordings. We have no evidence of reliable physical control.

## What should we investigate next?

1. **Learn which experiences are still useful.** First change how the
   reward predictor uses the history it already receives. Measure
   whether it can ignore obsolete rewards after a goal change and
   retain useful motion observations. Compare with the fixed and
   adaptive estimates on the same weights and histories. Check a
   motor change separately and score failures as well as mean reward.
2. **Measure where the longer teaching signal gets lost.** On fresh
   simulator copies, compare the network's predicted preference with
   measured outcomes. Test both a command against zero and the full
   list the planner actually uses. Repeat on histories from random
   actions and from the controller. In [training](branch-choice.md)
   the long outcomes often disagreed even at the same starting state.
   Test whether better estimates transfer to a new unstable body
   before spending more compute generating long example sequences.
3. **Test retention separately.** Return to a mechanism after working
   with others. Compare the first actions against a reset copy. Only
   then ask if online weight updates keep useful skills across lives.
4. **Test command effects on physical recordings.** Calibrate timing
   and input ranges on a separate sequence. Compare fits 341 and
   460 on previously unused equipment. Require predictions from
   the actual commands to beat both holding the last input and repeating
   the last reading before drawing conclusions about motor control.

The [search record](search.md) includes unsuccessful ideas and the
[pilot replays](./pilots/README.md). See the [reproduction guide](reproduce.md)
for training and checks and the [previous round](../round-5/README.md)
for lifelong learning and measurements outside the simulator.
