# What the 25 follow-ups changed

**Keep training through changes. Keep the comparison with frozen
weights.** On a previously unseen type of rover, the model with learned
memory controlled returning bodies better than the one with eight fixed
samples of history. Its own frozen copy did even better. A model can
adapt as it collects observations while its weights stay fixed.

The other result worth keeping is a small change to how the shared
network weighs different sensor readings. It improved all five planned
tests on fresh seeds. It still lost to zero commands on both drones and
the cart with a pole.

A two-step training loss helped on a new telescoping arm in every
training run. The same change raised the average crash count on the
quadcopter. The [live viewer](live.md) can run both checkpoints side
by side. Use the paired evidence below to judge transfer.

See the [model guide](README.md), [first measurements](results.md),
[follow-up tables](comparisons.md) and [reproduction guide](reproduce.md).
The [dashboard](http://127.0.0.1:8770/dashboard.html#experiments) lets
you select a comparison and inspect all six training runs.

## How to read a result

We compare controllers on matched initial states, wiring, exploration draws
and candidate commands. Their paths can diverge after a different choice.
Scores are in each task's own units. A change of +0.2 means two tenths
of a reward unit. These tests do not measure a percentage of successes.

- A **visit** is 200 decisions over 20 simulated seconds. Early reward
  covers the first five seconds. A **life** visits A → B → A → C → B → A.
  Return reward averages the three returns. Each life counts once.
- A **paused copy** skips intervening experiences. At a return it starts
  on the same paused body as the continuing learner. Falling behind this
  copy measures a cost of intervening experience, including both memory
  and weight changes.
- A **fresh copy** starts with its initial pretrained weights and empty
  memory. On a new body both copies receive the same eight opening
  commands. The comparison asks whether previous experience helps on
  later bodies.
- Each follow-up used six independent training seeds. The 24 or 48 paired
  simulation trials share those fits. A win is a strictly better score.
  Where specified in advance, five of six positive training-seed means
  and a positive overall mean were required. This is a practical decision
  rule. It gives no statistical guarantee across many experiments.

## What transferred to an unfamiliar rover?

The [rover](rover.md) drives two wheels independently. The learner sees
only two offsets to the target. It can turn in place without changing
either reading, keeping its new heading hidden. We fixed
the [four comparisons](fresh.md) before running them. No rover
trajectories entered pretraining. Each row uses 48 pairs from the
[same six training seeds](./data/fresh.json).

| Change and outcome | Reference | Changed | Wins | Fits improved |
|---|---:|---:|---:|---:|
| Known goal, train through switches, early returns | −0.155 | +0.235 | 40/48 | 6/6 |
| Learned reward, replace fixed history with learned memory, early returns | +0.297 | +0.530 | 38/48 | 6/6 |
| Predict four steps, delayed rover, whole visit | −0.057 | +0.245 | 40/48 | 6/6 |
| Generate outcomes of alternative actions, delayed rover, first five seconds | −0.594 | −0.586 | 27/48 | 4/6 |

The first two rows use slow updates. The known-goal controller receives
the distance objective. The other learns reward after acting. Compare
within rows because they use different information and training budgets.
Zero and random commands earned −0.890 and −0.865 on early returns.

With the learned reward, the advantage of learned memory over fixed
history was +0.233 on returns and −0.024 on first encounters. On returns
the learned model scored +0.624 with frozen weights. Enabling slow weight
updates cost it 0.094 on average, with a loss in all six fits. In the
known-goal model the same decision to enable updates **gained** 0.408.
The [paired rover replay](http://127.0.0.1:8770/dashboard.html#model?memory=rover&visit=2)
illustrates one life. The [full table](comparisons.md#which-gains-transferred-to-a-two-wheel-rover)
shows both update rules across lives.

## How much change should pretraining include?

The [first comparison](results.md#ordinary-arm-delayed-arm-and-drone)
kept the same actions, observed changes, 3,750 parameters and optimizer.
Training the recurrent network with a possible switch inside each
sequence gained 0.237 in early return reward on the original route and
0.208 on the [tether route](results.md#tethered-body-arm-and-drone).
It still trailed its paused copy by 0.090 and 0.240 respectively.

Five follow-ups tested ways to improve that trade-off.

| Intervention | Result and decision |
|---|---|
| [More switches](memory-probe.md) | One possible switch again beat intact training by 0.215 in 20/24 lives. Three fixed switches lost 0.150 against one variably timed switch. The comparison also changed the timing. |
| [Vary the timing](cadence.md) | With slow updates, three switches versus one cost 0.087 at fixed intervals. With varied timing the gain was 0.019 and only 3/6 fits improved. Keep the simpler single change. |
| [Carry state between batches](stream.md) | Keeping memory between unrelated shuffled sequences while retaining the switch reduced early returns by 0.292 in the mean, with losses in all six fits. The experiment leaves open what would happen with genuinely continuous experience. |
| [Train for rapid adaptation](meta-fit.md) | For the fixed-history model, one temporary update at 0.01 reduced prediction loss by 0.00098 versus 0.00085 for ordinary training. It started further behind and finished worse, at 0.07711 versus 0.07539. Judge the final error as well as the size of the improvement. |
| [Replay previous experiences](episode-replay.md) | Storing 16 blocks of 16 transitions and replaying uniformly cost 0.027 in early returns versus recent experience alone. Choosing blocks with diverse gradients cost 0.072. Neither improved average performance relative to a fresh copy on new arms. |

The [first new-arm screen](results.md#new-arrivals) found no positive
mean advantage for a continuing learner among eleven conditions. Some
later variants were closer to a tie. The evidence still supports
training for *returning* to a body more strongly than learning ever
faster on *new* ones.

## How did the model find useful readings?

The [first signal test](wire-probe.md) tried using past rewards to
choose a weight for each sensor. It lost 0.363 on the tracker against
using motion and won none of 24 trials. Reversing past rewards in the
weighting calculation preserved all 336 saved visit summaries. A
[detailed check](balanced.md#why-did-reversing-the-rewards-change-nothing)
of one training seed showed why. Every signal weight was close to its
upper limit of two. Reversing the rewards changed none of 9,318 winning
commands.

We [subtracted the mean score](balanced.md) across the available
readings before turning each score into a weight. Every sensor still
uses the same learned operation. An experimental control using only
motion to compute these relative scores proved especially useful.
The model still uses the last eight real rewards to correct its reward
estimate. We selected this version after seeing the development results,
then specified [five new comparisons](center-check.md) before training
six fresh pairs of the 4,058-weight network.

| Test | Original | Centered | Wins | Fits improved |
|---|---:|---:|---:|---:|
| Extra readings at quarter size | −0.038 | +0.101 | 43/48 | 6/6 |
| Original units | +0.011 | +0.214 | 46/48 | 6/6 |
| Random units | −0.174 | −0.063 | 40/48 | 6/6 |
| Robot arm | −0.255 | −0.095 | 42/48 | 6/6 |
| Tracker | −0.205 | +0.146 | 48/48 | 6/6 |

The first three rows average four simulated families within each seed
over the ten seconds after a hidden goal reversal. The others cover
whole visits. In a separate check, randomly choosing which pair of
readings determined reward still gave a gain of 0.090 in 35/48 pairs.
Some assigned goals may be unreachable. On the [three remaining public
bodies](comparisons.md#do-relative-sensor-weights-help-again) centered
motion trailed zero input by 0.042 on the planar drone, 0.341 on the
cart and 0.294 on the quadcopter.

In the [assignment test](assignment.md) the two target offsets both
outranked every other signal on 97.4% of tracker plans and just 3.9%
of arm plans. Rotating the learned weights by one wire hurt all 48
tracker visits and 44 of 48 arm visits. Giving each wire the mean weight
hurt all 48 visits on each body. Keeping the tracker's first set of
weights throughout a visit cost only 0.007 on average. The association
between a reading and its weight mattered. We have yet to test whether
the model recovers if a sensor silently changes meaning during a visit.

## Can feedback teach a different goal?

In the [ring study](ring.md) paired copies of a controller received
different scores on the same simulated bodies. One was rewarded for
reaching the center. The other was rewarded for staying at a radius
of 0.6, an objective absent from pretraining. The learner saw neither
the radius nor the formula. We scored both paths using the ring rule
over the last ten seconds and averaged four families per trial.

| Model | Center feedback | Ring feedback | Wins | Fits improved |
|---|---:|---:|---:|---:|
| Centered motion, temporary reward fit | −0.102 | +0.306 | 22/24 | 6/6 |
| Original motion, temporary reward fit | +0.071 | +0.170 | 15/24 | 3/6 |
| Learned wire memory, mixed forecasts, slow updates | +0.056 | +0.091 | 15/24 | 5/6 |
| Learned wire memory, one-step training, slow updates | +0.084 | +0.114 | 15/24 | 4/6 |

Centered motion also beat zero and random commands in all 24 pairs.
The [raw trials](./data/ring.json) include the reverse comparison.
Its center score increased by 0.680 when given center feedback. Both
frozen recurrent controls made identical choices for either reward on
every visit. Their memory tracks actions and motion. They have no
temporary reward fit and need weight updates to use new reward labels.
One can score well by staying still near the ring. This test establishes
an effect of feedback on behavior, without identifying what the
network understood about the goal.

In a [second study](reward-space.md) we replaced half the pretraining
reward functions with random smooth functions, using identical motion.
On the same exploratory readings with eight real outcomes, the new
model reduced ring reward prediction error from 0.1459 to 0.1369 in
21/24 trials and all six fits. Its ring control improved by only 0.011
in the mean, winning 13/24 trials and 3/6 fits. Center control lost
0.056. The original recipe again responded to ring feedback, gaining
0.422 in 22/24 trials. [Predicting a score](comparisons.md#can-varied-rewards-teach-a-new-objective)
on a supplied reading and picking commands to reach that reading are
different problems.

## What did a learned simulator contribute?

A [second neural predictor](branches.md) learned from 32,768 simulated
transitions. From a measured history it generated outcomes for
alternative commands. We compared training on those examples with
replaying data, doubling replay updates, using real simulator branches
and starting new simulated bodies.

One-step generated examples raised early reward by 0.033 on the
delayed arm and 0.006 on the ordinary arm against replay. With twice
the replay updates to match the total teacher and student optimizer
steps, only 3/6 fits favored the generator on the delayed arm. Its
cumulative motion error rose from 0.031 after one step to 0.402 after
eight. By then simply predicting no movement had error 0.470.

On the [new rover](fresh.md), the small early gain in the delayed
variant became a loss of 0.100 over the whole visit. A learned model
can generate additional training examples here. The cost and the
control results still favor keeping the procedural simulator as the
reference source of action outcomes.

## When did longer forecasts help?

We kept the two-step planner. The changes below affected training.

1. [Predicting four successive positions](multistep.md) improved mean
   reward by 0.135 on the delayed arm in 21/24 visits. It cost 0.102
   on the ordinary arm despite lower motion error at 800 ms. The same
   trade-off appeared on the rover, +0.303 with delay and −0.071
   without. The delayed and ordinary rover instances shared a seed.
2. [Giving extra weight to the effect of opposite commands](action-effect.md)
   gained 0.011 in early reward on the ordinary arm and cost 0.041 on
   the delayed arm. That arm executes the previous command, so the
   immediate effect of a new command is zero.
3. [Splitting updates equally](mixed-horizon.md) between one-step
   prediction and four-step forecasts raised average whole-visit reward
   across the two arms to 0.072, versus 0.023 and 0.024 with the pure
   schedules. The ordinary arm still lost 0.094 in the first five
   seconds against one-step training. On the two rover variants the
   mix beat one-step training by 0.068 and trailed four-step training
   by 0.048 on average.

**Does the network know which arm is delayed?** With the arms at
[matching poses](delay-check.md), giving the delayed arm the ordinary
arm's history improved predictions of action effects in all 48 trials.
After [four-step training](delay-path.md), its own history worked
better in all 48, but now giving the ordinary arm the wrong history
helped in all 48. A preference for one timing can help one body at the
other's expense. The tests do not establish reliable delay inference.

### Did the combined model benefit?

The [4,002-weight network](wire-path.md) trained on a 50/50 mixture of
one-step and four-step forecasts gained 0.096 in early return reward on
the lab route and 0.163 on the generated route with slow updates. The
development rule required improvement in at least five of six fits on
each route and no rise in mean drone crashes. The development result
passed. The [independent repeat](wire-confirm.md) missed one condition.

| Early returns, 48 new lives per route | One step | Mixed | Wins | Fits improved |
|---|---:|---:|---:|---:|
| Arm, planar drone, tracker | −0.646 | −0.596 | 24/48 | 4/6 |
| Sliding body, colliding discs, rotors | +0.252 | +0.431 | 40/48 | 6/6 |

Full return visits improved on both routes in all six fits. The mean
drone crash count per two-minute life fell from 23.79 to 23.42, still
well above 17.00 with zero commands. Each life includes 40 seconds on
the drone. Keep the two [training recipes](comparisons.md#did-longer-forecasts-help-a-second-time)
available. A better average across long visits cannot settle how quickly
control recovers after a switch.

## What happened on real recordings?

We fed an existing 3,745-weight motion predictor planned inputs and
past readings from physical apparatus. It forecast the next reading
before learning from it. All fits shared the same recordings. The
algorithm never chose an input for either machine. Lower root mean
squared error (RMSE) is better within each row.

The [electric drive test](drives.md) used five speed records from one
apparatus. Three share the same switching pattern. We scored 76 forecast
starts per record. At the primary 100 ms interval and horizon, simulation
pretraining plus online updates scored 0.8401, learning from scratch
0.8344 and repeating the last speed 0.8340. The pretrained learner beat
scratch in one of six fits and never beat persistence. At a finer 20 ms
sampling interval, pretraining helped against scratch at the same
100 ms horizon but still lost to repeating the last speed. The finer
interval also changed the history span and number of updates.

The input scale looked suspect. The model clipped 23% to 82% of recorded
speed changes at 100 ms, compared with under 1% in the corresponding
simulation. The [signal units study](signal-scale.md) used six fresh
training seeds. We scaled changes by the size of the last eight changes
on that wire during both training and use. We tested the same motor and
one new record from a pump feeding two tanks.

| Next-sample RMSE | Original scale | Local scale | Scratch, local scale | Last value | Linear fit |
|---|---:|---:|---:|---:|---:|
| Drive speed, 100 ms | 0.8360 | 1.1735 | 0.8799 | 0.8340 | 1.1465 |
| Tank level, 4 s | 0.0623 | 0.0812 | 0.0721 | 0.0960 | 0.0686 |

The local scale lost to the original scale and to starting from scratch
on both machines in every fit. On the tank it still beat persistence.
The original motor score differs from the first study because the
training seeds changed. See the [drive errors](./data/drives.json) and
[scale comparison](./data/signal-scale.json) for each recording and
horizon. Six repetitions on the same apparatus measure sensitivity to
training. Further evidence would require other machines, and testing
physical control would require actual interaction.

## What changed when the motors reversed without warning?

We trained two copies of the same network on identical movement data.
One saw reversed motor labels partway through half of its training
episodes. When we reversed real simulator commands ten seconds into
an arm, tracker or rover trial, the [switch-trained model](motor-switch.md)
gained 0.051 mean reward over the next two seconds. Four of six fits
improved. The decision rule required five. Over the remaining eight
seconds the gain became a loss of 0.037.

Both methods came within the chosen tolerance of their unchanged copies
in 71 of 72 visits. A weak score can be easy to match. We have no clear
evidence of reliable recovery. The [first paired run](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1)
shows a failure on the moving target. Training on switches led to
lower reward over the first two seconds after the change.

## Did the model overlook a better command?

At 12 planned decisions per visit we ran all 25 proposals on independent
copies of the simulator. The [36,000 alternatives](candidates.md) never
entered the model. Each copy held its command for 200 ms. We compared
the chosen reward with the mean across the 24 nonzero proposals.

| Body | Change in mean reward | Fits improved |
|---|---:|---:|
| Arm | +0.03114 | 6/6 |
| Moving target | +0.06766 | 6/6 |
| Cart with pole | −0.02426 | 0/6 |
| Planar drone | −0.00169 | 3/6 |
| Quadcopter | +0.00044 | 4/6 |

For an active cart the average chosen reward was +0.285. With the
true future sensor readings and the same reward estimate it rose to
+0.375. The best available command in hindsight averaged +0.516.
Both imperfect forecasts and the way the model values outcomes deserve
attention. Across all quadcopter starts even the best proposal gained
only about 0.003 over zero in this short window. A locally good decision
may still lead to a crash later. Use **Check other commands** in the
[live cart run](http://127.0.0.1:8770/live.html?body=cartpole&model=ranking&seed=41000&stop=1)
to inspect the choices from the first training run.

## Did a change to the shared model transfer to a new body?

The [telescoping arm](polar.md) has a sliding mass on a rotating boom.
It stayed out of training and model selection. We tested the existing
4,058-weight network with [two-step training](center-path.md). During
the second forecast it had to use its own prediction of the first
movement. Both conditions saw the same transitions and had the same
training budget and final planner.

Mean reward rose from −0.317 to −0.225. All six fits improved and the
two-step model won 16 of 24 visits. The
[first trial](http://127.0.0.1:8770/live.html?body=polar&model=path&reference=teacher&seed=42000&stop=1)
shows an unusually large gain. On the six familiar bodies we found
no consistent reward change. The two-step model crashed four more times
on the quadcopter across 24 visits, missing the planned criterion for
adoption. Keep the current centered model as the reference.

## What to build next

- **Test how far ahead the model needs to predict.** On frozen
  trajectories, check whether a better two-command outcome also predicts
  a better outcome one or two seconds later. Pair the continuation
  policy, exploration draws and starting states. Include resets and
  report results by body.
- **Train the same network to predict those consequences.** Compare
  two prediction windows on the same recorded transitions and optimizer
  budget. Preserve the same observations and candidate commands.
  Evaluate reward and crashes separately. Flight and balance are the
  clearest failures, so an added stabilizer would hide the question.
- **Reserve a new test.** The tether, rover and telescoping arm have
  now informed decisions. Choose another unfamiliar mechanism and a
  new goal before fitting, with a fixed rule for useful transfer.
  Continue checking for forgetting and compare ongoing weight updates
  with a frozen copy.

The [dashboard](http://127.0.0.1:8770/dashboard.html) keeps the
individual examples alongside the complete comparisons. The
[original benchmark](http://127.0.0.1:8770/results.html) retains its own
controller. All control in this study was simulated.
