# Round 5 · Learning through change

Can a single network learn how a body works, switch to another one and
still control the first body when it returns? **Training through unexpected
changes helped on three simulated routes, including a new two-wheel
rover.** A separate change to how the model weights its sensor readings
improved arm and tracker control. Neither result establishes that the
network keeps getting better at learning new bodies.

Open [Live 3D](http://127.0.0.1:8770/live.html) to watch real decisions
in a fresh simulation. Start a local server with
`uv run --locked -m lab.watch --live-3d`. The [viewer guide](live.md)
covers paired runs, motor reversal, controls and alternative commands.

Open the research dashboard with `uv run --locked -m lab.watch --dashboard`
or visit [Living Lab](http://127.0.0.1:8770/dashboard.html) on a running
lab server. Start with the [25 follow-up findings](findings.md) for what
replicated and what failed. The [initial tables](results.md) and
[paired comparisons](comparisons.md) cover 45 simulation studies and
two prediction studies on recorded physical systems. All control was
simulated. The models never sent commands to real equipment.

The [initial design](protocol.md) from 20 December 2026 covered simulated
bodies. The [confirmation plan](confirmation.md), [additional controls](integration.md)
and [reproduction guide](reproduce.md) trace the later comparisons, including
the separate tests on recordings. The previous
[controller benchmark](../TREE.md) and [pretraining pilot](../round-4/README.md)
remain separate.

### Which model am I looking at?

| Network | What it learns | What the test supplies |
|---|---|---|
| [Centered motion, 4,058 weights](center-check.md) | How much each reading matters relative to the others. A temporary reward estimate uses the last eight observed outcomes. | Anonymous sensor and motor wires, then a scalar reward. The pretrained weights stay fixed. |
| [Fixed history, 4,010 weights](ports.md) | Motion and reward from eight recent transitions and current readings | Anonymous wires and reward after each action |
| [Learned wire memory, 4,002 weights](ports.md#replacing-the-eight-samples-with-learned-memory) | Motion and reward with one learned rule that updates eight memory values per wire | The same signals as fixed history |
| [Known goal, 3,750 weights](switch-training.md) | How to update 32 memory values and predict the motion following a command | Two goal offsets, two motors and an explicit distance objective |

The overview starts with **centered motion** on the arm. It compares
48 matched trials against zero commands. In
[How it works](http://127.0.0.1:8770/dashboard.html#model?memory=fixed) inspect the
fixed and learned histories on one arm decision, the centered weights
on the tracker, a complete lifetime and a pair of rover paths. These
are saved measurements. The original viewer at `/` runs its own
benchmark session.

### Which saved weights produced the examples?

Each checkpoint holds a pretrained model from the first training seed of
its experiment. None contains a live body or memory from a saved life.
Numbers in the filenames identify training seeds. The example seeds
below control the simulation and exploration.

| Example | Checkpoint | Command from the repository root or link to a running lab |
|---|---|---|
| Tracker, seed 27100 | [centered-motion-200](centered-motion-200.npz) | `uv run --locked -m lab.continual.demo --centered` |
| Arm, seed 6000 | [motion-0](motion-0.npz) | `uv run --locked -m lab.continual.demo` |
| Same arm, learned memory | [wire-gru-70](wire-gru-70.npz) | `uv run --locked -m lab.continual.demo --joint --body arm` |
| Arm, drone and tracker, seed 14000 | [wire-gru-70](wire-gru-70.npz) | `uv run --locked -m lab.continual.demo --joint --timeline` |
| Same route, mixed forecast lengths, seed 30000 | [wire-mixed-230](wire-mixed-230.npz) | `uv run --locked -m lab.continual.demo --joint --weights research/round-5/wire-mixed-230.npz --seed 30000` |
| Three rovers, seed 24000 | [fixed-switch-170](fixed-switch-170.npz) and [wire-switch-170](wire-switch-170.npz) | `uv run --locked -m lab.continual.rover_replay --output lab/.cache/rover-life.json` |
| Known goal, seed 3000 | [switch-gru-0](switch-gru-0.npz) | `uv run --locked -m lab.continual.demo --recurrent` |
| Motor reversal, seed 40000 | [centered-motion-300](centered-motion-300.npz) and [motor-switch-300](motor-switch-300.npz) | [Watch the switch at 10 s](http://127.0.0.1:8770/live.html?body=tracker&model=switched&reference=steady&seed=40000&reverseAt=101&stop=1) |
| Cart and pole, seed 41000 | [centered-motion-310](centered-motion-310.npz) | [Inspect the ranked commands](http://127.0.0.1:8770/live.html?body=cartpole&model=ranking&seed=41000&stop=1) |
| Telescoping arm, seed 42000 | [center-teacher-320](center-teacher-320.npz) and [center-path-320](center-path-320.npz) | [Compare one-step and two-step training](http://127.0.0.1:8770/live.html?body=polar&model=path&reference=teacher&seed=42000&stop=1) |

See the [checkpoint hashes and retraining checks](reproduce.md#saved-models)
and [raw trials](./data). One example illustrates what the network did.
Use the paired studies below to judge how consistently it works.

## A · What made the biggest difference?

Two identical recurrent networks learned from the same 131,072 simulated
transitions. One saw each 32-step episode uninterrupted. The other
sometimes reached the middle of an episode and found that commands now
caused different movements. We switched complete sequences of actions
and measured responses. An artificial jump in position never became a
training target. We kept the optimizer, number of passes, parameters and
online learning rule the same.

At test time the network did not get a body name or a change notification.
Each life ran for two minutes, visiting A → B → A → C → B → A. Each paused
body kept its pose, target, time and wiring. We compared average reward
over the first five seconds of the three returns. Higher is better.

| Six new training seeds | Ordinary training | Training with switches | Paired wins with switches |
|---|---:|---:|---:|
| Arm, delayed arm, raw drone | −0.272 | −0.035 | 35 / 48 |
| Tethered body, arm, raw drone | +0.255 | +0.463 | 37 / 48 |

Each training seed favored experiencing switches on both routes. The
[matched recurrent comparison](switch-training.md) isolates the change
in experience. On the tether route it also beat a frozen eight-step model
in 35 of 48 lives. The advantage over frozen weights on the arm route
was smaller and varied across training seeds. The new family uses a
cable that pulls only when taut, a mechanism left out of pretraining.

**Remembering is still incomplete.** At each return we ran a private
copy of the learner from its last encounter, with exactly the same paused
body and exploration draws. That copy skipped the intervening experiences.
The recurrent learner trained on switches trailed its copy by 0.090 on
the arm route and 0.240 on the tether route. This comparison includes
both changes in short-term memory and changes to weights. The drone
still crashed about 14 times in 20 seconds.

**Learning to learn is unproven.** We also tried six freshly wired arms
in sequence, alternating ordinary and delayed ones. Another copy started
from birth on each new arm. Both saw the same eight opening actions.
Keeping experience did not produce a positive average advantage for any
of the eleven conditions in this [initial screen](results.md#new-arrivals).
For plain slow updates it cost 0.271 in early reward. Letting recent
weight changes decay reduced that cost to 0.074. Frozen eight-step
weights tied exactly. The strongest recurrent controller on returning
bodies still lost 0.137 on new arrivals. Returning to a familiar body
and becoming a better learner on new bodies are separate abilities.

### The learning experiments

We compared 30 configurations on the same initial twelve development
lives. The original 24 were followed by four rate and persistence choices
and two recurrent controls with switches during pretraining. GPT-6 Luna
assisted with implementation for A. The experiments train local neural
networks in NumPy. No language model chooses actions or judges their
quality.

| Idea | How we tested it and what we learned |
|---|---|
| [Short and long histories](plasticity.md) | Eight versus sixteen transitions, including a parameter-matched control. More history alone did not resolve interference. |
| [Recurrent memory](recurrent.md) and [gates](gated.md) | Plain recurrence struggled. The gated model learned when to replace its internal state. Training across changes made the largest difference in the matched test. |
| [Online rate learning](meta.md) and [offline calibration](calibration.md) | Gradient agreement and fitting rates on future predictions failed to protect control through a long life. One-step loss is an imperfect objective for learning speed. |
| [Retention](retention.md) | Replaying examples reduced prediction loss compared with the original updates. Slow updates alone did a little better on prediction retention and substantially better on return control. |
| [Fast and slow weights](timescales.md) | Letting displacement fade largely protected source accuracy. Preserving some displacement according to gradient agreement did not establish a general solution. |
| [Fresh arrivals](progression.md) | The continuing learner was compared with its original self on every new body. We kept this separate from tests of returning to paused bodies. |

The temporal and gated networks both have 3,750 parameters. One uses
eight recent transitions and a 96-unit hidden layer. The other carries
a 32-value recurrent state with learned reset and update gates. Both
receive two goal offsets and send two motor commands. They receive the
objective of minimizing those offsets. They cannot accept more wires.
Their example budgets match, but training minibatches and optimizer
counts differ. A comparison of the two recurrent training schedules
avoids that confound.

The slow fixed rate of 0.0001 gave −0.149 return reward in development.
Estimating one rate from later predictions gave −0.444. Estimating
four separate rates gave −0.525. Decaying recent changes toward the
pretrained weights gave −0.132. This last method also limited the rise
in source prediction error to 0.0011, compared with 0.0080 for slow
updates. We kept it as a control in confirmation. Optimizing prediction
on the next batch alone did not protect control through a lifetime.

## B · What does the more general network do?

The [shared interface](ports.md) uses the same learned operations on every
sensor and on every motor. It can reuse its parameters after the number
of wires changes. A full history has eight transitions. The network predicts
how a proposed command would change each reading. In the 4,010-parameter
version a learned function predicts reward from the resulting absolute
readings and recent motion. Reward errors train the dynamics too.

Every 100 ms the controller compares 25 continuous candidate commands,
including zero, predicts two steps ahead and chooses the highest total
predicted reward except during exploration. Only actual outcomes train it.
It receives a scalar reward without target-channel indices. It keeps
weights, update statistics and recent examples through a change in port
count and clears the incompatible eight-step signal history. Equal-size
changes are invisible. Sensor names, order and physical constants are
unavailable. The model still relies on each wire keeping the same meaning
within a history.

This is a different experimental model from the recurrent comparator in
A. A [matched follow-up](integration.md) changed the history used in
pretraining without changing the present readings or prediction targets.
The slow learner gained 0.007 on returns to public bodies, winning 12
of 24 paired lives, and 0.052 on generated bodies, winning 14 of 24.
Five of six average differences were positive across both routes and
three update rules. None favored changes for all six training seeds.
We cannot assume the result in A transfers to this architecture.
The [saved arm choice](./data/decision.json) shows every proposed command,
both predicted rewards and the single observed outcome.

### What transferred?

The initial model treated reward changes as another signal to predict.
It predicted sensor changes better than a no-change prediction on seven
of nine layouts. Its actions were often poor. Supplying the two goal
channels on the sliding body raised reward from −0.454 to +0.636. That
diagnostic motivated learning reward from the predicted absolute readings.
On that same development task the new readout achieved +0.561 with no
goal indices. Adding recent motion helped the full arm and tracker.
Across the five original lab bodies, that version beat neutral commands
on those two. The drone, cart and pole, and quadcopter still did worse.

For confirmation, one network moved between the new tethered body
with five readings and three motors, an arm with eight readings and two
motors, and a cart with five readings and one motor. All training data
came from other layouts and mechanisms. Each model saw 48 matched lives.

| Whole-visit reward | Tether | Arm | Cart and pole |
|---|---:|---:|---:|
| No motor input | −0.752 | −0.786 | −0.093 |
| Learn from scratch | −0.673 | −0.855 | −0.331 |
| Pretrained, frozen | +0.183 | −0.456 | −0.216 |
| Pretrained, slow updates | +0.139 | −0.517 | −0.217 |

Slow updates beat neutral commands on the tether in every life. They
beat the frozen model in 21 of 48. A neutral motor command can be a
weak control because the body drifts. Compare with random commands
(−0.632 on the tether), frozen weights and learning from scratch as well.
Mean rewards on different bodies have different interpretations.

### Can it infer a changed goal?

We tested a [temporary adjustment](goals.md) of the shared readout using
the last eight real rewards. The input did not reveal the new goal. The
best location changed at ten seconds. On the tether with two readings
and two motors, reward in the remaining ten seconds improved from −0.091
to +0.486 in the mean, winning 47 of 48 paired trials. With five readings
and three motors it changed from −0.193 to −0.199 and won 24 of 48.
That difference alone cannot isolate sensors from motors. The [separate
channel experiment](integration.md) holds the physical body fixed.

### Can the learner pick out useful readings?

On sliding bodies and colliding discs, we hid either three readings,
one motor, both or neither. At two readings, remembering recent scores
improved mean reward by 0.422 to 0.499 on the four comparisons. At
five readings the change ranged from −0.118 to −0.032. Extra readings
were sufficient to remove the advantage at either motor count.

We gave every wire the same learned function of its eight recent changes.
It scales the contribution of that channel to the existing reward features.
Every gain starts at one. No sensor is identified as useful. This adds
240 trainable weights to the 3,818-parameter temporary readout model.
With five signals the average after reversal rose by 0.170 across
four generated families and two motor counts, improving in all six
training runs. The two-reading mean changed by just +0.004 with gains
and losses on individual bodies. These are development results.

Two later experiments exposed a limitation.

1. **The weight needs to follow the right wire.** With the same frozen
   network, five shuffled readings and three motors, mean reward was
   +0.054 using its learned weights, −0.157 using their mean and −0.161
   after moving each weight to a different wire. All six training runs
   favored the original match. Reducing the three extra readings to one
   quarter of their size removed the consistent advantage. The network
   can use motion scale as a clue. This test cannot establish that it
   discovered which signals cause reward.
2. **Varying units in training had a cost.** With six fresh pairs of
   models, training with different units improved the mean by 0.052
   when every test wire had random units. It lost 0.024 at original
   units and 0.031 on the quarter-size test. Tracker reward fell by
   0.109 across all six training runs. On the arm the mean rose by
   0.021. Keep the original training recipe as the reference.

The [implementation notes](goals.md) cover the temporary fit, gradients
and units. The [tables](results.md) include all cells and paired results.
The tether stayed closed after confirmation.

### Which sensor rule do we keep?

When all scores were large, every wire could receive nearly the same
weight. Subtracting the mean score across wires before applying the
bounded weighting function lets the model compare readings using the
same 4,058 parameters. The useful version computes scores from motion,
then estimates reward using its last eight outcomes.

The [independent repeat](center-check.md) passed all five planned
comparisons against the original weighting rule. On the tracker it
gained 0.351 reward and won 48 of 48 visits. On the arm it gained
0.160 and won 42 of 48. Against zero commands, the gains were 0.520
and 0.688, respectively. All three flight and balance tasks still
favored zero commands. Those failures stay in the dashboard alongside
the two successes.

The [assignment test](assignment.md) moved each weight to a different
wire while preserving the set of weights. The tracker lost 0.917 reward
on average. Yet keeping each wire's first learned weight throughout a
visit cost only 0.007 on average. This supports matching weights to
signals on this task. It leaves continuous reassignment and adaptation
to silent rewiring open.

## C · Is more pretraining worth it?

The [generator](worlds.md) produces free sliding masses, elastic joints,
coupled rotors and colliding objects. It varies inertia, gravity, drag,
bounciness, motor strength and delay, sensor counts, directions and
wiring. These mechanisms come from a procedural simulator. We also
trained a [second predictor](branches.md) to generate the consequences
of alternative actions from simulated histories. It saw no real
measurements, and its own errors grew as it predicted further ahead.

We ran twelve controlled conditions on a fixed two-input, two-motor
task. Increasing the network from 737 to 20,225 weights lowered the
average source prediction error from 0.03248 to 0.03044. Better
prediction did not consistently improve the control rewards.

The confirmation matched 8,192 updates per condition. The 3,745-weight
anchor earned +0.613 early reward on the new tether. A wider network
earned +0.611. Four times the unique data earned +0.611. Training on
randomized sliding bodies alone earned +0.619. Differences varied across
initializations. There is no reliable control scaling law in these trials.

An independent [rover test](fresh.md) gave the learned generator a small
early advantage over replay on the delayed rover, +0.008 in 27 of 48
visits. Over a full visit it lost 0.100. Meanwhile training the existing
network to forecast four steps helped on the delayed rover and hurt on
the ordinary one. Keep the simulator as a source of verifiable action
consequences while testing what the learner does with them.

### What happened outside simulation?

We gave a motion predictor the planned inputs and previous measurements
of real machines. After each forecast it could learn from the next
recorded measurement. The [motor test](drives.md) missed its primary
target. At 100 ms the pretrained model had slightly higher error than
learning from scratch or repeating the last speed. A
[change of signal units](signal-scale.md) then raised next-sample
error on both that drive and a previously unused pump and tank system
in all six fits. These are offline forecasts. See the
[recording results](findings.md#what-happened-on-real-recordings)
for the controls and sample intervals.

## What happened when we put all three ideas together?

We trained [one 4,002-weight network](ports.md#replacing-the-eight-samples-with-learned-memory)
on four types of physics and four wiring layouts. Each wire carries eight
learned numbers instead of the last eight samples. The same gated update
applies to all wires. We trained every layer together using errors in both
motion and reward. At a change of wire count the network keeps its weights
and optimizer and begins a new compatible memory. When only the body
changes, memory continues without a reset.

The [design](integration.md#can-one-learner-combine-recurrence-and-flexible-wiring)
crossed memory type with training order, then tested frozen weights and
slow updates. Each cell below averages the early reward on three return
visits, with 24 matched lives from six new training runs. “Switches” means
that partway through a training sequence the body changed. Read across a
row to compare like with like. These are development results. No tethered
body was reused.

| Route and online updates | Fixed history | Fixed + switches | Learned memory | Learned + switches | Zero commands |
|---|---:|---:|---:|---:|---:|
| Arm, drone, tracker · slow | −0.617 | −0.587 | −0.629 | −0.582 | −0.761 |
| Arm, drone, tracker · frozen | −0.572 | −0.568 | −0.546 | −0.590 | −0.761 |
| Slide, discs, rotors · slow | +0.179 | +0.200 | +0.281 | +0.303 | −0.805 |
| Slide, discs, rotors · frozen | +0.342 | +0.375 | +0.414 | +0.325 | −0.805 |

With slow updates and switches, replacing fixed history with learned
memory gained **0.005** on lab bodies and **0.103** on generated bodies.
It won 14 of 24 lives on each route, with gains in three and four of six
training runs respectively. The raw drone crashed **24.29 times per
two-minute life**, up from 22.75 with fixed history and 17.00 with zero
commands. Both drone visits together last 40 seconds. Generated bodies
have no crash counter. Their zeros cannot establish safe control.

Within the learned model, switching the pretraining sequence improved
mean reward with slow updates by 0.047 on lab bodies and 0.022 on
generated bodies. With frozen weights those differences were −0.044 and
−0.089. The latter was negative in all six training runs. A frozen network
still updates its recurrent state on every action. **A useful short-term
memory does not by itself establish a benefit from online weight changes.**

Keep the fixed-history comparison and the original recurrent experiment.
The [combined study](http://127.0.0.1:8770/dashboard.html#memory?view=joint)
shows that one learned rule can run across different interfaces. The
evidence for a general control improvement is mixed. The archived joint
model uses the first training seed specified in advance, irrespective of
its score. The [measured tables](results.md#learned-memory-for-every-wire)
include each visit and the paired differences for every training seed.

On the [previously unseen rover](fresh.md), learned memory beat fixed
history by **0.233** on early returns in 38 of 48 lives with slow updates.
The same comparison favored learned memory with frozen weights, by
0.209 in 41 of 48. Slow updates themselves cost the learned model 0.094
against its own frozen copy. The rover always has two sensors and two
motors. It tests a new kind of motion without a change in wire count.

[Training on longer forecasts](wire-path.md) also helped the combined
model in development. The [repeat](wire-confirm.md) missed its joint
criterion on early returns. Six of six training runs favored the change
on the generated route and four of six on the lab route. Five were
required on each. Keep both training recipes for comparison.

## Decisions and remaining limits

1. **Keep the training-with-switches result as the lead for memory.**
   It changed no task rules or parameter counts. Keep both the frozen
   baseline and the isolated copy. The continued learner still loses
   knowledge, and training on switches was not enough for fresh arrivals.
2. **Keep the anonymous interface and centered motion as a reference.**
   Its shared computation handles different counts without a new controller
   per body. The follow-ups tested [reward reassignment](center-check.md)
   and [motion size](wire-probe.md). [Training on motor reversals](motor-switch.md)
   helped early recovery in four of six runs, below the required five.
   Both methods sometimes stayed close to a weak unchanged score.
3. **Test control before scaling up.** A wider predictor, more episodes,
   [synthetic experience](branches.md) and [more varied rewards](reward-space.md)
   each left important gaps. [Branching from identical states](candidates.md)
   showed worse choices than random on the cart in all six fits.
   [Two-step training](center-path.md) helped the unfamiliar telescoping
   arm in all six fits but increased quadcopter crashes. Keep both
   checkpoints available. Test a shared prediction of longer-term
   consequences next, with another previously unused mechanism.
4. **Preserve the older work.** The original benchmark, private exam,
   specialist controllers, saved lives and recordings were not used for
   training. The dashboard reads saved summaries and notes. The original
   live session retains its own controller. The
   [prior tag](https://github.com/Samuelk0nrad/living-neural-network/tree/pre-general-pretraining)
   preserves the state before general pretraining.

These are deliberately small models with dense learned weights, fixed
connectivity and engineered training procedures. The simulator still
defines sensory values, physical laws and rewards. We still choose memory
bounds, update rules, exploration schedules and action proposals. The
models have no video input. Physical control, human-like intelligence,
self-directed reward design and permanent improvement as a learner
remain unproven.
