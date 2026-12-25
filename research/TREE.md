# The tree

The memory of this project: every branch, where it stands, what it scored and what it
taught, and every idea that was proposed, including the ones that were not chosen.
What is not written here is forgotten.

The project lead (the AI that runs the builds) keeps this file up to date: whenever a
branch is started, parked, measured or closed, and whenever new ideas arrive.

**Research principle · 22 December 2026**

Aim for one learned recurrent system. No programmed reflexes, behavioral
strategies, decision procedures for choosing movements or predefined reasoning
modes. Give the network experience, memory, sensory input, motor outputs and a
finite compute budget. Let it learn how to use them. When progress stalls, first
test what keeps the existing network from learning. State the biases of the
interface and the limits of the evidence. See [Round 12](round-12/protocol.md).

**22–25 December 2026 · [Round 12](round-12/README.md) · one continuous controller**

We combined steering, prediction, short-term adaptation and resource requests
in [one recurrent cell](round-12/architecture.md). A training copy can see
alternative outcomes. A controller receives only its own stream of observations
and rewards. The three starting proposals and the reasons for pursuing them are
in the [protocol](round-12/protocol.md). The [development log](round-12/development.md)
records unsuccessful variants alongside the promising ones.

On the seven main bodies, [physics followed by goal and live practice](round-12/online-design.md)
earned mean reward +0.2570, compared with +0.0395 for Rank. It won
every training block and lost every block after a hidden goal reversal.
We changed what the model experiences while learning. In a fresh set of
twelve runs, training on frequent changes earned +0.5900 after reversal
against +0.4892 for Rank. Occasional changes preserved more ordinary
steering performance. Both variants lost ground to visible-goal training
in a [second simulator](round-12/external-design.md). The
[live comparison](http://127.0.0.1:8770/live.html?body=hidden-slide&model=r12-changing&reference=previous&seed=460000&stop=1)
repeats a goal reversal with truthful or stale feedback.

The [independent review](round-12/review.md) caught a restriction in how the
forecast handled simultaneous proposals. A linear average after a single
private update cannot tell when one motor changes another motor's effect.
The [two-call test](round-12/coupling-design.md) lets the same weights exchange
that information before answering. Separate [scaling](round-12/capacity-design.md)
and [goal](round-12/utility-design.md) experiments change what the network
learns and the experience it gets. No trial changes the live default.

The [first independent action comparison](round-12/consequence-design.md)
found that stronger supervision improved the ordering of action pairs in
all twelve runs. Steering did not reliably improve. We followed one choice
for up to 1.28 seconds in [generated worlds](round-12/time-credit.md) and
on [project bodies](round-12/lasting.md). Even the true best action for the
next 160 milliseconds often missed a better long-term choice.

The [private timing test](round-12/private-timing.md) charges for updating
memory between measurements. Learned requests beat always using one or two
extra calls. On four additional bodies the same weights did better with no
extra calls in all twelve runs. The [measured response](round-12/depth-return-design.md)
experiment trains from the effect of granting or denying those calls.

The [longer-trained Mixed file](round-12/duration-fixed.md) improved steering
but failed the goal reversal check. We tested the same starting weights with
more frequent goal changes. [Long Changing](round-12/frequency-fixed.md)
passed both live comparisons on fresh starts. Across [twelve training runs](round-12/frequency.md) it
beat Rank on ordinary control and after hidden goal changes. Its advantage after changes
came at a [cost in a second simulator](round-12/frequency-transfer.md) relative to Long Mixed.
Over [eight consecutive rounds](round-12/endurance.md), Long Changing
kept its average steering score. Every one of the seven tested controllers
crashed both aircraft within the first twenty seconds on every start.
[Reducing motor strength](round-12/motor-strength.md) cost reward elsewhere.
The [warm-up](round-12/warmup-design.md)
study tests a different question. Can delaying updates to the recurrent
weights help the motor output use what physics training taught?

Four times as much experience improved the original width on all eight
paired sets of project bodies. [The larger controller](round-12/scaling.md)
predicted movement better after pretraining but struggled to steer.
Letting it [ask for readings](round-12/cadence.md) narrowed the gap.
In [the same generated worlds](round-12/practice-length-design.md)
it won all eight paired runs over the first 2.56 seconds, then lost
seven of eight runs over the last ten seconds of a 20-second visit.
[Forcing every later reading](round-12/later-readings.md) hurt it in all
eight runs. We varied the [final training settings](round-12/refit-design.md)
and extended [training visits](round-12/exposure-design.md) from 2.56 to 10.24 seconds
with equal simulated steps and a separate control for how far gradients
can travel back through the controller and the body. The next
[lifetime test](round-12/lifetime-design.md) holds bodies and events fixed
while varying how long the model lives with its own mistakes.

At [four times the original training budget](round-12/consequences.md),
practising with alternatives improved the ranking of commands. Leaving
out the ranking lessons improved steering in eleven of twelve runs and
adaptation in eleven of twelve. Giving the network a better way to
choose *when* to update its memory also left [the value of those
updates](round-12/depth-return.md) unresolved.

An independent collaborator suggested that our practice worlds lacked
the connection between orientation and acceleration. We designed
[new practice mechanics](round-12/coverage-design.md), [controls for
the amount and kind of practice](round-12/refinement-design.md)
and [two sealed tasks](round-12/blind-design.md). The tasks stay
hidden until the trained weights and evaluation rules are frozen.
The controller still uses one shared network. The simulator can
change its forces, the duration of a life and which derivatives it
passes back during training. An independent check of a [short order test](round-12/practice-order.md)
found the largest drops when the optimizer first restarted. Counting
only branches with earlier gains can exaggerate forgetting. We
separated [order and batch composition](round-12/batching-design.md)
from the size of the first updates. The [impact study](round-12/recovery-design.md)
separates a numerical error in the training signal from any benefit
in actual flight.

**22 December 2026 · [Round 11](round-11/README.md) · generating motor commands**

We kept the predictor and Rank weights fixed. Adding 108 directions
improved the best measured option on two thirds of the main states.
Rank captured [9.1% of the gain](round-11/headroom.md) on average.

- [Direct](round-11/direct.md) and [Hybrid](round-11/hybrid.md)
  improved the best available return on [the same decisions](round-11/decisions.md)
  but reduced the selected return. Both lost to Rank in all twelve
  [autonomous driving](round-11/driving.md) blocks. Optimizer steps
  helped [Direct](round-11/direct-scale.md) in development. More unique
  examples helped [Hybrid](round-11/hybrid-scale.md).
- [Numerical refinement](round-11/refine.md) gained 0.00026 over Rank,
  won six of twelve blocks and increased ordinary failures on all
  three counted bodies. It helped most with [only eleven forecasts](round-11/budgets.md).
  Two prediction passes have a [measurable cost](round-11/timing.md).
- A perfect blend of the two supplied forecasts still left
  [51.1% of the reward gap](round-11/selection.md) to the best option.
  A more flexible scorer failed to improve autonomous driving reliably.
  Learning from [480 ms of coasting after a command](round-11/horizon.md)
  improved Hybrid in all twelve blocks and Direct in eleven over their
  short targets. Both still trailed Rank on average.
  The [cable](round-11/cable.md) and [slider](round-11/axes.md) experiments
  separate additional motor wires from additional mechanical dimensions.

**Decision.** Keep Fit 460 as the default. Keep Rank as a research comparison.
The next open question is how to teach the shared model to anticipate
later corrections when judging a first command.

[Reproduce Round 11](round-11/reproduce.md) · [Watch the saved models](round-11/live.md) · [Audit](round-11/audit.md)

**22 December 2026 · [Round 10](round-10/README.md) · learning when to use feedback**

The [feedback review](external/when-to-trust-feedback.md) found that
the correction often reduced raw prediction error even when it led to
a worse choice. We froze the joint predictor and [trained the scoring
rule](round-10/training.md) on alternative actions. No body or hidden
change labels enter the controller.

- **Forecast switching and sequence.** The two primary rules that
  respectively chose between the two recommended actions and blended
  all commands equally did not improve the [main comparison](round-10/decisions.md).
  Replanning labels, error weighting and a separate [forecast sharing
  rule](round-10/share.md) did not establish reliable timing of updates.
- **Relative ranking.** One shared scorer combines centered predictions
  per command. It cut missed reward by 1.81% and 2.54% in separate
  groups of twelve fits. [Third actions](round-10/selectivity.md) explained
  much of that gain. Ordinary history reassignment tests were inconclusive.
  Reward after a goal reversal rose in all 24 fits. In the [repeat](round-10/replication.md),
  the extra records also beat a matched ranker trained without them on
  that reversal test in all twelve fits.
- **Experience and transfer.** The reward gained from ordinary corrections
  exceeded losses fivefold during training but fell below losses on
  both groups of evaluation bodies. [Changing the data](round-10/diversity.md),
  [pairing worlds](round-10/paired-training.md) and [balancing the
  examples](round-10/balance-pilot.md) exposed trade-offs. Use the
  [paired goal](round-10/twins.md), [report quality](round-10/reliability.md)
  and [autonomous recovery](round-10/recovery.md) tests to distinguish
  using evidence from having a stronger starting policy. With each
  model steering, the extra records helped both ordinary and noise-trained
  ranking in all twelve repeat fits. The noise-trained ranker led overall
  in this test, yet trailed the prior while reports were unreliable.

**Decision.** Keep relative ranking as the research candidate. In the
first [driving study](round-10/driving.md) it led on six paired fits
with ordinary motors and seven with delayed motors. In the repeat it
led on eight and nine. The decision requires ten at each timing, and
the first group also saw more drone crashes and pole falls. Fit 460
remains the live default. Test the next data recipe against both normal
control and recovery, including combinations of bodies and feedback
conditions absent from training.

**Follow-up.** The external sampler offers only 19 or 21 commands per
decision. [Round 11](round-11/README.md) tested whether one shared
model can generate better continuous commands for unfamiliar bodies
with different numbers of motors.

[Reproduce Round 10](round-10/reproduce.md) · [Watch the saved models](round-10/live.md) · [Compare with Fit 460](round-10/installed.md)

**22 December 2026 · [Round 9](round-9/README.md) · learning the value of sensor readings**

We isolated the two reward questions before starting the other
proposals from Round 8. Each of five studies uses its own twelve
training seeds. Within each seed, all treatments see the same
training examples and updates. Compare choices on identical
histories first. Then give each controller its own 20-second
visits, changes in goals, motor reversals and delays. The seven
main bodies and four transfer bodies remain separate throughout.

- **Training through adaptation.** The [eight combinations](round-9/decisions.md)
  of penalty, mixing history lengths and slope calibration all
  use the same live scorer. Matching every setting increased
  missed reward from 0.023783 to 0.037230. Every fully matched
  fit lost whole-visit reward at both main timings. Adding
  [sensor interactions at the same time](round-9/visits.md)
  did not fix the loss.
- **How the scorer learns.** Holding the slope and history mixing
  values fixed during differentiation, while still recalculating
  them for each decision, [recovered 88% of the loss](round-9/calibration.md).
  The remaining gap was positive. The correction [often ran at
  full strength](round-9/saturation.md). [Exchanging learned
  functions](round-9/swaps.md) attributed most of the loss to the
  starting reward prediction. Giving the model perfect future
  readings still left most of the gap.
- **Matching in reverse.** Using the training rule live on the
  [same twelve frozen models](round-9/deployment.md) also hurt.
  Ignoring feedback entirely improved short choices on both groups
  of bodies. This gives up the ability to respond to a changed
  objective when reward is the only cue. Ordinary reward fell
  by 0.04012. Delayed reward rose by 0.01726.
- **Which sensors interact.** [Conditioning only the correction](round-9/sensors.md)
  on the other sensors beat a same-size single-sensor comparison
  on every training pair. Against the smaller Original model it
  missed the ten-win requirement. An [independent repeat](round-9/replication.md)
  reduced missed reward by 6.5% with eleven wins. The reaching arm
  provided 88% of the net gain. All four transfer bodies lost on
  shared choices. On full visits the ordinary and delayed gains
  each held for nine seeds. All three ordinary failure counts rose.
  The benefit from correct ring feedback improved in all twelve
  pairs in each study. Tray and Crane consistently lost reward.
- **Which readings matter.** [Learned sensor weights](round-9/selection.md)
  reduced missed reward by 6.2% when used only in the correction.
  They beat equal weights in nine pairs. The planned comparison
  required ten. Full-visit reward improved on seven training pairs
  at ordinary timing and eight with delay, with more failures on
  all three mechanisms. [Timing measurements](round-9/selection-times.md)
  cover the same four layouts for every weighting method.

**Decision.** Keep joint training with eight rewards and penalty
0.01, and calibrated Adaptive 8/16 with penalty 0.001 at inference
for this research model. Fit 460 stays the live default. No recipe
passed both tests. Keep the two correction variants for research.
The next question is when evidence from recent outcomes justifies
changing a good starting estimate. Goal inference, self-generated
practice and transition rewards remain untested in this round.

[Reproduce the studies](round-9/reproduce.md) · [Watch the saved models](round-9/live.md)

**21 December 2026 · [Round 8](round-8/README.md) · learning from alternative actions**

[Prior work](round-8/evidence.md) led to four decision objectives,
a control trained on the same 21 commands, and a comparison with
the old allocation. The shared network still predicts two steps and
chooses one command. See the [design](round-8/protocol.md).
We measured 270 training runs across nine network configurations.
None of the 36 proposals passed all four comparisons. The closest,
All pairs on small attention, received an [exploratory test on
fresh starts](round-8/fresh.md). Against the same examples scored
relative to zero it gained 0.00044 and 0.00108. Against the old
GPU training it lost 0.00304 and 0.01232. Each pair of numbers
gives the ordinary change in mean reward followed by the change
at 40 ms. Fit 460 stays the live default.

[Motion-only pretraining](round-8/stages.md) followed by goal
training improved control at 40 ms compared with skipping the first
half in eleven of twelve fits. With equal updates, learning both
from the start did better on reward at both timings. The staged
model had fewer ordinary failures on all three mechanisms. Keep
the [reusable files and training commands](round-8/reproduce.md)
available for testing transfer to new goals. Neither the saved weights
nor the feedback used within a visit demonstrate continual learning.

On [identical decisions](round-8/fresh-decisions.md), supplying the
actual future sensor readings to the All pairs reward estimator
removed only a quarter of its cost against the best available command.
[Changing the input to reward training](round-8/scoring.md),
[giving training sets more starts](round-8/coverage.md), and
[reducing the weight of large reward differences](round-8/balance.md)
did not clearly resolve that gap. The delayed pretraining gain over
starting cold came mostly from the telescoping arm, both with the
original trajectories and [new ones](round-8/reuse.md).
The next question is how much information
the shared history provides about which outcomes are valuable. See
the [live comparisons](round-8/live.md) to inspect the full set of actions.

**21 December 2026 · [Round 7](round-7/README.md) · attention and transfer**

Of [84 control options](round-7/checkpoint-choice.md), no other file
beat Adaptive 341 on both timings. Fit 460 stays the default.
[Learned reward weighting](round-7/memory.md) underperformed the recent
feedback rule. A [joint predictor](round-7/motion.md) that allowed past
movements to cancel helped under delay, especially on the telescoping
arm, but caused more cart falls. Reading 32 movements instead of eight
improved all six paired fits on the [generated worlds](round-7/reached-states.md)
at each timing, and reduced the same models' average reward on the seven
evaluation bodies in every pair. [128 past movements](round-7/horizon-results.md)
did not close the gap. The [transfer audit](round-7/transfer-audit.md)
found that better movement forecasts did not reliably identify the
commands that earned more reward.

The [GPU study](round-7/scale.md) trained 108 networks, up to 1,079,610
weights. At [equal GPU time](round-7/compute.md), a 49,818-weight model
improved both timings over its smaller reference. The largest settings
lost ordinary reward. A separate [file test](round-7/gpu-file-results.md)
chose Large 341 on development data and measured it on 96 new starts.
Under delay it gained 0.0614 over Adaptive 341. Its ordinary lead was
uncertain, its reaction wheel lost 0.1115 and the quadcopter crashed
25 more times than 460. Large 341 is a live comparison option.

The [signed predictor](round-7/scale-confirm.md) beat Adaptive in all
12 fresh pairs with delayed motors but increased ordinary failures.
[Changing motor directions](round-7/physics-confirm.md) lost its
development advantage when compared with matching GPU training.
[More practice](round-7/volume-confirm.md) helped ordinary control
but missed the required win count. [Smaller learning steps](round-7/width-confirm.md)
helped the million-weight model less on new fits. [Extra sensor copies](round-7/density.md)
and [alternate training goals](round-7/twins.md) did not qualify.
The [feedback audit](round-7/twin-audit.md) revealed a loss on the
original goal hidden by a larger improvement on the new goal.

Round 7 closed with [16 live demos](round-7/live.md) from seed 341.
The [handoff](round-7/handoff.md) records remaining problems and the
proposal to learn from the full set of possible commands. No next round
has started.

**21 December 2026 · [Round 6](round-6/README.md) · transfer across eleven bodies**

The shared model learns from alternative commands tried on copies of
generated worlds. It predicts 80 ms and 160 ms ahead, then acts for
80 ms and checks what happened. It can control the [new tanks](round-6/tanks.md)
without training on that mechanism. We kept the same 4,058 weights
and tested different training data, reward corrections, timing and
command sizes. [Seven comparisons](round-6/reproduce.md) used 12 fresh
training runs each. See [the search](round-6/search.md) for what failed.

The [adopted controller](round-6/control.md) improved mean reward
in 11 of 12 fits and all 12 with 40 ms of additional motor delay.
The [actual live files](round-6/checkpoints.md) improved under delay
but were close ordinarily. The newer file struggled on the rover.
Zero still beats the learned controller on both drones. Extra loss on
[command effects](round-6/motion.md) helped with delay and increased
ordinary failures. Neither version [kept a pendulum balanced](round-6/wheel-balance.md).
[Two-step training](round-6/two-step.md) works better when later
errors can change the first prediction. [Real motor recordings](round-6/recordings.md)
show weak use of the upcoming commands. Keep testing longer action
consequences, transfer and retention separately.

The [next file comparison](round-6/file-results.md) found stronger
movement on the rover and higher seven-body scores with fit 341, but
weaker use of ring feedback. [Twenty-five training variants](round-6/refinements.md)
did not qualify across bodies. A longer [reward history](round-6/reward-window.md)
helped with the ring at a cost on moving goals. [Adaptive 341](round-6/adaptive-results.md)
uses recent prediction errors to choose how much of that history to
use. It gained 0.0689 ordinarily and 0.0726 with delay over 460. More
ordinary drone crashes kept 460 as the default. We [tested the same
rule on twelve new fits](round-6/history-results.md) separately. Correct
ring feedback and hidden-goal reversal improved on all twelve, but
delayed control improved on eight and ordinary quad crashes increased
by 21. The [live viewer](round-5/live.md) offers the three controllers
on two different sets of weights.

Looking ahead [one command at a time](round-6/replanning.md) and
[averaging across future choices](round-6/averaged.md) improved
first moves on the cart and quad on simulator copies. Training
worlds gave a less reliable signal. We kept both short predictions.
[Nine changes to the training examples](round-6/experience-choice.md)
all lost reward with delay. A [comparison with zero](round-6/pair-audit.md)
showed better choices using measured later outcomes. In [48 training
runs](round-6/branch-choice.md), learning that preference improved
delayed control but worsened ordinary control. No setting qualified.

**21 December 2026 · [Live 3D](round-5/live.md) and three new tests**

Start `uv run --locked -m lab.watch --live-3d` or open the running
[viewer](http://127.0.0.1:8770/live.html). Trained networks now drive
private simulations alongside a comparison. The viewer can pause,
revisit decisions and test alternative commands on copies of the body.
The [original session](http://127.0.0.1:8770/) remains separate.

[Motor reversal training](round-5/motor-switch.md) helped just after
a switch in four of six fits. The rule required five. Across 36,000
[command alternatives](round-5/candidates.md), the model beat random
choices on the arm and tracker but picked worse actions on the cart.
[Predicting two training steps](round-5/center-path.md) improved reward
on the unfamiliar telescoping arm in all six fits. Four more quadcopter
crashes in 24 visits kept it from becoming the default. We changed
how the shared model trains. Keep this arm as a development case from now on.

**20 December 2026 · [Round 5](round-5/README.md)**

Thirty learning configurations, a shared sensor and motor interface,
and twelve controlled pretraining conditions are now measured. The most
consistent result came from a change of training experience. Two identical
recurrent networks learned from the same actions and physical responses.
The one trained through changes controlled returning bodies better across
all six new training runs on both routes. It still lost ground to a copy
that skipped other bodies. No tested method gained a positive average
advantage over its fresh copy on six newly wired arms in the initial screen.

The [dashboard](http://127.0.0.1:8770/dashboard.html) opens the current
study, including the complete set of 25 actions from one saved decision.
Use `uv run --locked -m lab.watch --dashboard` if the lab is not running.
The [saved checkpoints](round-5/reproduce.md) serve different tests.
The original recurrent study uses two goal readings and two motors.
The flexible interface can handle the five public bodies, but its motion
readout beat zero commands on only the arm and tracker. A
[joint model](round-5/ports.md#replacing-the-eight-samples-with-learned-memory)
shares one recurrent update across all wires. Its advantage depends on
training order and online updates. It still struggles on the drone.

The [follow-up studies](round-5/findings.md) test which behaviors transfer.
On the new [rover](round-5/fresh.md), learned memory beat fixed history
in 38 of 48 paired lives after both models trained through changes.
A [sensor comparison](round-5/assignment.md) found that moving learned
weights to the wrong wires hurt all 48 tracker visits. Replay of lifetime
experience still failed to improve average early returns. The new
[motor probe](round-5/drives.md) checks predictions against recorded
hardware. All actions taken by the learner remain in simulation.

**Earlier pilot · [Round 4](round-4/README.md)**

Pretrain one model on experience across many simulated worlds, then let it
keep learning in a new body. The three research questions below share that
model and one transfer test. Development of specialized descendants is paused.
The [pre-general-pretraining tag](https://github.com/Samuelk0nrad/living-neural-network/tree/pre-general-pretraining)
at `4a78434` preserves the old controllers, their measurements and unfinished
experiments. The diary keeps results and plans as recorded at the time.

**[First result](round-4/results.md) · simulation only.** During the
first five seconds on the arm, the pretrained model that kept learning
earned +0.188 mean reward, ahead of frozen weights (+0.094) and learning
from scratch (−0.256). With a 100 ms motor delay, continued learning
did worse than frozen weights (−0.693 vs −0.570). On the raw drone it
fell behind neutral commands (−0.863 vs −0.819). These are native rewards
from 24 paired trials per scenario across three training seeds. The
model also lost some prediction accuracy on its original worlds. The
pilot supports transfer to the ordinary arm. It leaves broad adaptation
and transfer to real hardware unproven.

**[Timing follow-up](round-4/timing.md).** A command arriving one decision
late has no influence on the next reading. We tested a longer planning
horizon and varied training delays independently on fresh seeds. With a
two-step horizon and online updates, varying the delay improved early
control on the 100 ms delay held out of training and hurt the ordinary
arm. The frozen model still performed better on the delayed arm. Keep
both cases as controls when testing how quickly weights should change.

Where the details are:

| what | where |
|---|---|
| lab notes of each branch: what was built, the maths, results, dead ends | `branches/` |
| the raw idea lists of the four models | `round-1/ideas-*.md`, `round-2/ideas-*.md` |
| how the ideas were sorted and judged | `round-1/evaluation.md`, `round-2/evaluation.md` |
| candidates from the controller experiments, with papers, risks and controls | [round 3](round-3/evaluation.md) |
| current decisions, failures, next steps and limits | [round 5](round-5/README.md) |
| paired trials, return gaps, goal changes and scaling | [first results](round-5/results.md), [later comparisons](round-5/comparisons.md) |
| original design, reserved family and later development | [protocol](round-5/protocol.md), [confirmation](round-5/confirmation.md), [follow-ups](round-5/integration.md) |
| saved models, retraining and dashboard commands | [reproduction](round-5/reproduce.md) |
| decision to pause specialist development and test pretraining | [round 4](round-4/README.md) |
| transfer pilot with fixed and varied physics, including failed cases | [first results](round-4/results.md) |
| seed choices, independent checks and how to interpret the runs | [verification](round-3/verification.md) |
| crash locations, approaches, and the timing of warnings | [flight evidence](round-3/flight-evidence.md) |
| the test scripts behind the round-2 diagnoses | `round-2/experiments/` |
| the exact task every builder was given | `briefs/` |
| the measuring scripts of a branch | `branches/<id>-experiments/` |
| the lead's measuring scripts (official run, merge, compare, tables) | `tools/` |
| the numbers and learning curves | `results/*.json` |
| the original map in the benchmark archive | `tree.json`, shown by `uv run -m lab.watch --bench-results` |

## The goal

A neural network that

1. is **live**: always running, with loops and inner state, never reset;
2. **keeps learning** after pretraining, retaining skills as its body and world change;
3. takes **any sensors** that are plugged in (video, sound, anything), also mid-life;
4. takes **any actuators** that are plugged in and learns to drive them;
5. is **general**: not built for one task;
6. will sit in a **robot**. For now a simulation is enough, and speed does not matter.

**The robot it is for** (set by the project owner on 19 December): a small assistant
robot that **walks on six legs and can fly**, **understands speech and speaks**, and
**acts in the real world and in the digital world** (messages, calendar, smart home,
files). It should be small. The brain may run on a computer outside the robot for
now: hardware gets cheaper and smaller and models get more efficient, so parts move
onto the robot later. How to get there is in "The way to the robot" below.

## The rules of the process

Set by the project owner.

1. **Prefer general methods.** First ask whether better experience or an
   improvement to the shared learner can solve the problem across bodies.
   Avoid hand-written responses and a new layer per failure. Test the
   proposed improvement on unfamiliar bodies before adopting it.
2. Rounds 1 and 2 asked Opus 5.5, Gemini 4 Neon, GPT-6.3 Astra and Fable 5.2 for
   independent ideas from research papers and for unusual ideas worth testing.
   Since 20 December the owner has requested Codex subagents for ongoing work.
   Earlier reports remain part of the record.
3. Group the ideas, compare their evidence, risks and dependencies, then
   build and measure the strongest ones. Keep earlier controllers available
   as controls and possible sources of demonstrations.
4. **At most three branches are followed at a time** (since 19 December).
   The three questions in round 5 occupy those places together.
5. When progress stalls, record what was learned before closing a branch.
6. **Everything is written down in this file**, including the ideas at the ends of the
   branches that were not chosen, so that none of them is lost.

## How branches are judged

**Round 5.** Follow one learner through a continuous life. Compare each
return with the same learner and body paused at departure. Separately
compare each new arrival with the learner as it was at birth. Match
training data, seeds and action draws across methods. Report the behavior
of each training initialization. Keep predictions, actual control,
forgetting and crashes separate. Freeze the [confirmation](round-5/confirmation.md)
before opening the reserved family. The tether has now been used.
The later [diagnostics](round-5/integration.md) use development families.
The [rover tests](round-5/fresh.md) use a separate mechanism. Retire
the tether and rover as new test families now that both have results.

**Round 4.** Give the same architecture three conditions. One
learns from scratch, one uses frozen pretrained weights, and one keeps
learning after the same pretraining. Compare them on whole body families
excluded from pretraining. The [first test](round-4/protocol.md) uses
the arm and the drone. The delayed arm tests a missing effect within
the same family. Include fixed-physics pretraining to separate the
effect of variation from the effect of prior experience. Measure early
and later control, forecasts on matched actions and retention of
prediction skill after learning. Keep these results separate from the
original scores.

**Original benchmark.** Each core starts from scratch. Every brain goes
through the same lives in `lab/` (see `lab/README.md`). A life is 20
to 40 simulated minutes in one or two bodies, with learning never switched off. The
brain is told nothing about the body: it gets numbered wires, in shuffled order and
with flipped signs, and one number that says how good the present moment feels (the
valence). Scores are between 0 and 1. 0 means no better than doing nothing or flailing
at random; 1 means as good as a hand-written expert that sees the true state of the
world.

The original memory score covered the first 30 seconds after a return.
The [revised comparison](round-3/verification.md#comparing-individual-trials-on-the-dashboard)
separates the first five seconds from the following 25. Compare only
results that use the same windows.

| score | question | lives |
|---|---|---|
| competence | how well does it control each body after 20 minutes? | `tracker`, `cartpole`, `drone`, `forager`, `arm` |
| speed | how quickly does it get there? | the same five |
| adaptation | does it recover when a motor is reversed or the rule changes? | `motor_flip`, `arm_flip`, `rule_swap` |
| plug | does it use new sensors and motors, survive a lost sensor, ignore junk? | `plug_sensor`, `plug_motor`, `lose_sensor`, `junk` |
| memory | does it still know a body or a wiring it returns to? | `two_bodies`, `motor_flip` |
| state | can it act on what it cannot see right now? | `blink` |
| senses | can it steer by a raw picture or by raw sound? | `see`, `hear` |
| flight | can it fly a quadcopter with four raw rotors and no stabilisation? | `pilot`, `course` |

`overall` is the mean of the eight. The **exam** is a ninth number that is kept out of
`overall`: four bodies (a boat, a ball on a beam, a mixing valve that answers late, a
tracker with noisy and late senses) that no builder may run, read or tune on. Only the
lead runs it, when a level is finished, to see how a brain copes with bodies nobody
prepared it for.

Since 19 December there is a tenth number, **rough**, for now also outside `overall`:
four lives in which the senses are noisy and arrive late. In `rough_drone`,
`rough_arm` and `rough_cartpole` every sense value carries a random error at every
tick, the readings are two ticks old and the motors follow a command with a short
lag. `rough_pilot` is the quadcopter with a little noise, readings one tick old, and
a rescue that puts it back a little differently after every crash. Unlike the exam,
builders may use these lives. They exist because the best brain is at its worst
exactly there, and because a real robot's senses are never exact. A hand-written
expert whose commands come two ticks late still reaches 0.96 to 1.00 in all four.
Whether `rough` joins `overall` is decided when level 2 is measured.

Since the late afternoon of 19 December there is an eleventh number, **camera**,
also outside `overall`: two lives in the body `scene`. It is the tracker again (the
same puck, the same target path, the same valence), but the brain's main sense is a
real colour picture: 128 x 128 pixels in three colours, taken from above and centred
on the puck. The picture shows a patterned floor, the target and three other things
that wander about. Every thing has a shape, two colours and a pattern, and which look
the target has is drawn anew for every life, so nothing can be built for "the red
one": the brain has to find out from valence which thing matters. In `look_twin` one
of the other things has the target's shape and colours and differs only by its
pattern. These two lives are not part of `--lives all`, because a brain without a
front end for pictures cannot take 49,152 numbers per tick. They exist for the
project owner's idea of a ready-made picture network (branch 1.2.1), which needs a
picture that shows more than two blobs.

The first numbers: the final performance in each body with exact senses, and behind
the slash in its rough form (full length, 3 seeds).

| brain | drone | arm | cartpole | quadcopter | rough score |
|---|---|---|---|---|---|
| `noise` | -0.02 / -0.01 | -0.02 / -0.02 | -0.09 / -0.08 | -0.26 / -0.13 | 0.00 |
| `tumble` | -0.01 / -0.01 | +0.02 / +0.01 | -0.29 / -0.28 | -0.44 / -0.27 | 0.00 |
| `reinforcer` | +0.11 / +0.03 | +0.10 / +0.08 | -0.05 / -0.11 | -0.30 / -0.16 | 0.03 |
| `spiker` | 0.00 / -0.01 | -0.05 / -0.03 | -0.24 / -0.21 | -0.38 / -0.21 | 0.00 |
| `planner` | +0.38 / -0.01 | +0.22 / +0.07 | +0.55 / +0.22 | -0.34 / -0.22 | 0.07 |
| `senses` (planner inside) | +0.38 / -0.01 | +0.22 / +0.07 | +0.55 / +0.22 | -0.40 / -0.23 | 0.07 |
| `reflex` (planner inside) | +0.30 / -0.01 | +0.27 / +0.07 | +0.85 / +0.22 | +0.43 / -0.22 | 0.07 |
| `steady` (measured later that day) | +0.97 / +0.02 | +0.87 / +0.06 | +0.62 / +0.37 | -0.45 / -0.16 | 0.11 |

The planner loses nearly all it can do. So does `steady`, which is far better with
exact senses: it falls from +0.97 to +0.02 in the drone and from +0.87 to +0.06 in
the arm. The reflex does not notice a single fall in
any of the four lives, so with it every number is the planner's to the last digit, and
the hover is gone (L50). The front ends change nothing in the three bodies without a
picture, as they should. This is the number the next branches have to move.

Which of the three ingredients does the damage? The planner with each alone and in
every combination (last 5 minutes, 3 seeds; `tools/rough_parts.py`):

| | cartpole | drone |
|---|---|---|
| exact senses and motors | +0.55 | +0.38 |
| noise only | +0.49 | +0.02 |
| late readings only | +0.53 | +0.18 |
| slow motors only | +0.49 | +0.11 |
| noise and late readings | +0.42 | +0.01 |
| noise and slow motors | +0.37 | +0.01 |
| late readings and slow motors | +0.38 | +0.11 |
| all three (the bench's life) | +0.22 | -0.01 |

It depends on the body. In the drone the noise alone wipes out everything the
planner can do, and each of the other two alone costs half or more. On the cartpole
each one alone costs next to nothing, any two cost a third, and all three cost more
than half: the damage does not simply add up. Why the drone suffers so much more is
not measured. One number that may matter: under good control a reading changes by
about 0.005 per tick in the drone and by 0.0001 on a balanced cartpole, ten to
several hundred times less than the noise of 0.05; under random commands the change
per tick is about as large as the noise (0.05 and 0.07). A model that learns from
one tick to the next learns mostly noise there.

What this says about the three ideas: a belief around the core (1.4) can at best
remove the noise and the lateness, which leaves "slow motors only" (+0.11 in the
drone with the old planner inside). The slow motors are the core's own business: it
has to know what it commanded a moment ago (L40).

The same question for the repaired core `steady`. The last five minutes of
three full-length seeds are recorded in `tools/data/parts-steady-*.txt`
and `tools/data/parts2-steady-*.txt`.

| | drone | arm | cartpole (the three seeds) |
|---|---|---|---|
| exact senses and motors | +0.97 | +0.87 | +0.62 (0.82, 0.27, 0.78) |
| noise only | +0.18 | +0.26 | +0.39 (0.33, 0.54, 0.30) |
| late readings only | +0.74 | +0.65 | +0.80 (0.80, 0.77, 0.83) |
| slow motors only | +0.69 | +0.62 | +0.64 (0.75, 0.47, 0.70) |
| late readings and slow motors | +0.48 | +0.48 | +0.67 (0.76, 0.55, 0.72) |
| all three (the bench's life) | +0.02 | +0.06 | +0.37 |

The missing combination was finished on 20 December. Holding delay and
motor lag fixed, adding noise costs 0.46 on the drone, 0.42 on the arm
and 0.30 on the cartpole. This is the comparison that motivates `echo`.

`steady` no longer loses everything to late readings or slow motors alone, as the
planner did in the drone. The noise alone still takes most of what it can do, in all
three bodies, and all three together leave next to nothing in the drone and the arm.
So the noise is the first thing to remove, and that is the belief's job. If a belief
removed noise and lateness completely, the rough lives would end near the row "slow
motors only" (about 0.7, 0.6, 0.65) and not near the top row: the last 0.25 to 0.3
in the drone and the arm are the core's to win (L40). On the cartpole the mean with
exact senses contains one seed that never learns to balance (L58); with late
readings alone all three seeds balance, so on the cartpole the seeds say more than
the mean.

The first runs of level 1 used an earlier bench with 14 lives and the first six
scores. All three roots have since been measured on the current bench; the planner's
second run reproduced its first numbers exactly.

## The tree at a glance

The archive lists the [current agenda](round-5/README.md) separately
from the original controller tree. Only controllers have entries in the
benchmark table.

```
0    noise           reference   random commands: the zero line
0.1  tumble          reference   climbs valence by trial alone: a second zero line
1    planner         open        learns a model of its body and plans with it. The trunk.
├─ 1.1  steady       open        a repaired core, overall 0.46 on the original measure
│  └─ 1.1.1 echo     paused      recent commands and readings for noisy, delayed bodies
├─ 1.2  senses       open        front ends for pictures and sound: it steers by a picture
│  └─ 1.2.1 eyes     paused      a frozen pretrained picture network in front of the brain
├─ 1.3  reflex       open        a learned reflex that holds the body: the quadcopter hovers
│  └─ 1.3.1 reflex2  paused      the same reflex, carrying out requests to fly to the ball
├─ 1.4  belief       open        estimates help sonar and a failed camera, verification paused
└─ leaves L1 to L25, L33 to L40, L48 to L93
S1   stack           combined    eyes → reflex2 → belief → steady, one controller across bodies
2    reinforcer      open        trial and error with a dopamine signal
├─ 2.1  reinforcer2  parked      the repaired learner with a one-step model; one attempt, pass mark 0.40
└─ leaves L26 to L28, L41 to L43
3    spiker          open        the project owner's living spiking network as the core
├─ 3.1  spiker2      parked      the network's last fair test, in three roles
└─ leaves L29 to L32, L44 to L47
```

| status | meaning |
|---|---|
| reference | the zero line the others are measured against |
| running | being built or measured right now (at most three) |
| paused or parked | work stopped or deferred, with any existing measurements preserved |
| open | built and measured; can go further |
| combined | an integration check of existing layers, no additional development slot |
| merged | lives on in a child branch |
| closed | a dead end; the lesson is recorded |
| leaf | an idea nobody has built |

## Where things stand

| Round 5 priority | Decision from the experiments |
|---|---|
| A · Learning and memory | Keep training through changes as a recurrent control. Test forgetting separately from gains on entirely new bodies. |
| B · General world model | Keep shared operations across all wires. Learn reward from predicted readings and motion. Relative weighting helped on several unit changes. Keep testing which signals it uses. |
| C · Experience and pretraining | Keep procedural physics as the reference. Learned branches did not convincingly beat replay on the rover. Test timing, signal ambiguity and transfer before scaling. |

Two earlier results motivate this choice. Improving one prediction model
in `steady` helped several bodies at once. In flight, [reversing a request](round-3/flight-evidence.md#six-new-routes-after-a-warning)
looked useful in short copies but increased collisions across complete
continuations. Test the shared learner through the consequences of its own
actions, including when a simulator assumption fails. Varying a few
parameters alone gives no guarantee of transfer to hardware.

**What the tag preserves**

| Branch | Evidence available at `4a78434` |
|---|---|
| [Echo](branches/1.1.1-echo.md) | Short trials and a frozen implementation. No final `results/echo.json`. |
| [Eyes](branches/1.2.1-eyes.md) | Six paired camera trials on seeds 0–2 with pretrained and random filters. More target appearances remain unverified. |
| [Reflex2](branches/1.3.1-reflex2.md) | Three pilots and direct steering checks. Only [seed 0](tools/data/flight-loop-route-0.json) and [seed 1](tools/data/flight-loop-route-1.json) of the six planned routes testing reuse of a lost controller were saved. |
| [Belief](branches/1.4-belief.md) | [Eleven lives](results/belief-steady.json) on seeds 0–2. The independent whole-bench check is incomplete. |
| [Stack](branches/S1-stack.md) | Integration and [restart](tools/data/resume-viewer.json) checks. No full performance file. Restoring one saved life tests continuity. Transfer to a new body is a separate question. |

### Earlier choices and deferred work

The following rationale records the controller strategy before round 4.
The branch briefs and proposed follow-ups remain available for reference.

**The last three specialist builds**

| branch | why it was picked |
|---|---|
| 1.2.1 `eyes` | Took the place of 1.1 to test the owner's proposal for a pretrained vision network. The method from 1.2 made the test possible independently of the other builds. |
| 1.3.1 `reflex2` | Followed 1.3 to test which brain could steer the hovering quadcopter toward a target without interfering with the other builds. |
| 1.1.1 `echo` | Followed `belief` to isolate the contribution of recent readings and commands when every sensor reading carries some error. |

**Handed in.** 1.4 `belief` finished its build on 19 December.
The first full run stopped before saving. The lead restarted it on 20 December
with a checkpoint after each completed seed. That check was paused at the pivot.

**Finished:**

| branch | when | in one line |
|---|---|---|
| 1.3 `reflex` | 19 December, midday | the raw quadcopter hovers: flight 0.00 to 0.46, overall 0.23 to 0.29 |
| 1.2 `senses` | 19 December, early afternoon | it steers by a picture: `see` 0.00 to 0.96, the senses score 0.00 to 0.48, overall 0.23 to 0.29; sound waits for the repaired core |
| 1.1 `steady` | 19 December, 16:00 | the repaired core: overall 0.23 to 0.46 (arm 0.22 to 0.87, drone 0.38 to 0.97, tracker 1.10 on every seed with nobody pinned at a wall); rough 0.07 to 0.11, exam 0.03 to 0.09. It adapts within seconds, does not keep a wiring it has left, and is still helpless with noisy senses |

The two layers helped the old planner in different lives. The proposed
test was to combine them with `steady` and measure the effect across lives.

**Why `reflex2` took the first free place.** `reinforcer2` and `spiker2` help the
final brain less than a quadcopter that flies to its target, and `belief` was then
still waiting for the repaired core.

**Why `belief` took the second.** The alternatives were the two parked roots (as
before: less useful for the final brain), the follow-ups on the core (L34, L35, L36,
L40, L1: they change the same models as `steady` and wait for its result), and a real
pretrained picture network (L55: it first needs a body whose camera shows more than
two blobs). `belief` had waited for `steady`, because the lives it repairs end pinned
at a wall with the old planner inside. Three things changed: its builder can steer by
a direct measurement that needs no core (how close is the belief to the truth while
the target is hidden?), `steady` already exists in versions that work (see 1.1), and
the new `rough` lives give the layer something to be measured on that no other branch
covers.

**Why `eyes` took the third.** When `steady` was handed in, the candidates were: the
echo core (L40: what the core commanded and sensed a moment ago, as extra inputs to
its models), memory (L33 under L1, and L2), a reflex for noisy senses (L50), the
pretrained picture network (L55), the two cartpole seeds that never learn (L58) and
the two parked roots. The echo core is aimed at the `rough` lives, and so is
`belief`, then under development. In the drone the noise alone costs `steady`
four fifths of what it can do, and removing noise is the belief's job; a second
branch on the same lives at the same time could not show what it adds. So L40 waits
for the belief's result. Memory waits for a repair of its own measure, which today
gives a fast learner zero (see "Ideas about the test bench"). L50 changes the reflex
while `reflex2` is changing it. The picture network had waited only for a body with
a real picture. The lead built that body (`scene`) while the official run of
`steady` was going, and the branch started the same hour.

**Parked in the previous order of priority**

| branch | why it waits |
|---|---|
| 2.1 `reinforcer2` | two of the three idea reports expect this brain to be closed or merged into the planner, but they were written before the exam showed it ahead of the planner in unknown bodies (0.16 to 0.03). One attempt with a pass mark is planned |
| 3.1 `spiker2` | all four idea reports expect the spiking network to be closed after one fair test. The test is designed and half built, and the fourth report made it cheaper: two deciding experiments of minutes come first. It gets its turn only when it is the best candidate left |

**The fourth round-2 idea report** (Fable 5.2, unconventional approaches) arrived on
19 December. Its ideas are leaves L33 to L49, its findings are judged in
`round-2/evaluation.md` under "The fourth report", and the parts that concern the
three branches were passed to their builders.

**Integration.** [S1](branches/S1-stack.md) combines the handed-in or frozen
layers in the planned order. It loads as `stack`. A full comparison needs all
the public lives, the rough and camera tasks and the exam. From the outside
in the order is `eyes`, `reflex2`, `belief`, then the core `steady`.
(An earlier plan had `belief` outside the reflex.
That would blind the reflex: it recognises a fall by senses that stand perfectly
still, so it has to get the readings as they are and at once. Only the core gets the
belief.) The previous plan was to improve that stack in the following order.

1. late motors and late senses in the core itself (L40). Started as 1.1.1 after
   the 1.4 hand-in. It must show what it adds to a belief;
2. memory: a slow and a fast copy of the models (L33), a shelf of body models (L1,
   L2), and no dip after a return (L62). `steady` keeps a body it has left but no
   wiring, and it damages what it knows about the arm in the seconds after a
   return. The [recall experiment](briefs/1.1.2-recall.md) can now use the
   revised measurement;
3. a reflex that survives a real robot's senses (L50), measured on `rough_pilot`,
   after `reflex2` ([balance](briefs/1.3.2-balance.md));
4. a longer look ahead learned from what really happened (L36 with L6
   and L68, [steer](briefs/1.3.1.1-steer.md));
5. why two cartpole seeds in nine never learn (L58): small, and the largest loss
   left in a single body;
6. an arbiter between reflex, plan and habit (L39, L8), and curiosity (L4, L5).

(A way out of the wall trap, first on this list until the afternoon, is no longer on
it: `steady` closed the trap wherever the brain can see what it needs, and what is
left of it is missing information, which is the belief's business.)

## The way to the robot (level 3 and after)

This is the **19 December proposal** following the owner's description of
the robot and a study of Waymo (`external/reports/How Waymo built its AI.md`).
The robot remains the goal. The proposed layers, timing and phases below
are historical options. [Round 4](round-4/README.md) supersedes the
architecture and sequence of work.

**The body.** A small quadcopter (3 to 4 inch frame) with six light legs of two
joints each (lift and swing), about 300 to 400 g in all. Walking is the default,
because flight costs a lot of power (an estimated 4 to 8 minutes per battery) and
every gram of leg costs flight time. Propeller noise makes listening in flight close
to impossible, so it listens and speaks on the ground. Research robots that walk
and fly exist (Caltech's LEONARDO and M4, from memory, not checked). Parts: a small
drone kit, micro servos, an ESP32 or a small Linux board, a Wi-Fi camera, a
microphone and a speaker; about 200 to 400 EUR per robot.

**The brain, split by how fast each part has to answer:**

| layer | where | how fast | what | from this tree |
|---|---|---|---|---|
| reflexes | on the robot | 500 to 1000 Hz | stay level in the air, balance on the legs, stop safely | `reflex`, `reflex2`; in the air an ordinary flight controller (Betaflight, PX4) first |
| gait rhythm | on the robot | 50 to 100 Hz | the rhythm of six legs (tripod gait, turning), steered from above | new (R2 below) |
| senses | outside | 10 to 30 Hz | camera through a frozen pretrained network, sound, the body's own state | `senses`, `eyes` |
| belief and core | outside | 50 Hz | where things are, a learned body model, plans, learning all the time | `belief`, `steady` |
| language and assistant | outside or cloud | about 1 Hz | hear, speak, decide, use digital tools | new (R3 below) |
| safety check | on the robot | every tick | a fixed rule that can veto a command (limits, stop safely); it never learns | new (R4 below) |

The fast loops stay on the robot because a wireless link adds 20 to 100 ms, too
slow to hold a drone. The slow layers move onto the robot when small chips can
carry them.

**What is ready-made and is used, not built:** speech to text (Whisper), a language
model (local, such as Qwen or Llama, or an API), text to speech (Piper, Kokoro),
tool use for the digital world (Home Assistant, calendar, messages, web), a
simulator for the real body (MuJoCo or Isaac Sim), PyTorch for larger models, and
optionally an open robot foundation model as a frozen base (SmolVLA, Octo, OpenVLA,
pi0).

**New research questions (candidates for branches, numbered R to keep them apart
from the leaves):**

- **R1. The robot's body in the lab.** A walking and flying hexapod in a physics
  simulator, behind the same ports and valence as every lab body, as new lives and
  later as an exam body. It is the bridge from the lab to the real robot.
- **R2. A gait rhythm the core can steer.** A small rhythm generator for six legs
  (in animals: a central pattern generator) that the core steers by a few requests
  (speed, turn), the way `reflex2` hands the core a held quadcopter.
- **R3. Language to valence.** The brain's only task signal is valence. A sentence
  such as "go to the kitchen" or "bring me the keys" has to become something the
  core can feel (good = the kitchen in view). The language model is the slow,
  advising layer, as in Waymo's design: it gives goals and hints, it does not steer.
  The central new question of level 3.
- **R4. A safety check that never learns.** Waymo never trusts a learned driver
  without a fixed check that can veto it and a way to stop safely. For a brain that
  learns all the time this matters more, not less.
- **R5. A critic.** A judge of behaviour separate from the brain's own sense of
  "good" (Waymo: the driver should not grade its own homework). This tree found that
  the brain's own valence model is what fails first (1.1).
- **R6. Sleep.** The brain learns live, and at night replays the day's logs to
  train the slower, larger models offline (what Waymo does in place of learning in
  the car). Also a way to keep old knowledge (L33, L62).

**The phases:**

| phase | what | done when |
|---|---|---|
| 0 | finish level 2 in the lab: `steady`, `belief`, `eyes`, `reflex2`, and stack them | a brain that steers by pictures, holds a flying body and survives noisy senses |
| 1 | R1: the robot's body in simulation, the same brain behind it | it learns to walk and to fly that body |
| 2 | R3 in simulation | "walk to the red box" works in simulation |
| 3 | a real hexapod that only walks, brain on the PC over Wi-Fi, with R2 and R4 | real legs, camera and noise: the rough lives become real |
| 4 | the voice assistant: hearing, speaking, digital tools, joined to phase 3 | a walking robot that talks and does computer tasks |
| 5 | the flying hexapod: a flight controller holds it, the brain sends requests | it walks, takes off, flies a short way, lands |
| 6 | move layers onto the robot as hardware allows (distilled models, small AI chips) | less dependence on the PC |

Legs come before flight because a crash on legs costs nothing. The lab's ports and
valence stay the one interface: the real robot is one more body.

**What it needs:** a PC with a good graphics card (there is one); parts for two or
three robots, because some will crash (about 600 to 1200 EUR); a 3D printer for legs
and frame; and on the way some soldering, 3D design and setting up a drone flight
controller. Phases 1 to 4 are months of work; phase 5 comes after.

## Every branch

### 0 `noise`: random commands (reference)

The zero line. Overall 0.00, rough 0.00, exam 0.00 (`results/noise.json`, current
bench).

### 0.1 `tumble`: run and tumble (reference)

- **What it is.** The simplest brain that climbs valence, 40 lines, written by the lead
  on 19 December: hold one random command; every half second compare how the last
  half second felt with the one before; keep the command if it felt better, draw a
  new one if not. No model, no memory. This is leaf L35 in its purest form.
- **Files.** `lab/brains/tumble.py`, `results/tumble.json`.
- **Scores (current bench).** 0.00 on all eight scores, rough 0.00, exam 0.00. Most
  lives end below the zero line (`tracker` -0.48, `pilot` -0.44). Command sizes of
  0.1, 0.2, 0.3 and 0.5 in place of 1 change nothing (overall 0.01 each, standard
  lives only).
- **Lesson.** In a raw body a constant command is a force, not a direction: the body
  runs into the nearest wall within a second, and there valence is flat. Climbing
  valence by trial needs a body in which "the same command" means "the same steady
  movement". A layer that holds the body could give exactly that, which is why this
  brain is the measuring instrument of 1.3.1.

### 1 `planner`: learn a model of the body, plan with it (open, the trunk)

- **What it is.** Two models learned online: what my motors do to my senses, and which
  sensations feel good. Every tick it imagines 64 short futures (half a second) and
  takes the first step of the best.
- **Files.** `lab/brains/planner.py`, notes `branches/1-planner.md`,
  `results/planner.json`.
- **Scores (current bench).** competence 0.43, speed 0.44, adaptation 0.27, plug
  0.51, memory 0.20, state 0.00, senses 0.00, flight 0.00; overall 0.23; rough 0.07;
  exam 0.03.
  The mean of the first six scores is 0.31. In the four new lives it ends at or below
  the zero line (`see` 0.00, `hear` -0.49, `pilot` -0.34, `course` -0.44).
- **Cost.** 2 to 5 ms per tick in the small bodies. With many wires it is far over the
  limit of 5 to 10 ms: `forager` 14, the quadcopter 15, `hear` 19, `see` 54. These were
  measured on a busy machine; on a quiet one they are about a third (`see` 23).
- **Lesson.** Learns a body in minutes, far faster than trial and error. It has no
  inner state, no curiosity and only partial memory. And it is not general yet: in
  the exam only the ball on the beam ends above the zero line.
- **What round 2 found (mostly measured, see `round-2/evaluation.md`).**
  1. Its sense of "good" goes wrong, not its sense of physics: the weights of the
     valence model grow without limit over a life, and its shape cannot express a
     distance. With the true valence, the arm's failure mostly disappears.
  2. The wall trap: after a calm stretch, one large surprise flips the slope of the
     valence model, the body drives into a corner and stays there. This explains the
     tracker's dips, the weak `plug_motor` score and half of `two_bodies`.
  3. Frozen moments after a crash teach it that motors do nothing.
  4. Zeros from a blind or dead sensor look exactly like "on target".
  5. One memory for everything: the last body overwrites the one before.
  6. Pictures and sound cost too much and are not understood, wire by wire.
  7. It cannot fly: random plans almost never find a hover.
  8. From the fourth report: the wall trap is most of the lost score. In tracker
     lives about a fifth of all time is spent pinned at a wall (2 to 7 % in quiet
     phases, 34 to 44 % after a flip, a plug or a change of body). Three things hold
     it: pushing against a wall teaches the model that the motor does nothing; the
     valence really is flat far from the target; and plans that differ by less than
     the planner's fixed temperature are averaged into "carry on". It also corrects
     item 4: the lives with a blind or noisy sensor end pinned at a wall, not resting
     on a false target.
  9. From the fourth report: the arm's decline with age is drift of the valence
     weights, and its low level is the shape of the valence model. Both repairs are
     needed. The rule: forget physics fast, keep values.
- **Children.** 1.1, 1.2, 1.3, 1.4 below. Leaves L1 to L25.

### 1.1 `steady`: a planner core whose sense of "good" stays sane (open; finished 19 December)

- **What it is.** The planner with repaired models; the planning itself is unchanged.
  Four ingredients, each with a switch so that its effect can be shown alone:
  1. *Weights that cannot drift.* Forgetting fades old examples; here a prior "every
     weight is zero" is renewed at the same pace (ridge forgetting), so a weight that
     the recent data no longer pins down returns to zero instead of wandering off.
     And the valence model remembers ten times longer than the body model (200 s
     against 20 s): forget physics fast, keep values.
  2. *A valence model that can say "far away".* Besides a bounded curve per wire it
     reads the length of every sensor port's vector, through bounded curves at five
     scales. Closeness to a target is a length; a sum of per-wire curves can only
     approximate it, and the leftover was explained by wires the brain can steer.
     Imagined valence is kept inside the range ever felt.
  3. *Clean lessons.* No lesson for the body model from ticks in which nothing moved
     at all (a body lying on the floor), from jumps no motor can make (being put
     back, a target that jumps) and from the ticks around a plug; the error scale of
     a silent wire cannot shrink to nothing; the learner's bookkeeping stays
     consistent when ports come and go.
  4. *One-way muscles* (leaf L34): push and pull of every motor are separate things
     to the body model, so pushing against a wall teaches only "pushing does nothing
     here".
- **Files.** `lab/brains/steady.py`, brief `briefs/1.1-steady.md`, notes
  `branches/1.1-steady.md`, measuring scripts `branches/1.1-experiments/`, results
  `results/steady.json` (the lead's run on the whole bench) and
  `results/steady-builder.json` (the builder's own twelve lives).
- **Scores (the lead's run, whole bench and exam, 3 seeds).** It reproduces the
  builder's twelve lives and its four rough lives to the last digit.

  | | planner | `steady` |
  |---|---|---|
  | competence | 0.43 | **0.69** |
  | speed | 0.44 | **0.67** |
  | adaptation | 0.27 | **0.61** |
  | plug | 0.51 | **0.75** |
  | memory | 0.20 | 0.43 (but see "What it says about the bench") |
  | state | 0.00 | 0.18 |
  | senses | 0.00 | 0.34 |
  | flight | 0.00 | 0.00 |
  | **overall** | 0.23 | **0.46** |
  | rough | 0.07 | 0.11 |
  | exam | 0.03 | 0.09 |

  In the lives the builder did not run: `see` on the raw pixels, with no front end,
  +0.68 (0.47, 0.79, 0.78) where the planner has 0.00, at 88 ms per tick; with the
  front end `senses` it is +1.09 at a small part of the cost (see 1.2). `hear` on raw
  sound -0.51 on every seed, pinned at a wall; with the front end +0.99. `arm_flip`
  after the flip 0.82 (planner 0.30). `forager` and `rule_swap` 0.00 as before: it
  still does not go looking for anything. The raw quadcopter -0.45 and -0.35: it
  flails like the planner, flight is the reflex's business. The exam more than
  doubles and stays low; the reinforcer's 0.16 is still the best there.
- **Against its targets** (full length, 3 seeds):

  | target | planner | `steady` | met |
  |---|---|---|---|
  | `arm` final at least 0.5, no decline with age | 0.22 (0.47 falling to 0.22) | 0.87; per five minutes 0.87, 0.82, 0.71, 0.87 | yes |
  | `tracker` final at least 0.95, no seed at the wall | 0.98, one seed 0.81 | 1.10 on every seed, pinned at most 1 % | yes |
  | `plug_motor` after_final at least 0.9 on all seeds | 0.52 (1.06, -0.47, 0.94) | 1.10, 1.10, 1.10 | yes |
  | `two_bodies` a_trained at least 0.9 | 0.54 | 1.11 | yes |
  | `cartpole` not below the planner | 0.55 | 0.62 (0.82, 0.27, 0.78) | yes, but see weak spot 1 |
  | `drone` not below the planner | 0.38 | 0.97 | yes |
  | `motor_flip`, `junk`, gain in `plug_sensor` at most 0.05 below | after 0.51, 1.07, 0.54 | after 1.04, 1.10, 1.00 | yes |
  | cost per tick not above the planner | 1.90 ms (arm) | 2.20 ms | **no** (+16 %) |

- **Cost.** 2.20 ms per tick on the arm against the planner's 1.90, measured alone
  (CPU time). The port lengths add 0.25 ms, the one-way muscles 0.20 ms, a tidier
  layout of the imagined futures gives 0.15 ms back. Speed is not a goal of this
  project, so the missed target is accepted.
- **Lessons.**
  1. *The repair was in the sense of "good", as round 2 said.* Nothing in the body
     model changed except cleaner lessons and the one-way features, and the arm went
     from 0.22 to 0.87, the drone from 0.38 to 0.97.
  2. *The length of a port is the main repair.* Without it everything else is worth
     nothing (arm 0.16, drone 0.36, tracker 0.21 with every seed pinned 17 to 30 % of
     the time, `plug_motor` 0.74, `two_bodies` 0.40). With it the arm no longer gets
     worse with age and the valence weights stay small (on the arm their size goes
     from 1.2 to 1.5 over a life; the planner's from 6.9 to 19.1).
  3. *Keep values ten times longer than physics.* A valence memory of 200 s instead
     of 40 s lifts the cartpole from 0.51 to 0.68 over nine seeds and changes nothing
     elsewhere. A guess at why: during long upright stretches a short memory forgets
     that a fallen pole is bad.
  4. *Ridge forgetting moves no score in a life of 20 minutes.* It keeps the weights
     bounded (cartpole: 8.8 against 16.1 and still rising without it). It is kept for
     lives longer than the bench's; nothing here shows that it is needed.
  5. *The wall trap was mostly the valence model.* With ingredients 1 to 3 no seed is
     pinned any more in the lives where an experienced brain was surprised (tracker,
     flips, plugs, a change of body: at most 2 % of the time per seed, where the
     planner had single seeds at 28 to 43 %). What is left of the trap sits where
     information is missing: the blinking target and the sonar alone.
  6. *One-way muscles free two of three `blink` seeds* (visible -0.32 to +0.22) and
     lift the arm a little (0.82 to 0.87); they cost nothing elsewhere.
  7. *It adapts in seconds and does not keep a wiring.* After a motor is reversed it
     is back within 10 to 30 s, and again when the motor is turned back: in the first
     5 s after the flip back it is as helpless as after the first flip. So
     `motor_flip` after rises from 0.51 to 1.04 while nothing of the old wiring is
     kept: relearning fast is not remembering. A body is another matter, see
     lesson 9.
  8. *A port has to be one quantity.* The length of a port means something for an
     offset, a velocity, the "where" of one colour. For a whole picture as one port
     it mixes everything (`see` +1.08 against +0.52, measured by the builder of 1.2).
     Front ends have to hand this core one port per quantity.
  9. *It keeps a body it has left, and can lose it on the return.* (Measured by the
     lead after the hand-in with `tools/memory_windows.py`; every number against the
     expert in the same seconds.) Back in the tracker after ten minutes in the arm it
     is at the expert's level within the first 2 s, where a newborn needs 5 to 10 s:
     a port keeps its place in the models while it is unplugged, and nothing touches
     its weights. Back in the arm it is at the expert's level for 10 s, then falls to
     +0.17 for the next 20 s and needs two minutes to get back to where it had left
     (+0.63). The knowledge survives the absence; the first seconds of learning
     after the return damage it (L62). The bench's memory number shows none of
     this.
- **What did not work** (numbers in the notes).
  - *Run and tumble* as a way out of the trap (L35, the fourth report's P3): it frees
    `blink`, but it also takes over in the seconds after a motor flip, where
    planning recovers by itself, holds a full command and drives the puck far from
    the target, where valence is flat and the rule never lets go (`motor_flip` back
    0.56 to -0.30, drone 0.95 to 0.79, arm 0.82 to 0.52). A patient version (wait 5 s) no
    longer harms and no longer helps. The bacterium's rule needs a valence that
    changes; where this brain gets stuck, valence is flat.
  - *A stuck alarm* (Opus P1): frees one `blink` seed of three and costs one cartpole
    seed.
  - *Shrinking unused weights* (Opus P0): erases the small weights that carry the
    slope (arm 0.82 to -0.02, drone 0.95 to 0.04).
  - *Rings* in place of bounded lengths (Opus P0): arm 0.39, cartpole 0.28.
  - *A model per port, mixed by error* (Astra P1): as good as one model with the same
    features, worse on the cartpole (0.31), and one more model per port.
  - *Bounded curves per wire without port lengths* (Neon P1 alone): worse than the
    planner on arm, drone and tracker.
  - *Hard ramps* in place of tanh curves: arm 0.75, cartpole 0.39.
  - Winning the cost back by writing features into buffers: bit-identical and slower.
- **Predictions checked.** "The valence model is the weak part, not the physics" (all
  four reports): right. "Both the anti-drift rule and the distance features are
  needed" (fourth report): half right; the distance features repair both the level
  and the decline. "Forget physics fast, keep values": right, most clearly on the
  cartpole, which the report had not tested. "The wall trap has more ways in: flips,
  plugs, a change of body, birth": right for the planner, and all of them are closed
  by ingredients 1 to 3. "An exit that does not ask the model will be needed": right
  for `blink` and the sonar; one-way muscles are the exit that works. "`motor_flip`
  after and the gain in `plug_sensor` stay below 0.8 without such an exit": wrong,
  both were at 1.0 before any exit was built. "Run and tumble lifts the sonar phases
  and the drone" (P3): wrong.
- **Weak spots.**
  1. *Two cartpole seeds in nine never learn to balance well* (0.25 to 0.29 for the
     whole life), with or without one-way muscles. Not traced (L58).
  2. *The sonar alone* (`plug_sensor` before -0.50, `lose_sensor` after -0.37, where
     a hand-written controller gets 0.55): pinned 7 to 22 % of the time. Between two
     readings the brain does not know where the target is. Nothing in the core
     helps; this is what 1.4 is for. The same for the last `blink` seed.
  3. *Noisy and late senses.* The body model learns the change from one tick to the
     next, and under noise that change is noise: its error in the rough drone is
     exactly the variance of the difference of two noise draws. The two-tick delay is
     not represented at all. The score `rough` is 0.11
     (drone 0.02, arm 0.06, cartpole 0.37, quadcopter -0.16), where the planner has
     0.07. Which ingredient costs how much is measured under "How branches are
     judged": the noise alone takes most.
  4. *No memory for a wiring.* Measured in the first 5 s after the flip back,
     `motor_flip` kept is 0.00; the bench's 0.34 (0.68, 0.18, 0.00) is noise from
     relearning inside its 30-second window. One forgetting model cannot keep an old
     wiring. A second model is needed (L33 under L1). And the dip after the return
     to a body (L62).
  5. *The second body of `two_bodies`* (the arm) is learned more slowly than the arm
     alone (0.70 against 0.87). Not traced; a guess is the bias of the valence
     model, which is shared with the tracker and remembered for 200 s.
  6. *Frozen ticks are recognised only when nothing moves at all*, and jumps are
     defined in units of order 1 (L60).
  7. *Cost*, see above (L61).
- **What it says about the bench** (the builder's remarks; see "Ideas about the test
  bench"): "kept" counts as 0 for a brain that learned so fast that its first shock
  was small; the per-seed numbers are on the scale of all seeds together and differ
  by up to 0.06 from a seed measured against its own references; the printed
  milliseconds per tick are wall time on a busy machine.
- **The exam rule.** The builder reports that it twice printed the planner's exam
  numbers by accident, when listing result files, and did not use them. It never ran
  or read the exam.
- **Which offered ideas were used.** Fable 6.2.1 and P2 (ridge forgetting with a
  slower valence memory, one-way muscles), Neon P1 (bounded curves, imagined valence
  inside the range felt; the ridge prior as a virtual example is Neon's test), Opus
  P0 and Astra P1 in part (the length of a port, in Astra's bounded form, without
  Opus' rings and shrinking and without Astra's separate models), Astra's code notes
  (the bookkeeping repair). Tried and left out: Opus P1, L35.
- **Children.** 1.1.1 `echo` (paused) and the S1 integration. Leaves L58
  to L62, L33, L36 and L40 build on it.

### 1.1.1 `echo` · recent actions and readings in the forward model (paused)

[Branch notes](branches/1.1.1-echo.md) cover the short trials and frozen
implementation. The final comparison stopped before publication.

The test for L40. When a motor takes time to respond, the next reading may
depend on commands sent well before the latest one. A measurement error can
also be larger than the movement in a tick. The core tried retaining a
short record of the readings and actions and learning the body from more
examples. Its choices have to work on the clean bodies and through changes
of wiring too. The [brief](briefs/1.1.1-echo.md) fixes the comparisons,
including `belief` around both cores and a check on new seeds.

**Before building.** In [the diagnostic](tools/spans.py), the same simulated
state is copied and two different commands are held for a while. A model
that thinks commands make no difference has relative error 1. Lower is better.
The following numbers are at 25 ticks (half a second), averaged over three
seeds with all three disturbances. Each model was fitted to data from the
specified driver. A reader uses noisy readings to imitate the expert after
a minute. Only the diagnostic sees the true state.

| Driver | Seconds of lessons | Current reading | Reading and command history |
|---|---:|---:|---:|
| Drone, expert | 20 | 0.86 | 0.45 |
| Drone, expert | 200 | 0.33 | 0.11 |
| Drone, reader | 20 | 1.36 | 0.53 |
| Drone, reader | 200 | 0.20 | 0.11 |
| Arm, expert | 20 | 2.47 | 1.63 |
| Arm, expert | 200 | 0.48 | 0.41 |

On the cartpole, both commands have to leave the pole standing for this
comparison. At 25 ticks only 9, 14 and 3 pairs survive. At 50 ticks none
survive. The original script stopped on an empty set. It now reports counts
and skips the missing comparison. At 12 ticks, with 84, 86 and 67 pairs,
the 200-second model gets slightly worse with history (0.19 to 0.21).
The evidence is strongest for the drone. The experiment cannot tell whether
an agent gathering its own data will make better decisions. See
[drone](tools/data/spans-drone.txt), [reader](tools/data/spans-drone-reader.txt),
[arm](tools/data/spans-arm.txt) and [cartpole](tools/data/spans-cartpole.txt).

### 1.2 `senses`: front ends for pictures and sound (open; finished 19 December)

- **What it is.** A layer in front of any brain. Vector ports pass through untouched.
  For every other sensor it looks only at the kind and shape the port declares and
  replaces it by a few numbers that mean something. Everything is a fixed formula:
  nothing in it learns or adapts, because a front end that keeps changing the meaning
  of its outputs breaks every model behind it.
  1. **Pictures.** Per colour, seven numbers: how much is there, how bright the
     brightest spot is, where the centre is (two numbers), how spread out it is, and
     where the brightest spot is (two). The 9 by 9 picture in two colours becomes 14
     numbers in place of 162. The brain gets them as two small ports per colour, a
     "where" port and a "what" port. A dark picture reads exactly zero.
  2. **Sound.** The last 32 samples per microphone, the loudness per octave of pitch
     on a logarithmic scale, and then turned into relative form: how loud each pitch
     is over all microphones, and which microphone hears it louder than the others.
     Four microphones become 16 numbers in place of 64 samples.
  3. **A slot for a ready-made picture network** (the project owner's idea). A network
     that answers with a grid of features goes through the picture recipe. One that
     answers with a long flat list is squeezed into 12 numbers, chosen once in the
     port's first 5 seconds and then frozen. No real pretrained network is available
     in NumPy, so two fixed random networks stood in for it.
- **Must hold, and does.** In a body with vector ports only it behaves exactly like
  the brain inside it.
- **Files.** `lab/brains/senses.py`, brief `briefs/1.2-senses.md`, notes
  `branches/1.2-senses.md`, measuring scripts `branches/1.2-experiments/`, results
  `results/senses.json` (the whole bench) and `results/senses-reinforcer.json`.
- **Result (planner inside, full length, 3 seeds).** The lead's run of the whole bench
  reproduces the builder's six lives exactly.

  | | plain planner | with `senses` |
  |---|---|---|
  | `see` final | 0.00 | **+0.96** |
  | `hear` final | -0.49 | -0.21 |
  | senses score | 0.00 | **0.48** |
  | `forager` final | 0.00 | 0.00 |
  | `pilot`, `course` final | -0.34, -0.44 | -0.40, -0.49 (both flail; at equal load no difference) |
  | the 12 lives without a picture or a sound | | identical, to the last digit |
  | **overall** | 0.23 | **0.29** |
  | rough | 0.07 | 0.07 |
  | exam | 0.03 | 0.03 (identical) |

  With other cores behind the same front ends (the builder's runs): the reinforcer
  goes from -0.09 to +0.54 in `see` and from -0.16 to +0.72 in `hear`; versions of
  `steady` that were still being built reach +1.08 in `see` and +0.77 to +0.99 in
  `hear`.

  **With the finished `steady` inside** (the lead's run on 19 December, full length,
  3 seeds, `results/senses-steady.json`): `see` +1.09 (1.08, 1.08, 1.09) and `hear`
  +0.99 (0.91, 0.99, 1.05). The senses score is 0.99, where the old planner behind
  the same front ends has 0.48. Both lives are solved; sound was never the front
  end's problem. In a real colour picture the formulas fail, see 1.2.1.
- **Cost** (the whole tick, measured one run at a time). `see` 2.8 ms against 39 for
  the planner alone, `forager` 2.5 against 5.2, `hear` 2.7 against 6.5. The quadcopter
  saves less (11 against 16), because its distance rays are only 24 of its 38 sense
  wires. The formulas cost almost nothing; what is saved is the work of the brain
  behind, which grows with the number of wires.
- **Against the targets.** Met: `see` (0.6 asked), cost, `forager` no worse, the
  invariant. Missed: `hear` behind the planner (0.4 asked, -0.21 reached).
- **Lessons.**
  1. **The right few numbers beat all the raw ones.** The centre of a colour moves in
     a straight line with the body's own movement, and that is exactly what the
     planner's models can learn: one life was on the target 15 seconds after birth.
     From 162 raw pixels it learned nothing in 20 minutes, at 14 times the cost.
  2. **Sound is learnable; the old planner is what fails.** Shown three ways. Taught
     by the expert for two minutes, the planner then tracks by sound (+0.75). Left
     alone, a seed either learns completely or sits at a wall, and seeds that had
     learned fall back into the wall trap. And with another core behind the same
     front end the life is learned (see the result above). Why the planner is slow
     here: whether moving right makes a pitch louder depends on which side the target
     is, and its model cannot express that (L57). While the model is wrong, nothing
     pulls the body off a wall, and at a wall nothing is learned.
  3. **How a front end groups its numbers matters to the brain behind it.** One port
     per colour and kind costs the planner nothing and lifts the reinforcer from
     +0.35 to +0.54 and `steady` from +0.52 to +1.08 in `see`, because those two treat
     a port as a unit (the length of a "where" port is how far off-centre that colour
     is). The relative form of sound is the same information as loudness per
     microphone, and worth -0.21 against -0.43 behind the planner.
  4. **A ready-made network has to keep its layout.** Every fixed squeeze of a flat
     feature list into 12 numbers lost where things are (`see` -0.42 to -0.47). A
     grid of features goes through the picture recipe and keeps it (+0.19 with random
     filters, which mix the two colours). So a pretrained picture network should be
     taken as a grid of features (L55).
- **Predictions checked.** The fourth report expected that `see` works and that the
  score is capped by the old planner underneath. Both right; `hear` is where the cap
  shows.
- **What did not work** (details in the notes): a longer sound window (four ticks:
  smoother, but later and blurrier); loudness per microphone behind the planner;
  every fixed squeeze of a flat feature list (the directions of largest variation,
  random directions, and the sign-and-bucket squeeze the fourth report suggested);
  learning which directions of such a list "move with me" (the body's own motion
  moves target and decoy alike, so it cannot tell them apart).
- **Weak spots.**
  1. "Where" assumes that something like a blob matters. Two things of one colour
     give a centre between them. Textures, edges and many objects need more: a coarse
     copy of the picture (built, switched off) or a real picture network (L55).
  2. A hidden target and a dark picture both read "where = 0", which is also what "on
     target" looks like. Only the "what" numbers tell them apart, and no brain is
     told so (L54).
  3. Fixed scales: pictures are assumed to have values around 1 and sound to be
     measured against full scale. A camera that delivers 0 to 255 would be read
     wrongly (L12).
  4. A port cannot say that an axis wraps around (the quadcopter's distance rays form
     a circle), what its sample rate is, or that its values can be negative (L56).
  5. Octaves and the two-tick window were chosen on the only sound life there is.
- **Which offered ideas were used.** From the fourth report: the plain power spectrum
  as the baseline for sound (it is beaten by octaves in relative form), the
  sign-and-bucket squeeze (a dead end here), L48 (not built: nothing in the layer
  learns).
- **Children.** 1.2.1 `eyes` (paused). Leaves L54 to L57; L12, L20 and L48 concern
  it too.

### 1.2.1 `eyes`: a frozen pretrained picture network in front of the brain (paused)

- **What it is.** The project owner's idea from the first day: do not train a vision
  model; put a ready-made picture network, trained elsewhere on photographs and
  frozen, in front of the brain and let the brain learn on top of it. A layer like
  `senses`, whose child it is: sound and small pictures keep the parent's formulas,
  and a colour picture large enough for a network goes through the early part of one
  small public network (SqueezeNet, ResNet-18 or MobileNet; the builder chooses),
  run in NumPy. The weights are a file in `lab/brains/weights/`, never trained and
  never tuned on the lab's lives. Rule 3 of the lab got an exception for exactly
  this.
- **The question.** A network answers with a few hundred feature maps. How does a
  brain that knows nothing about the world find the few that show where the thing is
  that matters? What 1.2 found out: the answer has to be taken as a grid, each map
  through the picture formula (where is it active, how much); only a few maps can be
  handed on, chosen by what predicts valence (L48); and every port has to be one
  quantity, because `steady` reads the length of a port. Three directions were given
  to the builder, none of them tested: choose the maps whose "where" predicts valence
  in the first minutes; learn one weighting over the maps against valence, then
  freeze it; compare what the maps show under the middle of the picture at good
  moments and at bad ones (the puck sits on the target exactly when it feels good).
- **The body.** `scene`, built by the lead for this branch (see "How branches are
  judged" and "Ideas about the test bench"): the tracker with a real colour picture,
  the target's look drawn anew for every life, and in `look_twin` a twin that differs
  from the target only by its pattern.
- **Controls, so that the result means something.** (1) The formula front end
  `senses` with `steady` inside, in the same lives. (2) The same network with random
  weights: what the pretraining adds beyond a stack of random filters. (3) The
  yardstick that no front end can beat: `steady` with the exact camera, +1.10 in the
  tracker. And a direct measurement that needs no life of 20 minutes: how well can
  the target's true offset be told from the numbers the layer hands on?
- **Targets (full length, 3 seeds, `steady` inside).** `look` final at least 0.6,
  every seed above 0.3, clearly above both controls. `look_twin` more than 0.1 above
  both controls. `see` and `hear` within 0.05 of `senses`. A tick in `scene` under
  about 20 ms. If pretrained weights do not beat random ones, that is a result too.
  At hand-in the lead runs three more seeds, whose target looks the builder has not
  seen.
- **Guesses to check** (the lead's). A network trained on photographs may say little
  about flat, drawn things 18 pixels wide. Early layers answer to every edge, the
  floor's tile joints included; late layers are coarse (a grid of 15 x 15 or 7 x 7)
  and "where" gets blunt. A twin lights up most of the maps the target lights up, so
  a centre of mass lands between the two (the parent's weak spot 1). And a choice of
  maps made in the first minutes is made while the brain behind it still flails and
  valence says little.
- **Files.** `lab/brains/eyes.py`, `lab/brains/weights/`, brief
  `briefs/1.2.1-eyes.md`, notes `branches/1.2.1-eyes.md`, scripts
  `branches/1.2.1-experiments/`, results `results/eyes.json` and
  `results/eyes-random.json`, the formula's baseline `results/senses-steady.json`.
- **The baseline** (the lead's run: the formula front end `senses` with `steady`
  inside, full length, 3 seeds, `results/senses-steady.json`). `look` final -0.16
  (per seed +0.25, -0.51, -0.22), `look_twin` -0.48 (-0.43, -0.50, -0.51). About -0.5
  is a puck that sits at a wall for the whole life; a puck that never moves would
  get 0. The centre of a colour over the whole picture points at the wrong thing or
  at the middle of the floor's colours, and the brain steers by it with full
  confidence: a "where" that is wrong costs more than no "where". So a real picture
  is beyond the formulas, which is what this body was built to show. It cost 19.7 ms
  per tick on a machine that was more than full (wall time, the world's drawing
  included), so `steady` behind seven ports is not cheap, and the guideline of 20 ms
  leaves a network little room. The builder was told not to let the guideline
  decide the design and to report both costs measured alone.
- **State on 20 December.** Early frozen SqueezeNet 1.1 maps improved
  steering on all six [paired trials](branches/1.2.1-eyes.md#how-well-did-it-drive)
  over matched random weights. Only the image features were pretrained.
  The half-length pilot belongs to an earlier revision. The formula
  comparison across six seeds is saved in `results/senses-steady-6seeds.json`
  (−0.17 and −0.45). Its scale is pooled over six seeds, so the first three
  numbers there differ slightly from the earlier table.

### 1.3 `reflex`: a learned reflex that holds the body (open; finished 19 December)

- **What it is.** A layer around any brain, organised like a flight controller or the
  spinal cord: a fast inner loop that the layer learns by itself holds the body
  steady, and the brain's commands ride on top as slow requests. How it learns, with
  no knowledge of the body:
  1. **Falls.** A fall is a stretch in which nearly every sense stops changing while
     it hurts about as much as anything ever has, ended by a sudden jump of the
     senses: the body was picked up and put back.
  2. **The pose to hold.** The senses that read alike at every rescue (level, not
     turning, not moving, the usual height). In the quadcopter 11 of its wires.
  3. **Its own experiments.** For half a second after each rescue it wiggles the
     motors itself. Only these ticks teach its model of what each motor does.
  4. **The loop.** From that model, the kind of controller an engineer would design
     by hand (a linear-quadratic regulator). It is switched on only where the model
     says the body cannot stay still by itself, and only if the loop is stable on
     paper.
  5. **Safety.** Its forecasts are checked every tick; when they keep failing (a motor
     wired backwards) it lets go and learns again.
- **Files.** `lab/brains/reflex.py`, brief `briefs/1.3-reflex.md`, notes
  `branches/1.3-reflex.md`, measuring scripts `branches/1.3-experiments/`, results
  `results/reflex.json`. To watch it: `uv run -m lab.watch reflex --world quad`.
- **Result (planner inside, full length, 3 seeds, the builder's run of eight lives).**

  | life | plain planner | with the reflex |
  |---|---|---|
  | `pilot` final | -0.34 | **+0.43** |
  | `course` final | -0.44 | **+0.48** |
  | flight score | 0.00 | **0.46** |
  | `cartpole` final | +0.55 | **+0.85** |
  | `drone` final | +0.38 | +0.30 (over six seeds 0.38 against 0.32: chance) |
  | `tracker`, `motor_flip`, `plug_motor` | | identical, to the last digit |
  | `arm` learn / final | +0.36 / +0.22 | +0.31 / +0.27 |

  **The whole bench** (the lead's run on 19 December; it reproduces the builder's
  eight lives exactly). The plain planner in brackets: competence 0.48 (0.43), speed
  0.49 (0.44), adaptation 0.23 (0.27), plug 0.51 (0.51), memory 0.12 (0.20), state
  0.00, senses 0.00, flight 0.46 (0.00); **overall 0.29 (0.23); exam 0.07 (0.03)**;
  rough 0.07 (0.07: it never acts there, see weak spot 1).
  Eight of the 18 standard lives are identical to the planner's to the last digit;
  in seven of them the layer never acted at all.

  **Not quite harmless where nothing falls.** Adaptation and memory are lower, from
  two lives: `arm_flip` (after_final -0.05 against +0.21) and `two_bodies` (a_back
  +0.12 against +0.38). Over six seeds the gaps shrink to what chance can explain
  (`arm_flip` after_final 0.11 against 0.18, `two_bodies` a_back 0.37 against 0.50,
  while single seeds move by 0.3 to 0.7 in both directions). But every mean leans the
  same way, and a cause is visible: weak spot 6.
- **Flight, measured directly** (last 10 minutes of 20, six lives). In the air 96.3 to
  100 % of the time, 0 to 2.2 crashes per minute; the plain planner: about 46 % and 32
  crashes per minute. It holds within 0.06 to 0.17 m/s and under 1 degree of tilt.
  The first 30 seconds of unbroken flight come 16 to 67 seconds after birth. One seed
  misses the crash target (fewer than one in two minutes): slow drifts into the same
  wall.
- **Cost.** The layer adds 0.16 ms per tick (a refit every 2 s takes up to 15 ms once).
- **Against the targets.** Met: flight (hovering), safe after a reversed motor or a
  weak rotor (noticed every time, at the price of one or two rough minutes), cost.
  Nearly met: harmless in bodies that need no reflex (its loop never switches on
  there, but its motor trials disturb a little: weak spot 6). Missed: the crash
  target on one `pilot` seed; `drone` by 0.03 on the three bench seeds.
  **Not achieved: going to the ball, and independence from the simulator's habits.**
- **Lesson.** A body-free reflex can be learned in a minute from falling and being
  picked up, and it turns an unflyable body into a quiet one. Three findings decide
  what comes next:
  1. **Only its own experiments may teach it.** Learning from ticks in which the brain
     above was driving, or in which the loop itself was holding, gave a confident and
     wrong model (81.5 % in the air and 11 crashes per minute, against 99.9 % and
     0.08). Where the commands follow the senses, the effect of a motor cannot be
     told from the effect of the situation.
  2. **A held body is not yet a steerable body.** Requests are averaged over a second,
     scaled down and then resisted by the loop like a spring: a full request moves
     the body at about 0.1 m/s. Stronger or unaveraged requests bring the crashes
     back.
  3. **The planner on top does not go to the ball, and not for the reason expected.**
     In six 20-minute lives no ball was reached. The planner is not undecided (its
     plan scores are 3.7 to 86 of its temperature units apart); it decides sharply in
     directions that do not lead to the target. Why is not measured.
- **Predictions checked.** The fourth report expected "it hovers and then stalls near
  0.3, because the planner's fixed temperature cannot see 0.05 of valence per metre".
  The stall is right, the hover is worth more (0.46), the reason is wrong (see 3).
- **What did not work** (details in the notes): learning from the planner's ticks or
  from held ticks; "hold still" as a cost on change alone, without a pose to return
  to (the body stays level and drifts into walls: the test of the stillness drive in
  L14); trying the motors after every fall while a loop holds; recognising a fall by
  pain in place of stillness (finds falls under noise, but also "falls" in bodies
  that never fall).
- **Weak spots.**
  1. It needs the simulator's exactness. With sensor noise of 0.001 it never sees a
     fall and learns nothing; with a rescue that is never quite the same it never
     finds a pose. A real robot has both. Confirmed on the bench: in `rough_pilot` it
     counts no fall in 20 minutes and the quadcopter ends at -0.22, where `pilot`
     ends at +0.43. (Leaf L50.)
  2. A loop under which the body keeps falling, but which forecasts well, is never
     questioned. (In 1.3.1.)
  3. The target's height can stay in the pose, and the body then follows the target
     up and down. (In 1.3.1.)
  4. It holds a pose, not a place: most late crashes are slow drifts into a wall.
     (Leaf L51.)
  5. The first minute is rough: 8 to 26 crashes before the first loop.
  6. Where it never finds a pose it never stops looking. Its question "is my loop
     needed here" then stays unanswered, so for the whole life every still stretch in
     pain counts as a fall and starts half a second of motor trials: 3 per life in
     the arm, 7 in `see`, 23 in the forager, 40 in `blink`, 176 in `rule_swap` (2.9 %
     of all ticks there). Found in the lead's whole-bench run; of the builder's eight
     lives only the arm shows it. (In 1.3.1.)
- **Which offered ideas were used.** L37 (the pose from what is alike when a pain
  ends): yes, with a range test in place of a variance. L14 (stillness): tested, a
  dead end by itself. L38 (flight school), L49 (babble as hard as you survive), L15
  (motor groups): not built; L49 and L15 are leads for 1.3.1.
- **Children.** 1.3.1. Leaves L50 to L53.

### 1.3.1 `reflex2`: a held body that goes where it is asked (paused)

- **What it is.** The reflex, changed so that a request is carried out by the loop and
  not resisted by it: a steady request gives a steady movement in proportion, and the
  body stops when the request stops. Then a measurement: which brain on top flies to
  the ball?
- **Ingredients.**
  1. Requests as set-points. The lead's suggestion: the reflex's own model already
     says which poses can be held with a constant command (in a quadcopter probably:
     drifting one way with a matching tilt, drifting the other way, turning, another
     height). Each request channel picks one of them. That gives the brain above
     "speed, turn, height" without the layer knowing those words (L15, and how real
     flight controllers take commands).
  2. Reach that is earned (from L49): how far a full request may move the body starts
     small, grows while the body stays up, and shrinks at every fall. A brain that
     steers into walls ends up hovering, so the parent's score cannot be lost. And a
     loop that the body keeps falling under with no request is questioned (the
     parent's weak spot 2).
  3. Three brains on top, counted in `pilot` and `course`: `tumble` (if even this
     reaches balls, the body can be steered by valence alone), the plain planner, and
     `steady` once it is handed in.
  4. If time is left: the target's height in the pose; no turning and no drift when
     nothing is asked.
- **Two guesses to check** (the lead's). The planner looks half a second ahead, but a
  request that is averaged over a second and then resisted shows in the senses after
  the plan has ended: the planner cannot learn or plan what it cannot see within its
  horizon. And the old planner's valence model cannot express "distance to the
  target", which needs all wires of the target port together; `steady` can.
- **Targets (full length, 3 seeds).** A full request held for 2 s moves the body at
  0.5 m/s or more, the same way each time, in every direction of space, and the body
  is slower than 0.1 m/s again 2 s after it ends. With `tumble` inside: balls reached
  in every `pilot` life and a flight score more than 0.05 above the hover's 0.46.
  With the planner inside: `pilot` and `course` not more than 0.05 below the parent.
  `cartpole` at least 0.80; `drone`, `tracker`, `arm`, `plug_motor`, `motor_flip` not
  more than 0.05 below the plain planner. The safety tests of the parent still pass.
  The layer adds well under 1 ms per tick.
- **Left out on purpose.** Noisy senses and an inexact rescue (L50). The life that
  scores them (`rough_pilot`) was added after this branch had started; L50 stays a
  branch of its own.
- **Files.** `lab/brains/reflex2.py`, brief `briefs/1.3.1-reflex2.md`, notes
  `branches/1.3.1-reflex2.md`, scripts `branches/1.3.1-experiments/`, results
  `results/reflex2.json`, `results/reflex2-tumble.json`, `results/reflex2-steady.json`.
- **State on 20 December.** The three previous runs survived the stop.
  The two-room flight mean was 0.47 with the planner, 0.41 with `steady` and
  0.59 with `tumble`. The [builder's checks](branches/1.3.1-reflex2.md)
  found that the planner reached no balls. A hover alone earns some credit
  here. The recovery study remains incomplete.

### 1.4 `belief`: its own estimate of the senses (handed in 19 December)

- **What it is.** A layer around any brain that hands it a belief in place of raw
  readings: an estimate of every sense, moved forward with a small model of how the
  senses change, and corrected by a reading only as far as that reading deserves. The
  heart of it is a learned judgement of what a reading is worth right now: precise or
  noisy, fresh or held, alive or dead. Three variants were proposed (Opus P2, Astra
  P3, Neon P2); the idea itself is the Kalman filter. The hard part here is that the
  layer does not know its sensors.
- **Where it sits.** Innermost, directly around the core: `senses` around `reflex`
  around `belief` around the core. The reflex needs the readings as they are (see
  "After level 2" above); only the core needs the belief.
- **Must hold.** Where every reading is precise and fresh it is close to invisible:
  `tracker` and `junk` within 0.03 of the brain inside it.
- **Targets (full length, 3 seeds; they count with `steady` inside once that is handed
  in).** `blink`: hidden at least 0.4, visible at least 0.7. `plug_sensor`: before at
  least 0.3, gain not lower than the core's. `lose_sensor`: after at least 0.3.
  `cartpole`, `arm`, `drone`: not more than 0.05 below the core alone. `rough_drone`,
  `rough_arm`, `rough_cartpole`: clearly above the core alone. It stacks: `pilot`
  with the reflex around it and `see` with `senses` around it lose not more than
  0.05. The layer adds well under 1 ms per tick.
- **Measured directly as well.** While the target is hidden, or with the noisy sonar
  alone: how close is the belief to the truth, compared with the raw reading? This
  number needs no core, so the builder steers by it until `steady` is handed in.
- **Files.** `lab/brains/belief.py`, brief `briefs/1.4-belief.md`, notes
  `branches/1.4-belief.md`, scripts `branches/1.4-experiments/`, results
  `results/belief.json` and `results/belief-steady.json`.
- **What helped.** The filter learned to distinguish fresh readings from old
  copies. On a slow sonar, repeating the last sample can teach the wrong motion.
  Between samples the layer now carries its estimate forward. If a port fails,
  it can borrow a reading from a previously correlated port. Precise fresh
  readings usually pass through unchanged. The model still learns inaccurate
  motion on fast noisy wires and leaves the delay in place.
- **Evidence.** Full length, seeds 0–2 in
  [the hand-in](results/belief-steady-builder.json) and the [branch notes](branches/1.4-belief.md).
  The independent whole-bench run is paused. Both columns use `steady`.

| Measurement | Bare core | With belief |
|---|---:|---:|
| Sonar alone before a camera arrives | −0.50 | +0.49 |
| After the camera fails | −0.37 | +0.40 |
| Hidden target | +0.18 | +0.31 |
| Blink, all ticks in the last ten minutes | +0.22 | +0.34 |
| Noisy drone | +0.02 | +0.01 |
| Noisy arm | +0.06 | +0.12 |
| Noisy cartpole | +0.37 | +0.35 |

The fourth report expected the bigger gain with the hidden target. The sonar
improved most. During hides the three outcomes were 0.05, 0.67 and 0.20. The
mean misses the 0.40 target. The 0.16 rough score of the builder's file covers
only three lives and cannot be compared directly to a four-life score. A
near-perfect result on one previously bad cartpole seed warrants a check on
other seeds. The old field called `visible` actually includes hidden ticks.

### 2 `reinforcer`: trial and error with a dopamine signal (open)

- **What it is.** A streaming actor-critic: it learns from valence alone, with no
  model of the body and no planning. The situation is represented by a large sparse
  random layer.
- **Files.** `lab/brains/reinforcer.py`, notes `branches/2-reinforcer.md`,
  `results/reinforcer.json`.
- **Scores (current bench).** competence 0.22, speed 0.12, adaptation 0.02, plug 0.51,
  memory 0.45, state 0.11, senses 0.00, flight 0.00; overall 0.18; rough 0.03; exam
  0.16. It costs 0.1 to 0.4 ms per tick, ten times less than the planner.
- **Lesson.** Cheap and robust, and it keeps bodies apart in memory (separate weights
  per port). But it is far too slow: after 20 minutes only the easiest body is
  learned.
- **New since the idea reports were written.** In the exam it beats the planner, 0.16
  to 0.03: it copes with the tracker whose senses are noisy and late, and learns the
  boat a little. The reports that advised closing it did not have this number.
- **What round 2 found.** Its 1280 nonlinear cells learn about 200 times slower than
  its plain inputs and carry almost no weight after 20 minutes, so in effect it is a
  linear brain. Learning from random wiggles alone carries about a hundredth of the
  information per tick that a model of the body gets. After a motor is reversed it
  drives into the wall, where the learning signal vanishes, and never comes back.
- **Verdicts of the idea reports.** Opus: close as a root and move its good parts into
  the planner. Astra: merge into the planner. Neon: one last child with a pass mark.
  Fable: merge into the planner; what carries over is crediting only the fresh part
  of smooth noise, separate weights per port, valence as an input, and the actor as a
  cheap habit.
- **From the fourth report.** After a motor is reversed the old wiring is not
  destroyed (53 to 96 % of the weight is still there at the flip back). The learner
  starves: far from the target the valence is flat, and without valence differences
  it relearns only 4 to 47 % of one weight in 10 minutes.
- **Children.** 2.1. Leaves L26 to L28. Its proven parts (separate weights per port,
  the careful learner, a value function) are candidates for the planner line either
  way (L8).

### 2.1 `reinforcer2`: the repaired learner with a one-step model (parked)

- **What it is.** One attempt at repair. Candidates, in the order to try them: step
  sizes per group of inputs, so that the sparse cells actually learn (Neon R1, Opus
  R4); a small one-step model of what each motor does to each sense, with the critic's
  gradient passed through it to the actor (Neon R2, Opus R3), while learning from
  wiggles stays beside it for events a one-step model cannot see. If time is left:
  credit the wiggle only where it is fresh (Astra R1); help for the forager's rare
  bites (Astra R2, R3); a small learned memory (Neon R3); fake junk wires as a ruler
  for noise (Neon R4); a scale per port fixed at birth (Opus R1). No planning by
  imagined futures: that is branch 1.
- **Pass mark.** The mean of the six original scores (competence, speed, adaptation,
  plug, memory, state) reaches 0.40. The parent is at 0.24, the planner at about 0.31.
  It has to keep what the parent is good at: memory (0.45), plug (0.51), a cost under
  about 1 ms per tick. If it misses the mark, the branch is closed and its notes are
  the product.
- **Files.** `lab/brains/reinforcer2.py` (half built: 604 lines, runs, never
  measured), brief `briefs/2.1-reinforcer2.md`.
- **State.** Started twice, stopped twice after a few minutes. Parked. The fourth
  report adds three candidates (L41 pink babble, L42 try on a different self, L43 feel
  the differences) and expects the branch to miss its pass mark.

### 3 `spiker`: the living spiking network as the core (open)

- **What it is.** The project owner's own spiking network (`network.py`: leaky
  integrate-and-fire neurons with spike-timing plasticity and homeostasis), unchanged
  and alive, as the middle of the brain. Senses are injected as currents; a critic and
  a motor readout learn from its filtered spikes.
- **Files.** `lab/brains/spiker.py`, notes `branches/3-spiker.md`,
  `results/spiker.json`, and the comparisons `results/spiker-nocore.json` (the same
  learner without the network) and `results/spiker-plastic.json`.
- **Scores (current bench).** 0.00 on all eight scores, 0.00 on the rough lives and
  0.00 in the exam: no life ends above the zero line. (The 14 older lives are from
  the level-1 run, the others were measured on 19 December.) The same learner without
  the network also scored 0.00 on the earlier bench. It costs 5 to 13 ms per tick in
  the small bodies and 24 to 36 ms with pictures, sound or the quadcopter (measured
  on a busy machine), where the limit is 5 to 10.
- **Lesson.** The core hands on a noisy copy of its input and mixes nothing, and the
  learner on top learned from it in no body.
- **What round 2 found.** Two separate failures, so level 1 does not yet show what a
  repaired version can do. The core is driven by its own injected noise, about 50
  times stronger than what a neuron hears from its neighbours, so signals do not
  travel through it. And the learner on top has four defects of its own, which is why
  it failed without the core too. Neon tried a quieter, more strongly coupled core:
  better, but still worse than using the senses directly.
- **Verdicts of the idea reports.** All four: close it as the core of the brain, after
  one cheap and fair test. The roles they still see: source of exploration (three of
  them) and sense organ for fast signals such as sound (Fable). Fable adds that on
  real hardware the answer may differ: event cameras and neuromorphic chips deliver
  spikes natively, and then a spiking front end is the natural adapter.
- **From the fourth report (measured).** The living core holds less of the recent
  past than a plain filter: a linear decoder recovers a sense reading of up to 5 ticks
  ago with a summed R² of 1.15 from the 500 spike traces, and of 1.86 from the senses
  plus two leaky averages per channel, at a twentieth of the cost.
- **Children.** 3.1. Leaves L29 to L32.

### 3.1 `spiker2`: the spiking network's last fair test (parked)

- **What it is.** With the reinforcer's proven learner in place of the broken one,
  does the living network add anything measurable, in any of three roles? Each role
  has a matched control that differs in nothing else.
  - A. **Features**: the learner sees the senses directly and, beside them, features
    from the network. Controls: no network; noise features of the same number,
    sparseness and statistics.
  - B. **Memory**: a quieter, clustered network (Neon S2, Opus S2), or reading how hard
    a neuron has become to excite (Astra S2). First measured directly: can a hidden
    target be decoded from the network better than from a plain running average of
    the senses? Only then behaviour in `blink`.
  - C. **Exploration**, turned round (Neon S3, Opus S3): the senses bypass the network,
    and the network produces the exploratory movements for a host brain. Control:
    plain filtered noise of the same strength and smoothness.
- **Verdict rule.** A gain counts only if it is clearly larger than the spread between
  seeds against the matched control. Either a role in which the network earns its
  place, or a closing note with exactly what was tried and what a spiking network
  would need to be like for the answer to change.
- **Files.** `lab/brains/spiker2.py` (half built: 289 lines, runs, never measured),
  brief `briefs/3.1-spiker2.md`. `network.py` itself is never edited.
- **Added from the fourth report.** Two deciding experiments of minutes come first:
  the memory function of a redesigned core, which must exceed 1.86 (two leaky averages
  per channel) or the memory role is closed; and `hear` with three front ends before
  the same learner (the plain power spectrum, non-spiking resonators, a spiking
  cochlea, L44), where the spiking one must be at least equal. Two more controls: two
  leaky averages per channel for role B, pink noise for role C.
- **State.** Started twice, stopped twice after a few minutes. Parked.

## Ideas that were not chosen (the leaves)

This list preserves the original proposals and the reasons given at the
time. Some ideas later entered a branch. See [the current priorities](#where-things-stand)
for the decisions that supersede these plans.

Codes say who proposed each idea.
"Opus 6" is idea 6 of that model's round-1 list; "Opus P3" is planner idea 3 of its
round-2 report (P = planner, R = reinforcer, S = spiker); letters D to Q are the
families of `round-1/evaluation.md`; F1 to F11 the families of
`round-2/evaluation.md`. "Wish" is an item of a builder's own list of next ideas in
its branch notes.

### On the planner line (branch 1)

**Building on `steady` (they change the same models; `steady` was handed in on 19
December):**

- **L1. A shelf of body models.** Keep several models of "the body I am in". The one
  that predicts the present best is in charge and is the only one that learns; when
  nothing fits, a new one is born. Going back to an old body is a switch, not a
  relearning. *From:* family D (Opus 6, Neon 8, Astra 3, Fable 2), Opus P3, Neon P3,
  Astra P5 (store everything needed to resume control: scales, offsets, uncertainty),
  F7. *Moves:* memory, adaptation. *Risks:* the birth rule (too eager and one body
  splits into many models, too slow and the old body is overwritten first); several
  models cost several times the computing.
- **L2. Try the old wiring first.** Before relearning, test whether the known model
  with one motor reversed or two swapped explains the surprise. A test of seconds
  where relearning takes minutes. *From:* Astra P4, Neon P6 (wild: a small fast "motor
  matrix" on top of a slow body model, with mirrored twins tried in parallel), F7.
  *Moves:* `motor_flip`, `arm_flip`.
- **L3. Two-speed memory with sleep and replay.** A fast memory for today and a slow
  one that is consolidated while rehearsing old and new together. *From:* family H
  (Opus 4; Opus 10, wild: dream of a damaged body and practise adapting), Opus P5.
  *Needs:* L1 first, because replay has to know which body a memory belongs to.
- **L4. Valence for what just happened.** Predict valence from what I saw and what I
  did, not from the next state: the food vanishes the moment it is eaten. *From:*
  planner wish 4, Opus P4, Neon P4, Astra R3 (keep the cue before a bite), family K
  (Astra 9, wild: the value of things that disappear; Astra 10, successor features),
  F8. *Moves:* `forager`, `rule_swap`, both at zero today.
- **L5. Curiosity.** A small bonus for plans that go where the model is still unsure,
  fading where there is nothing to learn. *From:* family G (Neon 5, a committee of
  models that disagree; Neon 4, prediction error in a learned summary space), Opus P4,
  Neon P4, Astra R2 (hold a movement long enough to meet something), F8. *Risk:* a
  sensor of pure noise is "interesting" forever.
- **L6. Seeing further ahead.** Imagine the later part of a plan in coarser steps, so
  that the same effort looks 2 seconds ahead instead of half a second. *From:* planner
  wish 3, Opus P8 (wild: "time stretched"), Neon P5, F9. *Moves:* `drone`, `cartpole`,
  flight.
- **L7. A cautious value for "where this leads".** A learned estimate of the future
  beyond the end of a plan, damped where the model is unsure. *From:* planner wish 3,
  Neon P5, F9. *Warning:* level 1 tried a value and it made things worse (0.52 to
  0.34); Neon's explanation is that it inherited the valence model's defect, fifty
  times amplified.
- **L8. Habits: plan when unsure, act from habit when sure.** The planner's own good
  moves are stored as a fast habit (the reinforcer's learner), which takes over where
  it is reliable and gives the planner a better starting point. *From:* Opus R2 (the
  actor learns from the planner), Neon's flight route (stage 3), F10. This is how
  branch 2's proven parts would join the trunk.
- **L9. Sharper plans.** Two or three rounds of refining the sampled plans per tick,
  and one candidate plan that follows the slope of the valence through the model.
  *From:* planner wish 5, Neon's flight route.

**Alternatives and fallbacks:**

- **L10. Flight inside the planner.** The rival of branch 1.3: learn only from ticks in
  the air, with a memory of the last commands (the rotors answer 60 ms late); a value
  that learns "a crash is coming" and a longer look ahead; plans sampled around a
  stored habit; products of two senses, picked by how much they explain the model's
  error, for "spin becomes tilt". *From:* Neon's flight route (four stages), Opus's
  flight list. *Why not now:* it collides with 1.3 (both want to be what keeps the
  body up), and only the reflex has a measured result. The fallback if 1.3 stalls.
- **L11. Forget faster after a surprise.** Speed up learning for a few seconds when the
  model's error jumps. *From:* planner wish 2, family F (Opus 5, neuromodulators;
  Fable 6, "glial tide"). *Why not:* it collides with L1: it would erase the old body
  just before the shelf could store it. Only if L1 fails.
- **L12. A scale per port, fixed once at birth.** So that the brain is not limited to
  bodies whose numbers are about 1, without the drift that sank the running
  normalisation in level 1. *From:* planner wish 6, Opus R1. Small; fits any core.
  *Also asked for by 1.2* (its next idea 3), for pictures and sound: the usual
  brightness or loudness over the first seconds of a port's life, then frozen, so
  that a camera that delivers 0 to 255 or a quiet microphone works without anybody's
  convention.
- **L13. Motor tags.** Each motor hums a faint private signature; by listening for it
  in the senses the brain knows which motor moves what. *From:* family E (Opus 9, Neon
  9, Astra 2, Fable 1: all four models, three as their wild idea). *Why not built:*
  the planner's model already relearns a reversed motor within seconds, and Fable's
  own test showed that the fast detector fails with a little sensor noise. It may
  return as the probe signal for L2.
- **L14. Drives that act before any valence.** Prefer states in which my next actions
  make the most difference to what I sense (family P, Fable 7); or prefer stillness
  first (Opus P7, wild). A fallen pole offers no options, a balanced one the most.
  *Measured in 1.3:* stillness alone, as a cost on change with no pose to return to,
  keeps the quadcopter level but lets it drift into walls. The other half (keep your
  options open) is untested.
- **L15. Move the motors in learned groups.** Explore in combinations of motors found
  from the learned body model, not motor by motor (for a quadcopter: all up, roll,
  pitch, turn). *From:* Opus P6. Not built in 1.3. *Status:* the lead for the
  set-points of 1.3.1.
- **L16. A diary.** Store every moment; to act, look up the most similar ones and fit
  a tiny model to them. Nothing is overwritten, so nothing is forgotten. *From:*
  family N (Fable 9). The rival of L1 for the memory score. *Risks:* poor in high
  dimensions, cost grows with age.
- **L17. Neurons that each predict the stream.** Every neuron predicts the target
  itself and is corrected on the spot; the situation selects which of its weight sets
  is used. A possible replacement for the planner's body model, with resistance to
  forgetting built in. *From:* family O (Fable 4).
- **L18. A bus for ports.** Every wire becomes a token with a learned identity, and
  attention pools any number of them into a workspace of fixed size. *From:* family J
  (Opus 7, Neon 7, Fable 3 with hypervectors). *Why not now:* fixed front ends (1.2)
  are the simpler answer; it returns when sensors get large and many.
- **L19. Memory cores.** Recurrent units that can be trained exactly online (Neon 3),
  liquid units with synapses on three time scales (Neon 6), a ring of neurons for
  cyclic quantities like the fly's compass (Astra 6), a reservoir with stored patterns
  (Fable 5). *From:* family I. For the `state` score. The belief layer (1.4) is the
  chosen answer; Neon 3 is also an optional part of 2.1.
- **L20. A front end that learns.** A compressor that learns which directions of a
  picture or sound matter (Neon's port encoder), or a pool of candidate features from
  which experience keeps the ones that help prediction (Astra P8). *Why not now:* 1.2
  is told to prefer fixed transforms, because anything that keeps adapting changes the
  meaning of its outputs under the brain behind it. *Measured in 1.2:* fixed
  transforms were enough for `see` and `hear`. One learning variant was tested and
  dropped: keeping the directions of a feature list that "move with me" does not
  separate objects, because the body's own motion moves target and decoy alike.
- **L21. Ports that say how fresh and how sure they are.** Every reading comes with a
  time stamp, a validity flag and an uncertainty. *From:* Astra's sensory interface.
  *Why not:* it changes the interface of every body, and the belief layer (1.4) is
  meant to find these things out by itself. It may matter on real hardware.

**Parked from round 1:**

- **L22. Small-animal tricks.** Keep going while things improve and turn when they get
  worse, like a worm (Astra 5); a bank of spinal rhythms to blend (Astra 7); a dying
  sensor teaches a movement that replaces it (Astra 8, wild). *From:* family L. No
  body in the bench walks yet.
- **L23. A market of tiny policies.** 128 small "firms" bet on actions and are paid in
  valence; broke ones sleep until their body returns. *From:* family M (Neon 10,
  wild). Credit through a market is about ten times slower than gradients.
- **L24. Evolve the learning rule.** Search for a local learning rule on thousands of
  random toy bodies. *From:* family Q (Fable 8). Days of computing, and strictly it is
  a training phase. A cheap variant stays possible: evolve only a handful of constants
  of another idea.
- **L25. Left out by Fable on purpose.** Valence as noise injected into the spiking
  network (the evidence stops at toy tasks), and plain spike-timing plasticity as the
  learner (the negative result in this repository already answers it).

### On the reinforcer line (branch 2)

What 2.1 holds is listed in its section above. Beyond that:

- **L26. Learn the size and the time scale of exploration per motor.** The tracker
  wants large and quick wiggles, the cartpole small ones, the forager slow drifts.
  *From:* reinforcer wish 2.
- **L27. More valence in the critic's inputs.** A trace of valence and of its change,
  and a second critic that looks less far ahead. *From:* reinforcer wish 3. Valence as
  an input was the largest single gain in level 1, but round 2 suspects it works as a
  shortcut in the tracker.
- **L28. Average the evidence before moving the actor.** Collect "this wiggle helped"
  on a slower time scale, for less noise than raw steps. *From:* reinforcer wish 4.

### On the spiker line (branch 3)

What 3.1 holds is listed in its section above. Beyond that:

- **L29. Spikes as a change alarm.** The network flags unexpected combinations of
  senses while a simpler controller keeps driving. *From:* Astra S3. Not one of the
  three roles in 3.1.
- **L30. Protect the input stage from homeostasis.** With plasticity on, steady inputs
  are erased within a second; freezing or slowing the threshold adaptation of the
  neurons that receive input should keep them. *From:* spiker wish 4, part of Neon S2.
- **L31. A fully spiking actor, and dopamine-gated plasticity inside the core.** Only
  worth it once a plain readout can learn from the core. *From:* spiker wish 5.
- **L32. Neuron pools as the readout.** Read the mean of 10 to 20 neurons in place of
  500 single ones, to average the noise away. *From:* spiker wish 1, Opus S2. It may
  end up inside 3.1 (role B).

### From the fourth round-2 report (Fable 5.2)

Added on 19 December. Codes are the report's own.

On the planner line (branch 1):

- **L33. Two-speed memory inside the learner.** Two sets of weights on the same
  features: a slow one that never forgets and that only repeated evidence moves, and
  a fast one for today's surprises that leaks back to zero when nothing excites it.
  Quiet times no longer erase old knowledge. *From:* Fable P1. *Status:* 1.1 chose a
  simpler anti-drift rule with one set of weights (ridge forgetting), and its result
  shows what that cannot do: `steady` relearns a reversed motor within 10 s and keeps
  nothing of the old wiring. Its builder's advice for this leaf: keep the two copies
  and put the ridge prior on the fast one. At level 3 the slow copy is what a shelf
  of body models (L1) would store. Not the same as L3, which is about rehearsing
  memories. *Risk:* a real change of what feels good lives in the fast copy only and
  fades.
- **L34. One-way muscles.** The model treats "push" and "pull" on a motor as two
  separate things. Pushing against a wall then teaches only "pushing does nothing
  here", and the way back stays known. *From:* Fable P2. No earlier family repaired
  this. *Status:* **built in 1.1** as its fourth ingredient. It frees two of three
  `blink` seeds (visible -0.32 to +0.22), lifts the arm from 0.82 to 0.87 and harms
  nothing that was measured. It does nothing for the sonar phases. *Cost:* twice the
  motor features, 0.20 ms per tick.
- **L35. Run and tumble.** When all plans look alike, stop asking the model: hold one
  command, keep it while valence improves, pick another when it worsens, as a
  bacterium does. An exit from the trap that needs no model, and long straight runs
  for the forager. *From:* Fable P3; Astra 5 of round 1 (see L22). *Status:* built
  into 1.1 and switched off there. Inside the core it frees `blink` but takes over in
  the seconds after a motor flip, where planning recovers by itself: it holds a full
  command, the puck ends far from the target where valence is flat, and the rule
  never lets go (`motor_flip` back 0.56 to -0.30, drone 0.95 to 0.79). Waiting 5 s
  before it starts removes the harm and the help. What is left of the idea: L59, and
  the test on top of a held body (1.3.1). *Risk:* a held command crashes an unstable
  body; flat or noisy valence makes it a random walk. *Measured alone* (the reference
  brain
  `tumble`, 0.1): zero in every raw body at every command size. A held command is a
  force there, and far from the target the valence is flat, so the risk named here
  is what happens. It can still work where a command means a steady movement (on top
  of a held body, 1.3.1) and inside a brain that knows what its commands do.
- **L36. Hindsight valence.** Besides "how good is this moment" learn "how good were
  the two seconds after moments like this", from what really happened, and add it at
  the end of every imagined plan. A longer look ahead without the bootstrapping that
  sank the value in level 1 (see L7), and the same regression gives credit to the
  senses before a bite (L4) and a warning before a crash. *From:* Fable P4. *Risk:* it
  describes the brain's own past behaviour: while it behaves badly, everything looks
  bad.
- **L37. Home is where the pain stopped.** Remember what the senses looked like each
  time a pain ended, find what those moments have in common (a small variance), and
  treat that as a place to return to: a goal before any reward exists. *From:* Fable
  P5 (wild); the same idea as Astra P6, found independently. *Status:* built in 1.3,
  with "the whole range of readings is small" in place of a variance. The variance is
  what L50 needs.
- **L38. Flight school.** Every crash ends a short flight. Try slightly different
  reflex strengths on each flight and keep those that stayed up longer: evolution
  inside one life. *From:* Fable P6. *Status:* offered to 1.3 and not built there; its
  builder ranks it fifth among its next ideas.
- **L39. The plan market.** Several small controllers (the planner, the reflex, run
  and tumble, the reinforcer's habit, "do nothing") each offer a command and a promise
  of how good the next half second will be. The richest credible bidder acts and is
  fined by how far its promise missed. *From:* Fable P7 (wild). It would be the one
  arbiter of the stack: after a motor reversal the reflex's promises fail and it
  loses control within a second, and "act from habit when sure" (L8) gets a
  definition of "sure". *Risk:* late effects are credited to whoever is in charge at
  the time.
- **L40. Echo lines.** Every sense and every motor command leaves three fading echoes
  (0.1 s, 0.4 s, 1.6 s) that the models read too, so they know what was commanded and
  seen a moment ago. For motors that answer late, dead time and senses that arrive
  late. *From:* Fable P8; Neon's motor-lag memory is the same thought. Measured: the
  senses plus two echoes per channel hold more of the past than the 500-neuron
  spiking core. *Why it matters:* late and noisy senses are where the exam showed the
  planner at its worst. *Needs:* the anti-drift rule first, because echoes nearly
  copy their source when things move slowly; `steady` has it since 19 December, so
  this leaf was tried in 1.1.1. *Measured by:* the `rough` lives, since 19 December. The belief layer (1.4) attacks the same lives from outside the core;
  whichever of the two is built second has to show what it adds to the first.
  *Evidence that it is needed:* motors that follow a command with a lag of a tenth of
  a second, with nothing else wrong, take the old planner from +0.38 to +0.11 in the
  drone, and no layer outside the core can repair that.
- **L48. A front end that learns carefully.** Compress a port's features by what
  matters, not by what varies: keep the directions that predict valence and what my
  own motors influence, so that a decoy drops out without anybody naming it. Adapt
  only in the first one or two minutes after a port is attached, then freeze, and
  reopen only after lasting surprise. *From:* Fable Part 4. Its answer to the risk of
  L20. *Status:* 1.2 built the fixed part. Its builder names it as the way to pick
  the few useful feature maps of a real picture network, and found that "what my
  motors influence" is not enough by itself: valence has to break the tie between a
  target and a decoy. It is now part of the question of branch 1.2.1.
- **L49. Babble as hard as you survive.** The size of exploration shrinks at every
  crash (times 0.8) and grows with every second without one (times 1.01). *From:*
  Fable Part 4 and R1. *Status:* not built in 1.3, which averaged the brain's requests
  instead. In 1.3.1 it returns in another form: the reach of a request is earned by
  staying up.

On the reinforcer line (branch 2):

- **L41. Pink babble.** Exploration noise on all time scales at once, fast twitches
  and slow drifts equally strong, in place of one hand-tuned kind of wiggling; credit
  goes to the fresh part only. *From:* Fable R1. An answer to L26. *Risk:* the slow
  parts carry the body to the walls.
- **L42. Try on a different self.** Do not shake the motors: shake the wiring a little
  for a second or two, and keep the change if life went better than expected. For
  bodies that punish motor noise (the cartpole). *From:* Fable R2.
- **L43. Feel the differences.** Constant pain stops being news: rescale valence by
  its recent level and spread, so that "slightly less bad" feels like something. For
  every part that learns from valence alone. *From:* Fable R3. *Risk:* a changing
  gain is a changing reward; truly flat valence becomes amplified noise.

On the spiker line (branch 3):

- **L44. A spiking cochlea.** Per microphone, eight neurons that each ring at one
  pitch and fire when it is present. Sound is where spikes are the natural tool.
  *From:* Fable S1. It is one of the two deciding experiments of 3.1, against the
  plain power spectrum, which does the same in three lines.
- **L45. Detectors that compete.** Spiking neurons that silence each other, and
  strengthen the inputs that made them fire, each end up owning one recurring pattern:
  an eye that grows its own "blob here" cells without a teacher. *From:* Fable S2.
  Waits for the two deciding experiments.
- **L46. Memory by design.** Groups of neurons that keep each other active, thresholds
  that tire on several time scales, and no homeostasis on the neurons that receive
  input. *From:* Fable S3 (with L30 and L32). Part of 3.1, role B. Fable's own
  estimate: it reaches two leaky averages at 30 times their cost, no more.
- **L47. The noise organ.** Stop asking the network to understand the world and let
  it be the brain's restlessness: without sense input, held at the edge between dying
  out and running away, it produces babble with structure, and babble that preceded
  better-than-expected moments becomes more likely. *From:* Fable S4 (wild), close to
  Neon S3 and Opus S3. Part of 3.1, role C. *Risk:* six lines of pink noise do as
  well; then the organ is decoration.

### From the level-2 builds

Added on 19 December, from the notes of branches 1.3 (L50 to L53) and 1.2 (L54 to
L57) and the lead's reading of them.

- **L50. A reflex for a real robot's senses.** The reflex of 1.3 needs exact stillness
  to see a fall and an exact pose after a rescue. Wanted: a sign of a fall that
  survives noise (pain that ends abruptly together with a jump of the senses; or
  senses that stop trending, the change over ten ticks being no bigger than over one),
  a model fitted on changes over several ticks, and the pose taken from the variance
  of what reads alike at rescues, measured against the spread over the whole life (L37
  as Fable wrote it). *From:* 1.3's weak spot 1 and its next idea 1. *Evidence:* with
  noise of 0.001, pain in place of stillness finds the falls again, but the fitted
  model is then too poor on two of three seeds (skill 0.71 against 0.99), and it also
  sees "falls" in bodies that never fall. *Status:* the life that scores it exists
  since the afternoon of 19 December (`rough_pilot`: the reflex of 1.3 ends at -0.22
  there, with no fall noticed, against +0.43 in `pilot`). It came after 1.3.1 had
  started, so this stays a branch of its own and a candidate for the next free place.
  The builder's measuring script: `branches/1.3-experiments/rough.py`.
- **L51. Hold a place, not only a pose.** Add to what the loop holds a position the
  layer makes itself (the running sum of the speed wires), or a small summary of the
  distance picture from the front end of 1.2. For the slow drifts into walls, which
  are most of the late crashes. *From:* 1.3's next idea 2.
- **L52. A flinch.** Learn which sensed situations come shortly before a fall, and
  brake or back off when one appears: a protecting reflex beside the holding one. It
  could use the distance picture (through 1.2's front end) to stay away from walls
  and obstacles whatever the brain above asks. *From:* the lead, on reading 1.3's
  crash list (on one seed 18 of 22 late crashes were slow drifts into a wall). Close
  to the crash warning in L36.
- **L53. Tell the brain above who is holding.** The inner brain's commands mean
  different things while the loop holds (requests) and while it does not (raw
  motors), and nothing tells it which is the case. One extra sense wire ("the reflex
  is holding", perhaps with how much reach it grants) would let a brain keep the two
  apart. *From:* the lead. *Risk:* it changes what the inner brain senses, which so
  far only the `senses` layer does.
- **L54. Say when there is nothing to see.** A hidden target and a dark picture both
  give "where = 0", which is exactly what "on target" looks like (round-2 diagnosis
  4). Today only the "what" numbers (how much is there, how bright) tell them apart,
  and no brain is told that they mean "do not trust where". Wanted: a judgement of
  presence that lets the belief layer hold its estimate while nothing is there.
  *From:* 1.2's next idea 2. *Status:* given to the builder of 1.4 as something its
  layer should find out in a general way (learn from the stream which wires announce
  that other wires are worth nothing right now), not as a special wire.
- **L55. A real pretrained picture network** (the project owner's idea; the next step
  after 1.2). **Became branch 1.2.1 on 19 December**; the body it needs was built by
  the lead (`scene`, see "Ideas about the test bench"). What was known when it
  started: the slot is built and was tested with stand-ins. What 1.2 found out
  about how to use it: take the network's answer as a grid of features, not as a flat
  list (every fixed squeeze of a flat list lost where things are); put each feature
  map through the picture recipe (where is it active, how much); and because a real
  network has hundreds of maps, keep only the few whose "where" moves with the body
  or predicts valence, chosen once in the first minutes and then frozen (L48).
  *Needs:* the weights of a small pretrained network, run in NumPy or through one
  added package (the lab is NumPy only so far); and a body whose camera shows more
  than two blobs on black, or the network has nothing to add (the 3D quadcopter world
  with a rendered camera would be the natural one). *Risks:* cost per tick; a network
  trained on photographs may say little about simple rendered scenes.
- **L56. Ports that say a little more about themselves.** Three things a front end
  cannot guess from a shape: that an axis wraps around (the quadcopter's eight
  distance rays form a circle, as would a panoramic camera; "where" should then be an
  angle); the sample rate of a sound port (today pitch is counted in fractions of the
  highest pitch a port carries, so two microphones with different rates would
  disagree); and that values can be negative (an event camera, a difference picture:
  the negative part would be a channel of its own). *From:* 1.2's next idea 5 and its
  weak spots. *Why not now:* it changes `Port`, which every body and every brain
  shares; cheap to do between two levels. Related to L21.
- **L57. Let the body model multiply two senses.** The planner learns sound slowly
  because whether moving right makes a pitch louder depends on which side the target
  is: what a motor does to one sense depends on another sense. Its model has "sense
  times command" and a few fixed random units, but nothing of the kind "sense times
  sense times command". *From:* 1.2's finding 5 (measured: with noise-free loudness
  per microphone the planner still fails, with the true offset it works, so the limit
  is the shape of the signal and not noise or the decoy). The same need shows up in
  flight ("spin becomes tilt", L10). *Why not now:* in the 1.2 builder's runs `steady`
  learns `hear` without it, so it may not be needed; products of all pairs are
  costly, and picking the few that matter is the hard part.
- **L58. Why two cartpole seeds in nine never learn.** `steady` balances the pole on
  seven seeds of nine and stays at 0.25 to 0.29 for the whole life on the other two,
  with or without one-way muscles. They never learn it, rather than learning and
  losing it. *From:* 1.1's weak spot 1 and its next idea 2: the largest loss left in
  a single body. *Status:* not traced.
- **L59. Run and tumble only while the body model is calm.** Run and tumble (L35)
  freed `blink` and did harm after a motor flip, when the body model's error is high
  and planning recovers by itself. A gate on that error might keep the first without
  the second. *From:* 1.1's next idea 4. Untested. *Doubt:* the phases in which this
  brain is still stuck (a target it cannot see, a sonar that reports five times a
  second) lack information, not an exit.
- **L60. Stillness and jumps measured against each wire's own noise.** The core
  skips lessons from a body that does not move at all and from jumps no motor can
  make. Both tests use fixed sizes (no change at all; ten times the usual change and
  more than 0.1). A noisy sensor never stands still, so a crashed body is learned
  from again. *From:* 1.1's weak spots. The same need as L50 has for the reflex; L12
  is the same thought for scales.
- **L61. Cheaper valence features.** Three length scales per port instead of five,
  or one tanh per wire instead of three (the other two follow from the addition
  formula). For the 16 % that `steady` costs more than the planner. *From:* 1.1's
  notes. *Why not now:* speed is not a goal.
- **L62. The dip after a return.** `steady` comes back to the arm as good as the
  expert for ten seconds and then loses it: +0.17 in seconds 10 to 30 (per seed 0.36,
  0.31, -0.17), +0.52 in the second half minute, +0.75 in the second minute; it had
  left at +0.63. The planner does the same in the tracker (back at +0.53, then -0.86
  in seconds 5 to 10). So the knowledge survives ten minutes in another body, and
  what damages it is the learning in the first seconds after the return. Guesses,
  none tested: while a port is away the learner's certainty about its weights goes
  stale (in recursive least squares the gain for directions without data grows with
  forgetting), so the first few examples after the return are believed far too
  much; the valence model's shared bias is still the other body's; the pause in
  learning around a plug ends before the models have settled. *From:* the lead's
  measurement for the memory score, 19 December (`tools/memory_windows.py`, raw
  output in `tools/data/memory-*.txt`). *Test:* learn nothing for the first N seconds
  after a port returns, or cap the learner's gain for a returning port, and see
  whether the dip goes. Belongs to a memory branch (with L33, L1, L2).

### From the belief hand-in · 19 December

- **L63. A forecast back from the core.** Give the belief a prior from the
  richer model inside it. A more accurate model might recover the fast wires.
  Risk of reinforcing a shared error. The independent alternative, L40, is
  being tested first.
- **L64. Estimate delays.** Compare how well old commands predict the new
  reading at different ages, then forecast ahead only when the delay estimate
  is reliable. Check carefully when several old commands are nearly identical.
- **L65. A separate confidence port.** Let the core distinguish a guess from a
  direct reading. A new input can disturb the controller, so compare on exact
  tasks and when a sensor dies.
- **L66. Learn links on varied readings.** An accurate controller holds most
  wires near one value. Prefer informative stretches when connecting two
  sensors, and test that this does not promote outliers.
- **L67. Trace the first disagreement.** Compare the ticks before `blink` seed 0
  gets worse and cartpole seed 1 improves. Check whether a repeated or blank
  wire was classified incorrectly before attributing either result to filtering.

### Candidates from the steering audit and the next literature pass

The [round 3 comparison](round-3/evaluation.md) gives the papers and the
experiments that could rule these ideas out. They wait for a free place.

- **L68. Learn a whole push.** Predict changes 5, 25 and 50 ticks ahead
  from the action over that interval. Compare to chained predictions on the
  same held flight. Good predictions have to improve steering too. A result
  about noise in the core (`echo`) would still leave open how to make a plan
  while another controller is balancing the body.
- **L69. Expose a forecast of the request.** The balance layer could report
  a summary of what its own loop will do in response to each request. It
  changes the interface and assumes that summary is trustworthy. Try L68 first.
- **L70. Distinguish position from speed.** A persistent request for a
  position could advance the set-point a little every tick, making the request
  a speed. The model must identify those directions without knowing the axes.
  A mistaken identification can drive a healthy body into an obstacle.
- **L71. Faster request response.** Anticipate the change of pose, or
  penalize error more strongly along the request directions. This might trade
  response time for overshoot. First measure whether a longer plan suffices.
- **L72. Question a predicted fall differently.** Compare actual motion
  with the loop's forecast before trying the motors again. A track with ends
  can cause falls even if the learned pose is correct. Keep distinct from
  detecting a fall with noisy readings, L50.
- **L73. Separate a moving target from a posture wire.** Check whether
  the target's height is leaking into what the reflex treats as a stable
  pose. Its effect on steering is unknown. The simulator can label diagnostic
  traces, never the controller.
- **L74. Learn how much movement to allow from the outcome.** A crash
  after a useful approach and a crash from a random push currently both cost
  reach. Use the preceding improvement as another signal and compare to
  a deliberately bad pilot. Changing targets can confound this signal.
  L68–L74 come from the [reflex2 notes](branches/1.3.1-reflex2.md).
- **L75. Time the search by the last reward.** Try a longer or shorter
  random run depending on the interval since a good event. An intermittent
  odor study in flies motivates the test. Shuffle the same run lengths as a
  control. A sparse-reward failure matters, but the motor and flight problems
  affect more bodies today.
- **L76. Ask old models for a test action.** When two stored motor models
  disagree, briefly apply a modest command whose outcomes should separate
  them. Measure whether it identifies a return sooner than an equally strong
  random command. This requires at least two useful models first.
- **L77. A motor probe as an instrument.** Regress the response on earlier
  independent variations of the action to reduce the bias from noise in the
  input. Test the strength of the signal and compare it with longer differences
  under L50. A weak instrument can worsen the estimate.
- **L78. Changing camera meanings.** The first usable visual template can
  survive a return, even if a different object now matters. Keep one stable
  template while a candidate learns from recent frames. Compare the two on
  unseen future frames before replacing the old one. A reversing motor can
  also make rewards change, so test a reversal as a negative control.
- **L79. Explore with a new sense without disturbing other motors.** The
  colour encoder adds exploratory movement while learning. Try restricting
  that exploration to actuators whose movements affect the image. Compare
  to equal-energy probes, including a camera that sees unrelated motion.
  Early correlation can be misleading while the body is falling.
- **L80. Keep the current computation small after several bodies.** [S1](branches/S1-stack.md)
  keeps separate slots for returning sensors and actuators. Each new layout
  grows the dense models, including products of inputs and motors that were
  never connected together. Measure time, memory and recall after repeated
  changes. Test an active subset against keeping the full model. A smaller
  update must still preserve information shared by two bodies.
- **L81. Learn how much time a warning buys.** The [first replay study](round-3/flight-evidence.md)
  tests L52. Learn from recent histories before a harmful event. Estimate risk
  for more than one horizon. Check how early a response starts and whether
  it produces fewer impacts when used. Repeated alarms in one approach can
  make a poor detector look good when counted one frame at a time.
- **L82. Protect progress under a warning.** If the warning starts early
  enough, compare a brief release, a reversal and a sideways change to
  continuing the last command. Measure the actual delayed outcome in copied
  states before training an action selector. A reflex already maintaining
  posture can oppose any one of these changes. Measure the lost progress as
  well as the avoided impact.
- **L83. Give a new movement to an old warning.** Deliberately replay a
  short sequence of earlier commands in reverse order when a harmful state
  looms. Compare with reversing their signs, and with an equally long
  shuffled sequence. Friction, inertia and rotation make exact reversal
  unlikely. The point of the test is whether the order carries useful
  information about how the body entered the situation.

- **L84. How much time does a change of direction need?** Test the same
  collisions at known lead times, including cases with no response at all.
  An alarm that works a fraction of a second before impact is of little
  help if the body needs two seconds to turn. Compare with the time a
  warning can provide without raising an unreasonable number of false alarms.
- **L85. Learn when a request reached the motors.** Estimate which parts of
  a movement request can actually change the resulting motor commands.
  Compare a planner using that estimate against one that assumes every
  request is obeyed. An error in the estimate could discourage precisely
  the new movements needed to escape. Re-probe when confidence is low.

- **L86. Distinguish a bad launch from a bad route.** On the first three
  obstacle flights, many impacts happen while the balance loop is absent.
  After detecting a rescue, compare a quick check of a saved loop with a
  completely new motor trial. Compare an actual motor failure with a fall
  that left the machine unchanged. Reinstating a broken loop immediately
  can cause a whole series of crashes. Test this with L50 on rough sensors.
- **L87. Keep uncertainty only where a sensor has evidence.** The current
  estimator allocates a large matrix for every channel of every old
  sensor, even for combinations it has never experienced. Allocate each
  sensor's uncertainty only for columns it has actually used. Do not lose
  the cross terms between two sensors when one disappears. Compare
  predictions after a return against the original dense model, wire by wire.

- **L88. Charge an action for the next recovery.** Keep track of what
  happened after the immediate improvement, including any sequence of
  failed launches. Compare the change in feeling over several durations
  on copies and then on free-running flights. An improved four-second
  prediction cannot by itself decide which pilot to keep.
- **L89. Turn away only from unexpected closing motion.** Estimate how a
  reading should change under the current command. Compare normal progress
  toward a target with a rapid, unexplained change. The [insect analogy
  and controls](round-3/evaluation.md#which-test-can-select-a-maneuver)
  motivate a test. It might mistake a wanted approach for danger or suffer
  from delayed readings. Keep separate matches for speed and alert count.

- **L90. Stop trying motors that teach the loop nothing.** Across the
  [21 independent lives](results/reflex2-trials.json) the reflex never
  took over, but it tried the motors in 16 of them. In one arm run the last
  trial was at 18:59. In one blinking tracker it was at 19:48. Compare
  an adaptive pause after fruitless trials with a fixed limit, then give
  both a real wiring change and a genuine delayed fall. A permanent
  stop could miss a later opportunity to learn. Count interventions and
  time to first useful correction, as well as the score.

- **L91. Repair one motor response at a time.** If the old model still
  predicts most motion, test whether updating a single motor response
  corrects the residual error. Compare with updating the wrong motor and
  with relearning every response. Motors that moved together can be hard
  to distinguish.
- **L92. Learn which motion can still be controlled.** Temporarily stop
  fighting a direction of motion that cannot be corrected. Keep predictions
  of that motion and test when control returns. A vehicle spinning in place
  can avoid a crash yet fail to go anywhere.
- **L93. Remember several different corrections.** Store a small number
  of successful corrections seen during this life. Compare with keeping
  the most recent one or the one that worked for longest. Selecting a
  correction can take longer than the body has before the next crash.
  [Evidence, risks and controls for L91–L93](round-3/evaluation.md#which-parts-of-a-motor-memory-should-survive-a-fall).

### Ideas about the test bench

Done since round 1: junk devices, memory measured in the first seconds after a return,
the flip back in `motor_flip`, noise and delay (in the exam), a penalty for crashes
(the quadcopter), bodies nobody tuned on (the exam).

Done on 19 December (afternoon), by the lead: **standard lives with noisy and late
senses**. A wrapper (`lab/worlds/rough.py`) puts any body behind noisy nerves: a
random error on every sense value at every tick, readings that arrive some ticks
late, motors that follow a command with a lag, and for the quadcopter a rescue that
is never the same twice. Four lives use it (`rough_drone`, `rough_arm`,
`rough_cartpole`, `rough_pilot`) and give the score `rough`, for now outside
`overall`. It was planned for the end of level 2 and came earlier because `belief`
needs it. Adding the lives changed no number of the existing ones (checked: identical
to the last digit), and the wrapper refuses the exam's bodies, so that the exam
cannot be rebuilt with it.

Also done that afternoon: **every seed alone.** A result file now holds each life's
numbers for every seed (`per_seed`) and the brain's own statistics of every seed, and
`--per-seed` prints them. Asked for by the fourth report and again by the builder of
1.2: a three-seed mean of 0.55 in a tracker life is usually two good seeds and one
pinned at a wall. Result files written before this hold the means only.

Done on 19 December (late afternoon), by the lead: **a body with a real picture.**
`scene` (`lab/worlds/scene.py`) is the tracker under a camera, described under "How
branches are judged". The lives `look` and `look_twin` use it and give the score
`camera`. The live viewer draws it: the table from above, and beside it the picture
the brain is given. Choices made on purpose:

- the picture is wide (2.6 to each side of the puck; the table is 1.5 to each side),
  so that the target is in it wherever the puck is. A failure in these lives is then
  about seeing and not about a target that left the picture, which would be the wall
  trap again under another name. The price: the target is only 18 pixels wide;
- the floor has clouds of colour, stains, tile joints and grain, slides through the
  picture against the puck's own movement and is darker beyond the walls, so that
  "the thing that moves" and "the thing that stands out" are not the answer;
- the looks are drawn from five colour pairs, six patterns and two shapes; one of the
  other things follows the tracker's decoy, the rest wander by themselves; where
  things overlap the target lies on top;
- it costs about 1 to 2 ms per picture (measured on a busy machine).

Adding a world changes the stamp under which reference runs are cached (it went from
`01cf1f1582` to `3cf828b8d7`), and every reference run of every life would have been
computed again. `tools/rekey.py` copies the cached runs of the lives that did not
change to the new stamp (471 files; seven of them were computed afresh as a check
and are identical).

Not done:

- `camera` stays separate from `overall`. Set `CAMERA=1` for official camera runs.
- a brain without a front end cannot live in `scene` at all. A guard in the plug
  board for ports with thousands of wires would let every brain survive a camera;
- the quadcopter has no camera yet;
- `rough` is not part of `overall` yet;
- a port cannot say that one of its axes wraps around or what its sample rate is
  (asked for by 1.2, L56);
- for the quadcopter lives, record time in the air, crashes and balls reached beside
  the valence (today only the builders' scripts count them);
- a variable length of the tick; slow drift in place of sudden events;
- a task in which a cue has to be remembered for many seconds; two tasks in one body;
- a check that learning late in life still works (nothing tests a brain after hours);
- jerky commands are logged but not scored;
- from the fourth report: add "pinned time" (the share of ticks at a wall with valence
  below -0.8) as a measure; `junk` scores only the last 5 minutes and so misses a seed
  that is pinned for the first 10; the windows for "back" and "kept" in `motor_flip`
  are the first 30 s after the flip back, when the body is still far out;
- **Original memory score, replaced on 20 December** (found by
  1.1, measured by the lead on 19 December with `tools/memory_windows.py`). Today
  "kept" compares the first 30 seconds after a return with the first 30 seconds of
  the first meeting, on one scale per phase. Three things are wrong with that. (1)
  A brain that learns a body within seconds is good in both windows; the difference
  is then noise or counts as zero (`steady`: tracker 0.96, 0, 0 on the three seeds;
  reversed motor 0.68, 0.18, 0.00). (2) Thirty seconds mix two things: whether the
  knowledge is there at the moment of return, and what the brain does to it
  afterwards. (3) In the arm the target jumps, and the expert's own valence swings
  between -0.8 and +1.0 within a phase, so a short stretch has to be measured
  against the expert in the same seconds. With windows of 5 seconds and such a
  scale:

  | kept in the first 5 s | reversed motor | body a (tracker) | body b (arm) | the bench's memory score today |
  |---|---|---|---|---|
  | `steady` | 0.00 | 0.97 | 1.00 | 0.43 |
  | `planner` | 0.05 | 0.99 | never learned it | 0.20 |
  | `reinforcer` | 0.18 | 1.00 | never learned it | 0.45 |

  Nobody keeps a wiring: after the flip back all three start again from nothing
  (`steady` is back in 10 to 30 s, the planner in 30 s, the reinforcer not within
  two minutes). Everybody keeps a body: a port's weights are untouched while it is
  unplugged, so all three are back in the tracker at once. And two of them lose a
  body after the return (L62). So level 1's lesson that the planner overwrites a
  body it leaves was read from a measure that could not tell these apart. The
  repair, built and tested in a copy of the lab on 19 December and kept as
  `tools/data/memory-score.patch`: per case two numbers. "kept": the first 5 seconds
  after the return, between what a newcomer does in its first 5 seconds (0) and the
  last minute before leaving (1). "held": seconds 5 to 30 after the return, as a
  share of the last minute before leaving. Each stretch is measured against the
  reference runs in the same seconds (the reference runs of the two memory lives
  now keep a mean for every second). The memory score is the mean of kept times
  held over the three cases: it knew the thing at once, and still knew it half a
  minute later. With it: `steady` 0.48 (reversed motor 0.00 x 0.64, tracker 0.97 x
  0.99, arm 1.00 x 0.50), `planner` 0.19, `reinforcer` 0.33; every other number of
  the two lives is unchanged to the last digit. The repair was installed on 20 December after the original
  1.3.1 runs were saved. [refresh_memory.py](tools/refresh_memory.py) runs these
  two lives again for each original brain and checks the old curves and all
  unchanged metrics before updating a file. The original scores and memory
  metrics remain under `memory_v1`. Hand-in snapshots keep the original measure.
- from 1.1: the numbers of a single seed are on the scale of all seeds together (so
  that their mean is the printed number); against a seed's own references they
  differ by up to 0.06;
- from 1.1 and 1.3.1: the milliseconds per tick are wall time and depend on how busy
  the machine is; the time the process itself used would not;
- On 20 December the viewer gained the small retina and four microphone traces.
  It uses the same first-body wiring and random baseline as the single-body bench.
  An extra sensor read at startup used to shift the audio noise by a frame.
  The results dashboard now separates partial groups and the old memory measure,
  and shows the metrics and internal statistics of each seed.
- Known flaws include the `junk` ratio depending on another life, the mild
  disturbance in `exam_rough`, the `visible` number of `blink` including hidden
  ticks, and no drawing of the exam bodies.

## What the levels taught

**Level 1, across the three roots:**

- **Learning a model beats trial and error by a wide margin.** With a model, every
  moment teaches something; with valence alone, only the rare moments in which a
  random wiggle happened to help. The planner is at 0.9 in the tracker after 2
  minutes, the reinforcer needs 15.
- **Nothing here has inner state.** All three act on the current senses only. A target
  that disappears for a second, or a sensor that reports five times a second, defeats
  them (`blink`, sonar alone).
- **Nothing here is curious.** Where valence is silent until something is found
  (`forager`), the planner never moves and the reinforcer finds food by accident.
- **Memory comes from keeping things apart.** The reinforcer keeps separate weights
  per port and so still knows a body it returns to; the planner shares one set and
  overwrites it. (Corrected on 19 December: measured in the first 5 seconds after
  the return, the planner still knows the tracker as well as the reinforcer does,
  0.99 against 1.00. It loses it in the seconds that follow. See "Ideas about the
  test bench" and L62.)
- **Dense, noisy features stop a three-factor learner.** The spiking core gave 500
  always-active, mostly noisy features; the same learner with 484 added noise features
  and no spikes failed the same way. Sparse, repeatable features (as in the
  reinforcer) do not have this problem.
- **Running normalisation of the senses is dangerous** for anything that keeps a
  model: the model learned in the first seconds is silently wrong once the scale has
  moved.

- **In bodies nobody prepared it for, the best brain is the worst.** Exam: planner
  0.03, reinforcer 0.16, spiker 0.00. The planner is ahead wherever it was developed
  (0.23 to 0.18 overall) and behind where it was not. Nothing is general yet.
- **Pictures, sound and flight are at zero for all three roots.**

**Round 2 (four models studied the code and ran experiments):** the diagnoses listed
under branches 1, 2 and 3 above. The largest change of picture: the planner's failures
on the arm, at the wall and after plugging a motor are one defect in its sense of
"good", not several defects in its sense of physics. The fourth report added how much
it costs (a fifth of all time in tracker lives is spent pinned at a wall), what holds
the trap, and a rule: forget physics fast, keep values.

**First level 2 results** (1.1 `steady`, 1.2 `senses`, 1.3 `reflex` and the reference
`tumble`, before the results of 1.2.1, 1.3.1 and 1.4)

- **The best brain's main defect was in its sense of "good", and one kind of feature
  repaired most of it.** The planner's valence model could not say "far from the
  target": that is a length, and it had only one curve per wire. What it could not
  express it explained by wires the brain can steer, and the plan then steered into
  walls. With the length of every port's vector as a feature the arm goes from 0.22
  to 0.87 and the drone from 0.38 to 0.97, and no seed is pinned at a wall any more
  in the tracker lives. The body model was hardly touched.
- **Forget physics fast, keep values.** A body can change in a second (a reversed
  motor), so the body model forgets within 20 seconds. What feels good changes
  rarely: a valence memory of 200 seconds instead of 40 lifts the cartpole from 0.51
  to 0.68 over nine seeds and costs nothing elsewhere.
- **What is left of the wall trap is missing information, not a missing exit.**
  `steady` still gets stuck where it cannot see what it needs: a target that
  disappears, a sonar that reports five times a second. No rule for getting out
  helped there. That is work for a belief (1.4).
- **Relearning fast is not remembering.** After a motor is reversed `steady` is back
  within 10 to 30 seconds, and again when the motor is turned back. Nothing of the
  old wiring is kept; a brain with one set of forgetting weights cannot keep it.
- **A body that was left is still known; the danger is the return.** Every core is
  back in the tracker at once after ten minutes in another body, because nothing
  touches a port's weights while it is unplugged. `steady` comes back to the arm at
  the expert's level, and ten seconds later it has damaged what it knew (L62). The
  old memory number showed neither.
- **An idea that is right alone can be wrong inside a brain.** Run and tumble climbs
  valence by itself; inside the core it took over in the seconds after a motor flip,
  exactly when planning would have recovered, and drove the body to where valence is
  flat. Shrinking unused weights sounds harmless and erased the small weights that
  carried the slope. Every ingredient has to be measured switched on and off, in
  every body.

- **Twice as good on the bench, and still not general.** `steady` doubles the
  planner's overall score (0.23 to 0.46) with one repaired model. In the bodies
  nobody prepared it for, the exam, it goes from 0.03 to 0.09: better, and still
  behind the slow reinforcer's 0.16. What it lacks there is what the open branches
  and leaves are about: noisy and late senses, a motor that answers late.
- **Flight came from a reflex, not from planning.** A loop that the layer learned in
  about a minute, from falling and being picked up, keeps the raw quadcopter in the
  air; 20 minutes of planning never did. The brain above does not have to understand
  balance, and the layer does not have to understand the task.
- **Whoever drives decides what can be learned.** The reflex's model was right only
  when it learned from its own half-second experiments. Data from ticks in which
  another controller was driving (the planner, or the loop itself) made it confident
  and wrong, because there the commands follow the senses.
- **Holding is only half of flying.** The held body answers a full request with 0.1
  m/s, and the planner on top never reached a ball. A layer has to hand the brain
  above a body that is easy to steer, not only one that stays up (1.3.1).
- **Climbing valence by trial is worthless in a raw body.** `tumble` ends at the zero
  line everywhere. The same rule may be all that is needed in a body where a command
  means a steady movement.
- **It works only in a tidy world so far.** A thousandth of noise on the senses, or a
  rescue that is not exactly repeatable, and the reflex never starts (L50).
- **Seeing came from a formula, not from learning.** Seven fixed numbers per colour
  (how much, how bright, where, how spread) make a picture steerable within seconds
  of birth, where 162 raw pixels taught the planner nothing in 20 minutes. A front
  end's job is to hand the brain numbers that change in a straight line with the
  body's own movement.
- **A layer can only be judged through the brain behind it.** The same sound front end
  scores -0.21 behind the planner, +0.72 behind the reinforcer and +0.99 behind
  `steady` (the senses score goes from 0.48 to 0.99 by changing nothing but the
  core). And merely grouping the same picture numbers into other ports moves
  `steady` from +0.52 to +1.08 in `see`. Every layer has to be measured again on the
  core it will live on.
- **Each finished layer lifts the old planner from 0.23 to 0.29, in different lives.**
  Neither made it more general: the exam moved from 0.03 to 0.07 with the reflex and
  not at all with the front ends.
- **A layer that acts can do harm where it is not needed.** The reflex's motor trials
  on false alarms cost a little in bodies that never fall. "Invisible where it is not
  needed" has to be checked on every life, not on a few.
- **The order of the layers is not free.** The reflex needs the readings as they are;
  the core should get a belief. So the belief goes directly around the core.
- **Nothing here copes with a real machine's senses yet.** With a small random error
  on every reading, readings two ticks old and motors that lag, the planner falls
  from +0.38 to -0.01 in the drone and from +0.55 to +0.22 on the cartpole. The reflex
  does not notice a single fall, so the hover is gone (+0.43 to -0.22). The `rough`
  score of the planner is 0.07, and of the repaired core `steady` 0.11: it loses as
  much (drone +0.97 to +0.02), and the noise alone does most of it. Three ideas aim at this: a belief around the core
  (1.4), echoes of the recent past inside the core (L40), and a reflex that
  recognises a fall through noise (L50).

## Diary

- **Up to 17 December.** The project owner builds a living spiking network
  (`network.py`) and its 3D dashboard (`dashboard/`).
- **18 December.** The lab is built (`lab/`): bodies, lives, scores. Round 1: four
  idea lists, 40 ideas, sorted into 17 families. Three roots are built and measured:
  `planner`, `reinforcer`, `spiker`. A live viewer, a 3D quadcopter world and a
  results dashboard are added. The bench is extended: pictures, sound, flight, the
  exam. Round 2: three of four reports arrive, with measured diagnoses. Six level-2
  branches are designed, as layers that can be stacked, and started in the evening.
  The owner pauses the project a quarter of an hour later; nothing was measured.
- **19 December.** Restart. The owner sets two rules: follow at most three branches at
  a time, always the ones the lead judges best; and write everything down, including
  the ideas not chosen. Running: 1.1, 1.2, 1.3. Parked: 1.4, 2.1, 3.1. The fourth
  round-2 report is restarted and arrives in the morning: 17 new leaves (L33 to L49),
  and its findings go to the three builders while they work. The spiker is measured
  on the eight lives it had not seen (all below the zero line). The planner is
  re-measured on the current bench: overall 0.23, exam 0.03.
- **19 December, midday.** Branch 1.3 `reflex` is handed in: the raw quadcopter
  hovers, flight 0.00 to 0.46, and the planner on top never reaches a ball. Its
  measuring scripts are saved in `branches/1.3-experiments/`. The lead adds the
  reference brain `tumble` (run and tumble, leaf L35 in its purest form): zero in
  every raw body. The free place goes to a new branch, 1.3.1 `reflex2` (requests that
  the loop carries out; three brains on top to see which one flies to the ball).
  Four new leaves, L50 to L53. A common file for all later builders replaces the
  level-2 one (`briefs/common.md`).
- **19 December, afternoon.** Branch 1.2 `senses` is handed in: `see` 0.00 to 0.96 and
  the senses score 0.00 to 0.48, at a tenth of the cost; `hear` stays below zero
  behind the old planner and is learned behind the other cores. Its measuring scripts
  are saved in `branches/1.2-experiments/`. The lead runs the whole bench and the
  exam on both finished layers: each lifts the planner from 0.23 to 0.29 overall, and
  the builders' numbers are reproduced to the last digit. The same run shows the
  reflex disturbing a little in bodies that never fall (its weak spot 6). At about
  12:15 the five-hour usage limit of the account the builders run on stops the two
  running builders (1.1, 1.3.1) and the lead; nothing is lost, and all are restarted
  at 14:00. The free place goes to 1.4 `belief`, with a rewritten brief. The lead adds
  four standard lives with noisy and late senses and the score `rough`, and tells the
  three builders. All measured brains fail them (0.07 at best). An experiment of the
  lead shows which ingredient does the damage: in the drone the noise alone, on the
  cartpole only the combination. Four new leaves, L54 to L57. Also new: result files
  hold every seed alone, the live viewer shows the rough bodies, and the lead's
  measuring scripts moved into `tools/`.
- **19 December, late afternoon.** Branch 1.1 `steady` is handed in at 16:00: arm 0.22
  to 0.87, drone 0.38 to 0.97, tracker 1.10 on every seed, seven of its eight targets
  met (it costs 16 % more per tick). The main repair is the length of each port's
  vector as a feature of the valence model. Run and tumble inside the core did harm
  and is switched off. The two running builders are told at once and go on with
  `steady` inside. One of them (1.3.1) had sat idle for 50 minutes: it waited for a
  run with a command that could never end, because it searched the process list for
  a text that the waiting command itself contained. A warning went into
  `briefs/common.md`. The lead measures which rough ingredient costs `steady` most
  (in the drone: the noise alone), builds a body with a real colour picture (`scene`,
  the lives `look` and `look_twin`, the score `camera`) and gives the free place to
  1.2.1 `eyes`, the project owner's idea of a frozen pretrained picture network,
  started at 16:40. Four new leaves, L58 to L61. The lead's run of the whole bench on
  `steady` ends at 17:44 and reproduces the builder's numbers exactly: overall 0.46
  (planner 0.23), rough 0.11, exam 0.09. The baseline for `eyes` is measured: the
  formula front end with `steady` inside solves the two old lives (`see` +1.09,
  `hear` +0.99, senses score 0.99) and fails in the real picture (`look` -0.16,
  `look_twin` -0.48). A closer look at the memory score with 5-second windows:
  nobody keeps a wiring, everybody keeps a body, and `steady` loses the arm ten
  seconds after returning to it (leaf L62); the score's repair is planned.

- **19 December, evening.** `belief` handed in. The full camera and independent
  verification jobs were interrupted. Their unfinished runs provided no scores.
  The comparison of command effects in copied worlds motivated 1.1.1.
  The six-legged flying assistant became the longer-term goal.
- **20 December.** Resumed with Codex builders for `eyes`, `reflex2` and
  `echo`. The lead restarted verification and the no-noise comparison, added
  checkpoints for completed seeds, repaired the empty cartpole comparison and
  began the two-life memory refresh. L63–L67 preserve the unchosen belief ideas.
- **20 December, integration check.** The planned layers were connected as
  [stack](../lab/brains/stack.py). It ran 0.4% of each of the 24 public lives,
  seed 2, without a brain exception or malformed command. This tests that the
  interfaces fit. No claim about learned performance follows from such short
  runs. The viewer now replays single-body commands exactly in the short
  tests on a tracker, sound, junk sensors and a quadcopter among obstacles.
  All three original reflex2 submissions are preserved as `*-builder.json`.
- **20 December, archived trajectories.** [Recomputed both memory windows](tools/archive_memory.py)
  directly from the saved valence traces and reference runs. All comparable
  metrics and ten-second curves agreed. Memory was 0.48398 for `steady`,
  0.18783 for `planner`, and 0.33333 for `reinforcer`. The new simulation
  runs form a separate reproduction. The [paired comparison](tools/paired.py)
  also showed that `tumble` inside the new reflex beat the planner on all
  six original room and seed pairs. L68–L77 preserve the follow-up ideas.
- **20 December, device changes.** Starting with just a colour camera and
  later reusing a connector with different dimensions exposed two failures
  outside the benchmark. [S1](branches/S1-stack.md) now delays the first
  downstream step until it has a connection and remembers layouts separately.
  L78–L80 record questions about changing visual meaning, exploration and
  the cost of retaining every wire.
- **20 December, memory check.** Compared all 495,000 valence values from
  six fresh `steady` trajectories to the archived observations one by one.
  Every value agreed. The same check passed for `reinforcer`. Under the
  revised rule `steady` scores 0.48398 on memory and 0.46530 overall. The
  corresponding old scores were 0.43446 and 0.45911. This difference is
  entirely a change of measurement. The code of the learner was unchanged.
- **20 December, six measured flights.** Independently repeated
  [reflex2 with tumble](results/reflex2-tumble.json) on the two rooms with
  seeds 0–2 for 20 minutes each. The builder's metrics, curves and all
  shared diagnostics matched exactly. The flight score is 0.58835.
  [Replay](../lab/README.md#replay-a-measured-flight) shows the whole
  measured path, including every crash. It does not restart the controller.

  | Room | Targets by seed | Crashes by seed | Targets in last 10 min | Crashes in last 10 min |
  |---|---|---|---|---|
  | Open | 4, 3, 1 | 61, 50, 16 | 4, 2, 1 | 0, 1, 0 |
  | Obstacles | 2, 1, 0 | 69, 161, 54 | 1, 1, 0 | 18, 18, 16 |

  In the obstacle room, all three trials spent at least 97% of the second
  half airborne, yet together they had 52 crashes in those 30 flight-minutes.
  Each relaunch is quick. The open-room result improved much more than the
  obstacle result. Future flight changes must be judged by targets and
  crashes separately from hovering. The pilot here holds random commands
  longer when things improve. This is a useful control for purposeful steering.
- **20 December, where to intervene.** [Replay analysis](round-3/flight-evidence.md)
  localized 37 of the 52 late mixed-room crashes to internal obstacles.
  Of 58 targets both introduced and resolved in the late window, only
  eight were observed within a metre. A passive proximity warning with a
  short extrapolation covered 38 of the 52 impacts at the looser threshold
  and only five at the stricter threshold. The next comparison keeps its
  original calibration. No avoidance rule has been installed. See L81–L83.
- **20 December, uninterrupted S1 run.** The [event record](tools/data/continuous-stack.json)
  covers 10,000 ticks, five bodies and 21 changes. Commands and forecasts
  passed at every step and the original wiring returned, with the same
  brain. On the shared CPU the run took 24 min 32 s for 200 s of simulated
  time. The full S1 study has begun on 84 separate trials. The results
  page tracks new bench commands and keeps pending runs out of the scores.
- **20 December, warning check on new layouts.** [Six fresh flights](results/reflex2-tumble-fresh.json)
  kept the previous calibration. The loose peak-plus-change cue warned
  0.2–1 second before 56 of 90 late mixed-room crashes, including 31 of
  38 obstacle contacts. It was active during 3.43% of otherwise clear
  samples. With the strict cutoff it warned for only 12 of 90 crashes.
  Stale readings warned for four and one, respectively. All variants
  and definitions are in [flight evidence](round-3/flight-evidence.md).
  This warrants testing whether a command can still make a difference in
  copies of the measured states. It is not a measured reduction in crashes.
- **20 December, planner memory.** The new six-life simulation matched
  all 495,000 saved observations exactly. Memory is 0.18783 and overall
  0.22965 with the revised windows, compared with 0.20455 and 0.23174 in
  the old measurement. Across planner, steady and reinforcer, the lead
  checked 1,485,000 valence values. The [open baselines](tools/open_lives.py)
  keep both the exam and fresh cohorts out of the builder's comparison.

- **20 December, first intervention results.** In [117 paired copies](round-3/flight-evidence.md)
  from the first three obstacle flights, reversing the last movement request
  avoided nine four-second windows with collisions and introduced five.
  The effect reversed sign on one seed. Reordering recent commands changed
  no collision outcomes at either cutoff. See L84–L85 for the next checks.
- **20 December, frozen code.** The [Eyes hand-in](results/eyes-builder.json)
  scored 0.66041 on the two camera lives. The basic picture and sound
  measurements matched the parent. Random filters, fresh layouts and the
  independent full run are separate checks. [Echo](../lab/brains/echo.py)
  is fixed at source digest
  `97615225d4660d83c92fd7d75ebe7036afb06875856aaad5e0886f94b208b54c`.
  Matching fresh-seed runs on three rough and three ordinary bodies began.
- **20 December, preserving a live learner.** The [viewer](../lab/README.md#keep-a-life-between-sessions)
  can save a named life and restart it at the same tick, including its body,
  previous bodies, wiring, learned parameters and random streams. Checks
  cover interruptions, invalid starts, damaged saves and the switch to a
  separate temporary learner. The benchmark has no access to these saves.
  A multi-process check of 19 restarts is in progress. A separate inventory
  of all 22 body layouts exposed a storage problem in S1, tracked under L80.
- **20 December, testing the warning on new flights.** In 141 fresh
  [copied situations](round-3/flight-evidence.md), reversing the last
  request prevented 12 windows with a collision and introduced five over
  four seconds. Reversing the order of the previous commands and shuffling
  them gave identical impact flags on all 258 original and fresh windows.
  This closes L83 for these conditions. Test the simpler reversal across
  ten uninterrupted minutes of changed flight. Local changes cannot
  establish what happens along a whole route.
- **20 December, simple picture layer.** The updated memory measurement
  for [senses](results/senses.json) reproduced the original trajectories.
  The revised memory score is 0.18783 and overall is 0.28975.
- **20 December, keeping unused wires affordable.** The [viewer study](branches/S1-stack.md#memory-across-many-bodies)
  tested L80 and L87 together. After 22 short visits the controller and
  estimator stored 18.21 MiB of covariance data and indices. Their original
  dimensions would require 6,882.33 MiB. Weights and other arrays remain
  separate. The 138-tick inventory repeated exactly, including return to the
  original tracker. No learning rule changed. The single-body dense bench
  remains the control. Long returns and fully active devices need separate
  checks.
- **20 December, measurement interruption.** At 15:25 UTC several
  unrelated experiment terminals received a termination signal. The cause
  is unknown. The lead retained completed trials and restarted interrupted
  ones, keeping the seed cohorts and independent checkpoint labels. The
  first complete route comparison survived and was kept. The first compact
  restart comparison had no completed record and was started from birth.

- **20 December, the path changed.** The [first six complete route comparisons](round-3/flight-evidence.md#following-the-changed-flight-for-ten-minutes)
  found 187 impacts after reversing the last request and 142 without it.
  Both pilots reached three targets. Neither release nor a random change
  reduced total impacts. Keep this rule out of the controller. A separate
  cohort tests the same choices. L88 and L89 record ways to follow up.
- **20 December, all 142 approaches.** The [timing experiment](round-3/flight-evidence.md#timing-check-on-the-three-fresh-seeds)
  checked 69,200 unchanged steps. In 72 of 74 short flights the request
  never reached the reflex in the last half-second. Of 68 longer flights,
  53 ended against internal obstacles. A selector with full knowledge of
  the future could avert 50 by acting two seconds in advance. A real
  controller still has to discover when and how to act. Separate early
  recovery from navigation in the next two flight tests.
- **20 December, testing combinations.** The [four-way comparison](round-3/verification.md#do-two-good-changes-work-together)
  measures each change separately, together and against the same parent.
  Individual scores are missing from the old Planner record on several
  common tasks. Remeasure those six lives for the comparison with Steady
  and Reflex2. A separate comparison tests Belief and Echo together.
- **20 December, warning response closed.** [Six new layouts](round-3/flight-evidence.md#six-new-routes-after-a-warning)
  confirm the risk of acting on an immediate improvement. Reversing the
  last request saved 22 crashes on four layouts but added 78 on the other
  two. Across twelve ten-minute continuations the pilot alone hit 269
  times and reached nine targets. Reversal hit 370 times and reached six.
  Release and random changes also increased the total. Drop these blanket
  rules. Keep L86 and L88 as tests of launch recovery and later costs.
- **20 December, relaunch streaks.** The [recovery audit](round-3/flight-evidence.md#when-the-next-takeoff-fails)
  found 60 short flights in 74 relaunches after another short flight on
  the course, against 13 in 68 after a longer flight. In the recordings,
  choose seed 5 of `reflex2-tumble-fresh` and **27 quick crashes** to see
  the longest streak in the second halves. The paired test separates
  launch location and the learner's choice to try the motors again.
  L90 records a second problem with trying motors on bodies that do
  not need the loop at all.
- **20 December, fair comparisons in the viewer.** Each [matched pair
  of trials](round-3/verification.md#comparing-individual-trials-on-the-dashboard)
  now shows the difference on the same seed. The new comparison excludes
  failed trials, detects incompatible simulator versions and never mixes
  the two memory windows. Checked against all 42 saved files present
  during development and synthetic cases with incomplete results.
- **20 December, where control is lost.** [Four copies at 143 launches](round-3/flight-evidence.md#position-and-motor-tests-at-launch)
  rule out the nearest clear restart spot as the main explanation for
  immediate failures in these recordings. Moving the drone helped one
  case. Blocking a new deliberate trial helped five. The reflex already
  lacked its learned model in 67 of 74 failures. Test L86 with the last
  model on unchanged and deliberately altered motors before building a
  recovery rule.
- **20 December, first test of L86.** Returning the last controller in
  [copies of 68 launches](round-3/flight-evidence.md#what-the-last-motor-model-could-still-do)
  with the model missing prevented 53 of 67 early failures on unchanged
  motors. It prevented none with an altered motor. The copies cover only
  14 different losses of control. Run the entire following route and
  check whether the same failed controller can trap the learner. L91–L93
  record three alternatives if simple recovery fails.
- **20 December, round 4.** Archived the controllers and partial measurements
  under `pre-general-pretraining` at `4a78434`. The specialist builds and
  independent checks stopped. Preserve the original benchmark for learning
  from scratch. Use the [new experiment](round-4/README.md) to test whether
  pretraining the shared model on diverse physics helps it control
  unfamiliar bodies and continue learning without losing earlier skills.
  The earlier proposals for extra layers, hand-written recovery rules and
  a fixed schedule of specialist descendants are deferred. A learned
  generator of new worlds remains an option once its errors can be checked
  against independent evidence.
- **20 December, first transfer results.** [Pretraining](round-4/results.md)
  improved arm control but failed the two-family test. The
  [timing experiment](round-4/timing.md) found a tradeoff between immediate
  and delayed control. Evaluate the shared learner's context length and
  update rate before adding components. [Round 4](round-4/README.md)
  records the decisions, limitations and commands for both runs.
- **20 December, round 5.** [Training through changes](round-5/switch-training.md)
  improved recurrent control on returns in 35 of 48 arm-route lives and
  37 of 48 tether-route lives. It did not prevent forgetting. The
  [new-arrival control](round-5/progression.md) found no average advantage
  for carrying experience to new arms. The [anonymous interface](round-5/ports.md)
  used one parameter set across changing wire counts. Hidden goal tests
  exposed sensitivity to extra readings. A shared learned gain helped,
  but the advantage depended on units. Varying the units in training
  hurt tracking. The [joint experiment](round-5/integration.md#can-one-learner-combine-recurrence-and-flexible-wiring)
  gave every wire the same learned memory. With switches and slow updates,
  the mean gain over fixed history was 0.005 on the lab route and 0.103
  on the generated route. Lab crashes rose from 22.75 to 24.29 per life.
  Keep the [failed cases](round-5/results.md) alongside the three saved
  models. The new dashboard reads this study independently of benchmark
  recordings and the active simulation.
