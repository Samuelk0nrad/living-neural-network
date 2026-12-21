# What can a controller learn from unnamed wires?

**Test how the current predictor connects a motor's history to a sensor's
response before replacing the whole model.** Varying the number of wires,
inferring what each wire does and recovering after a silent change are three
different problems. The first already works here. The other two depend on
which differences the controller has had a chance to observe.

## What survives a change of body

The [interface](../../lab/continual/wired.py) distinguishes observations,
commands and scalar reward. A wire keeps its address during a visit. The
learner gets no name, joint assignment or geometry. For example, the arm
and planar drone both expose eight sensors and two motors. The quad exposes
38 and four. The [training layouts](../../lab/continual/data.py) range
from one to six sensors and one to three motors.

The [4,058-weight reference](../round-6/control.md) already learns
interactions. Its [motion network](../../lab/continual/ports.py) combines
each proposed motor value with **that motor's** last eight commands before
summing across motors. A sensor's own movement history modulates this
shared message. This factorization saves a sensor-by-motor array. The
[reward fit](../../lab/continual/context.py) uses absolute readings and
measured rewards. It preserves which readings belong to the same wire
throughout the window. An architecture comparison should preserve both
that information and the two-step planner.

## Which results transfer to this question?

| Primary evidence | What it establishes | What remains open here |
|---|---|---|
| [AnyMorph, §4](https://proceedings.mlr.press/v162/trabucco22b/trabucco22b.pdf#page=4) and [Appendix D, Tables 5–6](https://proceedings.mlr.press/v162/trabucco22b/trabucco22b.pdf#page=14) | A Transformer controlled held-out body variants without a limb graph. The authors assign integer IDs by limb and feature or motor, reserve distinct ranges across families and omit missing limbs' IDs. The network learns the embeddings. | The [authors explicitly exclude transfer to wholly unseen families](https://proceedings.mlr.press/v162/trabucco22b/trabucco22b.pdf#page=15) with this encoding. The [noise test](https://proceedings.mlr.press/v162/trabucco22b/trabucco22b.pdf#page=13) corrupts low-attention sensors first. |
| [URMA](https://proceedings.mlr.press/v270/bohlinger25a.html) and its [joint encoder](https://www.ias.informatik.tu-darmstadt.de/uploads/Team/NicoBohlinger/amam_2025.pdf#page=2) | Shared encoders and decoders transferred locomotion across robots. | They receive grouped joint and foot readings and descriptions such as joint axes, limits and torque. |
| [Tang and Ha, limitations](https://arxiv.org/pdf/2109.02869#page=10) | Shared sensory modules can use history and previous actions to handle reshuffled observations. | The authors explicitly require fixed action order. [Masked sensory-temporal attention](https://arxiv.org/pdf/2409.03332#page=3) also supplies sensor type and within-sensor channel position. |
| [SymLA, Eq. 6 and Fig. 5](https://arxiv.org/pdf/2109.10781#page=6) | Reusing a recurrent update per connection preserved performance with shuffled observation and action order in three classic control tasks. A conventional recurrent baseline degraded. | The experiments choose one discrete action. Here several continuous motors act together. Per-connection state also costs memory. |
| [Moirai, Eq. 2](https://arxiv.org/pdf/2402.02592#page=4) | Attention uses relative time and a learned bias for *same wire* versus *different wire*. In [Table 7](https://arxiv.org/pdf/2402.02592#page=8), replacing this with learned IDs randomized during training worsened normalized forecast error from 0.655 to 0.904. | This is time-series forecasting. It measures neither action effects nor closed-loop reward. |
| [S5 in control, §§3.2–4.4](https://arxiv.org/pdf/2303.03982#page=8) | A recurrent state-space model beat LSTM on average across six control tasks with randomly projected observations and actions. | Projections produced fixed sizes. Transfer failed on unseen pendulum swing-up. In [Table 5](https://arxiv.org/pdf/2303.03982#page=16) the authors' GRU beat S5 on noisy stateless pendulum, 0.61 to 0.55. |

## What ordinary experience can tell us

Passive observations can teach persistence, rhythms and which readings
move together. Logged commands add evidence about responses and delays
where commands varied. [Forgione et al.](https://arxiv.org/pdf/2308.13380#page=11)
learned to predict previously unseen systems from examples. Their stable,
single-input systems received random inputs, an important source of information.

Suppose two candidate worlds produce a change equal to either the first
or the second motor command. If the two commands have always matched,
every measured outcome fits both worlds. No amount of memory identifies
which motor will matter when they disagree. Ordinary play may supply the
missing contrast without a dedicated probing routine. A simulator can also
measure both futures from the same start. Full identification can be
unnecessary when both worlds favor the same action, as illustrated in
the linear setting by [van Waarde et al.](https://arxiv.org/abs/1908.00468).

Our [belt-drive replay](../round-6/recordings.md) shows why to check this.
Fit 341 beat repeating the last speed by 4% at 400 ms. Hiding the upcoming
voltage actually helped at 80 ms. A recorded trajectory gives no measured
outcome for an alternative voltage.

## Tests in order

1. **Check the symmetry first.** Independently reorder sensor and motor
   columns across the entire history, current readings, candidate commands,
   saved state and labels. Keep time and reward fixed. Sensor predictions
   must follow the sensor permutation. Candidate scores must agree within
   rounding. For a unique winner the command must follow the motor permutation.
   Permute the actual proposal vectors, since regenerating them from the
   same seed can change the physical choices. Test padding, missing readings,
   duplicated channels and real zeros separately. A [silent reversal](../round-5/motor-switch.md)
   changes the future mapping only. Measure recovery time separately.
2. **Change only how channels interact.** Compare today's pooled predictor
   with one shared function of each sensor history, motor history and proposed
   value, summing signed contributions per sensor. [Hartford et al.](https://proceedings.mlr.press/v80/hartford18a/hartford18a.pdf#page=3)
   give the symmetry for independent row and column permutations. Compare
   against [set attention](https://proceedings.mlr.press/v97/lee19d/lee19d.pdf#page=4)
   with sensor queries and motor keys. Keep signed values. Softmax over one
   motor always gives weight one, and [duplicating every key and value](https://ijcai.org/Proceedings/2020/0194.pdf#page=3)
   leaves its average unchanged. Test a sensor with no responsive motor and
   two motors whose effects add or cancel. Never treat attention as proof
   of a physical connection.
3. **Change only time.** Compare ordered eight-step projections, the existing
   [per-wire GRU](../round-5/ports.md#replacing-the-eight-samples-with-learned-memory),
   a shared diagonal state-space recurrence and causal temporal attention.
   First match context, then vary how far back useful evidence occurs.
   Keep reward history fixed. Mask future steps and allow full interaction
   among simultaneous completed readings. Give each proposed future private
   state. Only the executed command and real outcome advance live memory.
   [Longer windows](../round-6/capacity.md) hurt delayed control here and
   [earlier GRU results](../round-5/README.md) varied by route. Remembering
   a cue and assigning credit for a late reward [can fail independently](https://arxiv.org/pdf/2307.03864#page=2).
4. **Require better decisions.** Match generated starts, commands, labels,
   updates and proposal menus. Report parameter count, training cost and
   decision latency by channel count. Compare persistence, last slope and
   a causal linear fit on identical histories. Score motion error and
   [reward lost by picking the worse branch](../round-6/pair-audit.md)
   separately. Then test fresh counts and body families under ordinary and
   delayed control. Include zero commands, per-body failures, goal changes
   and paired uncertainty across training runs. An improvement in average
   error alone would leave the control question open.
