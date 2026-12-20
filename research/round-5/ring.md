# Does feedback teach the controller to stay on a ring?

A controller can get a good reward by driving toward the center on
every task. Would its actions change if the highest reward were some
distance away? On the same body, give two identical copies different
rewards from the first decision onward. Score both trajectories on
both objectives. This protocol is fixed before fitting.

The ring is a new reward function on the four familiar development
families. It never appears in pretraining. The test allows the existing
learner to adapt during its own visit. We do not change the planner or
learning rules, carry test experience to another visit or train another
model on these outcomes. The rover and tether stay out of this study.

## What changes?

Use the [generated body](../../lab/continual/lifetime.py) with five
readings and three motors. Let d be the distance to the center after a
command, the Euclidean norm of the first two underlying readings.
Keep the generator's native wiring. The simulator alone knows the
coordinates used for scoring. No wire identities, reward formula,
preferred radius or task label reach either controller.

| Feedback throughout one visit | Score after each command | Maximum |
|---|---|---|
| Center | `2 / (1 + (d / 0.6)²) − 1` | At d = 0 |
| Ring | `2 / (1 + ((d − 0.6) / 0.3)²) − 1` | At d = 0.6 |

Use paired initial states, physics, visible readings, motor wiring,
exploration draws and proposals. Under identical commands, changing
the reward must leave all physical observations identical. The initial
reward input is zero. Only the reward from the assigned condition is
returned to the learner. The action at each decision precedes the
reward it earns. Different choices can then produce different states.
After the visit, compute both scores from the realized readings.

## Four trained candidates

Use fresh initializations 240–245. Keep the existing pretraining
recipes, each with 4,096 episodes of 32 decisions, eight passes and
8,192 Adam updates. Pair each controlled comparison by initialization.

| Case | Pretraining | Evaluation |
|---|---|---|
| `motion` | Original [motion gains](center-check.md), 4,058 weights | Frozen weights, temporary fit on recent rewards |
| `centered` | Same model with centered gain scores | Frozen weights, temporary fit on recent rewards |
| `teacher` | [Recurrent wire model](wire-path.md), 4,002 weights, measured history | Slow updates and a separate frozen copy |
| `mixed` | Same recurrent model with half the updates on four-step forecasts | Slow updates and a separate frozen copy |

Use `balanced.fit` in motion mode and `wire_path.fit` with the two
named schedules. The two architectures have different pretraining
targets and adaptation rules. A difference between architectures
cannot isolate the cause. The within-model intervention changes only
the scalar reward. This separates use of task evidence from successful
control, a distinction also made in [Rakelly and colleagues' research on
task inference and control](https://proceedings.mlr.press/v97/rakelly19a.html).

Use four consecutive test seeds per initialization, 31000–31023 in
total. For each seed test slide, lattice, rotors and contact. Start
each visit with a fresh copy. Use 200 decisions of 100 ms each, eight
initial random commands, then 15% exploration, 25 proposals and the
existing two-step planner. The slow recurrent controller updates all
weights at 0.0001 on the latest 32 measured transitions. The frozen
recurrent controller updates its state from commands and motion only.
It must choose the same commands under either reward. Treat any
disagreement in this negative control as a failed check.

Run two shared controls on the same initial conditions. One sends
zero on every motor from the first decision. One always executes
the command from the random exploration stream. Neither uses reward.
Score both on the center and the ring.

## How to decide

For each learner and update rule, the primary outcome is **ring score
under ring feedback minus ring score under center feedback**, averaged
over decisions 101–200. For the opposite direction subtract center
score under ring feedback from center score under center feedback.
Also report each difference over all 200 decisions, absolute scores,
paired wins and the six initialization means. Do not compare numbers
from different reward functions by subtraction.

First average the four physical families within a seed. Count strict
wins on the resulting 24 paired differences, then average the four
pairs within each training initialization. Require a positive overall
mean and positive means on at least five of the six initializations
for an improved response. Apply this criterion separately to each
learner. For useful absolute ring control, also require the last-half
ring score with ring feedback to beat **both** zero and random commands
by the same criterion, separately. A difference can be positive merely
because the other copy was especially poor at the new task.

Record how many planned commands differ and the first differing
decision. A divergence shows an effect of feedback on the subsequent
trajectory. It cannot establish that the learner inferred a particular
radius or understood the reward formula. A stationary body can already
be close to the ring, and staying near a radius does not require
traveling around it.

## Raw measurements

Each `runs` entry contains `init`, `case`, `method`, `parameters`,
`updates` and 16 `trials` keyed by `body` and `seed`. The two outer
keys `center` and `ring` select the feedback received. The same two
keys inside select the scoring rule. Each score contains `mean` for
the whole visit and `late` for the last 100 decisions. For example,
`trial.center.ring.late` scores the second half of a center-feedback
visit on the ring objective.

Each trial also stores `plans`, `changed` and `first_change`. The
last field counts decisions from one and is null for identical choices.
The `motion` row for each initialization holds a shared `controls`
list with the same body and seed keys. Each control has `neutral` and
`random` entries with the two scoring rules and time windows.
