# Can the combined learner train on its own forecasts?

## Reason to run this experiment

An even mix of one-step and four-step training raised the two-arm average
from 0.023 to 0.072 in the [schedule comparison](mixed-horizon.md). The
ordinary arm still lost 0.010 over a full visit. That predictor knew which
readings were distances to minimize. The [combined model](integration.md)
has to learn reward as well as motion. It updates one recurrent state on
each wire. We want to know whether the same training idea improves the
model we would actually keep.

[Hansen, Su and Wang, equation 3](https://arxiv.org/pdf/2310.16828#page=4)
jointly train multi-step dynamics and reward predictions in a latent
control model that also learns a value function. Our existing predictor
operates on readings. We leave its architecture and planner unchanged.
There is reason for caution. In [Hafner and colleagues, figure 8](https://proceedings.mlr.press/v97/hafner19a/hafner19a-supp.pdf#page=14),
adding a multi-step objective slightly reduced performance for one of
their models. An accurate longer forecast need not give a better choice.

## Protocol fixed before fitting

Use the original 4,002 weights, eight memory values per wire, four
training layouts, four source families, 4,096 episodes of 32 decisions,
eight passes and 8,192 Adam updates at 0.002. Each update uses four
complete episodes. Use six new initializations, 190–195. Each schedule
receives identical initial weights, episodes, targets and minibatches.
Hold out the tether and rover completely. This is a development study.

In every schedule use the existing one-switch donor permutation.
Choose the boundary uniformly from 8, 12, 16, 20 and 24. This keeps
four-step blocks inside a physical trajectory. A change of body's
absolute readings is never a motion label. The actual command and
change history continues through the switch. No boundary indicator
is available to the network. The aligned cuts mean we must rerun the
one-step reference here.

| Training schedule | Updates using measured history | Updates using four-step forecasts |
|---|---:|---:|
| Measured history | 8,192 | 0 |
| Even mix | 4,096 | 4,096 |
| Four-step forecasts | 0 | 8,192 |

Use the [same independent schedule ranking](mixed-horizon.md) for whole
updates, with half the batches in each pass assigned to each objective
in the mix. All schedules score 1,048,576 motion and reward predictions
per fit. Four-step training uses extra recurrent operations. We count
examples and optimizer steps separately from computational cost.

For a forecast block start from the real reading and the recurrent
state built from prior real outcomes. Apply the four recorded commands.
After the first command, advance both readings and memory using only
the model's own predicted changes until the block ends. Score the
error in **cumulative motion** at each endpoint with the original
scaled pseudo-Huber loss. Add the same half squared error for each
predicted reward against the actual reward. Differentiate both losses
through the imagined readings, the imagined state updates and the real
history before each start. The next block uses the real trajectory
again. No imagined transition enters the live learner.

## Outcomes and decision

Evaluate each network using the [same visits](integration.md) and
25-command, two-step planner as in the original combined study. Use
four paired lives per training seed on each route, 26000–26023 for
arm, drone and tracker and 26100–26123 for slide, discs and rotors.
Use slow online updates and frozen weights. Include zero commands for
context. A held-out copy from each previous visit still supplies the
comparison without intervening experience.

The primary comparison is **even mix minus measured history** on early
return reward with slow updates. Require gains on both routes, with
positive changes for at least five of the six training seeds separately
on each route, and no increase in mean drone crashes to recommend a
change. Report the other schedules, frozen comparisons, full returns,
differences from the paused copy and all training-seed means regardless
of that decision. Each life supplies one paired score per measure.
The two routes use the same trained models. They are separate tests of
the same weights. Neither is evidence about physical robots.
