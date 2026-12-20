# Can learned physics provide extra training data?

## Why try it?

[Waymo's world model](https://waymo.com/blog/2026/02/the-waymo-world-model-a-new-frontier-for-autonomous-driving-simulation/)
can continue a scene along different driving actions. The useful question
for this experiment is whether a learned predictor can supply *alternative
consequences* of actions we did not take. A dataset of past actions alone
does not answer this question. [Waymax](https://waymo.com/research/waymax/)
illustrates a limitation of passive playback when actions change.

[Model-Based Policy Optimization](https://proceedings.neurips.cc/paper/2019/hash/5faf461eff3099671ad63c6f3f094f7f-Abstract.html)
tests short model rollouts from recorded states for policy optimization.
[Synthetic Experience Replay](https://proceedings.neurips.cc/paper_files/paper/2023/hash/911fc798523e7d4c2e9587129fcf88fc-Abstract-Conference.html)
uses a diffusion model to expand experience. Here a second predictor of
the same size learns from predicted physical changes. That is a different
training objective. We have no camera model, natural video or real telemetry.

## Design fixed before running

Use development simulations only. Keep the tether closed. Generate
1,024 episodes of 32 transitions on the four varied training families,
two wires for readings and two for commands. Keep a balanced mixture of
32,768 transitions. A teacher sees this base dataset only. It has the same
3,745 parameters as the student, the original eight-step context, a new
initialization and 4,096 updates of 128 examples. After training it is
frozen. Predict the response to a fresh random command and optionally feed
the predicted result back for three more actions. A learned rollout never
calls the simulator for its target or reads hidden physics.

Each student receives the same base data and 32,768 additional examples.
Use the same student initialization, training order and 4,096 Adam steps
at 0.002. At a given depth the teacher and simulator alternatives start
from the same history, see the same new commands and use the same restart
points. The physical comparison uses a private simulator copy. A real
prefix ends *before* the first alternative command. Report all seven cases.

| Additional examples | Purpose |
|---|---|
| Repeat the base | Reference with identical student updates |
| Repeat, twice as many updates | Match the sum of teacher and student optimizer steps |
| Learned, one step | Alternative actions without accumulating prediction error |
| Simulated, one step | Check if correct labels for those same actions help |
| Learned, four steps | Include contexts created by the model itself |
| Simulated, four steps | Check if the same length of real branches helps |
| Fresh episodes | Use the same number of new transitions on independent bodies |

The two learned cases reuse the same teacher per seed. Separately count
physical labels, synthesized labels, teacher and student updates. Doubling
optimizer steps does not match inference or generation cost. The simulator
is cheap here, so synthetic labels must earn their place.

## What to measure

Use six training seeds 100–105. On fresh simulation prefixes, measure the
teacher's error in cumulative change at 1, 2, 4 and 8 decisions under new
commands against the physical continuation. Compare with predicting no
movement. Check student source error and test each frozen student with
the existing two-step grid planner, same target access, on four paired
trials per seed (17000–17023) on the original arm, delayed arm and raw
drone. Report first-five-second and whole-visit control, action-effect
error, crashes and each training-seed difference from replay. The two
arms are the primary tests. Keep them separate. The drone is a failure
check. We also compare each generated condition with its matched physical
branches and extra rehearsal. A forecasting improvement alone does not
establish better control or transfer to hardware.
