# Does learning the difference between two actions improve control?

A body can keep moving after its motors stop. A good forecast of that
motion may still give a planner little help choosing between commands.
This study changes the training loss of the existing [shared
predictor](ports.md). Both conditions see the same simulated outcomes.
The [branch study](branches.md) varies where additional outcomes come from.

[Seitzer, Schölkopf and Martius](https://papers.neurips.cc/paper_files/paper/2021/hash/c1722a7941d61aad6e651a35b65a9c3e-Abstract.html)
estimate when actions influence objects using conditional mutual information.
Two recent preprints tackle related problems in latent world models.
[DWM](https://arxiv.org/abs/2607.18715v2) adds a training head to separate
passive motion from action effects. [AD-WM](https://arxiv.org/abs/2609.30264v2)
trains auxiliary heads to recover actions from predicted transitions and
tests planning separately from prediction. Here we can directly measure
the difference at a copied simulator state. We need no extra learned head.

## Design fixed before training

For each initialization from 130 through 135, generate 1,024 episodes of
32 decisions, equally split across varied sliding, lattice, rotor and
contact worlds. Each has two readings and two motors. At each decision,
copy the simulator before stepping it. Send a uniform random command
`a` in [−1, 1] per motor to the original and `−a` to the copy for 100 ms.
Only the original continues. Both predictions use the same eight prior
command and motion pairs, padded with zeros at the start. Only the loss
sees both new outcomes. No body labels, hidden state or rewards enter
training. Leave the tether closed.

Both conditions use the same 32,768 prefixes and 65,536 simulated
transitions. Keep pairs together during shuffling. Match initial weights,
batch order, the width-48 network with 3,745 parameters and all optimizer
settings. Eight passes of 64 pairs per batch give 4,096 Adam steps at
0.002. Count both labels even when a command has no immediate effect.

Let `e+` and `e−` be predicted minus measured changes for the two commands,
each divided by the usual scale 0.1. Use `ρ(x) = sqrt(1 + x²) − 1`.
Average losses across pairs and readings.

| Condition | Loss |
|---|---|
| Paired prediction | `P = mean((ρ(e+) + ρ(e−)) / 2)` |
| Extra emphasis on action effects | `(P + mean(ρ((e+ − e−) / 2))) / 2` |

Halving the difference keeps the residual in single-command units. For
small errors the paired loss gives equal quadratic weight to the average
error and the half-difference. Equal mixing doubles the relative weight
on the half-difference, while retaining a penalty for wrong forecasts on
both commands. The weight is fixed without tuning. Reversing the motors
together tests only the part of the response that changes sign under
this reversal. A response shared by opposite commands can still depend
on the size of the action.

## How to judge the result

Freeze both networks. Use the existing two-step grid planner and its
usual goal readings, exploration and native rewards. Each initialization
gets four consecutive trial seeds, starting at 20000 for 130 and ending
at 20023 for 135. Pair cases on each seed and body. The primary control
outcomes are average reward in the first five seconds on the ordinary
arm and on the delayed arm, reported separately. Also report reward
over 20 seconds, raw drone performance and crashes. Show paired trial
wins and differences averaged within each training seed. The 24 trials
per body share six fitted models per condition.

Use the standard independent source panel to measure displacement RMSE
by family. On each test body, use the standard separate 200-command
random replay for displacement RMSE and action-effect RMSE in raw
units. Compare the predicted difference under `a` versus `−a` with the
measured difference from copies of the same state. Compare with
predicting zero difference. Also measure the difference at two decisions
with each command held constant, using each model's own imagined second
history. Keep all probes out of the control trial.

The delayed arm executes the previous command, so the true immediate
effect is zero. Its one-step error measures spurious response. The second
step reveals the first command's effect. A drop in forecast error alone
cannot establish better control. Treat a gain confined to one arm as
specific to that test. These are development simulations on fresh
instances of familiar tasks. They cannot establish transfer to hardware
or the ability to infer unobserved alternatives from logged data alone.
