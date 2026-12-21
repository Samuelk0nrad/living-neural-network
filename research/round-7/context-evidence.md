# Can a frozen world model learn a new machine from its recent history?

**Test whether earlier commands help the model predict the difference
between two possible next actions.** A motor wired backwards and one wired
normally can give identical readings while stationary. Extra history
helps only if it reveals something about that difference. Synthetic
pretraining can teach a model how to use such evidence. Transfer depends
on the kinds of machines, commands and measurements it has experienced.
These studies concern motion. The [first Round 7 experiment](memory-protocol.md)
isolates reward history while holding the motion predictor fixed.

## What the starting papers establish

[Forgione, Pura and Piga, §§3–4](https://arxiv.org/pdf/2308.13380#page=8)
separate two questions. A causal decoder predicts the next reading as
measurements arrive. An encoder–decoder sees a measured past and a
proposed sequence of commands, then predicts the entire response without
further measurements. The second question is closer to planning.

Their synthetic systems have one input and one output. They sample
stable linear systems of orders 1–10 or two filters of orders 1–5 around
a random static nonlinearity (Wiener–Hammerstein). Commands are Gaussian
white noise and outputs are standardized. For simulation they train
5.6 million weights with 400 observed and 100 forecast steps. The linear
run uses one million updates in batches of 32. The nonlinear run starts
from those weights and adds five million updates.

On 256 systems per class, [Tables 2–3](https://arxiv.org/pdf/2308.13380#page=14)
show the cost of fast adaptation. With clean histories, root mean squared
error (RMSE) was 0.013 against 0.007 for linear subspace identification
and 0.112 against 0.072 for a nonlinear fit given the true structure.
At context noise 0.1, the transformer won the linear comparison
(0.049 against 0.092) and lost the nonlinear one (0.172 against 0.101).

[Rufolo et al., §§3–4](https://arxiv.org/pdf/2410.03291#page=7)
separate evidence about the machine from evidence about its current
state. Two disjoint traces come from the same machine. One describes
its behavior. Ten measured steps of the other initialize a 100-step
forecast. A recurrent network compresses longer histories to 400 tokens.
Each model saw 32 million newly sampled training examples. The nonlinear
filters now have orders 1–10 and output noise has standard deviation 0.1.

| What changed | Test RMSE |
|---|---:|
| 400 / 800 observed steps | 0.166 / 0.143 |
| 16,000 / 40,000 observed steps | 0.128 / 0.128 |
| 16,000 steps, binary commands replacing Gaussian commands | 0.3094 |
| Binary commands after 40,000 extra training updates | 0.1058 |

[Table 1 and §4.4](https://arxiv.org/pdf/2410.03291#page=10) compare
separately trained models across history lengths. The binary test changed
the commands within the same class of physics. Recovery required changing
weights. Predicted uncertainty widened under this shift, but the plotted
bands alone cannot establish calibration on unfamiliar machines.

## Which results transfer to anonymous wires?

**Closest architecture.** [Yin et al., TrajWorld, §§3–5](https://arxiv.org/pdf/2502.01366#page=3)
alternate attention through time on each scalar with attention across
scalars at each time. Their main corpus spans 719 million steps from
80 environments. The model omits environment IDs but learns column
identities and uses bins bounded by training extrema. In a
[separate pendulum experiment](https://arxiv.org/pdf/2502.01366#page=15),
training gravity was 8–12 m/s² across 60 environments and testing
gravity was 6.5–7.5 across five. History cut mean squared prediction
error from 0.000017 to 0.0000029. Their [control test](https://arxiv.org/pdf/2502.01366#page=21)
used target data, a learned proposal policy and 128 candidate sequences.
Pretraining raised Hopper return from 1,090 to 1,401 and reduced
HalfCheetah from 5,858 to 5,809 over three seeds. Random proposals
performed poorly across models.

**Strongest direct planning evidence.** [Schubert et al., §5.2.2 and Fig. 7](https://arxiv.org/pdf/2305.10912#page=13)
trained on expert trajectories from up to 10,000 simulated walkers. On
ten unseen walkers the 362-million-parameter model reached roughly half
the maximum return when planning with predicted rewards. The same
weights used to imitate actions transferred poorly. All walkers shared
a locomotion goal and came from the same procedural family.

**A warning about synthetic rollouts.** [Ferreira et al., §4 and Appendix F](https://arxiv.org/pdf/2409.14084#page=5)
mixed random neural dynamics with momentum, shuffled coordinates and
supplied 1,000 simulator transitions. A policy trained inside the model
scored 196.5 on CartPole against 200 for direct training, but tied random
on MountainCar and barely beat random on Pendulum. Selection used
target-environment validation and the best checkpoint per seed.

## What has worked on hardware?

[Rufolo et al., 2026, §§6.1–6.2](https://arxiv.org/pdf/2610.13411#page=15)
trained on simulated nonlinear filters with random multisine commands.
Frozen weights plus recorded context gave [belt-drive RMSE](https://arxiv.org/pdf/2610.13411#page=18)
of 0.068 and 0.055 on two records. A fitted dynoNet did better
(0.062 and 0.047), while a linear autoregressive model with inputs did
worse (0.433 and 0.179). The paper initializes from four measured test
samples. The [current benchmark loader](https://github.com/MaartenSchoukens/nonlinear_benchmarks/blob/master/nonlinear_benchmarks/benchmarks.py#L80-L91)
allows ten after the 400 training samples on each of records 11 and 12.
Report those protocols separately.

[Our earlier replay](../round-6/recordings.md) used overlapping 400 ms
windows on five records of that machine. Fit 460 did better on average
when the upcoming voltage was hidden. [Using both published start
times](drives.md), a constant estimate from eight past changes beat every
checkpoint over both full test periods. The model clocks differ from the
recording rate, which limits direct comparison. Neither replay tests
physical control.
[Jian et al., §3.3 and Table 1](https://arxiv.org/pdf/2602.07173#page=4)
did apply commands to hardware. After synthetic pretraining and real
motor fine-tuning, they reduced ramp tracking RMSE on a two-inertia rig
from 1.70 with physics-based feedforward to 1.13. They knew the signals were
velocity and torque current and used a frequency sweep for context.

## Three experiments that could change the decision

1. **Can history identify the wiring?** Keep the [eight recent transitions](../round-6/two-step.md)
   and planned commands fixed. Supply an earlier, disjoint trace from the
   same simulated machine, then replace it with an equally long trace
   from a different machine with the same layout. Include an empty trace.
   Compare the predicted and measured *difference* between paired actions
   from identical states. A gain surviving the swap is weak evidence
   for identifying that machine.
2. **Does attention earn its cost?** Compare the [shared predictor](../../lab/continual/ports.py),
   a recurrent control and temporal plus cross-wire attention on identical
   histories, examples and updates. Preserve wire identity within a trace
   through shared processing. Permuting channels and undoing the output
   permutation should preserve forecasts. Use only past data for scaling.
   Vary command patterns independently of physics and withhold a whole
   pattern and mechanism. Report latency and parameter count.
3. **Does better prediction improve choices?** Keep [the same proposal budget](../round-6/budget.md)
   and reward correction. Measure wrong-choice cost on simulator copies,
   then reward, crashes and falls on fresh paired runs with immediate and
   delayed motors and changed goals. Include the cold start in elapsed
   time. Require improvement across independent fits without extra
   failures. [Better labels already failed to guarantee better control](../round-6/branch-choice.md).
