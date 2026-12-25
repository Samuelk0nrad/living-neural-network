# Does the network remember what its own motors do?

Recorded on 23 December before evaluating the paired-wiring study. We can already test whether a [forecast distinguishes nearby actions](direction-design.md). Here we ask a more specific question. If a body looks identical and the meaning of its commands has changed, can the network use past evidence to predict that difference and make a better first move?

The idea of identifying a robot from its history of commands and measurements appears in [Yu et al., 2017](https://arxiv.org/abs/1702.02453). They trained a separate estimator of physical parameters. Our question is whether the existing shared recurrent state carries useful information without such an estimator. [Bush et al.](https://arxiv.org/abs/2504.01871) motivate testing whether an internal representation affects behavior through an intervention. Here we exchange whole memories between two histories. That cannot identify a specific internal representation or demonstrate planning.

## What stays identical

Take two independent copies of one body. The second negates every motor command before it reaches the physical actuator. Neither controller sees the sign. On each copy use the same anonymous sensor order, start, feedback, motor noise and either zero or 40 ms motor lag. Give the same network every reading at the full 40 ms rate. Neither the wiring sign nor a command instruction enters its sensory input.

On the first body issue an independent uniform vector in [−1, 1] on each of twelve 40 ms events. On the second issue the opposite vector. Record the command **as issued** in each recurrent history. The physical inputs match exactly. Then issue two zero vectors to give both histories identical most recent commands and clear the delayed queue. Check that the histories agree on every observation and reward. At the next update (560 ms) the two copies have identical current and previous readings, rewards, elapsed times, motor noise and previous commands. Only recurrent memory can distinguish them.

Use the same starts for two negative controls. Initial measures the first decision before any previous command. Silent replaces the twelve random commands by zeros and waits just as long. Both must produce identical memories, commands and predictions across the two signs. The silent physical trajectory can differ from the stimulated trajectory. Compare **within** a pair for evidence of memory. A difference in raw reward between the two kinds of trajectories could have other causes.

## Two questions on the same pair

1. **What does it predict?** Ask each copy to estimate the consequences of the same two opposite vectors, +v and −v, drawn independently of the earlier commands and controller noise. Commit the predictions before measuring any consequences. Record the order of the predicted returns.
2. **Does that memory help it act?** Allow the network to choose its own command. In a separate copy exchange just the hidden states immediately before reading the release packet. Verify that this produces exactly the command from the opposite wiring. Compare the consequences of the command from matched memory with the command from exchanged memory. Hold the original controller state fixed when evaluating either first command. This isolates what changed in that command.

Try each of the four commands on its own private physical copy. Record the first 40 ms of reward. Also record mean reward over four 40 ms events under two continuations.

* **Coast.** Issue zero after the first command. The score for +v in the original wiring must equal the score for −v in the other wiring, and conversely. Every nonzero difference changes sign. A model without identifying information must average half credit on these pairs. This mechanically clean test changes the continuation from the one used in [training](effect-design.md).
* **Closed.** After the first command, let the original controller react to fresh observations and rewards in each copy for three more events. The physical lag, common random draws and actual issued commands are preserved. This uses the continuation policy of the 160 ms training objective. The initial forced history remains different from ordinary practice. The first action can affect later commands, so an exact reversal of outcomes is no longer guaranteed.

Count physical ties separately. A predicted tie earns half credit for order. Report the fraction correct and the fraction weighted by absolute reward gap. Among actual reversals report the fraction for which the forecast gets **both** signs strictly correct. At 40 ms lag the first reward has no information about the new command. Accuracy there is undefined. Retain the difference in mean reward between matched and exchanged commands, including ties. Each start contributes both signs. The body-level differences are also reported. Statistical replication requires independently trained networks. Neither signs nor command alternatives count as independent training trials.

## Interpretation and replay

After a development check on eight starts (8146730–8146737), we added a sensitivity measurement before the repeated comparison. Drop each body in turn and recompute gap-weighted accuracy on the others. A single body's large reward differences can dominate a pooled result. This check is descriptive.

Useful movement with weak forecasts would show that motor memory is more useful than the tested readout suggests. Better forecasts without a matched motor gain would leave open how to turn that information into a decision. A positive motor gain could reflect a useful response to the history of commands alone or their relation to readings. This test does not decode a model of the body. The sign is fixed throughout each life. Recovery when the sign changes during a life is a separate [protected outcome](confirmation.md). The live policy receives no forced exploratory commands, alternate memory or simulator responses from these diagnostic copies.

The [implementation](../../lab/continual/loop/wiring.py) accepts an ordered mapping of reader names to frozen weights. The caller supplies starts and may choose a subset of the seven main bodies. The start and tape number 120477 determine the twelve past vectors and the independent query. One model's decisions never steer any other model's history. The archive records the controller identities, stimuli, both first commands, forecasts, hidden-state distances and each sequence of four rewards. The [tests](../../lab/tests/test_loop_wiring.py) check the pairing and lag invariants.

For a separate development example with the [Round 12 environment](reproduce.md), run from the repository root with an unused output path.

```sh
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
.venv/bin/python -m lab.continual.loop.wiring \
  --reader W research/round-12/development/pilot-w/step-3072.npz \
  --starts 8146730 8146731 --jobs 2 --out /tmp/round12-example-wiring.npz
```

## Do the motor and forecast outputs agree about direction?

We added this diagnostic after seeing the off-study motor advantage and poor forecast accuracy, before measuring starts 336000–336015 or the twelve paired continuation blocks. Given a symmetric pair of pulses v and −v, compare which one is closer in Euclidean distance to the controller's actual motor output. Their squared distances differ by four times the dot product between v and the output, up to sign. This is a measurement on stored data. It requires no additional training or simulator run and has no influence on the command. Neither the robot nor its evaluator gets to issue the pulse it rates higher during ordinary visits.

Measure how frequently proximity to the sent command and the explicit value forecast each identify the better pulse, weighting by the absolute measured reward difference. With no identifying history, identical commands across opposite wirings imply exactly half credit on the coast test whenever the two outcomes differ. This checks the calculation. Stronger performance from command proximity could indicate information that the forecast does not use well. The comparison cannot tell us whether the network internally models the pulse.

The pilot compares W, BO, BX, BY and BZ on the same 16 starts, seven bodies and both lags. The [paired consequence study](consequence-design.md) repeats this design with distinct starts and independent training runs. Preserve each horizon separately. A short physical pulse is especially hard to distinguish before a delayed motor has had time to move.
