# Running the shared controller

The trained controller fits in a single NumPy checkpoint. Most files here generate training experience, test a hypothesis, or check an archive. You can trace the model itself in three files.

| What to inspect | Where to start |
| --- | --- |
| The learned operation | [Loop.forward and Loop.motor](cell.py) apply two affine maps with a gated recurrent update. Every sensor–motor pair shares them. |
| The same weights at inference | [Weights.advance and Stream](policy.py) hold one state's history for each body and pass motor commands back into subsequent calls. |
| Time and observations | [Rhythm](rhythm.py) receives the next packet, sends an immediate command and can process another packet 40 ms later. Both calls use the same cell. |

The network receives anonymous scalar measurements, feedback, changes since its previous reading, its issued command, an independent random input per motor, elapsed time and a compute price. Rows in the output map have different meanings. [The architecture note](../../../research/round-12/architecture.md) identifies which outputs received training. The direct driver issues a motor vector without querying another network or evaluating a menu.

## A complete 20-second visit

From the repository root in the [NumPy environment](../../../research/round-12/reproduce.md), the following runs the first Changing checkpoint on the existing cart and pole with ordinary motors. The simulator name selects the environment. The model sees only the measurements and feedback.

```python
import numpy as np
from lab.continual import motion_check
from lab.continual.loop import cohort, policy, rhythm

seed = 460000
plant = motion_check.body("cartpole", seed)
weights, info = policy.load(cohort.MODELS / "utility-changing-201260.npz")
agent = rhythm.Rhythm(weights, len(plant.observation), plant.motors, [seed])
feedback = np.zeros(1)
rewards = []
for _ in range(250):
    u = agent.start([plant.observation], feedback, requests=[True])
    early = plant.step(u[0], ticks=2)
    v = agent.middle([plant.observation], [early])
    late = plant.step(v[0], ticks=2)
    score, feedback = agent.complete(np.array([late]))
    rewards.append(score[0])
print(weights.count, np.mean(rewards))
```

This example uses both readings every cycle, with no learned withholding of sensor updates. It reproduces [the full-rate evaluation](streaming.py). Changing uses 101,640 parameters. The same checkpoint runs on other sensor and motor counts. A different body needs a fresh state of the corresponding shape. Restarting clears the history. No weights change during a visit.

**Why two calls in the example?** The interface groups two 40 ms intervals. It draws a random value for each motor at the first packet and reuses it on the second, just as in [training](online.py). Calling `Stream.receive` independently for every packet resamples those values and changes the trajectory. The first call uses a normalized initial interval of 1, then continuous full-rate readings use 0.5. When a measurement is skipped, the next reading covers both intervals.

## Following an experiment

* [Practice](practice.py) samples training worlds. [Training](train.py) updates and checkpoints the same shared weights. [Pretraining](pretraining.py), [online practice](post.py) and [goal variation](utility.py) define different experience and objectives.
* [Action effects](effect_learning.py) and [forecast tests](effects.py) branch copies of the world to measure differences between commands. This privileged information stays with training and evaluation. [The independent series](consequence.py) and [search analysis](breadth.py) distinguish forecasting, the hypothetical value of following a forecast and actual steering.
* [Self-assessment](assessment.py) uses the recorded forecasts and actual outcomes to test whether confidence identifies harder decisions. It checks each method at its training horizon and shows how much each body contributes to action ordering.
* [Shortlists](shortlist.py) measure mistakes among the most useful actions. [Changing purposes](purposes.py) holds each physical setting fixed while changing its reward. [One-step learning](teaching.py) uses steering on the next training batch to adjust how much to practice three kinds of prediction. These studies share the original motor interface.
* [Spare calls](spare.py) can update memory while a command remains in effect. [A different experiment](imagine.py) maintains multiple paths through tied weights. The live file determines which behavior is present.
* [Single-decision interventions](silent_value.py) compare the same command with different amounts of private computation. [Local motor updates](actor_credit.py) measure whether predicted and physical consequences would teach the controller to change a command in the same direction.
* [Request gradients](depth_audit.py) check whether the signal used to teach a second update agrees with its measured benefit. [Learning from measured returns](depth_learning.py) runs the later trajectory from each possible depth during training. [The comparison](depth_return.py) tests the trained requests against spending the same amount of computation elsewhere.
* [Generated worlds](time_credit.py) and [project bodies](lasting.py) show what happens when we follow the consequences of one command for up to 1.28 seconds. [Learning the horizon](temporal_learning.py) trains one set of duration weights from later steering. The [matched tests](temporal.py) include a fixed copy of the average weights and a shuffled schedule.
* [Early protection](warmup.py) starts each method from the same pretrained weights. [Parameter updates](warm_learning.py) control when each weight can move. [Measurements](warm_eval.py) compare steering with and without memory and score predictions on common histories at four training stages. [Transfer](warm_transfer.py) checks the final controllers on 20 tasks in a second simulator.
* [Goal schedules](duration.py) vary pretraining and the fraction of lives with changing goals. [Duration](duration_fixed.py) and [frequency](frequency_fixed.py) replay the precise files installed in the viewer. [Failure counts](stability.py) compare events by body and motor delay on those same visits.
* [Scaling](capacity.py) varies training duration, network width and continued forecasting. [Timing at larger width](cadence.py) tests what happens when the same controller can decline a second observation. [Online training settings](refit.py) compare smaller updates and reliable packet delivery from identical wide parents. [Length of training visits](exposure.py) changes the duration of a life and the span of the gradient independently for the longer visits. Both training comparisons use [the same continuation code](continuation.py). [Continuing the same worlds](practice_length.py) checks when performance changes within a life. [External evaluation](external.py) transfers the same checkpoint to a second simulator. [Repeated starts](crossed.py) separate a training run from its evaluation worlds, and [larger bodies](unseen.py) exercise more wires.
* [The live adapter](live_files.py) maps a viewer selection to one specific checkpoint. [Socket verification](verify_live.py) compares the actual transmitted steps with independent simulation.
* [The report](report.py) verifies the files and rebuilds the evidence used by the [research overview](../../../research/round-12/README.md). [The design history](../../../research/round-12/development.md) explains why unsuccessful experiments remain in the archive.
