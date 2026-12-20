# Can a robot learn the real dynamics if the simulator was wrong?

**Yes, in some cases.** A robot can adjust its next command from recent
motion with fixed weights. Correcting a faulty forecast can take minutes
of real data. Either way, until two bodies respond differently to a
command, their shared history cannot distinguish them.

## What the experiments measured

- **Randomizing timing helped a physical arm.** In [Peng et al.,
  tables II–III](https://arxiv.org/pdf/1710.06537#page=7), a Fetch arm
  pushed a puck to its goal in 89% of 28 trials after simulation training
  with varied dynamics. Fixing the interval between actions in training
  cut success to 29% in 17 trials. Neither result measures learning speed.
- **Disturbances could not fix missing physics.** [Tan et al., figure 6](https://arxiv.org/pdf/1804.10332#page=7)
  found that strong simulated controllers still performed poorly on the
  Minitaur quadruped after training with random pushes. Modeling the
  motors and measured feedback delay narrowed the gap.
- **History revealed changing friction.** [Yu et al.](https://arxiv.org/pdf/1702.02453#page=5)
  trained a separate estimator on friction labels and three recent steps.
  Their [simulated hopper](https://arxiv.org/pdf/1702.02453#page=7)
  traveled farther on a track with changing friction than when its
  controller assumed constant friction.
- **Fast reactions can use fixed weights.** [Rapid Motor Adaptation](https://www.roboticsproceedings.org/rss17/p011.html)
  transferred from simulation to an A1 quadruped without hardware
  fine-tuning. A separate network interpreted [0.5 seconds of motion and commands](https://ashish-kmr.github.io/rma-legged-robots/rma-locomotion-final.pdf#page=5).
  A [5 kg payload trial](https://ashish-kmr.github.io/rma-legged-robots/rma-locomotion-supplementary.pdf#page=3)
  shows the gait recovering with higher torque. The input window gives
  no guarantee about recovery time.
- **Online weight changes can help.** [Nagabandi et al., section 6.4](https://arxiv.org/pdf/1803.11347#page=9)
  trained a model to adapt using about 90 minutes of **real** motion on
  three surfaces. With a leg missing, the robot tracked paths better
  than with ordinary online updates.
- **Real data corrected a false forecast.** In the [Simulation Distillation
  preprint](https://arxiv.org/pdf/2603.15759#page=3), updating only the
  dynamics model improved performance across four tasks with 15–30
  minutes of hardware data. On [one held-out slippery-slope run](https://arxiv.org/pdf/2603.15759#page=8)
  the model began predicting foot slip. Its internal prediction loss on
  that trajectory fell from 0.076 to 0.019.

## How fast could our predictor adapt?

In our [timing experiment](../round-4/timing.md), varying delays during
training raised five-second reward by 0.156 on the delayed arm and cost
0.097 on the ordinary arm with online updates and two-step planning.
Our [training worlds](worlds.md) and [rover test](fresh.md) are
simulations. The [rover can turn](rover.md) without changing either
reading, so some movements give no immediate clue about heading.

**Proposed hardware replay.** Train the same 3,745-weight predictor twice
per seed. Keep motor lag, commands and update counts matched. Vary only
the added delay, comparing zero with a mixture of 0, 40, 80, 120 and 160 ms.

Reserve repeated hardware recordings with and without a hidden 100 ms
delay. Match the arm, wiring, starting pose and opening commands. Then
randomize the sign of a command held for 200 ms. Compare the predicted
difference between signs with the measured difference in mean movement.

Freeze both networks. At the same forecast point reveal 0, 2, 4 or 8
recent steps. After eight steps (0.8 s), the varied model should beat
both its empty-history prediction and the zero-delay model on delayed
trials, without losing accuracy on ordinary trials. Swap in the paired
history from the other delay. If the gain survives, the model may simply
tolerate both settings. Hardware control still needs closed-loop trials.
