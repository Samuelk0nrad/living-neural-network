# What would count as learning to adapt?

The [round-five experiments](README.md) found better control on some
return visits after pretraining through switches. On [six fresh arms](progression.md),
no tested condition gained on average from carrying experience forward.
The [combined model](integration.md) also changed its response to switch
training when we froze its weights. These observations leave several
explanations open.

## What other experiments established

- **Memory can change behavior with fixed weights.** In
  [Duan and colleagues’ RL² maze experiment, table 3](https://arxiv.org/pdf/1611.02779#page=7),
  successful paths were shorter on average on the second attempt in
  the same maze. The table reports their best training run. The recurrent
  network carried state across attempts and received rewards and episode
  endings. Our wire memory sees commands or sensor changes. A silent
  body switch gives it different evidence.
- **Meta-learning can train a model to adapt quickly.**
  [Nagabandi and colleagues](https://arxiv.org/pdf/1803.11347#page=5)
  trained a dynamics model to predict the next stretch of experience
  after adapting to the preceding stretch. They compared recurrent and
  gradient updates in simulation and tested the gradient method on a
  legged robot. Recovering after a malfunction leaves open whether
  earlier experience improves learning on the next robot.
- **Plasticity means retaining the ability to learn new tasks.**
  [Dohare and colleagues, figure 1](https://arxiv.org/pdf/2306.13812#page=6)
  saw performance on successive new image classification tasks decline
  over 2,000 tasks. Measuring an old skill answers a separate question
  about retention. Six arm visits are a short test for such a decline.
- **Body structure supplies information.**
  [Huang, Mordatch and Pathak, figure 5](https://proceedings.mlr.press/v119/huang20d/huang20d.pdf#page=7)
  transferred a shared controller to unseen simulated body shapes.
  Each actuator had local sensors and could exchange messages along known
  limb connections. Our anonymous wires lack those pairings.
- **A fixed reordering differs from a mid-episode rewire.**
  [Tang and Ha, table 6](https://proceedings.nips.cc/paper_files/paper/2021/file/be3e9d3f7d70537357c67bb3f4086846-Paper.pdf#page=10)
  reshuffled sensors every 25 steps. Mean CartPole score fell from 472 to
  107, while the Ant retained much of its score. Motor order stayed fixed.
- **Short predictions can make better training data.**
  [Janner and colleagues, figure 3](https://arxiv.org/pdf/1906.08253#page=8)
  branched predictions from recorded states. Single-step branches retained
  much of the benefit on Hopper. Long branches accumulated errors. They
  trained a policy. Using generated targets to train another predictor
  needs its own test.

## Matched tests for the shared model

These are proposals for development. Each can use the existing small
NumPy controller and planner.

1. **Separate memory from weight changes.** On same-size arrivals, fork
   the frozen learner with memory carried or cleared. Separately compare
   birth and lifetime weights with memory, optimizer and recent examples
   cleared in both. Test each with updates on and off. Give all copies
   the same eight opening actions. Compare early reward and the gain from
   enabling updates at each visit. A better starting point alone can
   raise reward. Keep these diagnostic resets outside the continuous life.
2. **Train for adaptation.** First compare one switch with several using
   the same transitions and batch sizes. Keep changes in wiring separate
   from changes in dynamics where possible. Then compare ordinary training
   with optimizing the starting weights for accuracy on later samples
   after one update on earlier samples. Pair trajectories, switches and outer
   updates. Count the extra gradient work. Check control and crashes
   alongside future prediction error.
3. **Change which readings earn reward.** Hold physics and opening actions
   fixed. Vary rewarded wires independently of their units. Compare learned
   weights with a motion-size control. On identical histories, shuffle
   past reward timing in the weighting calculation alone. A loss would
   implicate timing. Correlated wires could still serve as substitutes.
4. **Check generated experience against replay.** Match learner updates
   and observed data. Compare repeat sampling with short learned branches.
   Measure drift by step against the simulator using identical starting
   histories and commands. Account for generator training separately.

Report paired means for every training seed. Separate fresh arrivals
from returns. Keep the tether closed. Freeze choices before evaluating
a new family once.
