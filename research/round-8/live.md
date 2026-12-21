# See how the controller chooses a command

Use **Quick trials** in [Live 3D](http://127.0.0.1:8770/live.html) or open
any comparison below. Pause with Space. Choose **Check other commands**
to see how the predicted ranking compares with the measured consequences
of holding each command for 160 ms. Use the right arrow to step forward.
The inspection uses copies of the world. The controller never gets those
measurements to help it choose.

## Watch one network learn in two phases

These are three fixed checkpoints from training seed 800 on its
first test start, 110000. Each link starts a new simulation. Open
**Check other commands** to compare the motion and reward forecasts
with what happened on copies of the body.

- [After vs before goal training on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r8-physics&reference=r8-world&seed=110000&stop=1) shows what changed after 4,096 updates of goal training.
- [Before vs after goal training on the delayed tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r8-world&reference=r8-physics&seed=110000&delay=40&stop=1) puts the motion-only checkpoint in front.
- [Joint with restart vs physics first on the cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r8-restart&reference=r8-physics&seed=110000&stop=1) compares the two schedules after the same number of updates.

In this rover visit the model after goal training starts behind.
Its first 32 commands earn a mean of −0.323 against −0.149 before
goal training. At 20 seconds the full averages are +0.603 and +0.192.
These are one example from one training seed.

The motion-only file is a diagnostic. Its reward weights are still
at initialization. The same planner can run it because the controller
can also infer rewards from its recent observations. Those adjustments
expire when the visit ends. Only the two fully trained versions entered
the [whole-visit comparison](stages.md). The [decision study](stages-decisions.md)
includes all three on identical histories. All three are from the
first designated training seed, regardless of score.

## Compare six ways of learning from alternatives

The [development rule](protocol.md) selected the small attention
network with 4,073 parameters. All pairs came closest to passing the
screen. No method passed all four comparisons. The live default
remains fit 460. These six files show all five ways of training this
network on sets of commands and its original recipe. Every file uses training
seed 341. Each of the six links below opens its first development start, 44004. The
scenarios here were set while the study was running, independently of
the scores for these files. You can choose a different body, start,
comparison or motor delay. Each controller drives its own copy of the
same initial world, uses the same proposal budget and updates its
estimates from its own observations. Its weights stay frozen.

## Isolate the effect of the training signal

The comparison model here learned every alternative's consequences
and the reward difference between each alternative and zero drive.
It can choose any command. The only change within each pair is what
the network learned to do with the same examples.

- [All pairs on the rover](http://127.0.0.1:8770/live.html?body=rover&model=r8-pairs&reference=r8-zero&seed=44004&stop=1) learns how far apart every pair of commands is in reward.
- [Soft ranking on the delayed tracker](http://127.0.0.1:8770/live.html?body=tracker&model=r8-soft&reference=r8-zero&seed=44004&delay=40&stop=1) puts more training weight on the competition near the top.
- [Regret on the cart and pole](http://127.0.0.1:8770/live.html?body=cartpole&model=r8-regret&reference=r8-zero&seed=44004&stop=1) penalizes overestimating a competing command.
- [Effects on the delayed arm](http://127.0.0.1:8770/live.html?body=polar&model=r8-effects&reference=r8-zero&seed=44004&delay=40&stop=1) also compares the movement caused by different actions. Choose All pairs as the comparison to isolate this part.

## Isolate the effect of changing the examples

- [Full sets against original training on the quadcopter](http://127.0.0.1:8770/live.html?body=quad&model=r8-zero&reference=r8-original&seed=44004&stop=1)
- [Original training against full sets on the delayed planar drone](http://127.0.0.1:8770/live.html?body=raw_drone&model=r8-original&reference=r8-zero&seed=44004&delay=40&stop=1)

Both compare commands against zero drive. With full sets the network
sees 21 options at some states and fewer distinct states at the same
total simulation cost. The number of reuses of each example changes too.

A single 20-second run can be misleading. See the [complete comparison](development.md),
[measured decisions](development-decisions.md) and [independent test](fresh.md)
for evidence across training seeds. [Run the study or verify the files](reproduce.md).
