# See how the controller chooses a command

Use **Quick trials** in [Live 3D](http://127.0.0.1:8770/live.html) or open
any comparison below. Pause with Space. Choose **Check other commands**
to see how the predicted ranking compares with the measured consequences
of holding each command for 160 ms. Use the right arrow to step forward.
The inspection uses copies of the world. The controller never gets those
measurements to help it choose.

## What stays the same

The [development rule](protocol.md) selected the small attention
network with 4,073 parameters. All pairs came closest to passing the
screen. No method passed all four comparisons. The live default
remains fit 460. These six files show all five ways of training this
network on sets of commands and its original recipe. Every file uses training
seed 341. Every link opens its first development start, 44004. The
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
