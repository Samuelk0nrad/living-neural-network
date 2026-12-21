# What changed in the live controller?

**Use the shared 80 ms controller with scaled proposals as the new live
default.** Across seven bodies the mean reward rose from −0.0574 to
+0.0262 in ordinary conditions and from −0.2296 to −0.1207 with 40 ms
extra delay. The change passed every [adoption rule](control-protocol.md).
Both ordinary and delayed trials had fewer crashes on each drone and
fewer cart falls. Flight control is still poor.

[Compare all results](http://127.0.0.1:8770/dashboard.html#overview?set=sampling)
or [watch the first tank trial](http://127.0.0.1:8770/live.html?body=tanks&model=candidate&reference=original460&seed=56000&stop=1).
The two goal marks trade places at ten seconds. The chart and the
second-half score show how each controller responds.

## What does the planner do?

It considers zero and pairs of opposite motor commands. For each
random vector, multiply the whole vector by the largest absolute
value on any wire. A proposed pair of (0.6, −0.2) becomes
(0.36, −0.12). The direction stays the same and small commands
become more common. Inputs near maximum power remain possible.
This rule is a design choice shared by all bodies. With independent
uniform draws, the average multiplier is d/(d + 1) for d wires, so
bodies with fewer motor wires experience more shrinkage.

The network has 4,058 weights. The [training recipe](latency.md) gives
half the worlds 40 ms of motor delay. It learns motion and reward
over two steps, using reached goals and alternative futures. It keeps
the same temporary reward fit with penalty 0.001. At 80 ms the last
eight outcomes cover 640 ms. The two predicted steps cover 160 ms.
It acts once and observes again. In 20 seconds it chooses 250 times
from alternating sets of 19 and 21 options. The 100 ms model chooses
200 times from 25 options. Both rank exactly 5,000 possible commands.

## What repeated on new starts?

The [selection rule](control-protocol.md) was committed at `e784d76`.
[The choice](control-choice.md), evaluation code and unseen
[tank dynamics](tanks.md) were committed at `7ed3a67` before training.
The 0.01 penalty scored best in familiar ordinary conditions on
selection data. By reducing how much recent evidence can change a
forecast, it also hurt the ring, reversal and moving-goal tests.
The nominated sampler instead risked losing rover performance.
That loss did not repeat across fresh fits. The [two fixed release files](checkpoints.md)
did show the rover loss on independent starts.

All changes below subtract the retrained 100 ms planner, paired
at initialization and starting world. The seven-body average excludes
the tray, crane and tanks. Each score is a mean reward between −1 and
+1. Intervals use 20,000 resamples of complete training runs.

| Condition | Change | 95% interval | Paired wins | Fits ahead |
| --- | ---: | ---: | ---: | ---: |
| Ordinary | +0.0835 | +0.0407 to +0.1352 | 416/672 | 11/12 |
| 40 ms extra delay | +0.1089 | +0.0773 to +0.1463 | 461/672 | 12/12 |
| 60 ms extra delay | +0.1058 | +0.0912 to +0.1245 | 456/672 | 12/12 |
| 60 ms begins halfway, final 10 s | +0.0905 | +0.0572 to +0.1263 | 441/672 | 11/12 |

The ordinary paired median gain by fit was +0.0576. Dropping the
largest gain leaves an average of +0.0653 across the other 11.
The first fit, used in the viewer, lost 0.0136 ordinarily against
its matched 100 ms retraining and gained 0.0781 with delay.
That comparison differs from using the [previously deployed file](checkpoints-protocol.md).

Ordinary planar crashes fell from 1,214 to 1,190, cart falls from
1,097 to 992, and quad crashes from 995 to 967. Each body ran 96
twenty-second visits including resets. A trial can contain many
crashes. With delayed motors, the changes were −18, −81 and −20.
The [full tables](control-results.md) include all four conditions.

## Which part deserves credit?

Switching only the proposal distribution, with the same 80 ms weights,
gave +0.0163 ordinarily and +0.0033 with delay. The equal-condition
change was +0.0098, with a 95% interval of −0.0083 to +0.0346 and
only four of 12 fits ahead. Removing the largest change leaves
−0.0007. **We cannot credit the sampler with the overall improvement.**
In particular, changing the control rate, the simulated delay and
the real time covered by a forecast can also change the result.
The [previous timing study](timing.md) and [delay study](latency.md)
isolate parts of this comparison.

## What did the new task reveal?

On the [two connected tanks](tanks.md), reward was +0.6559 against
−0.1902 for zero commands. In the ten seconds after the targets
swapped it was +0.5646 against −0.2016. The model beat zero in all
96 trials in both windows, with no tank data in training or selection.
The retrained 100 ms controller achieved +0.6585 and +0.5585.
The new controller had no clear advantage over that learned baseline.
The change is visible through the level errors, so this test does
not require discovering a hidden objective from reward alone.

For a separate silent motor reversal, the new controller lost
0.1836 reward against itself in the next two seconds. The 100 ms
planner lost 0.2459. The difference of +0.0623 favored the new
controller in ten of 12 fits. Over ten seconds the cost difference
was just +0.0031. For a surprise delay, the change in cost was
+0.0216, with a 95% interval of −0.0004 to +0.0428. The evidence
for adaptation to the surprise remains limited.

## What is still broken?

The quad lost to zero commands in all 96 ordinary visits. Zero still
provides thrust. The planar drone, tray and crane also had lower mean
reward than zero. The cart averaged +0.0272 more than zero but won
only 48 of 96 pairs. With a 40 ms delay the seven-body reward was
still negative. Reliable flight, durable memory across bodies and
hardware transfer remain open.

[Every paired visit](./data/control-check.json) ·
[Training and evaluation](../../lab/continual/control_check.py) ·
[Decision and statistics](../../lab/continual/control_results.py) ·
[Reproduce](reproduce.md)
