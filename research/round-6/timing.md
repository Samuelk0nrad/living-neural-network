# Faster decisions helped until the motors responded late

A controller trained to act every 80 ms improved mean reward from
+0.0108 to +0.0420 across the seven primary bodies. It improved all
12 training runs and won 403 of 672 paired visits. The 95% resampling
interval for the gain was +0.0210 to +0.0419. It had 22 fewer planar
crashes, 71 fewer cart falls and four fewer quad crashes.

With a 40 ms delay the gain turned into a **loss of 0.0369**. The faster
controller fell behind in 11 of 12 training runs, with an interval
from −0.0509 to −0.0218. That failed the [decision rule](timing-protocol.md)
committed at `4074194`. We kept the 100 ms controller as the default.

[Try the cart](http://127.0.0.1:8770/live.html?body=cartpole&model=faster&reference=original&seed=52000&stop=1) ·
[Try the delayed arm](http://127.0.0.1:8770/live.html?body=polar&model=faster&reference=original&seed=52000&delay=40&stop=1) ·
[Explore all bodies](http://127.0.0.1:8770/dashboard.html#overview?set=timing) ·
[Scores and intervals](timing-results.md)

## Which change mattered?

The 80 ms model uses 250 decisions with alternating sets of 19 and
21 choices. The original controller uses 200 decisions with 25 choices.
Both score 5,000 possible commands in 20 seconds. At 80 ms the model
gets 25% more observations and performs 25% more local fits, so the
computational cost is not identical. The horizon falls from 200 to
160 ms. Eight outcomes now span 640 ms. Pretraining contains the same
number of commands and updates but less simulated time.

Matching training and control intervals mattered. Keeping the old
training and acting faster scored −0.0069. Training at 80 ms and acting
at 100 ms scored +0.0130. The best unadjusted score here was +0.0455
for the wider 80 ms menu. It cost 25% more proposals, was not eligible
for adoption and its advantage over +0.0420 was inconclusive.

## How did the motors affect the result?

The delay is an additional queue on each motor. For the first two
physics ticks, apply zeros. Then apply the command requested two ticks
earlier. The model sees only the command it sent and what happened.
Both controllers use exactly the same delay in milliseconds. It consumes
half of one fast decision and 40% of one original decision.

The largest losses were on the telescoping arm (−0.234) and rover
(−0.105). With delay the cart fell 39 more times and the quad had
two more crashes (1,001 against 999). There were ten
fewer planar crashes. The tracker still improved by 0.083. These results
motivated [training with hidden motor delays](latency-training.md).
The faster model still lost to zero commands on both drones, the cart
and the tilting tray under ordinary conditions.

In a separate intervention at ten seconds, the motor signs reversed
silently. Comparing the switched and unchanged visits, the first two
seconds of lost reward fell by 0.0561 in 11 of 12 fits. The average
effect over ten seconds improved by 0.0190, in only seven fits. All
observations came from simulation. We have no evidence here of a
lasting memory of a new motor mapping.

## Fair clocks and repeatability

All visits lasted 1,000 physical ticks. The hidden moving goal, ring
and reversal tasks scored every tick in the last ten seconds. Only the
feedback at each command boundary entered the model. This preserves
the 100 ms decisions while giving both policies common time points for
scoring. The earlier studies used only the endpoints for those tasks.

Rebuilding all 24 sets of weights and re-evaluating the 72 conditions
reproduced the [full file](./data/timing-check.json) exactly. We also
checked each of the 1,000 3D poses for each body on the first seed
in both comparison directions, with and without added delay. Swapping
the two controllers did not change either trajectory. See the
[development results](command-interval.md), [runner](../../lab/continual/timing_check.py)
and [regression tests](../../lab/tests/test_timing_check.py).
