# Does it help to predict the movement a command causes?

**Keep the current 80 ms controller.** Extra training on the difference
between acting and coasting helped when the motors were late. It had
more crashes and falls with ordinary motors. The improvement in the
seven-body delayed mean came almost entirely from the telescoping arm.

[Watch the first reaction-wheel trial](http://127.0.0.1:8770/live.html?body=wheel&model=effect&reference=original480&seed=60000&stop=1) ·
[Compare results](http://127.0.0.1:8770/dashboard.html#overview?set=movement&body=wheel) ·
[Full tables](motion-results.md)

## Why try it?

The [rover audit](rover.md) found that when approaching a target we
could eliminate 86% of the regret in two-step command selection by
giving the model the correct change in position relative to coasting.
Giving it the true scoring formula helped very little. This audit used
a simulator to try every option after the real choice. A live controller
never sees those answers.

The available alternative futures already contain both movements.
We added a training cost for getting their difference wrong at
80 and 160 ms. The [chosen setting](motion-choice.md), `small16`,
gives more weight to cases where the true difference is small.
This also affects the overall strength of the cost. The two models
start with the same weights and get the same episodes, commands,
observations, goals, optimizer schedule and number of updates. Only
the objective changes. There are no extra calculations in the viewer.

## Which results repeated?

We committed the [selection and decision rules](motion-protocol.md)
at `c1762d2` and the choice at `4f4adfa` before the fresh comparison.
On six development fits the new objective gained 0.0043 ordinarily
and 0.0541 with a 40 ms delay. On the rover it gained 0.0676 in
ordinary conditions. That rover effect reversed in the fresh test.

The table subtracts the matching [80 ms recipe](control.md) at the
same training start. Intervals resample the twelve complete pairs.

| Test | Mean change | 95% interval | Fits ahead |
| --- | ---: | ---: | ---: |
| Ordinary | −0.0108 | −0.0235 to +0.0012 | 6/12 |
| 40 ms extra delay | +0.0585 | +0.0421 to +0.0772 | 12/12 |
| 60 ms extra delay | +0.0701 | +0.0527 to +0.0870 | 12/12 |
| 60 ms begins halfway, final 10 s | +0.0875 | +0.0742 to +0.1015 | 12/12 |
| Rover, ordinary | −0.0389 | −0.0813 to +0.0034 | 3/12 |
| Tilting tray, ordinary | +0.0724 | +0.0520 to +0.0930 | 12/12 |
| Reaction wheel, ordinary | +0.0288 | −0.0193 to +0.0804 | 7/12 |

Ordinary planar crashes rose by 22, cart falls by 14 and quad
crashes by four. Reaching arm reward and reward after a motor
reversal both fell in ten fits. At 40 ms delay the telescoping arm
gained 0.4405. Removing that arm leaves a change of about −0.0052
on the other six bodies. This last calculation is a diagnostic
after seeing the result.

## Can it stay upright?

We kept the [reaction-wheel pendulum](wheel.md) out of development.
Its score is the cosine of its angle from upright. That score rises
briefly whenever the arm passes the top. It can therefore improve
without the motor ever stabilizing the arm.

In the [balance audit](wheel-balance.md) neither model kept the arm
within 15° of upright for the first two seconds on **any** of the
96 ordinary starts. The longest continuous stay averaged 0.589 s for
each. The old objective spent 0.775 s in range in total, the new one
0.720 s and zero commands 0.454 s, out of 20 s. These measurements
include every swing and there is no reset.

[Raw trials](./data/motion-check.json) ·
[Training changes](../../lab/continual/motion_study.py) ·
[Matched evaluation](../../lab/continual/motion_check.py) ·
[Reproduce](reproduce.md)
