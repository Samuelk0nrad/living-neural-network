# A differential-drive rover with hidden heading

The [rover](../../lab/continual/rover.py) is an evaluation-only family.
Its two wheels can drive it forward, backward or around a bend. It
cannot move sideways without turning. Turning in place can change what
the next command will do while leaving both visible readings unchanged.
This tests whether a controller can use a history of actions and their
effects on an unfamiliar mechanism.

## What the learner sees

The two readings are the fixed target position minus the midpoint of
the wheel axle, in metres along two world axes. The axes stay fixed
when the body turns. Neither the heading, wheel speeds, motor wiring,
response time nor any physical constants are supplied. There are two
anonymous motor commands. Each command is clipped to the interval
from −1 to 1 and held for 100 ms.

Each instance starts at the origin with both wheels at rest. The
random stream `[seed, 753]` supplies the following draws in order.

| Quantity | Distribution or setting |
|---|---|
| Initial heading and target bearing | Two independent uniform angles from −π to π |
| Distance to the fixed target | Uniform from 0.45 to 1.15 m |
| Assignment of commands to wheels | Random permutation of the two commands |
| Polarity | Independent fair sign per wheel |
| Wheel speed at full command | Independent uniform draw from 0.8 to 1.4 m/s per wheel |
| Speed response time | One shared time constant drawn uniformly from 0.05 to 0.12 s |
| Distance between wheels | Fixed at 0.4 m |

The delayed variant takes exactly the same draws. It stores a copy of
the current command and executes the preceding one, starting with zero.
This adds a 100 ms delay on top of the same wheel response.

## How motion and reward are calculated

The kinematics follow [Columbia University's differential-drive notes](https://www.cs.columbia.edu/~allen/F17/NOTES/icckinematics.pdf)
and [Lynch and Park's description of odometry at Northwestern](https://modernrobotics.northwestern.edu/nu-gm-book-resource/13-4-odometry/).
The wheels roll without slipping on an unbounded level plane. We use
signed ground speed directly, absorbing wheel radius into the motor
gain. The speed limits, time constants and goal distribution are design
choices for this simulation.

Each decision consists of five 20 ms ticks. For a wheel with current
speed v, requested speed u and time constant τ, the speed follows
`dv/dt = (u − v) / τ`. Over one tick of duration h the exact change in
speed is `Δv = (u − v)(1 − exp(−h / τ))`. The wheel travels
`u h − τ Δv`. The speed carries over between ticks and decisions.

Let L and R be the left and right distances within the tick. The axle
midpoint travels `s = (L + R) / 2` along the arc and turns through
`a = (R − L) / 0.4` radians. For initial heading θ, the displacement is

```text
dx = s sinc(a/2) cos(θ + a/2)
dy = s sinc(a/2) sin(θ + a/2)
```

Here `sinc(x) = sin(x) / x` and `sinc(0) = 1`. We wrap the new heading
θ + a to within π of zero. This arc integrates a constant forward
and turning speed equal to the respective tick averages. It is an
approximation when curvature varies during the tick. At full speed
the midpoint travels at most 0.14 m in one 100 ms sample.

After each tick the distance d to the target gives a reward of
`1 − 2 tanh(d / 0.4)`, following the [arm](../../lab/worlds/arm.py).
The step returns the average of all five tick rewards and exposes
the final offset. The target remains fixed even after a successful
approach. A learner can also drive arbitrarily far away, where the
reward approaches −1. There are no walls, impacts or resets, so a zero
crash count carries no evidence of safe driving.

The [mechanics tests](../../lab/tests/test_continual_rover.py) check
continuous straight-line travel, a pivot about one wheel, heading wrap,
rotation in place, lag and braking, reward timing, wiring, reproducibility
and the extra delay using only seeds 3, 5 and 6.
