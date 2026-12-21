# Balancing a reaction wheel pendulum

The [reaction wheel](../../lab/continual/wheel.py) is an evaluation-only
mechanism. A hinged arm starts just off upright. A motor at its tip spins
a disk. Accelerating the disk pushes the arm the other way. The motor
loses authority as it approaches its free speed, so a constant voltage
cannot sustain a constant balancing torque.

The pivot is passive. The arm can swing through the bottom or rotate
repeatedly without resets. A fall has no discrete penalty. Each 20 ms
tick scores `cos(θ)` after integration. The command returns the mean
across its ticks. Upright earns +1, horizontal earns 0 and hanging down
earns −1. A high score can reflect time spent near upright or repeated
recoveries. It does not by itself establish sustained balance.

## What the controller sees

One voltage command is clipped to [−1, 1] and routed through a hidden
polarity. Three readings are independently signed and shuffled once
per instance. They are the horizontal projection of the arm's unit
direction `sin(θ)`, the arm rate divided by 10 rad/s, and the wheel's
rate relative to the arm divided by 100 rad/s. These are fixed sensor
units. No parameter, target coordinate or wheel phase enters the readings.
Upright and hanging still give the same sensor values. Their rewards
differ.

## Physics

Angle `θ` starts at zero for upright and increases toward positive X.
The arm rate is `v`. The disk's rotation relative to the arm is `φ`,
with shaft speed `w`. Its angular speed in the world is `v + w`.
The simulated rod and disk are uniform. With rod mass `m`, disk mass
`M`, length `L` and radius `R`, define

```text
I = (m/3 + M) L²        arm inertia including the orbit of the disk center
J = M R² / 2            disk spin inertia about its own axle
G = (m/2 + M) g L       peak gravity torque, g = 9.81 m/s²
```

For signed voltage `u`, stall torque `T`, free speed `W` and pivot
friction coefficient `b`, the coupled equations are

```text
τ = T (u − w/W)
θ′ = v                    φ′ = w
I v′ = G sin(θ) − b v − τ
J (v′ + w′) = τ
```

The motor acts equally and oppositely on the disk and arm. Its back
electromotive force depends on relative shaft speed. Zero voltage
therefore brakes a moving shaft. There is no artificial speed clamp.
The model neglects electrical inductance, dry friction, flex and sensor
noise. See the [University of Illinois derivation, section 1.2](https://courses.grainger.illinois.edu/ece486/fa2020/laboratory/docs/Final_Project/ECE486_finalproj_Fall2020.pdf#page=5)
and [the voltage-driven model, equations 1–5](https://www.mdpi.com/2079-9292/13/3/514).

Each instance draws independent uniform values in these ranges. It
starts at rest with a random direction of tilt and zero relative rotation.
The ranges describe a synthetic mechanism.

| Quantity | Range |
| --- | --- |
| Initial tilt magnitude | 0.03–0.08 rad |
| Arm length | 0.36–0.52 m |
| Disk radius | 0.095–0.135 m |
| Rod mass | 0.16–0.28 kg |
| Disk mass | 0.20–0.32 kg |
| Pivot friction | 0.006–0.012 N m s/rad |
| Stall torque | 0.35–0.55 N m |
| Free shaft speed at full voltage | 50–90 rad/s |

Gravity amplifies a small tilt. Even the largest initial gravitational
torque is under 0.19 N m, below the weakest stall torque. The motor
can initially oppose the fall. This calculation makes no prediction
about whether an unfamiliar controller can balance it.

## Mechanical checks

Four simultaneous fourth-order Runge–Kutta substeps advance each
20 ms tick. Neither angle wraps. The [bench tests](../../lab/tests/test_wheel.py)
use synthetic initial states and prescribed inputs on development seeds
43000–43011. They use no model, policy or held-out trials.

- With gravity and pivot friction removed, the total angular momentum
  `I v + J (v + w)` stays constant even when voltage reverses. From rest
  the shaft response agrees with the analytic exponential.
- With no drive losses or pivot friction, relative energy drift stayed
  below 2 × 10⁻⁸ over 20 s in the tested free swings. With both losses
  active and zero applied voltage, energy decreased.
- Across a 4.08 s sequence with reversals, angles and rates agreed with
  eight times finer integration to within 5 × 10⁻⁷ rad or rad/s.
  Regrouping identical physical inputs into 1, 2, 4 or 5 ticks gave
  identical snapshots.

```sh
.venv/bin/python -W error -m unittest lab.tests.test_wheel
```

## Viewer coordinates

The XZ plane contains the arm. The pivot sits at `[0, 0, 0.8]` m.
`view()` gives `pivot`, `hub`, `target`, `length` and `radius` in metres.
The target marks the hub at upright. It also gives `angle` and
`rotation` in radians and `velocity` and `wheelSpeed` in rad/s.
The wheel's world phase is `angle + rotation`. Snapshots are available
through `step(action, on_tick=callback)` after every physics tick.
