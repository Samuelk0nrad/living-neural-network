# Two connected tanks with changing targets

The [tank experiment](../../lab/continual/tanks.py) asks whether a frozen
controller can move two water levels apart, keep them there against the
flow through a connecting port and then exchange their heights. The same
pump input can raise both levels through that port. The controller must
work from the two measured errors, past commands and reward.

## What the controller gets

Each tank has its own reversible pump connected to an external reservoir.
The controller sends two numbers in the range −1 to +1. It receives two
signed errors in metres, each formed from the target minus the measured
level. The motor and sensor pairs each have a separate random permutation
and random signs fixed for the visit. There is no wire for time, flow,
area, pump state or absolute level.

Every 20 ms the simulator scores the Euclidean distance `d` between the
two physical levels and their targets. The reward is
`1 − 2 tanh(d / 0.5 m)`. A command returns its mean across these ticks.
Both levels on target earn +1. Even the best common level, halfway
between the two targets, earns only −0.381 to +0.061 depending on their
separation. An idle pair moves toward a common level as water flows,
so passive motion can affect the score.

The first 500 ticks use the initial targets. At exactly 10 s the two
targets swap once. Tick 500 scores the interval just completed, then
the view and next observation expose the new targets. Tick 501 is the
first scored against those targets. This happens after 125 commands
at 80 ms and 100 at 100 ms. It also works when a command straddles the
swap. The water, lagged pump rates, wiring and physical parameters persist.

## Physical assumptions

Two vertical tanks have a common floor and are open to the atmosphere.
Each draw is uniform within its range. Initial levels and targets each
have an independently randomized left and right assignment. The initial
pump rates are zero.

| Quantity | Range |
| --- | --- |
| Level limits | 0–1 m |
| Initial low and high levels | 0.35–0.48 m and 0.52–0.65 m |
| Low and high targets | 0.20–0.32 m and 0.68–0.80 m |
| Tank cross section, independently per tank | 0.08–0.12 m² |
| Pump capacity, independently per pump | 32–48 L/s in either direction |
| Pump time constant, independently per pump | 0.08–0.24 s |
| Port discharge at one metre of head | 3–6 L/s |

With the held flow request `u`, actual pump rate `p` and time constant
`τ`, the simulator integrates `τ dp/dt = u − p` exactly. Over one tick
of duration `Δt`, the change in rate is `Δp = (u − p)(1 − exp(−Δt/τ))`.
The pumped volume is `u Δt − τ Δp`. This preserves the residual flow
when a command reverses.

The shared bottom port uses the submerged orifice equation with a signed
head difference. For left and right levels `h₁` and `h₂`, let
`D = h₁ − h₂`. The flow is `Q = K sign(D) √|D|`, where `K` combines
the discharge coefficient, opening area and `√(2g)`. Positive flow goes
left to right. The model extends this idealized relation down to zero
head and treats the port as a point at the floor. It ignores pipe inertia,
surface waves and changes in pump capacity with head. See the
[Federal Highway Administration, Introduction to Highway Hydraulics,
equation 3.10](https://www.fhwa.dot.gov/engineering/hydraulics/pubs/08090/hds4_608.pdf#page=56).

After accounting for the pumped volumes, let `x₁` and `x₂` be the
provisional levels and `A₁`, `A₂` the tank areas. One implicit step uses
the flow at the end of the tick to update both tanks together.

```text
h₁ = clip(x₁ − Δt Q / A₁, 0, 1)
h₂ = clip(x₂ + Δt Q / A₂, 0, 1)
```

The square root gives a quadratic for the magnitude of flow. The solver
checks the possible limits when the higher tank overflows or the lower
tank runs dry. Excess water spills back to the reservoir. A pump cannot
extract unavailable water. With the pumps off, the same volume leaves
one tank and enters the other, and the levels approach equality without
overshoot. There are no crashes or automatic resets.

## Why half power suffices

Even the weakest pump supplies 16 L/s at half command. The port carries
at most 6 L/s. At either target arrangement the pumps can cancel the
port flow with opposite rates using less than 19% of full command.
The largest required change is 0.60 m in a tank of at most 0.12 m²,
or 72 L. From rest, eight seconds of constant half power moves at least
`16 × (8 − 0.24) − 6 × 8 = 76.16` L against the worst opposing flow,
provided the tank has room. This bounds the time to cross the target.
Stopping and maintaining two accurate levels still requires control.

## Check the simulator

The [tests](../../lab/tests/test_tanks.py) use development seeds
43000–43011 and prescribed physical inputs. They check both equilibria,
the half-power travel bound, pump reversal, empty and full tanks,
determinism, input clipping and timing at three command lengths. Passive
equalization is compared at each tick with the continuous solution
`√|D(t)| = max(0, √|D(0)| − K (1/A₁ + 1/A₂) t / 2)`.
These checks use no trained controller. No task parameter was selected
from policy performance.

```sh
.venv/bin/python -W error -m unittest lab.tests.test_tanks
```

The viewer gets separate physical snapshots from `view()`. The two
`levels` and `target` values use metres, `areas` uses square metres,
and `flow` reports the signed port discharge in m³/s. All pairs are
ordered left to right. Call `step(action, on_tick=callback)` to sample
the measured state after every physics tick.
