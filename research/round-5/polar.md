# A new arm with a sliding joint

## Why this body?

The earlier [arm](../../lab/worlds/arm.py) has two joints that rotate.
The [new arm](../../lab/continual/polar.py) has a motor that turns a horizontal
boom and a second motor that slides a mass along it. Bringing the mass
inward can speed up the rotation even when the turning motor is off.
We chose the mechanism and froze these ranges before evaluating the
[two-step training experiment](center-path.md). It is an unseen mechanism
for that comparison. Further studies should treat it as a development body.

## What changes between seeds?

One stream determines the initial radius, angle and stationary goal. A
second one permutes the four sensor wires and the two motor wires, then
chooses the polarity of each. A third draws the physical parameters.
These streams are independent of candidate proposals and weight updates.
Angles start uniformly on a full turn. The carriage begins at rest
0.35–0.75 m from the axle and can travel from 0.18 m to 0.95 m. The goal
is 0.23–0.90 m from the axle in an independent direction.

The tip mass is 0.45–0.90 kg. The unloaded boom inertia is
0.055–0.12 kg m². Full turning effort gives 2.0–3.8 N m and full sliding
effort gives 3.0–6.0 N. The actuators approach these efforts with a
20–85 ms time constant. Linear viscous damping is 1.8–3.0 N s/m and
rotational damping is 0.45–0.80 N m s/rad. All ranges use uniform draws.
These are simulated values. We have no measurements from a physical boom.

## Integration and feedback

The state advances in 4 ms increments. Subtract viscous drag from the
actuator effort, then add the net torque impulse to angular momentum.
Radial acceleration is net force divided by mass plus radius times
squared angular speed. Update radial velocity and position. At a stop,
discard outward velocity. Divide the new momentum by the new moment of
inertia to advance the angle. At each 20 ms tick the arm reports the
same [distance reward](../../lab/worlds/base.py) as the two-joint arm.

The four readings are the two Cartesian components of target minus tip
and the two components of tip velocity, after scrambling. A decision lasts
100 ms and earns the mean reward over its five ticks. The controller
receives no angle, mass, inertia, motor type, goal equation or body ID.
The live view uses the true tip and axle positions only for display.
No polar arm experience enters pretraining.
