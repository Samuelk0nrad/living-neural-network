# Round 5 · Generating physical experience

The [experiment design](protocol.md) separates the effect of more examples
from the effect of different mechanics. The [generator](../../lab/continual/worlds.py)
can vary coefficients within a family or change the way a body moves. All
families expose the same interface. The training code chooses a mixture.
There are no demonstrations, expert commands or body-specific controllers.

## Families and split

| Name | Physical system | Reason to include it |
|---|---|---|
| `slide` | One driven mass on a tilted plane | A simple reference for inertia, friction and motor response |
| `lattice` | One driven and two passive masses connected by elastic links. Chain, fork and triangle occur with equal probability. | The same command can mean different things depending on the movement of hidden loads. |
| `rotors` | Two side-by-side rotating shafts with gravity, angular stops and a compliant gear | Nonlinear restoring torque and coupled coordinates, with no end effector |
| `contact` | A driven disk and a loose disk, each with a radius of 0.15 m | A collision can abruptly change the motion. Before contact this behaves like the sliding mass. |
| `cable` | A driven mass with a load on a slack tether | Confirmation only. The tether pulls only when stretched. It can neither push the load nor exert a force while slack. |

`FAMILIES` contains the first four names. `HOLDOUT` is separate. Reserve it
until the configurations and evaluation seeds have been frozen. The software
test checks its interface with one neutral command. The held-out mechanism
shares a simulation engine and measurements with training. The original lab
bodies are a separate check on transfer to different dynamics.

## What changes between episodes

Every episode starts at rest. The driven coordinates start independently
in [−0.35, 0.35], with a fixed goal in [−1, 1] on each axis. A passive mass
starts 0.36 m away at a random angle. A second passive mass, when present,
starts at a right angle to the first. The moving coordinates have stops at
±1.5 m or ±1.5 rad. All continuous draws below are uniform.

| Quantity | Range | Scope |
|---|---|---|
| Mass or moment of inertia | 0.7–1.5 kg or kg m² | Independent per mass, shared by a pair of shafts |
| Viscous drag | 2–5 kg/s or N m s/rad | Shared within a body |
| In-plane gravity | −1.5 to +1.5 m/s² | Per axis for the translating bodies |
| Restitution | 0.1–0.9 | Walls, angle stops and disk contact |
| Motor gain at full command | 12–22 N or N m | Per motor before combining the drives |
| Motor time constant | 10–120 ms | One lag for the whole body |
| Lattice stiffness | 12–48 N/m | Per connected edge |
| Shaft restoring acceleration factor | 4–14 s⁻² | Multiplies the negative sine of each angle |
| Compliant gear stiffness | 2–8 N m/rad | Both shafts feel torque opposing the sum of their angles |
| Slack length and cable stiffness | 0.4–0.65 m and 25–80 N/m | Confirmation family only |

A lattice link restores the original two-dimensional displacement vector.
This lets it resist shear as well as stretch. The cable instead acts along
the line between the masses and responds only to excess length. Each link
applies equal and opposite forces. The disk solver separates overlapping
centers in inverse proportion to mass, applying a normal impulse only when
the disks approach each other. Tangential motion is unaffected by this impulse.

A decision lasts five 20 ms ticks. For a held command the drive moves toward
the requested force by the fraction `1 − exp(−0.02 / time_constant)` each
tick. This lag starts responding immediately. A pure transport delay, such
as the [extra delay on the arm](../round-4/timing.md), has a different
effect. Each tick updates velocity before position, resolves disk contacts,
then clips positions at the stops and reflects outward velocity.

## What the learner receives

- Each motor accepts a value in [−1, 1]. Its direction comes from evenly
  spaced axes over a half-turn, with a random rotation, permutation and
  independent sign flips. The sum of the forces is divided by
  `sqrt(max(1, motors / 2))` to keep random exploration comparable as
  the motor count grows. A single motor can leave a body underactuated.
- The first one or two readings are goal minus position or angle, with a
  random permutation and signs. A single sensor reports one randomly chosen
  coordinate. Additional channels come from the first available entries
  of velocity divided by 4, position and actual drive divided by 40, two
  coordinates each. Above eight sensors, random unit projections of these
  six readings add redundant measurements. Extra channels are shuffled
  and signed separately. All wiring stays fixed within an episode.
- The reward after an action is `2 / (1 + d² / 0.6²) − 1`, where `d` is the
  length of the visible goal offset. It is +1 at the goal and zero at
  distance 0.6. Reward measures the final state of the decision.
- The simulator supplies a goal and defines the reward. A controller given
  the indices of the goal channels gets extra information. Label it
  separately from a controller that learns which observations predict reward.
  Family labels, coefficients, wire maps and copied futures stay outside
  the training examples.

## Generate, replay and compare

From the repository root, an example in Python uses the batch interface
to reproduce a generated trajectory.

```python
import numpy as np
from lab.continual.worlds import Batch, generate

options = {"family": "lattice", "sensors": 4, "motors": 3}
x, u, r = generate(np.random.default_rng(42), 64, 32, **options)
batch = Batch(np.random.default_rng(42), 64, **options)
np.testing.assert_array_equal(batch.observation, x[:, 0])
for t in range(32):
    np.testing.assert_array_equal(batch.step(u[:, t]), r[:, t])
    np.testing.assert_array_equal(batch.observation, x[:, t + 1])
```

For `N` episodes and `T` decisions, the shapes are `(N, T+1, sensors)`,
`(N, T, motors)` and `(N, T)`. Exploration draws every command independently
and uniformly. The stateful interface also accepts commands from a learner.
A deep copy of a batch preserves the current motion, lag and wiring, so an
evaluation can probe two commands from exactly the same state.

Match seeds, batch sizes, port counts and the number of calls between
conditions. Each batch draws four seeds for placement, sensors, motor axes
and physics. The parent generator then samples the command sequence.
`randomized=False` replaces coefficients with midpoints while retaining
placements, goals, graph choices, wiring and commands. At matched shapes,
switching family also preserves initial goal readings and exploration.
A larger batch can change individual episodes. Record batch sizes and seeds.

Run the [software checks](../../lab/tests/test_continual_worlds.py) with
`uv run python -W error -m unittest lab.tests.test_continual_worlds`.
They cover causal replay, paired draws, port counts, copied states, forces,
contacts, motor lag, stops, bounds and input validation.

## Limits

All tasks here share a goal geometry. Extra motors add ways to move in
two dimensions, and extra sensors cannot create new physical degrees of
freedom. Goals can be unreachable under limited actuation. Contacts occur
at discrete ticks, so sufficiently fast motion can miss an impact and a
wall correction can leave residual overlap. The generator provides
controlled interventions for a transfer study. No hardware measurements
calibrate these coefficients.
