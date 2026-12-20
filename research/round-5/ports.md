# One predictor for different sensor and motor counts

The [Round 4 predictor](../round-4/README.md#what-runs-today) had two
motor inputs and two sensor outputs. The [Round 5 model](../../lab/continual/ports.py)
learns how a motor's past and proposed command relate to a sensor's past.
It reuses the same functions on every channel. Changing the number of wires
requires no new parameters, padding to a maximum size or port IDs.

The [experiment design](protocol.md#b--shared-inputs-and-learned-action-choice)
separates prediction, action selection and control. This model predicts changes.
The controller decides which observations to expose and what to optimize.

## What the network learns

One history row contains the commands issued at a decision and the resulting
sensor changes. Commands are bounded to [−1, 1]. Each change is divided by
0.1 and clipped to [−4, 4] in history. At decision t the newest row is from
t−1. The target is the **raw** change at t. Keeping the current command
separate lets the controller compare alternatives with the same history.

1. A shared linear projection turns each sensor's history into two vectors,
   a local prediction and a sensitivity. A learned matrix mixes the mean
   of the tanh-transformed local vectors into a context for all sensors.
2. Each motor's history and proposed scalar command pass through separate
   learned affine maps and tanh. Multiplying their outputs element by element
   binds the proposed action to the right history. Sum these messages and
   divide by the square root of the motor count to limit changes in scale.
3. Each sensor multiplies the pooled message by its own sensitivity, adds
   its local prediction and the shared context, and applies tanh. A single
   learned scalar readout serves every sensor. Multiply by 0.1 to return
   to observation units. All weights and biases learn through the same
   mean pseudo-Huber loss as Round 4, computed in normalized units.

The multiplication in step 3 distributes over the sum in step 2. That lets
each sensor combine with each motor without storing a separate hidden vector
for every pair. For history length H and width W, the model has
**W² + (3H + 6)W + 1** parameters. The defaults H = 8 and W = 32 give
1,985 scalars. At fixed H and W, time and memory per example grow linearly
with the total number of channels. A batch groups examples of the same
shape. The next batch may have another shape and reuse the optimizer.

## Guarantees and limits

- Reorder motor histories and commands together and the sum stays the same.
  Reorder sensor histories and the outputs follow that permutation. The
  gradients stay the same when targets follow the same reordering, up to
  floating-point rounding. This symmetry covers order. Scale, polarity,
  rewiring during a history and changing units remain learning problems.
- Equal sensor histories produce equal forecasts. At birth, the network
  cannot distinguish untouched wires. It needs experience. A shared context
  of fixed width can lose information as the number of channels grows.
  Histories contain changes only, so an absolute position that cannot be
  inferred from recent motion is unavailable.
- `predict(past, actions)` takes histories shaped (batch, H, motors + sensors)
  or a single (H, motors + sensors) history and commands shaped (batch, motors).
  It returns (batch, sensors). `rollout(past, commands)` accepts
  (batch, steps, motors) and returns (batch, steps, sensors) raw changes.
  Each branch appends its own simulated transitions to a private history.
  No weight updates occur. Longer predictions can compound one-step errors.
  The caller owns the live history and must handle disconnects explicitly.

## Public lab adapter

[Wired](../../lab/continual/wired.py) exposes every reading and actuator
attached at the start of a fresh [solo life](../../lab/life.py). The
five public bodies run unchanged with their default settings, except
that the planar drone takes raw rotor commands. There are no scheduled
events, extra sensors, expert signals or private exam bodies.

| Body | Readings | Motors | Readings included before shuffling |
|---|---:|---:|---|
| Arm | 8 | 2 | Six joint channels and two target offsets |
| Raw planar drone | 8 | 2 | Five IMU channels, two target offsets and height |
| Cart and pole | 5 | 1 | Three pole and two cart channels |
| Tracker | 4 | 2 | Two motion and two camera channels |
| Quad | 38 | 4 | Gyro, level, flow and beacon triples, 24 lidar pixels and two vertical ranges |

For seed s, the simulator uses `1000 * s` and the original cable uses
`Wiring(s, "#0")`. That cable permutes and changes the signs of vector
channels within ports. We then flatten the visible sensors in attachment
order and shuffle across all port boundaries, including the lidar image.
Independent NumPy generators seeded with `[s, 87]` and `[s, 88]` give the
sensor and motor permutations. Both map anonymous channel indices to the
flattened lab order. The adapter inverts the motor permutation and uses
the cable's usual clipping to [−1, 1]. Both orders stay fixed for a body.
The learner receives no names, modality labels or image layout.

The adapter reads once at birth and once after each 20 ms simulator tick.
It holds a command for five ticks, returns their mean reward and exposes
the last cached observation read-only. Repeated reads and paused copies
do not resample the world. The counts above exclude any reward channel
appended by the experiment. Crash and fall counts are evaluation data only.

The [adapter tests](../../lab/tests/test_continual_wired.py) replay identical
commands through both paths with the extra permutation accounted for.
All five public bodies matched on every sampled reading, mean rewards
within recording precision, and crash or fall counts. Run
`OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m unittest lab.tests.test_continual_wired`.

## Checks and small benchmark

[Six tests](../../lab/tests/test_continual_ports.py) check every scalar
gradient of a small network by central differences, independent port
permutations, nonlinear command effects, private rollouts, malformed
shapes and learning with one optimizer across sizes.

The fitting test samples a fresh hidden matrix of random signs per example.
It maps the tanh of twice each command through this matrix, dividing by the
square root of the motor count. Four observed transitions give evidence
about the hidden signs. With seed 3 for the network, seed 16 for data,
width 24 and 100 Adam updates of 48 examples at 0.008, training alternates
between one and two motors and cycles through one to three sensors.
On 256 new examples with **three motors and four sensors**, mean squared
error was 0.00184 versus 0.00522 for predicting zero change. This single
synthetic check establishes that training can use past responses on an
unseen shape. It provides no evidence about physical control or retention.

Local timings in microseconds per call on an Intel Core i7-14700K with
NumPy 2.5.5 and one numerical library thread. Each cell is the median of
five repeats of 100 calls. These measure the default predictor alone,
excluding simulation, action search, data loading and optimizer updates.

| Motors | Sensors | 25 commands, one history | 25 three-step plans | Loss and gradients, batch 128 |
|---:|---:|---:|---:|---:|
| 1 | 1 | 25 | 109 | 277 |
| 2 | 8 | 70 | 348 | 1,194 |
| 4 | 16 | 125 | 625 | 2,515 |

Run from the repository root with the locked environment.

```sh
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m unittest -v lab.tests.test_continual_ports
.venv/bin/python - <<'PY'
from timeit import repeat
import numpy as np
from lab.continual.ports import PortPredictor

rng = np.random.default_rng(42)
net = PortPredictor(3)
for m, s in [(1, 1), (2, 8), (4, 16)]:
    past = rng.uniform(-1, 1, (128, 8, m + s))
    act = rng.uniform(-1, 1, (128, m))
    target = rng.normal(0, .1, (128, s))
    plans = rng.uniform(-1, 1, (25, 3, m))
    tests = [lambda: net.predict(past[0], act[:25]), lambda: net.rollout(past[0], plans),
             lambda: net.loss_and_gradients(past, act, target)]
    print(m, s, [round(np.median(repeat(f, number=100, repeat=5))*1e4) for f in tests])
PY
```
